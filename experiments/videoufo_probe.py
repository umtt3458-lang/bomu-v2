#!/usr/bin/env python3
"""VideoUFO (CC BY 4.0, ~1,09M altyazılı klip; HF'de 200 tar) deneme çekimi: tar'ı akıtarak oku, klipleri çöz, hızı ölç.

Ham video diske yazılmaz (yalnızca çözmek için geçici dosya); çıktı küçültülmüş dizidir:
ufo_<n>.npy (N,T,size,size,3 uint8) + ufo_<n>.json (tar içindeki dosya adları; altyazı eşleştirmesi için) + probe.json.
Lisans: videolar CC BY 4.0 (kaynak: WenhaoWang/VideoUFO, NeurIPS 2025 D&B); yayında atıf gerekir.
"""
import argparse
import json
import os
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.pexels_probe import clip_from_file  # noqa: E402

BASE = "https://huggingface.co/datasets/WenhaoWang/VideoUFO/resolve/main/"
VIDEO_EXT = (".mp4", ".avi", ".mkv", ".webm", ".mov")


def decode_bytes(data, name, frames, stride, size):
    """Bayt dizisi -> klip (frames,size,size,3) ya da None. Geçici dosya kullanır (cv2 dosyadan okur)."""
    fd, tmp = tempfile.mkstemp(suffix=Path(name).suffix or ".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        clip = clip_from_file(tmp, frames, stride, size)
        return clip if clip is not None else clip_from_file(tmp, frames, 1, size)
    except Exception:  # noqa: BLE001
        return None
    finally:
        os.unlink(tmp)


def stream_clips(fileobj, frames=16, stride=2, size=64, workers=8, max_clips=None, deadline=None):
    """Tar akışından (name, clip|None, bayt) üretir; çözme iş parçacıklarında paralel, sıra korunur."""
    pend, seen_names = [], []
    with tarfile.open(fileobj=fileobj, mode="r|*") as tf, ThreadPoolExecutor(workers) as ex:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith(VIDEO_EXT):
                continue
            data = tf.extractfile(m).read()
            seen_names.append(m.name)
            pend.append((m.name, len(data), ex.submit(decode_bytes, data, m.name, frames, stride, size)))
            while len(pend) > workers * 4:
                n, nb, f = pend.pop(0)
                yield n, f.result(), nb
            if (max_clips and len(seen_names) >= max_clips) or (deadline and time.time() > deadline):
                break
        for n, nb, f in pend:
            yield n, f.result(), nb


def _strip(argv):
    """--tars ve --out değerlerini argv'den çıkarır (alt çağrılar kendi değerini ekler)."""
    res, skip = [], False
    for x in argv:
        if skip:
            skip = False
        elif x in ("--tars", "--out", "--tar"):
            skip = True
        else:
            res.append(x)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tar", type=int, default=1, help="VideoUFO_tar/VideoUFO_<n>.tar (1..200)")
    ap.add_argument("--tars", default="", help="virgülle çoklu tar, ör. 2,3,4 (verilirse --tar yok sayılır)")
    ap.add_argument("--max-clips", type=int, default=6000)
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="out_videoufo_probe")
    a = ap.parse_args(argv)
    if a.tars:
        rc = 0
        for n in [int(x) for x in a.tars.split(",") if x.strip()]:
            sub = [x for x in (argv if argv is not None else sys.argv[1:])]
            rc |= main(_strip(sub) + ["--tar", str(n), "--out", str(Path(a.out) / f"tar{n}")])
        return rc
    import requests
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {"tar": a.tar}
    try:   # metadata sütunlarını görmek için CSV'nin ilk baytları
        r = requests.get(BASE + "VideoUFO.csv", headers={"Range": "bytes=0-2500"}, timeout=60)
        info["csv_head"] = r.content[:1500].decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        info["csv_head"] = f"okunamadı: {type(exc).__name__}"
    url = BASE + f"VideoUFO_tar/VideoUFO_{a.tar}.tar"
    t0 = time.time()
    for attempt in range(6):   # HF/LFS 5xx geçici olabilir
        resp = requests.get(url, stream=True, timeout=120)
        info["http"] = resp.status_code
        if resp.status_code < 500:
            break
        print(f"HTTP {resp.status_code}, yeniden deneme {attempt + 1}", flush=True)
        time.sleep(20 * (attempt + 1))
    if resp.status_code != 200:
        (out / "probe.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(info)
        return 1
    clips, names, errs, nbytes = [], [], Counter(), 0
    i = -1
    for attempt in range(3):   # bağlantı koparsa baştan dene; toplanan klipler korunur (ilk deneme yeterliyse durur)
        if attempt:
            time.sleep(15)
            resp = requests.get(url, stream=True, timeout=120)
            clips, names, nbytes, i = [], [], 0, -1
        try:
            for i, (name, clip, nb) in enumerate(stream_clips(resp.raw, a.frames, a.stride, a.size, a.workers, a.max_clips,
                                                              t0 + a.max_minutes * 60)):
                nbytes += nb
                if clip is None:
                    errs["decode"] += 1
                else:
                    clips.append(clip)
                    names.append(name)
                if (i + 1) % 500 == 0:
                    print(f"{i + 1} video, başarılı {len(clips)}, {(i + 1) / (time.time() - t0):.1f} video/s, {nbytes / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
            break
        except Exception as exc:  # noqa: BLE001 - HF bağlantı kopması vb.
            info["akis_hatasi"] = f"{type(exc).__name__}: {str(exc)[:120]}"
            print("akış koptu:", info["akis_hatasi"], f"(alınan klip {len(clips)})", flush=True)
            if len(clips) >= 1500:
                break
    secs = time.time() - t0
    info.update({"video": len(clips) + sum(errs.values()), "basarili": len(clips), "hatalar": dict(errs), "saniye": round(secs, 1),
                 "video_per_s": round((len(clips) + sum(errs.values())) / secs, 2), "MB": round(nbytes / 1e6, 1),
                 "MB_per_s": round(nbytes / 1e6 / secs, 1), "ilk_adlar": names[:5], "frames": a.frames, "size": a.size})
    if clips:
        arr = np.stack(clips)
        np.save(out / f"ufo_{len(arr)}.npy", arr)
        (out / f"ufo_{len(arr)}.json").write_text(json.dumps(names), encoding="utf-8")
        from PIL import Image
        grid = np.concatenate([np.concatenate(list(arr[i, ::max(1, a.frames // 6)][:6]), 1) for i in range(min(8, len(arr)))], 0)
        Image.fromarray(grid).save(out / "ornekler.png")
    (out / "probe.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
