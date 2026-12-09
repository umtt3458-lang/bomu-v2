#!/usr/bin/env python3
"""Pexels-400k (video URL + başlık metadata'sı, Hugging Face) deneme çekimi: hız, hata oranı, örnek klipler.

Metadata parquet'i Hugging Face'ten indirilir (genel veri, token yok); her videonun URL'sinden ilk birkaç MB çekilir,
cv2 ile T kareye (adım stride) çözülüp merkez kırpımla size x size'a küçültülür. Diske yalnızca küçültülmüş dizi
(pexels_<n>.npy: N,T,size,size,3 uint8) ve altyazılar (pexels_<n>.json) yazılır; video dosyaları saklanmaz.
Lisans: Pexels License (CC0 değildir). Yalnızca araştırma/eğitim denemesi; ağırlık/veri yayınlamadan önce yeniden kontrol edilir.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HF = "https://huggingface.co/datasets/jovianzm/Pexels-400k/resolve/main/pexels_400k.parquet"
MAX_BYTES = 6_000_000


def clip_from_file(path, frames=16, stride=2, size=64, start_frac=0.1):
    """Video dosyası -> (frames, size, size, 3) uint8 merkez kırpım klip; yetersiz kare/bozuksa None."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        need = (frames - 1) * stride + 1
        if n and n < need:
            return None
        start = int(max(0, (n - need)) * start_frac) if n else 0
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        out, i = [], 0
        while len(out) < frames:
            ok, fr = cap.read()
            if not ok:
                return None
            if i % stride == 0:
                h, w = fr.shape[:2]
                s = min(h, w)
                fr = fr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
                out.append(cv2.cvtColor(cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            i += 1
        return np.stack(out).astype(np.uint8)
    finally:
        cap.release()


def fetch_clip(session, url, frames, stride, size):
    """(klip | None, hata etiketi, indirilen bayt). İlk MAX_BYTES baytı çeker (MP4 başı yeterli değilse 'decode' sayılır)."""
    try:
        r = session.get(url, timeout=30, stream=True, headers={"Range": f"bytes=0-{MAX_BYTES}"})
        if r.status_code not in (200, 206):
            return None, f"http{r.status_code}", 0
        data = r.raw.read(MAX_BYTES + 1, decode_content=True)
    except Exception as exc:  # noqa: BLE001
        return None, type(exc).__name__, 0
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        clip = clip_from_file(tmp, frames, stride, size)
    except Exception:  # noqa: BLE001
        clip = None
    finally:
        os.unlink(tmp)
    return clip, ("" if clip is not None else "decode"), len(data)


def pick_rows(df, n, min_dur=5, max_dur=60, seed=0):
    """Güvenli (sfw) ve uygun uzunlukta videolardan rastgele n satır."""
    d = df[df["sfw"].fillna(False).astype(bool) & df["duration"].between(min_dur, max_dur)]
    return d.sample(n=min(n, len(d)), random_state=seed).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="farklı koşular farklı videolar seçsin")
    ap.add_argument("--out", default="out_pexels_probe")
    a = ap.parse_args(argv)
    import pandas as pd
    import requests
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=a.workers * 2))
    meta = out / "meta.parquet"
    meta.write_bytes(sess.get(HF, timeout=120).content)
    df = pick_rows(pd.read_parquet(meta), a.n, seed=a.seed)
    print(f"metadata: {len(df)} satır seçildi; ilk URL: {df['video'].iloc[0]}", flush=True)
    t0, clips, caps, errs, nbytes = time.time(), [], [], Counter(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_clip, sess, u, a.frames, a.stride, a.size) for u in df["video"]]
        for i, (f, title) in enumerate(zip(futs, df["title"])):
            clip, err, nb = f.result()
            nbytes += nb
            if clip is not None:
                clips.append(clip)
                caps.append(str(title))
            else:
                errs[err] += 1
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(df)} başarılı {len(clips)} hatalar {dict(errs)} {(i + 1) / (time.time() - t0):.1f} video/s", flush=True)
    secs = time.time() - t0
    summary = {"istenen": len(df), "basarili": len(clips), "hatalar": dict(errs), "saniye": round(secs, 1),
               "video_per_s": round(len(df) / secs, 2), "MB_indirilen": round(nbytes / 1e6, 1),
               "frames": a.frames, "stride": a.stride, "size": a.size}
    if clips:
        arr = np.stack(clips)
        np.save(out / f"pexels_{len(arr)}.npy", arr)
        (out / f"pexels_{len(arr)}.json").write_text(json.dumps(caps, ensure_ascii=False), encoding="utf-8")
        from PIL import Image
        grid = np.concatenate([np.concatenate(list(arr[i, ::max(1, a.frames // 6)][:6]), 1) for i in range(min(8, len(arr)))], 0)
        Image.fromarray(grid).save(out / "ornekler.png")
    meta.unlink()
    (out / "probe.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
