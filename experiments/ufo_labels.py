#!/usr/bin/env python3
"""VideoUFO.csv'den yoğun kavram etiketi tablosu (GPU gerekmez).

Her klip için: id, topic, brief altyazı, kavram listesi (ayrıntılı altyazıdan içerik sözcükleri), kalite/hareket skorları.
Çıktı küçük tutulur (ayrıntılı altyazı atılır): labels.parquet (ya da labels.jsonl.gz), vocab.json (kavram -> klip sayısı), meta.json.
Eğitimde id, tar içindeki dosya adıyla eşleşir (ör. 'VideoUFO/<id>.mp4').
"""
import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

BASE = "https://huggingface.co/datasets/WenhaoWang/VideoUFO/resolve/main/VideoUFO.csv"
STOP = set("""a an the and or but of in on at to from with without by for as is are was were be been being it its this that these those
there their they them he she his her him we you i me my our your who whom which what when where while as than then so such very more most
some any each all both few many much one two three into onto over under above below up down out off again further once only own same
too can will just also not no nor how why has have had do does did doing would could should may might must about against between through
during before after video videos scene shot frame clip camera appears seems seem shows show showing shown begins begin opens open
continues continue throughout progresses progress then next finally another other around near behind front""".split())
WORD = re.compile(r"[a-z][a-z\-]{2,}")
SCORES = ["Aesthetic Quality", "Background Consistency", "Dynamic Degree", "Imaging Quality", "Motion Smoothness", "Subject Consistency"]


def concepts(text, limit=40):
    """Ayrıntılı altyazıdan sıralı, tekrarsız içerik sözcükleri (ilk geçiş sırası korunur)."""
    seen, out = set(), []
    for w in WORD.findall(str(text).lower()):
        if w in STOP or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= limit:
            break
    return out


def process_chunk(df, vocab):
    rows = []
    for rec in df.to_dict("records"):
        cs = concepts(rec.get("Detailed Caption", ""))
        vocab.update(cs)
        row = {"id": rec["ID"], "topic": rec.get("Topic", ""), "brief": rec.get("Brief Caption", ""), "concepts": cs}
        for k in SCORES:
            row[k] = float(rec[k]) if rec.get(k) == rec.get(k) else None
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=BASE, help="CSV URL ya da yerel yol")
    ap.add_argument("--out", default="out_ufo_labels")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50000)
    a = ap.parse_args(argv)
    import pandas as pd
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = a.src
    if src.startswith("http"):
        import requests
        resp = requests.get(src, stream=True, timeout=300)
        resp.raise_for_status()
        src = resp.raw
    vocab, rows, n = Counter(), [], 0
    for df in pd.read_csv(src, chunksize=a.chunk):
        rows += process_chunk(df, vocab)
        n += len(df)
        print(f"{n} satır", flush=True)
        if a.max_rows and n >= a.max_rows:
            break
    try:
        pd.DataFrame(rows).to_parquet(out / "labels.parquet", compression="zstd")
        fmt = "parquet"
    except Exception as exc:  # noqa: BLE001 - pyarrow yoksa jsonl.gz
        print("parquet yazılamadı:", type(exc).__name__)
        with gzip.open(out / "labels.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        fmt = "jsonl.gz"
    (out / "vocab.json").write_text(json.dumps(dict(vocab.most_common(20000)), ensure_ascii=False), encoding="utf-8")
    meta = {"satir": len(rows), "format": fmt, "sozluk": len(vocab), "en_sik": vocab.most_common(30),
            "kaynak": "WenhaoWang/VideoUFO (CC BY 4.0)"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
