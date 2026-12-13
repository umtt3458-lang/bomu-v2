"""UFO etiket tablosu <-> klip eşleştirme: tar üye adı -> id -> konu/kavramlar; sınıf-koşullu eğitim için konu indeksi."""
import gzip
import json
from collections import Counter
from pathlib import Path


def member_id(name):
    """'VideoUFO/abc.12.mp4' ya da 'abc.12.mp4' -> 'abc.12'."""
    base = Path(name).name
    return base.rsplit(".", 1)[0] if "." in base and base.lower().rsplit(".", 1)[1] in ("mp4", "avi", "mkv", "webm", "mov") else base


def load_table(root):
    """root altındaki labels_*.parquet / labels_*.jsonl.gz -> {id: {topic, brief, concepts, dyn}}."""
    out = {}
    for f in sorted(Path(root).glob("**/labels_*")):
        if f.suffix == ".parquet":
            import pandas as pd
            recs = pd.read_parquet(f).to_dict("records")
        else:
            with gzip.open(f, "rt", encoding="utf-8") as h:
                recs = [json.loads(line) for line in h]
        for r in recs:
            out[r["id"]] = {"topic": r.get("topic", ""), "brief": r.get("brief", ""), "concepts": list(r.get("concepts") or []),
                            "dyn": r.get("Dynamic Degree")}
    return out


def topic_classes(names, table, top_k=20, min_clips=50):
    """Klip adlarından en sık top_k konuyu seç. Dönüş: (cls (len(names),) indeks ya da -1, konu listesi). Eşleşmeyen/seçilmeyen = -1."""
    topics = [table.get(member_id(n), {}).get("topic") for n in names]
    common = [t for t, c in Counter(t for t in topics if t).most_common(top_k) if c >= min_clips]
    idx = {t: i for i, t in enumerate(common)}
    return [idx.get(t, -1) for t in topics], common


def load_names(root):
    """ufo_*.json (tar üye adları) dosyalarını load_real_clips'in npy sırasıyla aynı sırada birleştirir."""
    names = []
    for f in sorted(Path(root).glob("**/ufo_*.json")):
        names += json.loads(f.read_text(encoding="utf-8"))
    return names


def lines_from_chunks(chunks):
    """Bayt parçaları -> satır sonları korunmuş metin satırları (csv, tırnaklı çok satırlı alanları böyle doğru okur)."""
    import codecs
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    buf = ""
    for ch in chunks:
        buf += dec.decode(ch)
        parts = buf.split("\n")
        buf = parts.pop()
        for ln in parts:
            yield ln + "\n"
    buf += dec.decode(b"", final=True)
    if buf:
        yield buf


def topic_table_from_csv(src, ids):
    """VideoUFO.csv'den (URL ya da yol) yalnızca istenen id'lerin konusunu ve hareket skorunu akıtarak okur -> {id: {"topic","dyn"}}. Yalnızca standart kütüphane."""
    import csv
    ids = set(ids)
    out = {}
    if str(src).startswith("http"):
        import requests
        resp = requests.get(src, stream=True, timeout=300)
        resp.raise_for_status()
        reader = csv.DictReader(lines_from_chunks(resp.iter_content(chunk_size=1 << 20)))
    else:
        # Open the CSV file using a context manager to keep it alive during iteration.
        with open(src, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["ID"] in ids:
                    out[row["ID"]] = {"topic": row["Topic"], "dyn": row.get("Dynamic Degree"), "caption": row.get("Detailed Caption", "")}
    return out


def concept_matrix(names, table, vocab_size=1024, min_clips=20, max_df=0.12, limit=40):
    """Her klip için altyazıdan kavram çok-sıcak vektörü. Sözcük: seçilen kliplerde min_clips..max_df*N aralığında geçen en sık vocab_size sözcük.
    Dönüş: (list[list[int]] klip başına sözcük indeksleri, vocab listesi). Dolgu ve çok nadir sözcükler dışarıda kalır."""
    from collections import Counter
    words = []
    for n in names:
        cap = table.get(member_id(n), {}).get("caption", "")
        words.append(_caption_words(cap, limit))
    df = Counter(w for ws in words for w in set(ws))
    n = max(1, len(names))
    vocab = [w for w, c in df.most_common() if min_clips <= c <= max_df * n][:vocab_size]
    index = {w: i for i, w in enumerate(vocab)}
    return [[index[w] for w in ws if w in index] for ws in words], vocab


_STOP = set("""a an the and or but of in on at to from with without by for as is are was were be been being it its this that these those
there their they them he she his her him we you i me my our your who whom which what when where while than then so such very more most
some any each all both few many much one two three into onto over under above below up down out off again further once only own same
too can will just also not no nor how why has have had do does did doing would could should may might must about against between through
during before after video videos scene shot frame clip camera appears seems seem shows show showing shown begins begin opens open
continues continue throughout progresses progress next finally another other around near behind front""".split())


def _caption_words(text, limit=40):
    import re
    seen, out = set(), []
    for w in re.findall(r"[a-z][a-z\-]{2,}", str(text).lower()):
        if w in _STOP or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= limit:
            break
    return out
