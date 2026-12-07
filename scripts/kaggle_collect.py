#!/usr/bin/env python3
"""Süre sınırına takılan Kaggle çalışmasının çıktısını (bittiyse) geri alır: results/<zaman>-collect/ altına."""
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask import mask  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 50 * 1024 * 1024


def kaggle(*a, timeout=900):
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True, timeout=timeout)
    return r.returncode, mask((r.stdout or "") + (r.stderr or ""))


HF_REPO = "Umutbozk/bomu-data"   # özel veri seti deposu (büyük çıktılar için)


def hf_upload(files, base, slug):
    """50 MB üstü dosyaları (anahtar varsa) özel HF veri setine yükler; hata toplamayı bozmaz, anahtar yazdırılmaz."""
    tok = os.environ.get("HF_TOKEN")
    if not files or not tok:
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
        for p in files:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{slug}/{p.relative_to(base).as_posix()}",
                            repo_id=HF_REPO, repo_type="dataset")
            print("HF'ye yüklendi:", p.name, round(p.stat().st_size / 1e6, 1), "MB")
    except Exception as exc:  # noqa: BLE001
        print("HF yüklemesi başarısız:", type(exc).__name__, mask(str(exc))[:200])


def main():
    user = os.environ.get("KAGGLE_USERNAME")
    if not user or not (os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")):
        print("Kaggle anahtarı yok")
        return 1
    slug = os.environ.get("KERNEL_SLUG") or "agent-run-batch"
    ref = f"{user}/{slug}"
    code, out = kaggle("kernels", "status", ref, timeout=120)
    print(slug, "->", out.strip().replace(user, "***")[:160])
    m = re.search(r'"?(\w+)"?\s*$', out.strip().rstrip('."'))
    low = out.lower()
    if code != 0 or "complete" not in low:
        print("henüz tamamlanmamış (ya da erişilemedi); çıktı alınmadı")
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    d = ROOT / "results" / f"{stamp}-collect-{slug}"
    d.mkdir(parents=True, exist_ok=True)
    code, out = kaggle("kernels", "output", ref, "-p", str(d))
    print("indirme:", code, out.strip()[-200:])
    big = [p for p in d.rglob("*") if p.is_file() and p.stat().st_size > MAX_FILE_BYTES]
    hf_upload(big, d, slug)
    for p in big:
        p.unlink()
    (ROOT / ".collected").write_text("1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
