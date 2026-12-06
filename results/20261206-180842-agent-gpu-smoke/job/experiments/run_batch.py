#!/usr/bin/env python3
"""Bir iş listesini (JSON) tek oturumda art arda koşturur (Kaggle kuyruğunu tek sefer beklemek için).

İş biçimi: {"plugin": "patchdict", "params": {...}, "tag": "k1600", "n_train": 15000, "n_val": 2000, "n_test": 10000}
Bir iş hata verirse kaydedilir ve sıradakine geçilir; en az biri başarılıysa çıkış kodu 0'dır.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import harness  # noqa: E402


def run_jobs(jobs, out_dir, data_root, synthetic=False, seed=0):
    summary = []
    for j in jobs:
        argv = ["--plugin", j["plugin"], "--params", json.dumps(j.get("params", {})),
                "--n-train", str(j.get("n_train", 5000)), "--n-val", str(j.get("n_val", 1000)),
                "--n-test", str(j.get("n_test", 2000)), "--seed", str(j.get("seed", seed)),
                "--tag", j["tag"], "--out-dir", str(out_dir), "--data-root", str(data_root)]
        if synthetic:
            argv.append("--synthetic")
        t0 = time.time()
        print(f"\n=== iş: {j['plugin']} / {j['tag']} ===", flush=True)
        try:
            harness.main(argv)
            summary.append({"tag": j["tag"], "plugin": j["plugin"], "ok": True, "seconds": round(time.time() - t0, 1)})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            summary.append({"tag": j["tag"], "plugin": j["plugin"], "ok": False,
                            "error": f"{exc.__class__.__name__}: {exc}"[:300], "seconds": round(time.time() - t0, 1)})
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    summary = run_jobs(jobs, a.out_dir, a.data_root, a.synthetic)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"batch_{Path(a.jobs).stem}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nÖZET:")
    for s in summary:
        print(f"  {'OK ' if s['ok'] else 'HATA'} {s['plugin']}/{s['tag']} {s['seconds']}s {s.get('error', '')}")
    return 0 if any(s["ok"] for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
