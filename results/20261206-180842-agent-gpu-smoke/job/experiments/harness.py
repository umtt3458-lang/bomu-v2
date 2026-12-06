#!/usr/bin/env python3
"""Ortak değerlendirme koşum takımı (harness).

Yapay zekaların yazdığı özellik çıkarıcı EKLENTİLER (experiments/plugins/<ad>.py) burada,
hepsi için AYNI protokolle ölçülür: aynı veri bölünmesi, standartlaştırma, kapalı biçimli
ridge probe, lambda seçimi doğrulama kümesiyle, test yalnız seçilen lambda ile raporlanır.

Eklenti sözleşmesi:
  build(params: dict) -> nesne;  nesne.fit(x_train) ve nesne.transform(x) -> (N, D) tensör.
  Eklenti ETİKET GÖRMEZ (denetimsiz özellik öğrenimi) ve skorlamayı değiştiremez.
  İsteğe bağlı: modülde SMOKE_PARAMS (küçük test parametreleri), nesnede signed_sqrt = False.
Kullanım:
  python experiments/harness.py --plugin patchdict --params '{"k":1600,"pool":2}' --tag deneme
"""
import argparse
import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.understand.common import Timer, get_device, load_cifar10, set_seed  # noqa: E402
from src.understand.probe import Standardizer, select_and_score, signed_sqrt  # noqa: E402

LAMS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
MAX_DIM = 16384
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


def load_plugin(name):
    if not NAME_RE.match(name):
        raise SystemExit(f"geçersiz eklenti adı: {name!r}")
    return importlib.import_module(f"experiments.plugins.{name}")


def check_features(f, n, max_dim=MAX_DIM):
    if not isinstance(f, torch.Tensor) or f.ndim != 2 or f.shape[0] != n:
        raise ValueError(f"transform (N,D) tensör döndürmeli; N={n}, gelen={getattr(f, 'shape', type(f))}")
    if not 1 <= f.shape[1] <= max_dim:
        raise ValueError(f"boyut 1..{max_dim} aralığında olmalı, gelen {f.shape[1]}")
    f = f.detach().float().cpu()
    if not torch.isfinite(f).all():
        raise ValueError("özelliklerde NaN/inf var")
    return f


def evaluate(plugin, x, y, dev, max_dim=MAX_DIM, lams=LAMS):
    """x, y: {'train','val','test'} sözlükleri. Eklenti yalnız x['train'] görür (etiket yok)."""
    times = {}
    with Timer() as t:
        plugin.fit(x["train"])
    times["fit_s"] = t.seconds
    feats = {}
    with Timer() as t:
        for s in ("train", "val", "test"):
            feats[s] = check_features(plugin.transform(x[s]), x[s].shape[0], max_dim)
    times["transform_s"] = t.seconds
    n_all = sum(v.shape[0] for v in x.values())
    times["ms_per_img"] = 1000 * t.seconds / n_all
    if len({f.shape[1] for f in feats.values()}) != 1:
        raise ValueError("train/val/test özellik boyutları aynı olmalı")
    f = {s: v.to(dev) for s, v in feats.items()}
    if getattr(plugin, "signed_sqrt", True):
        f = {s: signed_sqrt(v) for s, v in f.items()}
    sc = Standardizer().fit(f["train"])
    f = {s: sc.transform(v) for s, v in f.items()}
    with Timer() as t:
        r = select_and_score(f["train"], y["train"], f["val"], y["val"], f["test"], y["test"], lams)
    times["probe_s"] = t.seconds
    return {"dim": int(feats["train"].shape[1]), "best_lam": float(r["best_lam"]),
            "val_acc": float(r["val_acc"]), "test_acc": float(r["test_acc"]),
            "val_acc_by_lam": {str(k): float(v) for k, v in r["val_acc_by_lam"].items()}, "times": times}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--params", default="{}", help="JSON sözlüğü")
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--max-dim", type=int, default=MAX_DIM)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    params = json.loads(a.params)
    set_seed(a.seed)
    dev = get_device()
    mod = load_plugin(a.plugin)
    data = load_cifar10(a.data_root, a.n_train, a.n_val, a.n_test, seed=a.seed, synthetic=a.synthetic)
    x = {s: data[f"x_{s}"] for s in ("train", "val", "test")}
    y = {s: data[f"y_{s}"] for s in ("train", "val", "test")}
    res = evaluate(mod.build(params), x, y, dev, max_dim=a.max_dim)
    out = {"plugin": a.plugin, "params": params, "tag": a.tag, "device":
           torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "n_train": a.n_train, "n_val": a.n_val, "n_test": a.n_test, "seed": a.seed,
           "synthetic": bool(a.synthetic), **res}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"exp_{a.plugin}_{a.tag}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    t = res["times"]
    print(f"cihaz: {out['device']} | eklenti={a.plugin} params={params}")
    print(f"boyut={res['dim']} val={res['val_acc']:.4f} test={res['test_acc']:.4f} lambda={res['best_lam']:g} "
          f"| fit {t['fit_s']:.1f}s, {t['ms_per_img']:.2f} ms/img, probe {t['probe_s']:.1f}s")
    print("RESULT " + json.dumps({"plugin": a.plugin, "tag": a.tag, "val": res["val_acc"], "test": res["test_acc"]}))
    print("yazıldı:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
