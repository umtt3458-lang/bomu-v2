#!/usr/bin/env python3
"""Kavram bağlama (binding) testi: iki nesne yan yana (sol/sağ), hangisi nerede?

Veri: CIFAR-10'dan iki farklı sınıflı resim yan yana (32x64). Koşul iki kavram token'ı.
 - bag   : kavram token'ları konumsuz (torba) -> 'kedi ve köpek' ama kim nerede belli değil
 - bound : her token = kavram gömmesi + rol/konum gömmesi (sol/sağ) -> bağlama
 - bound_swap_test: bound modeli, kavram sırasını değiştirerek (sol=b, sağ=a) sınanır
Ölçü: küçük bir CIFAR sınıflandırıcıyla üretilen resmin sol ve sağ yarısı istenen sınıf mı (sol, sağ, ikisi birden).
Görsel modelde 'yürüyen insan telefonla konuşuyor' tipi birleşik isteklerin ilk, ölçülebilir basit hali.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.diffusion.flow import flow_matching_loss, sample_heun  # noqa: E402
from src.diffusion.memory import EMA  # noqa: E402
from src.diffusion.model_xattn import XAttnUNet, set_layout  # noqa: E402
from src.understand.common import get_device, load_cifar10, set_seed  # noqa: E402

N_TRAIN, N_VAL = 49000, 1000   # CIFAR-10 eğitim kümesi 50000: toplam bunu aşmamalı
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def to_pm1(x):
    x = x.float()
    return x * 2 - 1 if x.max() <= 1.01 else x / 127.5 - 1


def make_pairs(x, y, n, gen):
    """n çift: sol/sağ farklı sınıf. Dönüş: img (n,3,32,64), a (n,), b (n,)."""
    ia = torch.randint(0, len(x), (n,), generator=gen)
    ib = torch.randint(0, len(x), (n,), generator=gen)
    bad = y[ia] == y[ib]
    while bad.any():
        ib[bad] = torch.randint(0, len(x), (int(bad.sum()),), generator=gen)
        bad = y[ia] == y[ib]
    return torch.cat([x[ia], x[ib]], dim=3), y[ia], y[ib]


class Cond(nn.Module):
    """İki kavram token'ı üretir. bound=True: kavram + rol (sol/sağ) gömmesi; False: yalnızca kavram, sıra karışık (torba)."""

    def __init__(self, dim=64, bound=True):
        super().__init__()
        self.c = nn.Embedding(10, dim)
        self.r = nn.Embedding(2, dim)
        self.bound = bound

    def forward(self, a, b):
        ta, tb = self.c(a), self.c(b)
        if self.bound:
            ta, tb = ta + self.r.weight[0], tb + self.r.weight[1]
        else:   # torba: sırayı rastgele (eğitim) / sabit sıralı sınıf numarası (sınama) -> konum bilgisi yok
            lo, hi = torch.minimum(a, b), torch.maximum(a, b)
            ta, tb = self.c(lo), self.c(hi)
        return torch.stack([ta, tb], 1)


class Net(nn.Module):
    def __init__(self, base, bound, masked=False):
        super().__init__()
        self.cond = Cond(64, bound)
        self.unet = XAttnUNet(base=base, tok_dim=64, n_tok=2, mults=(1, 2, 4))
        if masked:   # sol token yalnızca sol yarıya, sağ token yalnızca sağ yarıya bakar
            set_layout(self.unet, [(0.0, 0.5), (0.5, 1.0)])

    def forward(self, x, t, c):
        return self.unet(x, t, self.cond(c[:, 0].long(), c[:, 1].long()))


def classifier(x, y, dev, steps=1500):
    net = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(), nn.Linear(256, 10)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(steps):
        i = torch.randint(0, len(x), (256,), device=dev)
        loss = F.cross_entropy(net(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(net, clf, dev, a, b, steps, gen):
    cond = torch.stack([a, b], 1).float().to(dev)
    x = sample_heun(net, (len(a), 3, 32, 64), steps=steps, cond=cond, device=str(dev), generator=gen).clamp(-1, 1)
    pl, pr = clf(x[..., :32]).argmax(1).cpu(), clf(x[..., 32:]).argmax(1).cpu()
    return {"sol": (pl == a).float().mean().item(), "sag": (pr == b).float().mean().item(),
            "ikisi": ((pl == a) & (pr == b)).float().mean().item()}, x


def run_mode(bound, x, y, dev, a, out, masked=False):
    net = Net(a.base, bound, masked).to(dev)
    ema = EMA(net, 0.999)
    opt = torch.optim.AdamW(net.parameters(), 2e-4)
    gen = torch.Generator().manual_seed(1)
    t0 = time.time()
    step = 0
    while time.time() - t0 < a.train_min * 60 and step < a.max_steps:
        img, ca, cb = make_pairs(x, y, a.batch, gen)
        loss = flow_matching_loss(net, img.to(dev), torch.stack([ca, cb], 1).float().to(dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        ema.update(net)
        step += 1
        if step % 500 == 0:
            print(f"{'masked' if masked else 'bound' if bound else 'bag'} adım {step} kayıp {loss.item():.3f}", flush=True)
    return net, ema, step


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="out_binding")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--train-min", type=float, default=15.0)
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_cifar10(a.data_root, n_train=N_TRAIN if not a.smoke else 600, n_val=N_VAL, n_test=0, seed=0, synthetic=a.smoke)
    x, y = to_pm1(d["x_train"]).to(dev), d["y_train"].long().to(dev)
    clf = classifier(x, y, dev, steps=1500 if not a.smoke else 5)
    if a.smoke:
        a.base, a.batch, a.n_eval, a.sample_steps = 16, 8, 16, 2
        a.max_steps = 3
    res = {}
    gen = torch.Generator().manual_seed(5)
    xc, yc = x.cpu(), y.cpu()
    _, ea, eb = make_pairs(xc, yc, a.n_eval, gen)
    for bound, masked in ((False, False), (True, False), (True, True)):
        net, ema, steps = run_mode(bound, xc, yc, dev, a, out, masked)
        ev = Net(a.base, bound, masked).to(dev).eval()
        ev.load_state_dict(net.state_dict())
        ema.copy_to(ev)
        name = "masked" if masked else "bound" if bound else "bag"
        m, imgs = evaluate(ev, clf, dev, ea, eb, a.sample_steps, torch.Generator(device=dev).manual_seed(3))
        m["adim"] = steps
        res[name] = m
        if bound and not masked:   # sıra değişimi: sol=b, sağ=a istendiğinde de doğru yere gidiyor mu
            m2, _ = evaluate(ev, clf, dev, eb, ea, a.sample_steps, torch.Generator(device=dev).manual_seed(4))
            res["bound_takas"] = m2
        try:
            import torchvision.utils as vu
            vu.save_image((imgs[:32].cpu() + 1) / 2, out / f"ornek_{name}.png", nrow=8)
        except Exception as exc:  # noqa: BLE001
            print("görsel kaydedilemedi:", type(exc).__name__)
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
