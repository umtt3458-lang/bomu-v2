#!/usr/bin/env python3
"""Video otokodlayıcı (3B AE) eğitimi: gerçek Pexels kliplerini sıkıştırıp yeniden kurar.

Soru: videoyu 12x küçük bir koda sıkıştırıp ne kadar iyi geri kurabiliyoruz? (PSNR, keskinlik, zamansal tutarlılık.)
Çıktı: ae_video.pt (ağırlıklar + kanal ortalama/std + ayarlar), strips_eval<k>.png (üst satır gerçek, alt satır yeniden kurulan).
Bir sonraki adım experiments/video_latent.py bu dosyayı bulup gizli uzayda difüzyon eğitir.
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

from experiments.video_toy import save_strips  # noqa: E402
from src.diffusion.memory import autocast_ctx  # noqa: E402
from src.diffusion.train_utils import cosine_warmup_lr  # noqa: E402
from src.understand.common import get_device, set_seed  # noqa: E402
from src.video.ae import VideoAE, ae_loss, psnr  # noqa: E402
from src.video.synth import load_real_clips, temporal_stats  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real-dir", default="/kaggle/input")
    ap.add_argument("--ch", type=int, default=48)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--train-min", type=float, default=25.0)
    ap.add_argument("--evals", type=int, default=3)
    ap.add_argument("--out", default="out_video_ae")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


@torch.no_grad()
def reconstruct(ae, x, dev, chunk=8):
    outs = []
    for i in range(0, len(x), chunk):
        with autocast_ctx(dev.type, "fp16"):
            outs.append(ae(x[i:i + chunk].to(dev)).float().clamp(-1, 1))
    return torch.cat(outs)


def main(argv=None):
    a = parse_args(argv)
    if a.smoke:
        a.ch, a.latent, a.frames, a.size, a.batch, a.train_min, a.evals = 16, 4, 4, 32, 4, 0.05, 2
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, held = load_real_clips(a.real_dir, a.frames, a.size, dev)
    print(f"klipler: eğitim {len(train)}, bekletilen {len(held)}", flush=True)
    ae = VideoAE(a.ch, a.latent).to(dev)
    print("parametre:", sum(p.numel() for p in ae.parameters()), flush=True)
    opt = torch.optim.AdamW(ae.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    budget = a.train_min * 60
    marks = [budget * (i + 1) / a.evals for i in range(a.evals)]
    m = {"config": vars(a), "real_clips": temporal_stats(held), "curve": []}
    step, trained, tick = 0, 0.0, time.time()
    parts = {}
    while marks:
        ae.train()
        idx = torch.randint(0, len(train), (a.batch,), device=dev)
        x = train[idx].float() / 127.5 - 1
        x = torch.where(torch.rand(a.batch, 1, 1, 1, 1, device=dev) < 0.5, x.flip(-1), x)
        progress = min(1.0, (trained + time.time() - tick) / budget)
        if step < 200:
            for pg in opt.param_groups:
                pg["lr"] = a.lr * (step + 1) / 200
        else:
            for pg in opt.param_groups:
                pg["base_lr"] = a.lr
            cosine_warmup_lr(opt, int(progress * 10000), 10000, 0, min_ratio=0.1)
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(dev.type, "fp16"):
            xr = ae(x)
        loss, parts = ae_loss(x, xr.float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 200 == 0:
            print(f"adım {step} kayıp {loss.item():.4f} {parts} dk {(trained + time.time() - tick) / 60:.1f}", flush=True)
            if not torch.isfinite(loss):
                raise SystemExit(f"kayip sonlu degil, adim {step}")
        if trained + time.time() - tick >= marks[0]:
            trained += time.time() - tick
            marks.pop(0)
            ae.eval()
            sub = held[:64]
            rec = reconstruct(ae, sub, dev)
            r = {"psnr": psnr(sub, rec), "step": step, "train_minutes": trained / 60, **parts,
                 "recon_motion": temporal_stats(rec)["mean_change"], "real_motion": temporal_stats(sub)["mean_change"]}
            m["curve"].append(r)
            k = len(m["curve"])
            n = min(4, len(sub))
            save_strips(torch.cat([sub[:n], rec[:n]]), out / f"strips_eval{k}.png", rows=2 * n)
            (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
            print("DEĞERLENDİRME", r, flush=True)
            tick = time.time()
    ae.eval()
    with torch.no_grad(), autocast_ctx(dev.type, "fp16"):
        z = torch.cat([ae.encode(train[i:i + 16].float().div(127.5).sub(1)).float() for i in range(0, min(len(train), 256), 16)])
    mu, sd = z.mean(dim=(0, 1, 3, 4)), z.std(dim=(0, 1, 3, 4)).clamp_min(1e-4)
    torch.save({"state": {k: v.cpu() for k, v in ae.state_dict().items()}, "mu": mu.cpu(), "sd": sd.cpu(),
                "cfg": {"ch": a.ch, "latent": a.latent, "frames": a.frames, "size": a.size}}, out / "ae_video.pt")
    m["summary"] = m["curve"][-1]
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
