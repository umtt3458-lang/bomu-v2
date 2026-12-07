#!/usr/bin/env python3
"""Video altyapısı ilk deneyi: yön koşullu (CFG) akış eşleştirme ile sentetik hareket videosu üretimi.

Soru: uzay-zaman U-Net (kare başına 2B U-Net + zamansal dikkat) koşul yönünde akıcı, tutarlı hareket üretebiliyor mu?
Metrikler (gerçek sentetik kliplerle karşılaştırmalı): direction_acc, jerk, visible_frac, mean_speed.
Eğitim süre bütçelidir; ara değerlendirmeler eşit aralıklıdır. Veri sınırsızdır (her adım taze üretilir).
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

from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx  # noqa: E402
from src.diffusion.model import count_params  # noqa: E402
from src.diffusion.train_utils import cosine_warmup_lr  # noqa: E402
from src.understand.common import get_device, set_seed  # noqa: E402
from src.video.model import NULL, VideoCFG, VideoUNet, load_body  # noqa: E402
from src.video.synth import N_DIRS, load_photos, load_real_clips, make_clips, motion_metrics, temporal_stats  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=int, default=48)
    ap.add_argument("--attn", choices=["mid", "all", "none"], default="mid", help="zamansal dikkat yeri")
    ap.add_argument("--tconv", action="store_true", help="zamansal 3B evrişim ekle")
    ap.add_argument("--image-frac", type=float, default=0.0, help="bütçenin bu oranında önce tek kare (görüntü) ön eğitimi")
    ap.add_argument("--bg", choices=["black", "smooth", "photo"], default="black")
    ap.add_argument("--photo-dir", default="/kaggle/input", help="pd12m_*.npy aranacak klasör (bg=photo)")
    ap.add_argument("--init-from", default="", help="görüntü modeli ckpt'si (dosya adı; /kaggle/input altında da aranır)")
    ap.add_argument("--freeze-body", type=float, default=0.0, help="bütçenin bu oranında gövde dondurulur, yalnız zamansal katmanlar eğitilir")
    ap.add_argument("--real-dir", default="", help="gerçek klipler (pexels_*.npy) bu klasörde aranır; verilirse koşulsuz gerçek video eğitimi")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--train-min", type=float, default=20.0)
    ap.add_argument("--evals", type=int, default=3)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=128)
    ap.add_argument("--out", default="out_video_toy")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def save_strips(videos, path, rows=8):
    """Her satır bir video, sütunlar kareler (iki kat büyütülmüş PNG)."""
    from PIL import Image
    v = ((videos[:rows].clamp(-1, 1) + 1) / 2).cpu()                    # (R, T, 3, H, W)
    R, T, C, H, W = v.shape
    g = v.permute(0, 3, 1, 4, 2).reshape(R * H, T * W, C)
    arr = (g * 255).byte().numpy()
    Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.NEAREST).save(path)


def _find(fname, out):
    """Çıktı klasöründe, sonra /kaggle/input altında (önceki kernel bağlıysa) dosya ara."""
    cands = [Path(out) / fname] + list(Path("/kaggle/input").glob(f"**/{fname}"))
    return next((c for c in cands if c.is_file()), None)


def save_gif(videos, path, n=4):
    from PIL import Image
    v = ((videos[:n].clamp(-1, 1) + 1) / 2).cpu()
    T = v.shape[1]
    frames = []
    for t in range(T):
        row = torch.cat(list(v[:, t]), 2).permute(1, 2, 0)
        frames.append(Image.fromarray((row * 255).byte().numpy()).resize((row.shape[1] * 3, row.shape[0] * 3), Image.NEAREST))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=150, loop=0)


@torch.no_grad()
def generate(ev, a, dev, dirs, chunk=4):
    """Klipleri küçük gruplar halinde örnekler (64px 16 kare tek seferde belleğe sığmaz)."""
    gen = torch.Generator(device=dev).manual_seed(7)
    outs = []
    for i in range(0, len(dirs), chunk):
        with autocast_ctx(dev.type, "fp16"):
            x = sample_heun(VideoCFG(ev, a.cfg).eval(), (len(dirs[i:i + chunk]), a.frames, 3, a.size, a.size),
                            steps=a.sample_steps, cond=dirs[i:i + chunk].to(dev), device=str(dev), generator=gen)
        outs.append(x.float().clamp(-1, 1))
    return torch.cat(outs)


def main(argv=None):
    a = parse_args(argv)
    if a.smoke:
        a.base, a.frames, a.size, a.batch, a.train_min, a.evals, a.sample_steps, a.n_eval = 16, 4, 16, 8, 0.05, 2, 2, 16
        if a.bg == "photo":
            a.bg = "smooth"   # smoke testte fotoğraf dosyası yok
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = VideoUNet(base=a.base, attn=a.attn, tconv=a.tconv).to(dev)
    ev = VideoUNet(base=a.base, attn=a.attn, tconv=a.tconv).to(dev).eval()
    init_info = None
    if a.init_from:
        src = Path(a.init_from) if Path(a.init_from).is_file() else _find(Path(a.init_from).name, out)
        if src is None:
            raise SystemExit(f"--init-from bulunamadı: {a.init_from}")
        loaded, total = load_body(model, torch.load(src, map_location="cpu", weights_only=True))
        if loaded < 0.9 * total:
            raise SystemExit(f"gövde ağırlıkları uyuşmuyor: {loaded}/{total}")
        ev.load_state_dict(model.state_dict())
        init_info = {"from": str(src), "loaded": loaded, "total": total}
        print("gövde yüklendi:", init_info, flush=True)
    ema = EMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    g = torch.Generator(device=dev).manual_seed(123)
    train_bg, eval_bg = (load_photos([a.photo_dir], a.size, dev) if a.bg == "photo" else (None, None))
    kind = "black" if a.bg == "photo" else a.bg
    real_train = None
    if a.real_dir:
        real_train, held = load_real_clips(a.real_dir, a.frames, a.size, dev)
        gt = held[:a.n_eval]
        eval_dirs = torch.full((len(gt),), NULL)
        real = temporal_stats(gt)
        print(f"gerçek klipler: eğitim {len(real_train)}, bekletilen {len(held)}", flush=True)
    else:
        gt, gd, _ = make_clips(a.n_eval, a.frames, a.size, torch.Generator(device=dev).manual_seed(99), dev, kind, eval_bg)
        eval_dirs = torch.arange(a.n_eval) % N_DIRS
        real = motion_metrics(gt, gd)
    m = {"params": count_params(model), "config": dict(vars(a)), "real_clips": real, "init": init_info, "curve": []}
    print("gerçek klipler:", real, flush=True)
    t_all, budget = time.time(), a.train_min * 60
    marks = [budget * (i + 1) / a.evals for i in range(a.evals)]
    step, trained, tick = 0, 0.0, time.time()
    loss = torch.zeros(())
    while marks:
        model.train()
        frozen = (trained + time.time() - tick) < a.freeze_body * budget
        for p_ in model.spatial.parameters():
            p_.requires_grad_(not frozen)
        img_phase = (trained + time.time() - tick) < a.image_frac * budget
        if real_train is not None:
            idx = torch.randint(0, len(real_train), (a.batch,), device=dev)
            x1 = real_train[idx].float() / 127.5 - 1
            x1 = torch.where(torch.rand(a.batch, 1, 1, 1, 1, device=dev) < 0.5, x1.flip(-1), x1)
            if img_phase:
                x1 = x1.flatten(0, 1).unsqueeze(1)
            d = torch.full((len(x1),), NULL, device=dev)
        elif img_phase:   # görüntü ön eğitimi: tek kare klipler, koşulsuz (yön tek karede bilinemez)
            x1, d, _ = make_clips(a.batch * a.frames, 1, a.size, g, dev, kind, train_bg)
            d = torch.full_like(d, NULL)
        else:
            x1, d, _ = make_clips(a.batch, a.frames, a.size, g, dev, kind, train_bg)
            d = torch.where(torch.rand(a.batch, device=dev) < 0.1, torch.full_like(d, NULL), d)
        t = torch.rand(len(x1), device=dev)
        tv = t.view(-1, 1, 1, 1, 1)
        x0 = torch.randn_like(x1)
        xt = (1 - tv) * x0 + tv * x1
        progress = min(1.0, (trained + time.time() - tick) / budget)
        if step < 300:
            for pg in opt.param_groups:
                pg["lr"] = a.lr * (step + 1) / 300
        else:
            for pg in opt.param_groups:
                pg["base_lr"] = a.lr
            cosine_warmup_lr(opt, int(progress * 10000), 10000, 0, min_ratio=0.1)
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(dev.type, "fp16"):
            loss = F.mse_loss(model(xt, t, d).float(), x1 - x0)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.decay = min(0.999, (step + 1) / (step + 10))
        ema.update(model)
        step += 1
        if step % 500 == 0:
            print(f"adım {step} kayıp {loss.item():.4f} dk {(trained + time.time() - tick) / 60:.1f}", flush=True)
            if not torch.isfinite(loss):
                raise SystemExit(f"kayip sonlu degil, adim {step}")
        if trained + time.time() - tick >= marks[0]:
            trained += time.time() - tick
            marks.pop(0)
            ema.copy_to(ev)
            vid = generate(ev, a, dev, eval_dirs)
            r = temporal_stats(vid) if real_train is not None else motion_metrics(vid, eval_dirs)
            r.update(step=step, train_minutes=trained / 60, loss=float(loss), image_phase=bool(img_phase))
            m["curve"].append(r)
            k = len(m["curve"])
            save_strips(vid[:N_DIRS], out / f"strips_eval{k}.png")
            save_gif(vid[:N_DIRS], out / f"samples_eval{k}.gif")
            torch.save({kk: v.half().cpu() for kk, v in ema.shadow.items()}, out / "ckpt_ema_fp16.pt")
            (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
            print("DEĞERLENDİRME", r, flush=True)
            tick = time.time()
    m["summary"] = m["curve"][-1]
    m["total_seconds"] = time.time() - t_all
    save_strips(gt[:N_DIRS], out / "strips_real.png")
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
