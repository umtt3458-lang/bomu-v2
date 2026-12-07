"""Difüzyon eğitim yardımcıları: logit-normal zaman, ısınmalı kosinüs LR, kenar kaybı, süre bütçeli eğitim."""
import contextlib
import math
import time
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from src.diffusion.memory import EMA, autocast_ctx


def sample_t_logit_normal(b: int, device, mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """t = sigmoid(N(mean, std)); (0, 1) içinde, orta gürültü seviyelerine ağırlık verir."""
    t = torch.sigmoid(torch.randn(b, device=device) * std + mean)
    return t.clamp(1e-5, 1 - 1e-5)


def edge_loss(pred_x1: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Sobel kenarları arasındaki L1 farkı (bulanıklığa karşı)."""
    c = x1.shape[1]
    sx = x1.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
    k = torch.stack([sx, sx.t()]).unsqueeze(1).repeat(c, 1, 1, 1)  # (2c, 1, 3, 3)
    return F.l1_loss(F.conv2d(pred_x1.float(), k.float(), groups=c),
                     F.conv2d(x1.float(), k.float(), groups=c))


def flow_matching_loss_weighted(model, x1: torch.Tensor, cond: Optional[torch.Tensor] = None,
                                t_sampler: Optional[Callable] = None,
                                edge_weight: float = 0.0) -> torch.Tensor:
    """flow.flow_matching_loss ile aynı hedef; t verilen örnekleyiciden gelir."""
    b, device = x1.shape[0], x1.device
    t = t_sampler(b, device) if t_sampler else torch.rand(b, device=device)
    tv = t.view(b, *([1] * (x1.dim() - 1)))
    x0 = torch.randn_like(x1)
    xt = (1 - tv) * x0 + tv * x1
    v = model(xt, t, cond)
    loss = F.mse_loss(v, x1 - x0)
    if edge_weight > 0:
        loss = loss + edge_weight * edge_loss(xt + (1 - tv) * v, x1)
    return loss


def cosine_warmup_lr(opt, step: int, total: int, warmup: int, min_ratio: float = 0.0) -> float:
    """Doğrusal ısınma, sonra kosinüs azalma. Her parametre grubunun temel lr'si korunur."""
    if step < warmup:
        ratio = (step + 1) / max(warmup, 1)
    else:
        p = min(1.0, (step - warmup) / max(total - warmup, 1))
        ratio = min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    for g in opt.param_groups:
        g.setdefault("base_lr", g["lr"])
        g["lr"] = g["base_lr"] * ratio
    return opt.param_groups[0]["lr"]


def train_loop(model, data_fn: Callable, minutes: float, lr: float = 2e-4, ema_decay: float = 0.9995,
               use_logit_normal: bool = True, grad_clip: float = 1.0, fp16: bool = True,
               edge_weight: float = 0.0, max_steps: Optional[int] = None, warmup_frac: float = 0.05):
    """data_fn() -> (x1, cond). Süre (veya max_steps) dolana kadar eğitir. (ema, geçmiş) döner."""
    device = next(model.parameters()).device
    use_amp = fp16 and device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, ema_decay)
    sampler = sample_t_logit_normal if use_logit_normal else None
    budget, start, step, losses = minutes * 60, time.time(), 0, []
    model.train()
    while time.time() - start < budget and (max_steps is None or step < max_steps):
        # İlerleme: adım sınırı varsa adıma, yoksa süreye göre.
        progress = step / max_steps if max_steps else (time.time() - start) / budget
        cosine_warmup_lr(opt, int(progress * 10000), 10000, int(warmup_frac * 10000))
        x1, cond = data_fn()
        x1 = x1.to(device)
        cond = cond.to(device) if cond is not None else None
        with autocast_ctx(device.type, "fp16") if use_amp else contextlib.nullcontext():
            loss = flow_matching_loss_weighted(model, x1, cond, sampler, edge_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        # Başta kısa bellekli EMA: rastgele başlangıç ağırlıkları uzun süre kalmasın.
        ema.decay = min(ema_decay, (step + 1) / (step + 10))
        ema.update(model)
        step += 1
        losses.append(loss.detach())
    history = {"steps": step, "seconds": time.time() - start,
               "losses": torch.stack(losses).float().cpu().tolist() if losses else []}
    return ema, history
