import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple


def flow_matching_loss(model: torch.nn.Module, x1: Tensor, cond: Optional[Tensor] = None) -> Tensor:
    """Flow matching loss.

    x0 ~ N(0, I) aynı boyutta x1 ile.
    t ~ U(0, 1) her örnek için skaler.
    xt = (1 - t) * x0 + t * x1
    hedef v = x1 - x0
    model(xt, t, cond) -> v̂
    MSE loss between v̂ ve v.
    """
    device = x1.device
    batch = x1.shape[0]
    x0 = torch.randn_like(x1, device=device)
    t = torch.rand(batch, device=device).view(batch, *([1] * (x1.dim() - 1)))
    xt = (1.0 - t) * x0 + t * x1
    target = x1 - x0
    t_flat = t.view(batch)
    v_hat = model(xt, t_flat, cond)
    loss = F.mse_loss(v_hat, target, reduction="mean")
    return loss


def time_schedule(steps: int, shift: float = 1.0) -> Tensor:
    """Monoton zaman çizelgesi (0 -> 1).

    shift > 1: daha fazla adımı düşük t (gürültülü) tarafa kaydırır.
    Few-step (4-8) için shift=1.5~2.0 önerilir.
    """
    if steps <= 1:
        return torch.tensor([0.0, 1.0])  # tek adım: iki nokta (başlangıç, bitiş)
    t = torch.linspace(0.0, 1.0, steps + 1)  # steps+1 nokta, dt'ler için
    if shift != 1.0:
        # power schedule: t'yi kaydır
        t = t ** shift
    return t


def sample_euler(
    model: torch.nn.Module,
    shape: Tuple[int, ...],
    steps: int = 8,
    cond: Optional[Tensor] = None,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
    shift: float = 1.0,
) -> Tensor:
    """Euler integrasyonu. shift ile few-step kalitesi artırılabilir."""
    device_obj = torch.device(device)
    x = torch.randn(shape, device=device_obj, generator=generator)
    ts = time_schedule(steps, shift=shift).to(device_obj)
    batch = shape[0]
    for i in range(steps):
        t = torch.full((batch,), fill_value=ts[i].item(), device=device_obj)
        dt = (ts[i + 1] - ts[i]).item()
        v = model(x, t, cond)
        x = x + dt * v
    return x


def sample_heun(
    model: torch.nn.Module,
    shape: Tuple[int, ...],
    steps: int = 8,
    cond: Optional[Tensor] = None,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
    shift: float = 1.0,
) -> Tensor:
    """Heun (2. derece). shift ile few-step kalitesi artar.

    Önerilen few-step ayarları:
      steps=6-8, shift=1.5 ~ 2.0
    """
    device_obj = torch.device(device)
    x = torch.randn(shape, device=device_obj, generator=generator)
    ts = time_schedule(steps, shift=shift).to(device_obj)
    batch = shape[0]
    for i in range(steps):
        t_k = torch.full((batch,), fill_value=ts[i].item(), device=device_obj)
        dt = (ts[i + 1] - ts[i]).item()
        v_k = model(x, t_k, cond)
        x_temp = x + dt * v_k
        t_k1 = torch.full((batch,), fill_value=ts[i + 1].item(), device=device_obj)
        v_k1 = model(x_temp, t_k1, cond)
        x = x + dt * 0.5 * (v_k + v_k1)
    return x
