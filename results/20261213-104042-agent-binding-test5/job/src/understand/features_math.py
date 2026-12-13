"""Hızlı matematik özellikleri: renk + Haar dalgacık + kenar.

Hepsi vektörleştirilmiş torch işlemleridir; cihazdan bağımsızdır (cuda varsa cuda).
Sütun düzeni: [renk 55 | dalgacık 45 | kenar 144] = 244.
"""
from functools import lru_cache

import torch
import torch.nn.functional as F

from src.understand.common import get_device

N_COLOR = 55
N_WAVELET = 45
N_EDGE = 144
_LEVELS = 3
_N_BINS = 8


def _grid_mean(t: torch.Tensor, g: int) -> torch.Tensor:
    """(N,C,H,W) -> (N, C*g*g): g x g hücre ortalamaları (H, W, g'ye bölünebilir)."""
    return F.adaptive_avg_pool2d(t, g).flatten(1)


def _gray(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _color_features(x: torch.Tensor) -> torch.Tensor:
    """Renk: 4x4 hücre ortalaması (48) + kanal std (3) + opponent ortalama/std (4) = 55."""
    grid = _grid_mean(x, 4)
    std = x.flatten(2).std(dim=2, unbiased=False)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    opp = torch.stack([r - g, (r + g) / 2 - b], dim=1).flatten(2)  # (N,2,HW)
    opp_feat = torch.cat([opp.mean(dim=2), opp.std(dim=2, unbiased=False)], dim=1)
    return torch.cat([grid, std, opp_feat], dim=1)


def _haar_level(cur: torch.Tensor):
    """Ortonormal tek-seviyeli 2B Haar. cur: (N,1,h,w), h ve w çift."""
    a = cur[..., 0::2, 0::2]
    b = cur[..., 0::2, 1::2]
    c = cur[..., 1::2, 0::2]
    d = cur[..., 1::2, 1::2]
    ll = (a + b + c + d) / 2
    lh = (a + b - c - d) / 2
    hl = (a - b + c - d) / 2
    hh = (a - b - c + d) / 2
    return ll, lh, hl, hh


def _wavelet_features(gray: torch.Tensor) -> torch.Tensor:
    """3 seviye Haar: alt bant |.| 2x2 ızgara ortalaması (3*4*3=36) + alt bant enerjisi (9) = 45."""
    grids, energies = [], []
    cur = gray
    for _ in range(_LEVELS):
        cur, lh, hl, hh = _haar_level(cur)
        for sub in (lh, hl, hh):
            grids.append(_grid_mean(sub.abs(), 2))              # (N,4)
            energies.append((sub ** 2).mean(dim=(1, 2, 3))[:, None])  # (N,1)
    return torch.cat(grids + energies, dim=1)


def _edge_features(gray: torch.Tensor) -> torch.Tensor:
    """Sobel: 8 yön kutusu x 4x4 ızgara büyüklük ağırlıklı histogram (128) + hücre ortalama büyüklük (16) = 144."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=gray.device, dtype=gray.dtype)
    kernels = torch.stack([kx, kx.t()]).unsqueeze(1)  # (2,1,3,3): gx, gy
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")  # sabit görüntüde sahte kenar olmasın
    g = F.conv2d(padded, kernels)  # (N,2,H,W)
    gx, gy = g[:, 0:1], g[:, 1:2]
    mag = torch.sqrt(gx ** 2 + gy ** 2)  # (N,1,H,W)
    ang = torch.remainder(torch.atan2(gy, gx), torch.pi)  # işaretsiz yön [0, pi)
    bins = torch.clamp((ang / torch.pi * _N_BINS).floor().long(), 0, _N_BINS - 1)  # (N,1,H,W)
    onehot = F.one_hot(bins.squeeze(1), _N_BINS).permute(0, 3, 1, 2).to(mag.dtype)  # (N,8,H,W)
    hist = _grid_mean(onehot * mag, 4)  # (N,8*16)
    avg_mag = _grid_mean(mag, 4)        # (N,16)
    return torch.cat([hist, avg_mag], dim=1)


def _compute(x: torch.Tensor) -> torch.Tensor:
    gray = _gray(x)
    return torch.cat([_color_features(x), _wavelet_features(gray), _edge_features(gray)], dim=1)


@lru_cache(maxsize=1)
def feature_dim() -> int:
    """Çıktının gerçek genişliği (sahte bir görüntü üzerinden ölçülür)."""
    with torch.no_grad():
        return int(_compute(torch.zeros(1, 3, 32, 32)).shape[1])


@torch.no_grad()
def extract_math_features(x: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    """x: (N,3,32,32) float32 [0,1] -> (N, feature_dim()) float32 CPU tensör."""
    device = get_device()
    outs = []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i:i + batch_size].to(device=device, dtype=torch.float32)
        outs.append(_compute(xb).cpu())
    if not outs:
        return torch.zeros(0, feature_dim())
    return torch.cat(outs, dim=0)
