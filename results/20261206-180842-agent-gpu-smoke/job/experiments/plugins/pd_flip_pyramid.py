"""Lider pd_soft_flip + 2x2 ve 3x3 uzamsal piramit (boyut 26k)."""
from typing import Any, Dict

import torch
import torch.nn.functional as F

from experiments.plugins.pd_soft_flip import SoftThreshFeatures as SoftFlip
from src.understand.patch_dict import get_device

_DEFAULTS: Dict[str, Any] = {'patch': 6, 'stride': 1, 'n_patches': 50000, 'seed': 0, 'alpha': 0.5, 'k': 380}

SMOKE_PARAMS: Dict[str, Any] = {'patch': 6, 'stride': 1, 'n_patches': 200, 'seed': 0, 'alpha': 0.5, 'k': 8}


class FlipPyramid(SoftFlip):
    """Çevirme ortalamalı 2x2 + 3x3 havuzlama."""

    pools = (2, 3)

    def _pyramid(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        if self.pd.centroids_ is None:
            raise RuntimeError("PatchDictionary not fitted yet.")
        device, out = get_device(), []
        centroids = self.pd.centroids_.to(device)
        side = (x.shape[2] - self.pd.patch) // self.pd.stride + 1
        for start in range(0, len(x), batch_size):
            batch = x[start:start + batch_size].to(device)
            a = self.pd._extract_normalized_patches(batch) @ centroids.t()  # (B, L, k)
            codes = torch.cat([F.relu(a - self.alpha), F.relu(-a - self.alpha)], dim=2)
            codes = codes.permute(0, 2, 1).reshape(len(batch), 2 * self.pd.k, side, side)
            out.append(torch.cat([F.adaptive_avg_pool2d(codes, s).flatten(1)
                                  for s in self.pools], dim=1).cpu())
        return torch.cat(out, dim=0)

    def transform(self, x: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
        return (self._pyramid(x, batch_size) + self._pyramid(x.flip(3), batch_size)) / 2


def build(params: Dict[str, Any]):
    kw = dict(_DEFAULTS)
    for key, value in params.items():
        if key in _DEFAULTS:
            kw[key] = float(value) if key in ('alpha',) else int(value)
    return FlipPyramid(**kw)
