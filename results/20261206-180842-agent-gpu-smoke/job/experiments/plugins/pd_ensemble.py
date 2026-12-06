"""Üç ölçekli (yama 5, 6, 7) ve üç tohumlu yumuşak eşik sözlüğü topluluğu (boyut 24k)."""
from typing import Any, Dict

import torch

from experiments.plugins.pd_softthresh import SoftThreshFeatures

_DEFAULTS: Dict[str, Any] = {'k': 400, 'pool': 2, 'n_patches': 50000, 'seed': 0, 'alpha': 0.5}

SMOKE_PARAMS: Dict[str, Any] = {'k': 8, 'pool': 2, 'n_patches': 200, 'seed': 0, 'alpha': 0.5}


class Ensemble:
    def __init__(self, k, pool, n_patches, seed, alpha):
        self.members = [SoftThreshFeatures(k=k, patch=p, stride=1, pool=pool, n_patches=n_patches,
                                           seed=seed + i, alpha=alpha)
                        for i, p in enumerate((5, 6, 7))]

    def fit(self, x_train: torch.Tensor) -> "Ensemble":
        for m in self.members:
            m.fit(x_train)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        return torch.cat([m.transform(x, batch_size=batch_size) for m in self.members], dim=1)


def build(params: Dict[str, Any]):
    kw = dict(_DEFAULTS)
    for key, value in params.items():
        if key in _DEFAULTS:
            kw[key] = float(value) if key in ('alpha',) else int(value)
    return Ensemble(**kw)
