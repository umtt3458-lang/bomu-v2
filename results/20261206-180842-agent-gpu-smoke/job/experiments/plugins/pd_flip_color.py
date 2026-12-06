"""pd_soft_flip + zıt renk kanallarında ikinci, küçük sözlük."""
from typing import Any, Dict

import torch

from experiments.plugins.pd_soft_flip import SoftThreshFeatures as SoftFlip

_DEFAULTS: Dict[str, Any] = {'patch': 6, 'stride': 1, 'n_patches': 50000, 'seed': 0, 'alpha': 0.5, 'k': 800, 'k2': 300, 'pool': 2}

SMOKE_PARAMS: Dict[str, Any] = {'patch': 6, 'stride': 1, 'n_patches': 200, 'seed': 0, 'alpha': 0.5, 'k': 8, 'k2': 8, 'pool': 2}


def opponent(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return torch.stack([(r - g) / 2, (r + g - 2 * b) / 4, (r + g + b) / 3], dim=1)


class FlipColor:
    def __init__(self, k2: int = 300, **kw: Any) -> None:
        self.rgb = SoftFlip(**kw)
        self.color = SoftFlip(**dict(kw, k=k2, seed=kw.get("seed", 0) + 1))
        self.scale = None

    def fit(self, x_train: torch.Tensor) -> "FlipColor":
        self.rgb.fit(x_train)
        o = opponent(x_train)
        # Her kanal ayrı ölçeklenir (ölçek yalnız eğitim verisinden).
        self.scale = o.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-3)
        self.color.fit(o / self.scale)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        if self.scale is None:
            raise RuntimeError("FlipColor not fitted yet.")
        o = opponent(x) / self.scale.to(x.device)
        return torch.cat([self.rgb.transform(x, batch_size=batch_size),
                          self.color.transform(o, batch_size=batch_size)], dim=1)


def build(params: Dict[str, Any]):
    kw = dict(_DEFAULTS)
    for key, value in params.items():
        if key in _DEFAULTS:
            kw[key] = float(value) if key in ('alpha',) else int(value)
    return FlipColor(**kw)
