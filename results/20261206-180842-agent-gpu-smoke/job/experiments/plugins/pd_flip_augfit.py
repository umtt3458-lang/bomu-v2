"""pd_soft_flip; sözlük özgün, çevrilmiş ve kaydırılmış görüntülerden öğrenilir."""
from typing import Any, Dict

import torch
import torch.nn.functional as F

from experiments.plugins.pd_soft_flip import SoftThreshFeatures as SoftFlip
from experiments.plugins.pd_softthresh import SoftThreshFeatures as SoftThresh

_DEFAULTS: Dict[str, Any] = {'patch': 6, 'stride': 1, 'n_patches': 50000, 'seed': 0, 'alpha': 0.5, 'k': 1000, 'pool': 2, 'shift': 2}

SMOKE_PARAMS: Dict[str, Any] = {'patch': 6, 'stride': 1, 'n_patches': 200, 'seed': 0, 'alpha': 0.5, 'k': 8, 'pool': 2, 'shift': 2}


def random_shift(x: torch.Tensor, shift: int, seed: int) -> torch.Tensor:
    """Her görüntüyü yansıtmalı dolguyla en fazla +-shift piksel kaydırır."""
    if shift <= 0:
        return x
    g = torch.Generator().manual_seed(seed)
    n, _, h, w = x.shape
    padded = F.pad(x, (shift,) * 4, mode="reflect")
    dy = torch.randint(0, 2 * shift + 1, (n,), generator=g).tolist()
    dx = torch.randint(0, 2 * shift + 1, (n,), generator=g).tolist()
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


class FlipAugFit(SoftFlip):
    def __init__(self, shift: int = 2, **kw: Any) -> None:
        super().__init__(**kw)
        self.shift = int(shift)

    def fit(self, x_train: torch.Tensor) -> "FlipAugFit":
        # Üç grup eşit büyüklükte olduğu için yamalar gruplardan eşit olasılıkla çekilir.
        groups = [x_train, x_train.flip(3), random_shift(x_train, self.shift, self.pd.seed)]
        SoftThresh.fit(self, torch.cat(groups, dim=0))
        return self


def build(params: Dict[str, Any]):
    kw = dict(_DEFAULTS)
    for key, value in params.items():
        if key in _DEFAULTS:
            kw[key] = float(value) if key in ('alpha',) else int(value)
    return FlipAugFit(**kw)
