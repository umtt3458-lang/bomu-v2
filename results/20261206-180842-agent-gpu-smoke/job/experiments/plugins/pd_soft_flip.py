import torch
import torch.nn.functional as F
from typing import Dict, Any

from experiments.plugins.pd_softthresh import SoftThreshFeatures as BaseSoftThreshFeatures
from src.understand.patch_dict import get_device

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 8,
    "patch": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 200,
    "seed": 0,
    "alpha": 0.25,
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1000,
    "patch": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 50000,
    "seed": 0,
    "alpha": 0.25,
}

class SoftThreshFeatures(BaseSoftThreshFeatures):
    def fit(self, x_train: torch.Tensor) -> "SoftThreshFeatures":
        """Sözlüğü hem orijinal hem yatay çevrilmiş veriler üzerinde öğren.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        """
        # Orijinal ve yatay çevrilmiş verileri birleştir
        x_train_flipped = x_train.flip(3)
        x_combined = torch.cat([x_train, x_train_flipped], dim=0)
        super().fit(x_combined)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi yumuşak eşikli kodlayıcıya dönüştür, orijinal ve çevrilmiş özellikleri ortala.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 2*k*4) CPU float32 tensör.
        """
        # Orijinal ve yatay çevrilmiş verileri ayrı ayrı dönüştür
        x_flipped = x.flip(3)
        feats_orig = super().transform(x, batch_size=batch_size)
        feats_flipped = super().transform(x_flipped, batch_size=batch_size)
        # Ortalama al ve döndür
        return (feats_orig + feats_flipped) / 2.0

def build(params: Dict[str, Any]):
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # Varsayılanları güncelle, int tipine zorla (alpha hariç).
    kw: Dict[str, Any] = {k: int(v) for k, v in params.items() if k in _DEFAULTS and k != "alpha"}
    # alpha bir float olabilir, varsayılanı koru.
    if "alpha" in params:
        kw["alpha"] = float(params["alpha"])
    # Eksik parametreleri defaults ile doldur.
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return SoftThreshFeatures(**kw)