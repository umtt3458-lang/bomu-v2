import torch
from typing import Dict, Any

from src.understand.patch_dict import PatchDictionary, get_device

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 8,
    "patch_small": 4,
    "patch_large": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 200,
    "seed": 0,
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 500,
    "patch_small": 4,
    "patch_large": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 50000,
    "seed": 0,
}


class DualPatchDict:
    """İki farklı yama boyutuna sahip sözlüğü birleştiren özellik çıkarıcı.

    4x4 ve 6x6 yama sözlüklerinin özelliklerini birleştirir.
    """

    def __init__(self, k: int = 500, patch_small: int = 4, patch_large: int = 6,
                 stride: int = 1, pool: int = 2, n_patches: int = 50000, seed: int = 0):
        self.k = k
        self.patch_small = patch_small
        self.patch_large = patch_large
        self.stride = stride
        self.pool = pool
        self.n_patches = n_patches
        self.seed = seed

        # İki ayrı sözlük oluştur
        self.dict_small = PatchDictionary(
            k=k, patch=patch_small, stride=stride, pool=pool,
            n_patches=n_patches, seed=seed
        )
        self.dict_large = PatchDictionary(
            k=k, patch=patch_large, stride=stride, pool=pool,
            n_patches=n_patches, seed=seed + 1  # Farklı tohum ile çeşitlilik
        )

    def fit(self, x_train: torch.Tensor) -> "DualPatchDict":
        """Her iki sözlüğü de veriler üzerinde öğren.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        Returns:
            self
        """
        self.dict_small.fit(x_train)
        self.dict_large.fit(x_train)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Her iki sözlükten özellikleri çıkar ve birleştir.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, D) CPU float32 tensör, D = k * pool * pool * 2
        """
        # Her iki sözlükten özellikleri çıkar
        feats_small = self.dict_small.transform(x, batch_size=batch_size)
        feats_large = self.dict_large.transform(x, batch_size=batch_size)

        # Özellikleri birleştir (concatenate)
        # Her sözlük (N, k * pool * pool) boyutunda döndürür
        # Toplam D = 2 * k * pool * pool
        combined = torch.cat([feats_small, feats_large], dim=1)

        return combined.cpu().float()


def build(params: Dict[str, Any]) -> DualPatchDict:
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # Varsayılanları güncelle, int tipine zorla.
    kw: Dict[str, Any] = {k: int(v) for k, v in params.items() if k in _DEFAULTS}
    # Eksik parametreleri defaults ile doldur.
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return DualPatchDict(**kw)
