import torch
import torch.nn.functional as F
from typing import Dict, Any

from experiments.plugins.pd_soft_flip import SoftThreshFeatures as BaseSoftFlipFeatures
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
    "shifts": 1,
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
    "shifts": 1,
}


class SoftFlipTTAFeatures(BaseSoftFlipFeatures):
    """Lider pd_soft_flip yöntemine kaydırmalı test-zamanı artırma ekler.

    5 görünüm üzerinden özellikleri ortalar:
    1. Orijinal
    2. Yatay çevrilmiş
    3. Orijinal 1 piksel sağa kaydırılmış (yansıtma dolgulu)
    4. Orijinal 1 piksel sola kaydırılmış (yansıtma dolgulu)
    5. Yatay çevrilmiş 1 piksel sağa kaydırılmış (yansıtma dolgulu)
    """

    def __init__(self, **kw: Any) -> None:
        # shifts parametresini ayır, kalanını base'e ver
        self.shifts: int = int(kw.pop("shifts", 1))
        super().__init__(**kw)

    def _shift_image(self, x: torch.Tensor, dx: int) -> torch.Tensor:
        """Görüntüyü yatayda dx piksel kaydırır (yansıtma dolgulu).

        Args:
            x: (N, 3, 32, 32) tensör.
            dx: kaydırma miktarı (pozitif sağa, negatif sola).
        Returns:
            (N, 3, 32, 32) tensör, boyut korunur.
        """
        if dx == 0:
            return x
        # Yansıtma dolgusu: kenarlardan dx genişlet
        x_padded = F.pad(x, (abs(dx), abs(dx), 0, 0), mode="reflect")
        # Kaydırma: dx>0 ise sağa, dx<0 ise sola
        if dx > 0:
            # Sağa kaydır: soldan dx kes
            return x_padded[:, :, :, dx:dx + x.shape[3]]
        else:
            # Sola kaydır: sağdan dx kes
            return x_padded[:, :, :, :x.shape[3]]

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """5 görünüm üzerinden özellikleri ortala.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 2*k*4) CPU float32 tensör.
        """
        # Görünümleri oluştur
        views = [x]  # 1. orijinal
        x_flipped = x.flip(3)  # 2. yatay çevrilmiş
        views.append(x_flipped)

        if self.shifts == 1:
            # 3. orijinal 1 piksel sağa
            x_shift_right = self._shift_image(x, 1)
            views.append(x_shift_right)
            # 4. orijinal 1 piksel sola
            x_shift_left = self._shift_image(x, -1)
            views.append(x_shift_left)
            # 5. yatay çevrilmiş 1 piksel sağa
            x_flipped_shift_right = self._shift_image(x_flipped, 1)
            views.append(x_flipped_shift_right)

        # Her görünümü dönüştür ve ortala
        total = torch.zeros(x.shape[0], 2 * self.pd.k * self.pd.pool * self.pd.pool, dtype=torch.float32)
        for view in views:
            feats = super().transform(view, batch_size=batch_size)
            total += feats
        total /= len(views)
        return total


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
    return SoftFlipTTAFeatures(**kw)
