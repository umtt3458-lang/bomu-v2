"""Çok ölçekli yumuşak eşik eklentisi.

Lider yöntem `SoftThreshFeatures` (pd_softthresh) iki farklı yama boyutuyla
çalıştırılır ve özellikler kanal boyutunda birleştirilir. Böylece hem küçük
hem de büyük ölçekli yama desenleri aynı özellik vektöründe temsil edilir.

Varsayılan ayarlar:
* küçük yama: 5
* büyük yama: 8
* k: 1000
* alpha: 0.25
* pool: 2

Çıktı boyutu: 2 * (2 * k * pool * pool) = 4 * k * pool * pool.
Varsayılanlarla 4 * 1000 * 4 = 16000 olur ve 16384 sınırının altındadır.
"""

from typing import Any, Dict

import torch

# Aynı dizindeki lider eklentiyi içe aktar. Farklı içe aktarma yollarına
# karşı dayanıklı olmak için iki yol denenir.
try:  # paket içi göreli içe aktarma
    from .pd_softthresh import SoftThreshFeatures
except ImportError:  # depo kökünden mutlak içe aktarma
    from experiments.plugins.pd_softthresh import SoftThreshFeatures


# Küçük veri setiyle hızlı çalışacak parametreler (smoke test).
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 8,
    "alpha": 0.25,
    "patch_small": 4,
    "patch_large": 6,
    "pool": 2,
    "n_patches": 200,
    "seed": 0,
    "stride": 1,
}

# Gerçek deneylerde kullanılacak varsayılan parametreler.
_DEFAULTS: Dict[str, Any] = {
    "k": 1000,
    "alpha": 0.25,
    "patch_small": 5,
    "patch_large": 8,
    "pool": 2,
    "n_patches": 50000,
    "seed": 0,
    "stride": 1,
}


class SoftMultiscaleFeatures:
    """İki farklı yama ölçeğinde yumuşak eşik özellikleri.

    Her ölçek için ayrı bir `SoftThreshFeatures` nesnesi eğitilir. Dönüşüm
    sırasında iki ölçeğin çıktıları kanal boyutunda birleştirilir.
    """

    def __init__(self, **kw: Any) -> None:
        # Parametreleri tip dönüşümleriyle birlikte ayarla.
        self.k: int = int(kw.get("k", _DEFAULTS["k"]))
        self.alpha: float = float(kw.get("alpha", _DEFAULTS["alpha"]))
        self.patch_small: int = int(kw.get("patch_small", _DEFAULTS["patch_small"]))
        self.patch_large: int = int(kw.get("patch_large", _DEFAULTS["patch_large"]))
        self.pool: int = int(kw.get("pool", _DEFAULTS["pool"]))
        self.n_patches: int = int(kw.get("n_patches", _DEFAULTS["n_patches"]))
        self.seed: int = int(kw.get("seed", _DEFAULTS["seed"]))
        self.stride: int = int(kw.get("stride", _DEFAULTS["stride"]))

        # Her ölçek için ayrı lider eklenti nesnesi oluştur.
        self.small = SoftThreshFeatures(
            k=self.k,
            patch=self.patch_small,
            stride=self.stride,
            pool=self.pool,
            n_patches=self.n_patches,
            seed=self.seed,
            alpha=self.alpha,
        )
        self.large = SoftThreshFeatures(
            k=self.k,
            patch=self.patch_large,
            stride=self.stride,
            pool=self.pool,
            n_patches=self.n_patches,
            seed=self.seed,
            alpha=self.alpha,
        )

    def fit(self, x_train: torch.Tensor) -> "SoftMultiscaleFeatures":
        """Her iki ölçekteki sözlükleri eğit ve kendini döndür.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        """
        # Eğitim CPU üzerinde yapılır; böylece cihazdan bağımsız ve hızlı olur.
        x_cpu = x_train.detach().to("cpu").float()
        self.small.fit(x_cpu)
        self.large.fit(x_cpu)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """İki ölçeğin özelliklerini birleştirerek dönüştür.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 4*k*pool*pool) CPU float32 tensör.
        """
        # Alt eklentilerin sözlükleri eğitilmiş olmalı.
        if self.small.pd.centroids_ is None or self.large.pd.centroids_ is None:
            raise RuntimeError("SoftMultiscaleFeatures not fitted yet.")

        small_feats = self.small.transform(x, batch_size=batch_size)
        large_feats = self.large.transform(x, batch_size=batch_size)
        # Kanal boyutunda birleştir: (N, 2*k*pool*pool) + (N, 2*k*pool*pool)
        feats = torch.cat([small_feats, large_feats], dim=1)
        # Sözleşme gereği CPU float32 tensör döndür.
        return feats.to("cpu").float().contiguous()


def build(params: Dict[str, Any]):
    """Eklentiyi verilen parametrelerle oluştur.

    `params` içinde eksik anahtarlar `_DEFAULTS` ile doldurulur. Tamsayı
    parametreleri int, `alpha` ise float tipine dönüştürülür.
    """
    kw: Dict[str, Any] = {}
    for key, default in _DEFAULTS.items():
        if key in params and params[key] is not None:
            if key == "alpha":
                kw[key] = float(params[key])
            else:
                kw[key] = int(params[key])
        else:
            kw[key] = default
    return SoftMultiscaleFeatures(**kw)
