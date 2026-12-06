import torch
import torch.nn.functional as F
from typing import Dict, Any

from experiments.plugins.pd_soft_flip import SoftThreshFeatures as BaseSoftThreshFeatures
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
    "lcn_size": 5,
    "lcn_mix": 0.5,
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
    "lcn_size": 5,
    "lcn_mix": 0.5,
}

class LCNSoftFlipFeatures(BaseSoftThreshFeatures):
    """Yerel kontrast normalizasyonu + yumuşak çevirme özellik çıkarıcı.

    Bu sınıf, önce her kanala 5x5 ortalama tabanlı LCN uygular,
    ardından `pd_soft_flip`'in özellik çıkarımını yürütür.
    """

    def __init__(self, *, lcn_size: int = 5, lcn_mix: float = 0.5, **kwargs: Any) -> None:
        """Parametreleri ayarlar.

        Args:
            lcn_size: Yerel pencere boyutu (tek sayı, varsayılan 5).
            lcn_mix: Orijinal ve normalize edilmiş görüntünün ağırlıklı ortalaması.
            **kwargs: `SoftThreshFeatures` için gerekli diğer parametreler.
        """
        super().__init__(**kwargs)
        self.lcn_size = int(lcn_size)
        self.lcn_mix = float(lcn_mix)

    def _apply_lcn(self, x: torch.Tensor) -> torch.Tensor:
        """Giriş görüntülerine kanal bazlı yerel kontrast normalizasyonu uygular.

        Args:
            x: (B, 3, H, W) float32 tensör.
        Returns:
            Aynı boyutta, LCN uygulanmış tensör.
        """
        device = x.device
        pad = self.lcn_size // 2
        # yerel ortalama
        local_mean = F.avg_pool2d(x, kernel_size=self.lcn_size, stride=1, padding=pad)
        # yerel ortalama kare
        sq = x * x
        local_mean_sq = F.avg_pool2d(sq, kernel_size=self.lcn_size, stride=1, padding=pad)
        # varyans = E[x^2] - (E[x])^2
        var = local_mean_sq - local_mean * local_mean
        eps = 1e-5
        norm = (x - local_mean) / torch.sqrt(var + eps)
        # orijinal ve normalize edilmiş görüntünün karışımı
        out = self.lcn_mix * norm + (1.0 - self.lcn_mix) * x
        return out.to(device)

    def fit(self, x_train: torch.Tensor) -> "LCNSoftFlipFeatures":
        """Eğitim verisine LCN uygular ve temel sınıfın fit metodunu çağırır.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        Returns:
            Kendisi.
        """
        x_lcn = self._apply_lcn(x_train)
        super().fit(x_lcn)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Giriş verisine LCN uygular ve temel sınıfın transform metodunu yürütür.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: İşlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, D) CPU float32 tensör.
        """
        x_lcn = self._apply_lcn(x)
        return super().transform(x_lcn, batch_size=batch_size)


def build(params: Dict[str, Any]):
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # Tip dönüşümleri: int için tüm anahtarlar, float için alpha ve lcn_mix.
    kw: Dict[str, Any] = {}
    for k, v in params.items():
        if k in _DEFAULTS:
            if k in ("alpha", "lcn_mix"):
                kw[k] = float(v)
            else:
                kw[k] = int(v)
    # Eksik parametreleri defaults ile doldur.
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return LCNSoftFlipFeatures(**kw)
