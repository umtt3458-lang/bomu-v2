"""Lider yumuşak eşik + yatay çevirme + 2x2 ve 3x3 havuzlama eklentisi.

Bu eklenti, `pd_soft_flip`'taki `SoftThreshFeatures` sınıfını genişletir.
İki havuzlama boyutu (2×2 ve 3×3) uygulanır, sonuçlar birleştirilir ve
çift yönlü (orijinal + yatay çevrilmiş) ortalama alınır.

Çıktı şekli: (N, 2 * k * (4 + 9)) = (N, 26 * k) float32 CPU tensörü.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any

# Base sınıfı, flip mantığını ve temel yumuşak eşik işlemlerini içerir.
from experiments.plugins.pd_soft_flip import SoftThreshFeatures as BaseFlipFeatures

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 8,
    "patch": 6,
    "stride": 1,
    "n_patches": 200,
    "seed": 0,
    "alpha": 0.25,
}

# Gerçek deneylerde kullanılacak varsayılanlar.
_DEFAULTS: Dict[str, Any] = {
    "k": 350,          # 350 * 26 = 9100 < 10000 sınırı
    "patch": 6,
    "stride": 1,
    "n_patches": 50000,
    "seed": 0,
    "alpha": 0.25,
}


class FlipGridFeatures(BaseFlipFeatures):
    """Yumuşak eşik + flip + iki farklı havuzlama boyutu.

    `BaseFlipFeatures` zaten `fit` metodunu (orijinal + flip) uygular.
    Burada sadece `transform` metodunu iki havuzlama boyutunu (2 ve 3)
    içerecek şekilde genişletiyoruz.
    """

    def _transform_one(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Tek yön (orijinal ya da flip) için özellikleri üretir.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 2 * k * (4 + 9)) CPU float32 tensör.
        """
        if self.pd.centroids_ is None:
            raise RuntimeError("PatchDictionary not fitted yet.")

        device = self.pd.mean_.device if self.pd.mean_ is not None else torch.device("cpu")
        N = x.shape[0]
        outputs = []
        # Uzamsal çıkış boyutları (patch ve stride aynı olduğu için sabit)
        H_out = (x.shape[2] - self.pd.patch) // self.pd.stride + 1
        W_out = (x.shape[3] - self.pd.patch) // self.pd.stride + 1
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)
            # (B, L, D) normalize edilmiş yamalar
            patches = self._extract_normalized_patches(batch)
            B, L, D = patches.shape
            # a = patches @ centroids.T  -> (B, L, k)
            centroids = self.pd.centroids_.to(device)  # (k, D)
            a = patches @ centroids.t()
            # Pozitif ve negatif kanallar
            pos = F.relu(a - self.alpha)          # (B, L, k)
            neg = F.relu(-a - self.alpha)         # (B, L, k)
            # Kanal bazlı yeniden şekillendirme (B, k, H_out, W_out)
            pos = pos.permute(0, 2, 1).reshape(B, self.pd.k, H_out, W_out)
            neg = neg.permute(0, 2, 1).reshape(B, self.pd.k, H_out, W_out)
            feats = torch.cat([pos, neg], dim=1)  # (B, 2*k, H_out, W_out)

            # 2x2 ve 3x3 adaptive avg pooling sonuçlarını birleştir
            pooled_features = []
            for pool_sz in (2, 3):
                pooled = F.adaptive_avg_pool2d(feats, output_size=(pool_sz, pool_sz))
                pooled = pooled.reshape(B, -1)  # (B, 2*k*pool_sz*pool_sz)
                pooled_features.append(pooled)
            # Concatenate across pool sizes -> (B, 2*k*(4+9))
            batch_feat = torch.cat(pooled_features, dim=1)
            outputs.append(batch_feat.cpu())
        return torch.cat(outputs, dim=0)

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Orijinal ve yatay çevrilmiş görüntüler için özellikleri üretir ve ortalar.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 2 * k * (4 + 9)) CPU float32 tensör.
        """
        x_flipped = x.flip(3)
        feats_orig = self._transform_one(x, batch_size=batch_size)
        feats_flipped = self._transform_one(x_flipped, batch_size=batch_size)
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
    return FlipGridFeatures(**kw)
