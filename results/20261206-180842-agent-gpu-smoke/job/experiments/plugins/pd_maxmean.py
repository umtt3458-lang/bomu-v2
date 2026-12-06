"""Ortalama + maksimum havuzlama ve güç normalizasyonu eklentisi.

Bu eklenti, `PatchDictionary`'nin öğrenilmiş sözlüğünü (centroids_, mean_, W_)
kullanarak yama bazlı bir dönüşüm gerçekleştirir. İşlem adımları:
1. Yamalara `unfold` ile erişilir.
2. Her yama per‑patch normalize edilir ((p-mean)/sqrt(var+0.01)).
3. ZCA beyazlatması uygulanır ((p-mean_) @ W_.T).
4. `a = patches @ centroids_.T` hesaplanır.
5. Pozitif ve negatif kodlar ayrı kanallara ayrılır:
   * `pos = relu(a - alpha)`
   * `neg = relu(-a - alpha)`
6. Her iki kanal da 2×2 ortalama havuzlama VE 2×2 maksimum havuzlamadan geçer.
7. Havuzlanmış sonuçlar birleştirilir (boyut 2*k*4*2).
8. Sonuçlara sqrt (güç normalizasyonu) uygulanır.
9. Sonuçlar (N, 2*k*4*2) boyutunda CPU `float32` tensör olarak döndürülür.

Testler, bu eklentiyi `tests/test_plugins.py` içinde otomatik olarak çalıştırır.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import PatchDictionary, get_device

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test).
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
    "k": 500,
    "patch": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 50000,
    "seed": 0,
    "alpha": 0.25,
}


class MaxMeanFeatures:
    """PatchDictionary tabanlı ortalama + maksimum havuzlama kodlayıcı.

    Parametreler `PatchDictionary` ile aynı isimleri taşır ve ek olarak
    `alpha` (eşik) parametresi bulunur.
    """

    def __init__(self, **kw: Any) -> None:
        # PatchDictionary için gerekli parametreleri ayırıp nesne oluştur.
        pd_kwargs = {k: kw[k] for k in ["k", "patch", "stride", "pool", "n_patches", "seed"] if k in kw}
        self.pd = PatchDictionary(**pd_kwargs)
        self.alpha: float = float(kw.get("alpha", 0.25))

    def fit(self, x_train: torch.Tensor) -> "MaxMeanFeatures":
        """Sözlüğü öğren ve kendini döndür.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        """
        self.pd.fit(x_train)
        return self

    def _extract_normalized_patches(self, x: torch.Tensor) -> torch.Tensor:
        """PatchDictionary'nin aynı normalizasyon ve beyazlatma adımlarını uygular.

        Returns:
            (B, L, D) tensör – B batch, L yama sayısı, D yama vektör uzunluğu.
        """
        # PatchDictionary içinde zaten aynı işlev var; doğrudan çağır.
        return self.pd._extract_normalized_patches(x)

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi ortalama + maksimum havuzlama kodlayıcısına dönüştür.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 2*k*4*2) CPU float32 tensör.
        """
        if self.pd.centroids_ is None:
            raise RuntimeError("PatchDictionary not fitted yet.")

        device = get_device()
        N = x.shape[0]
        outputs = []
        # Spatial boyutları (patch ve stride) aynı olduğu için önceden hesaplayabiliriz.
        H_out = (x.shape[2] - self.pd.patch) // self.pd.stride + 1
        W_out = (x.shape[3] - self.pd.patch) // self.pd.stride + 1
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)
            # (B, L, D) normalizasyon + beyazlatma
            patches = self._extract_normalized_patches(batch)
            B, L, D = patches.shape
            # a = patches @ centroids.T  -> (B, L, k)
            centroids = self.pd.centroids_.to(device)  # (k, D)
            a = patches @ centroids.t()
            # Pozitif ve negatif kanallar
            pos = F.relu(a - self.alpha)          # (B, L, k)
            neg = F.relu(-a - self.alpha)         # (B, L, k)
            # Kanal bazlı yeniden şekillendirme
            pos = pos.permute(0, 2, 1).reshape(B, self.pd.k, H_out, W_out)  # (B, k, H_out, W_out)
            neg = neg.permute(0, 2, 1).reshape(B, self.pd.k, H_out, W_out)  # (B, k, H_out, W_out)
            # İki kanal birleştir (pozitif önce, negatif sonra)
            feats = torch.cat([pos, neg], dim=1)  # (B, 2*k, H_out, W_out)
            # 2x2 ortalama havuzlama (adaptive)
            avg_pooled = F.adaptive_avg_pool2d(feats, output_size=(self.pd.pool, self.pd.pool))  # (B, 2*k, pool, pool)
            # 2x2 maksimum havuzlama (adaptive)
            max_pooled = F.adaptive_max_pool2d(feats, output_size=(self.pd.pool, self.pd.pool))  # (B, 2*k, pool, pool)
            # Ortalama ve maksimum havuzlama sonuçlarını birleştir
            combined = torch.cat([avg_pooled, max_pooled], dim=1)  # (B, 4*k, pool, pool)
            # Flatten: (B, 4*k*pool*pool)
            combined = combined.reshape(B, -1)
            # Güç normalizasyonu: sqrt
            combined = torch.sqrt(combined)
            outputs.append(combined.cpu())
        return torch.cat(outputs, dim=0)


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
    return MaxMeanFeatures(**kw)
