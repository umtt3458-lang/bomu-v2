"""İki katmanlı eğitimsiz sözlük eklentisi.

Bu eklenti, SoftThreshFeatures benzeri birinci katmanı ve
ikinci katmanda 3×3 yama tabanlı bir sözlük öğrenir.
İlk katman:
    - PatchDictionary (k1) ile yama çıkarır, beyazlatır.
    - a = patches @ centroids.T
    - pozitif ve negatif kanallar (relu(a-α), relu(-a-α))
    - (B, 2*k1, H, W) harita elde edilir.
    - 2×2 adaptive ortalama havuzlama → (B, 2*k1, 2, 2)
İkinci katman:
    - Birinci katmanın haritasından (B, 2*k1, H, W) 3×3 yama
      (tüm kanallar üzerinden) çıkarılır.
    - Bu yamalar için ayrı bir PatchDictionary (k2) öğrenilir.
    - Aynı soft‑threshold adımları uygulanır.
    - 2×2 adaptive ortalama havuzlama → (B, 2*k2, 2, 2)
Sonuç:
    - İki katmanın havuzlanmış çıktıları düzleştirilir ve birleştirilir.
    - Çıktı şekli (N, D) where D = 2*(k1+k2)*4 ≤ 16384.

Kullanım:
    >>> plugin = build({"k1": 400, "k2": 400, "alpha": 0.25, "n_patches": 2000, "seed": 0})
    >>> plugin.fit(train_tensor).transform(test_tensor)
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import PatchDictionary, get_device

# Smoke test parametreleri (hızlı çalışır).
SMOKE_PARAMS: Dict[str, Any] = {
    "k1": 8,
    "k2": 8,
    "alpha": 0.25,
    "n_patches": 200,
    "seed": 0,
}

# Varsayılan parametreler (gerçek deneyler).
_DEFAULTS: Dict[str, Any] = {
    "k1": 400,
    "k2": 400,
    "alpha": 0.25,
    "n_patches": 50000,
    "seed": 0,
}


class TwoLayerFeatures:
    """İki katmanlı sözlük kodlayıcı.

    Parametreler:
        k1 (int): Birinci katman sözlük boyutu.
        k2 (int): İkinci katman sözlük boyutu.
        alpha (float): Soft‑threshold eşik değeri.
        n_patches (int): Her katman için örneklenebilecek yama sayısı.
        seed (int): Rastgelelik tohumları.
    """

    def __init__(self, **kw: Any) -> None:
        self.k1: int = int(kw.get("k1", _DEFAULTS["k1"]))
        self.k2: int = int(kw.get("k2", _DEFAULTS["k2"]))
        self.alpha: float = float(kw.get("alpha", _DEFAULTS["alpha"]))
        self.n_patches: int = int(kw.get("n_patches", _DEFAULTS["n_patches"]))
        self.seed: int = int(kw.get("seed", _DEFAULTS["seed"]))

        # Birinci katman PatchDictionary (patch=6, stride=1, pool=2)
        self.pd1 = PatchDictionary(
            k=self.k1,
            patch=6,
            stride=1,
            pool=2,
            n_patches=self.n_patches,
            seed=self.seed,
        )
        # İkinci katman PatchDictionary (patch=3, stride=1, pool=2)
        self.pd2 = PatchDictionary(
            k=self.k2,
            patch=3,
            stride=1,
            pool=2,
            n_patches=self.n_patches,
            seed=self.seed + 1,
        )

    # ---------------------------------------------------------------------
    # Yardımcı fonksiyonlar
    # ---------------------------------------------------------------------
    def _first_layer_map(self, x: torch.Tensor) -> torch.Tensor:
        """Birinci katmanın (B, 2*k1, H, W) haritasını üretir.

        Args:
            x: (B, 3, 32, 32) float32 tensör.
        Returns:
            (B, 2*k1, H_out, W_out) tensör, CPU değil device üzerinde.
        """
        if self.pd1.centroids_ is None:
            raise RuntimeError("First layer PatchDictionary not fitted yet.")
        device = get_device()
        batch = x.to(device)
        # normalize + whitening
        patches = self.pd1._extract_normalized_patches(batch)  # (B, L, D)
        B, L, D = patches.shape
        centroids = self.pd1.centroids_.to(device)  # (k1, D)
        a = patches @ centroids.t()  # (B, L, k1)
        pos = F.relu(a - self.alpha)
        neg = F.relu(-a - self.alpha)
        # spatial dimensions before pooling
        H_out = (x.shape[2] - self.pd1.patch) // self.pd1.stride + 1
        W_out = (x.shape[3] - self.pd1.patch) // self.pd1.stride + 1
        pos = pos.permute(0, 2, 1).reshape(B, self.k1, H_out, W_out)
        neg = neg.permute(0, 2, 1).reshape(B, self.k1, H_out, W_out)
        feats = torch.cat([pos, neg], dim=1)  # (B, 2*k1, H_out, W_out)
        return feats  # device tensor

    def _second_layer_encode(self, first_map: torch.Tensor) -> torch.Tensor:
        """İkinci katmanın (B, 2*k2, 2, 2) havuzlu çıktısını üretir.

        Args:
            first_map: (B, 2*k1, H, W) tensör (birinci katman haritası).
        Returns:
            (B, 2*k2, 2, 2) tensör (device üzerinde).
        """
        if self.pd2.centroids_ is None:
            raise RuntimeError("Second layer PatchDictionary not fitted yet.")
        device = get_device()
        batch = first_map.to(device)
        # normalize + whitening on 3x3 patches of the first‑layer map
        patches = self.pd2._extract_normalized_patches(batch)  # (B, L2, D2)
        B, L2, D2 = patches.shape
        centroids2 = self.pd2.centroids_.to(device)  # (k2, D2)
        a2 = patches @ centroids2.t()  # (B, L2, k2)
        pos2 = F.relu(a2 - self.alpha)
        neg2 = F.relu(-a2 - self.alpha)
        # spatial dims for second layer (before pooling)
        H2_out = (first_map.shape[2] - self.pd2.patch) // self.pd2.stride + 1
        W2_out = (first_map.shape[3] - self.pd2.patch) // self.pd2.stride + 1
        pos2 = pos2.permute(0, 2, 1).reshape(B, self.k2, H2_out, W2_out)
        neg2 = neg2.permute(0, 2, 1).reshape(B, self.k2, H2_out, W2_out)
        feats2 = torch.cat([pos2, neg2], dim=1)  # (B, 2*k2, H2_out, W2_out)
        # 2×2 adaptive avg pool (output size 2×2)
        feats2 = F.adaptive_avg_pool2d(feats2, output_size=(2, 2))
        return feats2

    # ---------------------------------------------------------------------
    # API
    # ---------------------------------------------------------------------
    def fit(self, x_train: torch.Tensor) -> "TwoLayerFeatures":
        """İki katman sözlüğünü öğrenir.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        Returns:
            self
        """
        # Birinci katman öğrenimi
        self.pd1.fit(x_train)
        # Birinci katman haritasını tüm eğitim verisi için üret
        device = get_device()
        N = x_train.shape[0]
        batch_sz = 256
        maps = []
        for start in range(0, N, batch_sz):
            batch = x_train[start:start + batch_sz]
            maps.append(self._first_layer_map(batch).cpu())
        first_maps = torch.cat(maps, dim=0)  # (N, 2*k1, H, W)
        # İkinci katman öğrenimi
        self.pd2.fit(first_maps)
        return self

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi iki‑katmanlı özellik vektörüne dönüştürür.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, D) CPU float32 tensör, D = 2*(k1+k2)*4.
        """
        if self.pd1.centroids_ is None or self.pd2.centroids_ is None:
            raise RuntimeError("TwoLayerFeatures not fitted yet.")
        N = x.shape[0]
        outputs = []
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size]
            # Birinci katman haritası (B, 2*k1, H, W)
            first_map = self._first_layer_map(batch)  # device tensor
            # Birinci katman havuzlu özellikler (B, 2*k1, 2, 2)
            first_pooled = F.adaptive_avg_pool2d(first_map, output_size=(2, 2))
            # İkinci katman kodlaması (B, 2*k2, 2, 2)
            second_pooled = self._second_layer_encode(first_map)
            # Düzleştir ve birleştir
            B = batch.shape[0]
            f1 = first_pooled.reshape(B, -1)  # (B, 2*k1*4)
            f2 = second_pooled.reshape(B, -1)  # (B, 2*k2*4)
            feats = torch.cat([f1, f2], dim=1)  # (B, D)
            outputs.append(feats.cpu())
        return torch.cat(outputs, dim=0)


def build(params: Dict[str, Any]):
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # Varsayılanları doldur ve tipleri zorla.
    kw: Dict[str, Any] = {}
    for k, v in _DEFAULTS.items():
        if k in params:
            kw[k] = int(v) if k != "alpha" else float(v)
        else:
            kw[k] = v
    # alpha özel işleme
    if "alpha" in params:
        kw["alpha"] = float(params["alpha"])
    # k1, k2 ayrıca int olarak al
    if "k1" in params:
        kw["k1"] = int(params["k1"])
    if "k2" in params:
        kw["k2"] = int(params["k2"])
    return TwoLayerFeatures(**kw)
