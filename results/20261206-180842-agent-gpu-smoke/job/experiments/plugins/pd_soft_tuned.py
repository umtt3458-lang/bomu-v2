"""Yumuşak eşik + geliştirilmiş k‑means ve beyazlatma ayarı eklentisi.

Bu eklenti, `PatchDictionary`'nin öğrenme adımlarını (yama örnekleme,
ZCA beyazlatma, k‑means) doğrudan burada yeniden uygular ve ardından
soft‑threshold (relu(Wx - alpha)) kodlamasını gerçekleştirir.

API:
    - `build(params)` → SoftThreshTunedFeatures nesnesi döndürür.
    - `fit(x_train)` → sözlüğü öğrenir, kendini döndürür.
    - `transform(x)` → (N, D) CPU float32 tensör döndürür, D <= 16384.

Parametreler (`params` içinde bulunabilir):
    k (int): sözlük boyutu (default 1000)
    eps (float): beyazlatma epsilon (default 0.1)
    iters (int): k‑means yineleme sayısı (default 40)
    alpha (float): eşik (default 0.25)
    n_patches (int): eğitim sırasında örneklenebilecek yama sayısı (default 50000)
    seed (int): rastgelelik tohumu (default 0)
    patch (int): yama kenar uzunluğu (default 6)
    stride (int): yama kaydırma adımı (default 1)
    pool (int): uzamsal ortalama havuzlama boyutu (default 2)
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import (
    sample_patches,
    fit_whitening,
    kmeans,
    get_device,
)

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test).
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 8,
    "eps": 0.1,
    "iters": 5,
    "alpha": 0.25,
    "n_patches": 200,
    "seed": 0,
    "patch": 6,
    "stride": 1,
    "pool": 2,
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1000,
    "eps": 0.1,
    "iters": 40,
    "alpha": 0.25,
    "n_patches": 50000,
    "seed": 0,
    "patch": 6,
    "stride": 1,
    "pool": 2,
}


class SoftThreshTunedFeatures:
    """PatchDictionary tabanlı yumuşak eşik kodlayıcı (geliştirilmiş).

    `fit` aşamasında yama örnekleme, ZCA beyazlatma ve k‑means yapılır.
    `transform` aşamasında pozitif/negatif kanallar oluşturulur, 2×2
    ortalama havuzlama uygulanır ve düzleştirilir.
    """

    def __init__(self, **kw: Any) -> None:
        # Parametreleri ayıkla, eksikse varsayılanları kullan.
        self.k: int = int(kw.get("k", _DEFAULTS["k"]))
        self.eps: float = float(kw.get("eps", _DEFAULTS["eps"]))
        self.iters: int = int(kw.get("iters", _DEFAULTS["iters"]))
        self.alpha: float = float(kw.get("alpha", _DEFAULTS["alpha"]))
        self.n_patches: int = int(kw.get("n_patches", _DEFAULTS["n_patches"]))
        self.seed: int = int(kw.get("seed", _DEFAULTS["seed"]))
        self.patch: int = int(kw.get("patch", _DEFAULTS["patch"]))
        self.stride: int = int(kw.get("stride", _DEFAULTS["stride"]))
        self.pool: int = int(kw.get("pool", _DEFAULTS["pool"]))
        # Öğrenilen parametreler burada saklanacak.
        self.mean_: torch.Tensor | None = None
        self.W_: torch.Tensor | None = None
        self.centroids_: torch.Tensor | None = None

    # ---------------------------------------------------------------------
    # Öğrenme aşaması
    # ---------------------------------------------------------------------
    def fit(self, x_train: torch.Tensor) -> "SoftThreshTunedFeatures":
        """Sözlüğü öğren ve kendini döndür.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        """
        # 1) Yama örnekleme
        P = sample_patches(
            x_train,
            self.n_patches,
            patch=self.patch,
            seed=self.seed,
        )  # (n_patches, D)
        # 2) ZCA beyazlatma (eps ayarlanabilir)
        mean, W = fit_whitening(P, eps=self.eps)
        self.mean_ = mean  # (D,)
        self.W_ = W        # (D, D)
        # 3) Beyazlatılmış yamalar
        Pw = (P - self.mean_) @ self.W_.t()  # (n_patches, D)
        # 4) k‑means (iters ayarlanabilir)
        self.centroids_ = kmeans(Pw, self.k, iters=self.iters, seed=self.seed)
        return self

    # ---------------------------------------------------------------------
    # Yardımcı fonksiyon: normalize + beyazlatma
    # ---------------------------------------------------------------------
    def _extract_normalized_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Tüm yamaları çıkar, normalize et ve ZCA beyazlat.

        Returns:
            (B, L, D) tensör – B batch, L yama sayısı, D yama vektör uzunluğu.
        """
        if self.mean_ is None or self.W_ is None:
            raise RuntimeError("PatchDictionary not fitted yet.")
        # unfold → (B, D, L)
        patches = F.unfold(
            x,
            kernel_size=self.patch,
            stride=self.stride,
        )  # (B, D, L)
        D, L = patches.shape[1], patches.shape[2]
        patches = patches.permute(0, 2, 1)  # (B, L, D)
        # per‑patch normalize
        mean = patches.mean(dim=2, keepdim=True)
        var = patches.var(dim=2, unbiased=False, keepdim=True)
        patches = (patches - mean) / torch.sqrt(var + 0.01)
        # ZCA beyazlatma
        patches = (patches - self.mean_.to(patches.device)) @ self.W_.to(patches.device).t()
        return patches  # (B, L, D)

    # ---------------------------------------------------------------------
    # Dönüştürme aşaması
    # ---------------------------------------------------------------------
    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi yumuşak eşikli kodlayıcıya dönüştür.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, 2*k*pool*pool) CPU float32 tensör.
        """
        if self.centroids_ is None:
            raise RuntimeError("PatchDictionary not fitted yet.")
        device = get_device()
        N = x.shape[0]
        outputs: list[torch.Tensor] = []
        # Uzamsal çıkış boyutları (patch ve stride aynı olduğu için sabit)
        H_out = (x.shape[2] - self.patch) // self.stride + 1
        W_out = (x.shape[3] - self.patch) // self.stride + 1
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)
            patches = self._extract_normalized_patches(batch)  # (B, L, D)
            B, L, D = patches.shape
            # a = patches @ centroids.T → (B, L, k)
            centroids = self.centroids_.to(device)  # (k, D)
            a = patches @ centroids.t()
            # Pozitif ve negatif kanallar
            pos = F.relu(a - self.alpha)   # (B, L, k)
            neg = F.relu(-a - self.alpha)  # (B, L, k)
            # Kanal → uzamsal harita
            pos = pos.permute(0, 2, 1).reshape(B, self.k, H_out, W_out)
            neg = neg.permute(0, 2, 1).reshape(B, self.k, H_out, W_out)
            feats = torch.cat([pos, neg], dim=1)  # (B, 2*k, H_out, W_out)
            # 2×2 ortalama havuzlama (adaptive)
            feats = F.adaptive_avg_pool2d(feats, output_size=(self.pool, self.pool))
            # Flatten → (B, 2*k*pool*pool)
            feats = feats.reshape(B, -1)
            outputs.append(feats.cpu())
        return torch.cat(outputs, dim=0)


def build(params: Dict[str, Any]):
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # Varsayılanları güncelle, int tipine zorla (float dışındakiler).
    kw: Dict[str, Any] = {}
    for k, v in params.items():
        if k in _DEFAULTS and k != "alpha":
            kw[k] = int(v)
        elif k == "alpha":
            kw[k] = float(v)
        else:
            # Diğer parametreler (eps gibi) doğrudan al.
            kw[k] = v
    # Eksik parametreleri defaults ile doldur.
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return SoftThreshTunedFeatures(**kw)
