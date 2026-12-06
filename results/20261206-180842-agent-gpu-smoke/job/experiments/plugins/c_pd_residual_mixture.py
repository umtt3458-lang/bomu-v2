import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import get_device, sample_patches, kmeans

# Smoke test parametreleri (hızlı çalışması için)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 200,
    "k_res": 200,
    "alpha": 0.4,
    "patch": 6,
    "stride": 1,
    "n_patches": 500,
    "seed": 0,
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1000,
    "k_res": 1000,
    "alpha": 0.4,
    "patch": 6,
    "stride": 1,
    "n_patches": 50000,
    "seed": 0,
}

class ResidualMixtureFeatures:
    """Kalıntı‑Karışım Yama Sözlüğü.

    İki aşamalı k‑means tabanlı kodlayıcı. İlk aşamada yama merkezleri C,
    ikinci aşamada kalıntı merkezleri R öğrenilir. Transform aşamasında
    her yama için yumuşak atanma (softmax(-α·dist)) yapılır ve patch
    düzlemi boyunca ortalama alınarak (N, k) ve (N, k_res) özellikleri
    elde edilir; bunlar yatay birleştirilir.
    """

    def __init__(self,
                 k: int = 1000,
                 k_res: int = 1000,
                 alpha: float = 0.4,
                 patch: int = 6,
                 stride: int = 1,
                 n_patches: int = 50000,
                 seed: int = 0):
        self.k = int(k)
        self.k_res = int(k_res)
        self.alpha = float(alpha)
        self.patch = int(patch)
        self.stride = int(stride)
        self.n_patches = int(n_patches)
        self.seed = int(seed)
        self.C_: torch.Tensor | None = None  # (k, D)
        self.R_: torch.Tensor | None = None  # (k_res, D)

    # ---------------------------------------------------------------------
    # Yardımcı fonksiyonlar
    # ---------------------------------------------------------------------
    def _extract_normalized_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Tüm yamaları çıkar, normalize et.

        Args:
            x: (N, 3, 32, 32) tensörü.
        Returns:
            (N, L, D) tensörü, D = C*patch*patch.
        """
        # unfold -> (N, C*patch*patch, L)
        patches = F.unfold(
            x,
            kernel_size=self.patch,
            stride=self.stride,
        )  # (N, D, L)
        D, L = patches.shape[1], patches.shape[2]
        patches = patches.permute(0, 2, 1)  # (N, L, D)
        # per‑patch normalize (zero‑mean, unit‑var + eps)
        mean = patches.mean(dim=2, keepdim=True)
        var = patches.var(dim=2, unbiased=False, keepdim=True)
        patches = (patches - mean) / torch.sqrt(var + 0.01)
        return patches  # (N, L, D)

    # ---------------------------------------------------------------------
    # Öğrenme
    # ---------------------------------------------------------------------
    def fit(self, x_train: torch.Tensor) -> "ResidualMixtureFeatures":
        """Sözlüğü öğren.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        Returns:
            self
        """
        device = get_device()
        # Rastgele yamalar örnekle (örnekleme fonksiyonu zaten normalize eder)
        P = sample_patches(
            x_train,
            n_patches=self.n_patches,
            patch=self.patch,
            seed=self.seed,
        )  # (M, D)
        # İlk k‑means -> C
        C = kmeans(P, self.k, iters=20, seed=self.seed)  # (k, D)
        # Kalıntı vektörlerini hesapla
        # Mesafeler (squared Euclidean)
        P_norm = (P ** 2).sum(dim=1, keepdim=True)  # (M,1)
        C_norm = (C ** 2).sum(dim=1)  # (k,)
        cross = P @ C.t()  # (M, k)
        dists = P_norm - 2 * cross + C_norm  # broadcasting, (M, k)
        nearest = torch.argmin(dists, dim=1)  # (M,)
        # residuals
        C_selected = C[nearest]  # (M, D)
        R_vecs = P - C_selected  # (M, D)
        # İkinci k‑means -> R
        R = kmeans(R_vecs, self.k_res, iters=20, seed=self.seed)  # (k_res, D)
        # Depola
        self.C_ = C.cpu().float()
        self.R_ = R.cpu().float()
        return self

    # ---------------------------------------------------------------------
    # Dönüştürme
    # ---------------------------------------------------------------------
    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi özellik vektörüne dönüştür.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
            batch_size: işlem sırasında kullanılacak batch büyüklüğü.
        Returns:
            (N, k + k_res) CPU float32 tensör.
        """
        if self.C_ is None or self.R_ is None:
            raise RuntimeError("ResidualMixtureFeatures not fitted yet.")
        device = get_device()
        N = x.shape[0]
        outputs = []
        C = self.C_.to(device)  # (k, D)
        R = self.R_.to(device)  # (k_res, D)
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)  # (B,3,32,32)
            patches = self._extract_normalized_patches(batch)  # (B, L, D)
            B, L, D = patches.shape
            # ---------- C'ye soft‑assign ----------
            # squared distances (B, L, k)
            p_norm = (patches ** 2).sum(dim=2, keepdim=True)  # (B, L, 1)
            c_norm = (C ** 2).sum(dim=1)  # (k,)
            cross = patches @ C.t()  # (B, L, k)
            dists_sq = p_norm - 2 * cross + c_norm  # (B, L, k)
            dists = torch.sqrt(torch.clamp(dists_sq, min=0.0))  # (B, L, k)
            soft_c = torch.softmax(-self.alpha * dists, dim=2)  # (B, L, k)
            feat_c = soft_c.mean(dim=1)  # (B, k)
            # ---------- residualler ve R'ye soft‑assign ----------
            # En yakın C indeksini bul (hard) çünkü residual tanımı buna bağlı
            nearest_c = torch.argmin(dists_sq, dim=2)  # (B, L)
            # C'yi seç ve residual hesapla
            # C_selected: (B, L, D)
            C_selected = C[nearest_c]  # (B, L, D)
            residuals = patches - C_selected  # (B, L, D)
            # distances to R
            r_norm = (residuals ** 2).sum(dim=2, keepdim=True)  # (B, L, 1)
            r_norm_c = (R ** 2).sum(dim=1)  # (k_res,)
            cross_r = residuals @ R.t()  # (B, L, k_res)
            dists_r_sq = r_norm - 2 * cross_r + r_norm_c  # (B, L, k_res)
            dists_r = torch.sqrt(torch.clamp(dists_r_sq, min=0.0))
            soft_r = torch.softmax(-self.alpha * dists_r, dim=2)  # (B, L, k_res)
            feat_r = soft_r.mean(dim=1)  # (B, k_res)
            # ---------- birleştir ----------
            feats = torch.cat([feat_c, feat_r], dim=1)  # (B, k + k_res)
            outputs.append(feats.cpu())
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
    return ResidualMixtureFeatures(**kw)
