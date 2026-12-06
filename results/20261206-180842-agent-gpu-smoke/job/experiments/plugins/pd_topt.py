"""En iyi-t (top-t) yama kodlayici eklentisi.

Bu eklenti pd_softthresh.py yapisini kullanir ancak yumuşak esikleme
yerine asagidaki yontemi uygular:

1. Yamalar PatchDictionary ile cikarilir, per-patch normalize ve ZCA
   beyazlatma uygulanir (sabit matematik, egitim yok).
2. Aktivasyonlar a = patches @ centroids_.T olarak hesaplanir.
3. Her yama icin |a| buyuklugune gore en buyuk t ogesi torch.topk ile
   secilir; digerleri sifirlanir. Isaret korunur.
4. Pozitif ve negatif kismi ayrı kanallar halinde 2x2 ortalama
   havuzlamadan gecirilir ve birlestirilir.
5. Cikti CPU float32 tensoru, boyut (N, 2*k*pool*pool).

Egitim yok: sadece PatchDictionary'nin etiketsiz k-means sozlugu
kullanilir.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import PatchDictionary, get_device

# Smoke test parametreleri: kucuk, CPU'da hizli.
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 8,
    "t": 4,
    "patch": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 200,
    "seed": 0,
}

# Varsayilan deney parametreleri.
_DEFAULTS: Dict[str, Any] = {
    "k": 1000,
    "t": 8,
    "patch": 6,
    "stride": 1,
    "pool": 2,
    "n_patches": 50000,
    "seed": 0,
}


class TopKFeatures:
    """PatchDictionary tabanli en iyi-t kodlayici.

    Parametreler PatchDictionary ile aynidir; ek olarak t (her yama icin
    tutulacak en buyuk aktivasyon sayisi) bulunur.
    """

    def __init__(self, **kw: Any) -> None:
        pd_kwargs = {k: kw[k] for k in ["k", "patch", "stride", "pool", "n_patches", "seed"] if k in kw}
        self.pd = PatchDictionary(**pd_kwargs)
        self.t = int(kw.get("t", _DEFAULTS["t"]))

    def fit(self, x_train: torch.Tensor) -> "TopKFeatures":
        """Sozlugu ogren ve kendini dondur (etiketsiz, egitim yok).

        Args:
            x_train: (N, 3, 32, 32) float32 tensoru.
        """
        self.pd.fit(x_train)
        return self

    def _topk_mask(self, a: torch.Tensor) -> torch.Tensor:
        """a uzerinden son boyutta |a| buyuklugune gore en buyuk t'yi tut.

        Args:
            a: (B, L, k) aktivasyon tensoru.
        Returns:
            (B, L, k) tensoru; secilmeyen konumlar sifir, isaret korunur.
        """
        B, L, K = a.shape
        t = min(self.t, K)
        if t <= 0:
            return torch.zeros_like(a)
        abs_a = a.abs()
        _, top_idx = torch.topk(abs_a, k=t, dim=2)
        mask = torch.zeros_like(a)
        mask.scatter_(2, top_idx, 1.0)
        return a * mask

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi en iyi-t kodlayiciya donustur.

        Args:
            x: (N, 3, 32, 32) float32 tensoru, degerler [0,1] araliginda.
            batch_size: islem batch buyuklugu.
        Returns:
            (N, 2*k*pool*pool) CPU float32 tensoru.
        """
        if self.pd.centroids_ is None:
            raise RuntimeError("PatchDictionary not fitted yet.")

        device = get_device()
        x = x.float().to(device)
        N = x.shape[0]
        H_out = (x.shape[2] - self.pd.patch) // self.pd.stride + 1
        W_out = (x.shape[3] - self.pd.patch) // self.pd.stride + 1
        outputs = []
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size]
            patches = self.pd._extract_normalized_patches(batch)
            B, L, D = patches.shape
            centroids = self.pd.centroids_.to(device)
            a = patches @ centroids.t()
            a = self._topk_mask(a)
            pos = F.relu(a)
            neg = F.relu(-a)
            pos = pos.permute(0, 2, 1).reshape(B, self.pd.k, H_out, W_out)
            neg = neg.permute(0, 2, 1).reshape(B, self.pd.k, H_out, W_out)
            feats = torch.cat([pos, neg], dim=1)
            feats = F.adaptive_avg_pool2d(feats, output_size=(self.pd.pool, self.pd.pool))
            feats = feats.reshape(B, -1)
            outputs.append(feats.cpu())
        return torch.cat(outputs, dim=0).float()


def build(params: Dict[str, Any]):
    """Eklentiyi olustur.

    params icinde _DEFAULTS anahtarlari bulunabilir; tip donusumleri yapilir.
    """
    kw: Dict[str, Any] = {k: int(v) for k, v in params.items() if k in _DEFAULTS and k != "t"}
    if "t" in params:
        kw["t"] = int(params["t"])
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return TopKFeatures(**kw)