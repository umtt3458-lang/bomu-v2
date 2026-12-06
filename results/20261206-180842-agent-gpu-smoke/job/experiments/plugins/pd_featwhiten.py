import torch
from typing import Dict, Any

from src.understand.patch_dict import get_device

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 500,          # bileşen sayısı (küçük test için)
    "beta": 0.5,       # güç parametresi
    "eps": 1e-5,       # sayısal kararlılık
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 2000,         # tutulacak ana bileşen sayısı
    "beta": 0.5,
    "eps": 1e-5,
}

class FeatureWhiten:
    """PCA tabanlı kısmi beyazlatma eklentisi.

    Eğitim aşamasında giriş görüntülerini (N, 3, 32, 32) düzleştirir,
    ortalamasını çıkarır, kovaryans matrisini hesaplar ve özdeğer‑özvektör
    ayrışımını yapar. En büyük ``k`` özdeğere karşılık gelen özvektörler
    saklanır. Transform aşamasında aynı ortalama çıkarılır, projeksiyon
    uygulanır ve ``beta`` gücünde ölçeklendirme ile kısmi beyazlatma
    gerçekleştirilir.
    """

    def __init__(self, k: int = 2000, beta: float = 0.5, eps: float = 1e-5):
        self.k = int(k)
        self.beta = float(beta)
        self.eps = float(eps)
        # öğrenilen parametreler
        self.mean_: torch.Tensor | None = None          # (D0,)
        self.components_: torch.Tensor | None = None    # (D0, k)
        self.scaling_: torch.Tensor | None = None       # (k,)

    def fit(self, x_train: torch.Tensor) -> "FeatureWhiten":
        """Eğitim verileri üzerinden PCA ve kısmi beyazlatma parametrelerini öğren.

        Args:
            x_train: (N, 3, 32, 32) float32 tensör.
        Returns:
            self
        """
        device = get_device()
        # flatten ve double precision ile işlem
        N, C, H, W = x_train.shape
        D0 = C * H * W
        X = x_train.reshape(N, D0).to(device).double()
        # ortalama
        mean = X.mean(dim=0, keepdim=True)  # (1, D0)
        Xc = X - mean
        # kovaryans (D0 x D0) – nümerik stabilite için M yerine N kullandık
        cov = (Xc.t() @ Xc) / N
        # özdeğer‑özvektör ayrışımı (sym)
        eigvals, eigvecs = torch.linalg.eigh(cov)  # artan sırada
        # büyükten küçüğe sırala
        eigvals, eigvecs = eigvals.flip(0), eigvecs.flip(1)
        # k bileşeni seç (k > D0 ise D0 kadar al)
        k_eff = min(self.k, D0)
        eigvals_k = eigvals[:k_eff]
        eigvecs_k = eigvecs[:, :k_eff]  # (D0, k_eff)
        # ölçekleme faktörü: (sqrt(eigval) + eps) ** beta
        scaling = (torch.sqrt(eigvals_k) + self.eps) ** self.beta
        # sakla (CPU float32)
        self.mean_ = mean.squeeze(0).float().cpu()
        self.components_ = eigvecs_k.float().cpu()
        self.scaling_ = scaling.float().cpu()
        self.k = k_eff  # gerçek çıktı boyutu
        return self

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """Eğitim sırasında öğrenilen PCA‑beyazlatma işlemini uygular.

        Args:
            x: (N, 3, 32, 32) float32 tensör.
        Returns:
            (N, k) CPU float32 tensör.
        """
        if self.mean_ is None or self.components_ is None or self.scaling_ is None:
            raise RuntimeError("FeatureWhiten not fitted yet.")
        device = get_device()
        N, C, H, W = x.shape
        D0 = C * H * W
        X = x.reshape(N, D0).to(device).float()
        # ortalama çıkar
        Xc = X - self.mean_.to(device)
        # projeksiyon
        proj = Xc @ self.components_.to(device)  # (N, k)
        # kısmi beyazlatma (ölçekleme)
        out = proj / self.scaling_.to(device)
        return out.cpu()


def build(params: Dict[str, Any]):
    """Eklentiyi oluştur.

    ``params`` içinde ``_DEFAULTS`` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    # varsayılanları güncelle, int tipine zorla (beta ve eps hariç)
    kw: Dict[str, Any] = {k: int(v) for k, v in params.items() if k in _DEFAULTS and k not in ("beta", "eps")}
    # float parametreleri koru
    if "beta" in params:
        kw["beta"] = float(params["beta"])
    if "eps" in params:
        kw["eps"] = float(params["eps"])
    # eksik parametreleri defaults ile doldur
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return FeatureWhiten(**kw)
