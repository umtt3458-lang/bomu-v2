import torch
import torch.nn.functional as F

# Cihazı belirle
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def signed_sqrt(X: torch.Tensor) -> torch.Tensor:
    """X'in işaretini koruyarak karekökünü alır.
    sign(X) * sqrt(|X|)
    """
    return torch.sign(X) * torch.sqrt(torch.abs(X))


class Standardizer:
    """Özellikleri ortalamasını ve standart sapmasını öğrenir, ardından dönüştürür.
    mean ve std float32 olarak saklanır ve aynı cihazda tutulur.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mean = None
        self.std = None

    def fit(self, X: torch.Tensor):
        # X: (N, D) float32
        self.mean = X.mean(dim=0)
        self.std = X.std(dim=0, unbiased=False) + self.eps
        # aynı cihazda tut
        self.mean = self.mean.to(DEVICE)
        self.std = self.std.to(DEVICE)
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError('Standardizer not fitted yet')
        return (X - self.mean) / self.std

    def fit_transform(self, X: torch.Tensor) -> torch.Tensor:
        return self.fit(X).transform(X)


class RidgeProbe:
    """Kapalı biçimli ridge regresyon tabanlı sınıflandırıcı.
    - X: (N, D) float32
    - y: (N,) int64, sınıf etiketleri
    - lams: list[float] regularizasyon katsayıları
    One‑hot hedefi 0/1 olarak oluşturur.
    """

    def __init__(self):
        self.mean = None          # (D,)
        self.bias = None          # (C,)
        self.Ws = {}              # lam -> (D, C) float32
        self.num_classes = None
        self.device = DEVICE

    def _center(self, X: torch.Tensor) -> torch.Tensor:
        return X - self.mean

    def fit(self, X: torch.Tensor, y: torch.Tensor, lams: list[float]):
        # X: (N, D) float32, y: (N,) int64
        X = X.to(self.device)
        y = y.to(self.device)
        N, D = X.shape
        self.mean = X.mean(dim=0, keepdim=False)
        Xc = X - self.mean  # merkezleme, float32
        # one‑hot hedef (0/1)
        self.num_classes = int(y.max().item()) + 1
        Y_onehot = F.one_hot(y, num_classes=self.num_classes).float()  # (N, C)
        # float64'ye yükselt
        Xc64 = Xc.to(torch.float64)
        Y64 = Y_onehot.to(torch.float64)
        # XtX ve XtY
        XtX = Xc64.T @ Xc64  # (D, D)
        XtY = Xc64.T @ Y64   # (D, C)
        # özdeğer ayrıştırması
        eigvals, eigvecs = torch.linalg.eigh(XtX)  # eigvals: (D,), eigvecs: (D, D)
        # sınıf öncelik bias'i (proportion)
        class_counts = torch.bincount(y, minlength=self.num_classes).float()
        self.bias = (class_counts / N).to(self.device).float()  # (C,)
        # her lambda için ağırlıkları hesapla
        for lam in lams:
            diag = 1.0 / (eigvals + lam)  # (D,)
            # (D, C) = eigvecs @ (diag[:, None] * (eigvecs.T @ XtY))
            temp = eigvecs.T @ XtY  # (D, C)
            weighted = diag.unsqueeze(1) * temp  # broadcasting (D, C)
            W = eigvecs @ weighted  # (D, C)
            self.Ws[lam] = W.to(self.device).float()
        return self

    def predict(self, X: torch.Tensor, lam: float) -> torch.Tensor:
        if lam not in self.Ws:
            raise ValueError(f'Lambda {lam} not fitted')
        X = X.to(self.device)
        Xc = self._center(X)
        logits = Xc @ self.Ws[lam] + self.bias  # (N, C)
        return torch.argmax(logits, dim=1)

    def accuracy(self, X: torch.Tensor, y: torch.Tensor, lam: float) -> float:
        preds = self.predict(X, lam)
        correct = (preds == y.to(self.device)).sum().item()
        return correct / y.size(0)


def select_and_score(
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xval: torch.Tensor,
    yval: torch.Tensor,
    Xte: torch.Tensor,
    yte: torch.Tensor,
    lams: list[float],
) -> dict:
    """Tüm lambda'ları doğrulama kümesinde değerlendirir, en iyisini seçer ve test doğruluğunu döndürür.
    Returns:
        {
            "best_lam": float,
            "val_acc_by_lam": {lam: acc, ...},
            "val_acc": float,
            "test_acc": float,
        }
    """
    probe = RidgeProbe()
    probe.fit(Xtr, ytr, lams)
    val_acc_by_lam = {}
    for lam in lams:
        acc = probe.accuracy(Xval, yval, lam)
        val_acc_by_lam[lam] = acc
    # en iyi lambda
    best_lam = max(val_acc_by_lam, key=val_acc_by_lam.get)
    best_val_acc = val_acc_by_lam[best_lam]
    test_acc = probe.accuracy(Xte, yte, best_lam)
    return {
        "best_lam": best_lam,
        "val_acc_by_lam": val_acc_by_lam,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
    }
