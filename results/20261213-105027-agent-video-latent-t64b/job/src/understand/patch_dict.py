import torch
import torch.nn.functional as F
from typing import Tuple


def get_device() -> torch.device:
    """Cihazı (GPU varsa) döndürür."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sample_patches(x: torch.Tensor, n_patches: int, patch: int = 6, seed: int = 0) -> torch.Tensor:
    """Rastgele konumlardan yama örnekler.

    Args:
        x: (N, 3, H, W) tensörü, H=W=32 beklenir.
        n_patches: alınacak toplam yama sayısı.
        patch: yamanın kenar uzunluğu.
        seed: rastgelelik için tohum.
    Returns:
        (n_patches, 3*patch*patch) tensörü, her yama kendi içinde normalize edilmiştir.
    """
    torch.manual_seed(seed)
    N, C, H, W = x.shape
    max_i = H - patch + 1
    max_j = W - patch + 1
    # rastgele indeksler
    img_idx = torch.randint(0, N, (n_patches,))
    i_idx = torch.randint(0, max_i, (n_patches,))
    j_idx = torch.randint(0, max_j, (n_patches,))
    patches = []
    for img, i, j in zip(img_idx, i_idx, j_idx):
        p = x[img, :, i:i + patch, j:j + patch]
        p = p.reshape(-1)  # (C*patch*patch)
        # normalize per patch
        p = (p - p.mean()) / torch.sqrt(p.var(unbiased=False) + 0.01)
        patches.append(p)
    return torch.stack(patches, dim=0).float()


def fit_whitening(P: torch.Tensor, eps: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """ZCA beyazlatma.

    Args:
        P: (M, D) veri matrisi (float32).
        eps: sayısal kararlılık için ek epsilon.
    Returns:
        mean (D,), W (D, D) – her ikisi de float32.
    """
    # double precision ile hesapla
    P64 = P.double()
    mean = P64.mean(dim=0, keepdim=False)
    X = P64 - mean
    M = P64.shape[0]
    cov = (X.t() @ X) / M  # (D, D)
    # eigen decomposition (sym)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    # eigvals can be very small, ekle eps
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(eigvals + eps))
    W = eigvecs @ D_inv_sqrt @ eigvecs.t()
    return mean.float(), W.float()


def kmeans(P: torch.Tensor, k: int, iters: int = 20, seed: int = 0) -> torch.Tensor:
    """Lloyd algoritması ile k-means.

    Args:
        P: (M, D) veri matrisi (float32).
        k: küme sayısı.
        iters: yineleme sayısı.
        seed: rastgele tohum.
    Returns:
        (k, D) merkez matrisi (float32).
    """
    device = get_device()
    torch.manual_seed(seed)
    P = P.to(device)
    M, D = P.shape
    # rastgele başlangıç merkezleri
    indices = torch.randperm(M, device=device)[:k]
    centroids = P[indices].clone()
    for _ in range(iters):
        # uzaklıkları hesapla (squared Euclidean)
        # (M,1) + (k,) - 2*P@C^T
        P_norm = (P ** 2).sum(dim=1, keepdim=True)  # (M,1)
        C_norm = (centroids ** 2).sum(dim=1)  # (k,)
        cross = P @ centroids.t()  # (M,k)
        dists = P_norm - 2 * cross + C_norm  # broadcasting
        labels = torch.argmin(dists, dim=1)  # (M,)
        # yeni merkezler
        new_centroids = []
        for ci in range(k):
            mask = (labels == ci)
            if mask.any():
                new_c = P[mask].mean(dim=0)
            else:
                # boş küme, rastgele bir örnek al
                rand_idx = torch.randint(0, M, (1,), device=device)
                new_c = P[rand_idx].squeeze(0)
            new_centroids.append(new_c)
        centroids = torch.stack(new_centroids, dim=0)
    return centroids.cpu().float()


class PatchDictionary:
    """Coates & Ng tarzı yama sözlüğü.

    Params:
        k: sözlük boyutu.
        patch: yama boyutu (kenar).
        stride: yama kaydırma adımı.
        pool: uzamsal ortalama havuzlama boyutu.
        n_patches: eğitim sırasında örneklenebilecek yama sayısı.
        seed: rastgelelik tohumları.
    """

    def __init__(self, k: int = 400, patch: int = 6, stride: int = 1, pool: int = 3,
                 n_patches: int = 50000, seed: int = 0):
        self.k = k
        self.patch = patch
        self.stride = stride
        self.pool = pool
        self.n_patches = n_patches
        self.seed = seed
        # placeholder for learned params
        self.mean_ = None
        self.W_ = None
        self.centroids_ = None

    def fit(self, x_train: torch.Tensor) -> None:
        """Sözlüğü öğren.

        Args:
            x_train: (N,3,32,32) tensörü.
        """
        # yama örnekle
        P = sample_patches(x_train, self.n_patches, patch=self.patch, seed=self.seed)
        # beyazlatma
        mean, W = fit_whitening(P, eps=0.1)
        self.mean_ = mean
        self.W_ = W
        # beyazlatılmış yamalar
        Pw = (P - self.mean_) @ self.W_.t()
        # k-means
        self.centroids_ = kmeans(Pw, self.k, iters=20, seed=self.seed)

    def _extract_normalized_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Tüm yamaları çıkar, normalize et ve beyazlat.

        Returns:
            (N, L, D) tensörü.
        """
        N, C, H, W = x.shape
        # unfold -> (N, C*patch*patch, L)
        patches = F.unfold(x, kernel_size=self.patch, stride=self.stride)  # (N, D, L)
        D, L = patches.shape[1], patches.shape[2]
        patches = patches.permute(0, 2, 1)  # (N, L, D)
        # per‑patch normalize
        mean = patches.mean(dim=2, keepdim=True)
        var = patches.var(dim=2, unbiased=False, keepdim=True)
        patches = (patches - mean) / torch.sqrt(var + 0.01)
        # beyazlatma
        patches = (patches - self.mean_.to(patches.device)) @ self.W_.to(patches.device).t()
        return patches  # (N, L, D)

    def transform(self, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """Veriyi sözlüğe dönüştür.

        Args:
            x: (N,3,32,32) tensörü.
            batch_size: işlem sırasında kullanılacak batch.
        Returns:
            (N, k*pool*pool) tensörü, CPU, float32.
        """
        if self.centroids_ is None:
            raise RuntimeError('PatchDictionary not fitted yet.')
        device = get_device()
        N = x.shape[0]
        outputs = []
        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)
            patches = self._extract_normalized_patches(batch)  # (B, L, D)
            B, L, D = patches.shape
            # distances
            x_norm_sq = (patches ** 2).sum(dim=2, keepdim=True)  # (B, L, 1)
            c = self.centroids_.to(device)  # (k, D)
            c_norm_sq = (c ** 2).sum(dim=1)  # (k,)
            cross = patches @ c.t()  # (B, L, k)
            z_sq = x_norm_sq - 2 * cross + c_norm_sq  # broadcasting
            z = torch.sqrt(torch.clamp(z_sq, min=0.0))  # (B, L, k)
            # mean across patches per centroid
            mean_z = z.mean(dim=1, keepdim=True)  # (B,1,k)
            f = F.relu(mean_z - z)  # (B, L, k)
            # reshape to spatial grid
            # compute spatial dimensions
            H_out = (x.shape[2] - self.patch) // self.stride + 1
            W_out = (x.shape[3] - self.patch) // self.stride + 1
            f = f.permute(0, 2, 1).reshape(B, self.k, H_out, W_out)  # (B,k,H_out,W_out)
            # adaptive avg pool
            f = F.adaptive_avg_pool2d(f, output_size=(self.pool, self.pool))  # (B,k,pool,pool)
            f = f.reshape(B, -1)  # (B, k*pool*pool)
            outputs.append(f.cpu())
        return torch.cat(outputs, dim=0)
