import torch
import torch.nn.functional as F
from typing import Dict, Any

from src.understand.patch_dict import get_device, kmeans

# Smoke test parametreleri (hızlı çalışacak)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 200,
    "patch": 4,
    "stride": 2,
    "use_dct": True,
    "freq_mask": "low_mid",
    "alpha": 0.25,
}

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1500,
    "patch": 6,
    "stride": 1,
    "use_dct": True,
    "freq_mask": "low_mid",
    "alpha": 0.25,
}

def dct_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Ortonormal DCT-II matrisi (D @ D.T = I)."""
    i = torch.arange(n, device=device, dtype=torch.float64)
    D = torch.cos(torch.pi * (2 * i[None, :] + 1) * i[:, None] / (2 * n)) * (2.0 / n) ** 0.5
    D[0] /= 2.0 ** 0.5
    return D.to(dtype)


class DCTPatchDictionary:
    """DCT tabanlı yama sözlüğü.

    Bellek dostu sürüm: fit sırasında tüm yamaları biriktirmez,
    rastgele görüntülerden yeterince yama toplayıp durur.
    """

    def __init__(self, k: int = 1500, patch: int = 6, stride: int = 1,
                 use_dct: bool = True, freq_mask: str = "low_mid",
                 alpha: float = 0.25):
        self.k = int(k)
        self.patch = int(patch)
        self.stride = int(stride)
        self.use_dct = bool(use_dct)
        self.freq_mask = freq_mask
        self.alpha = float(alpha)
        self.centroids_: torch.Tensor | None = None
        self.proj_: torch.Tensor | None = None
        self.max_dim = 10000
        self._mask = self._create_mask(self.patch, self.freq_mask)

    @staticmethod
    def _create_mask(patch: int, mode: str) -> torch.BoolTensor:
        idx = torch.arange(patch)
        i, j = torch.meshgrid(idx, idx, indexing="ij")
        if mode == "low_mid":
            mask = (i + j) < patch
        else:
            mask = torch.ones(patch, patch, dtype=torch.bool)
        return mask.reshape(-1)

    def _extract_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Tüm yamaları çıkar, DCT uygula ve maskeyi seç.
        Returns (B, L, D)
        """
        B, C, H, W = x.shape
        patches = F.unfold(x, kernel_size=self.patch, stride=self.stride)
        P = self.patch
        L = patches.shape[2]
        patches = patches.reshape(B, C, P, P, L).permute(0, 4, 1, 2, 3)  # (B, L, C, P, P)

        if self.use_dct:
            D = dct_matrix(P, patches.device, patches.dtype)
            dct = D @ patches @ D.t()  # 2B DCT-II
        else:
            dct = patches

        mask = self._mask.to(dct.device)
        dct_flat = dct.reshape(B, L, C, -1)
        selected = dct_flat[..., mask]
        selected = selected.reshape(B, L, -1)

        mean = selected.mean(dim=2, keepdim=True)
        var = selected.var(dim=2, unbiased=False, keepdim=True)
        selected = (selected - mean) / torch.sqrt(var + 0.01)
        return selected

    def fit(self, x_train: torch.Tensor) -> "DCTPatchDictionary":
        """Sözlüğü öğren – bellek dostu."""
        device = get_device()
        if x_train.device.type != "cpu":
            x_train = x_train.cpu()

        N = x_train.shape[0]
        torch.manual_seed(0)
        order = torch.randperm(N)

        max_samples = 50000
        collected = []
        total = 0
        CHUNK = 256

        for i in range(0, N, CHUNK):
            if total >= max_samples:
                break
            idx = order[i : i + CHUNK]
            batch = x_train[idx].to(device)
            patches = self._extract_patches(batch)  # (B, L, D)
            B, L, D = patches.shape
            patches = patches.reshape(B * L, D).cpu()

            remain = max_samples - total
            if patches.shape[0] > remain:
                patches = patches[:remain]

            collected.append(patches)
            total += patches.shape[0]

            del batch, patches
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if not collected:
            raise RuntimeError("No patches collected")

        all_patches = torch.cat(collected, dim=0)
        del collected

        # kmeans için GPU'ya al
        sampled = all_patches.to(device)
        del all_patches

        self.centroids_ = kmeans(sampled, self.k, iters=20, seed=0)
        self.centroids_ = self.centroids_.cpu()

        if self.k > self.max_dim:
            torch.manual_seed(0)
            self.proj_ = torch.randn(self.k, self.max_dim, dtype=torch.float32)

        del sampled
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return self

    def transform(self, x: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
        if self.centroids_ is None:
            raise RuntimeError("DCTPatchDictionary not fitted yet.")

        device = get_device()
        N = x.shape[0]
        outputs = []
        centroids = self.centroids_.to(device)

        for start in range(0, N, batch_size):
            batch = x[start:start + batch_size].to(device)
            patches = self._extract_patches(batch)
            B, L, D = patches.shape

            p_norm = (patches ** 2).sum(dim=2, keepdim=True)
            c_norm = (centroids ** 2).sum(dim=1)
            cross = patches @ centroids.t()
            dists = p_norm - 2 * cross + c_norm

            weights = torch.softmax(-self.alpha * dists, dim=2)
            feats = weights.mean(dim=1)

            if self.proj_ is not None:
                feats = feats @ self.proj_.to(device)

            outputs.append(feats.cpu())

            del batch, patches, p_norm, c_norm, cross, dists, weights, feats
            if device.type == "cuda":
                torch.cuda.empty_cache()

        return torch.cat(outputs, dim=0)

def build(params: Dict[str, Any]):
    kw: Dict[str, Any] = {}
    for k, v in params.items():
        if k in _DEFAULTS:
            if k == "alpha":
                kw[k] = float(v)
            elif isinstance(v, bool):
                kw[k] = v
            elif isinstance(v, (int, float)):
                kw[k] = int(v)
            else:
                kw[k] = v
    for k, v in _DEFAULTS.items():
        if k not in kw:
            kw[k] = v
    return DCTPatchDictionary(**kw)
