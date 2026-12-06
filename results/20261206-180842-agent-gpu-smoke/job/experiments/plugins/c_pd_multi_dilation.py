import torch
import torch.nn.functional as F
from typing import Dict, Any, List

from src.understand.patch_dict import get_device

# Varsayılan parametreler – gerçek deneylerde kullanılacak.
_DEFAULTS: Dict[str, Any] = {
    "k": 1200,
    "patch": 6,
    "stride": 1,
    "dilation_rates": [1, 2, 4],
    "alpha": 0.4,
}

# Küçük veri setiyle hızlı çalışacak parametreler (Smoke test)
SMOKE_PARAMS: Dict[str, Any] = {
    "k": 300,
    "patch": 4,
    "stride": 2,
    "dilation_rates": [1, 2],
}


class MultiDilationPatchDict:
    """Çoklu genişletme (dilation) yama sözlüğü.

    Her dilation rate için boşluklu pencerelerle yamalar çıkarır,
    tüm yamaları birleştirip tek bir MiniBatchKMeans ile kümeleir.
    Transform aşamasında her dilation seviyesinden soft-assignment
    kodları üretilip yatay birleştirilir.

    Bellek dostu sürüm: fit sırasında tüm yamaları tutmaz,
    rastgele görüntülerden yeterince yama toplayıp durur.
    """

    def __init__(
        self,
        k: int = 1200,
        patch: int = 6,
        stride: int = 1,
        dilation_rates: List[int] = None,
        alpha: float = 0.4,
        n_patches_fit: int = 50000,
        seed: int = 0,
        mb_batch_size: int = 1024,
        mb_iter: int = 20,
    ):
        self.k = k
        self.patch = patch
        self.stride = stride
        self.dilation_rates = dilation_rates if dilation_rates is not None else [1, 2, 4]
        self.alpha = alpha
        self.n_patches_fit = n_patches_fit
        self.seed = seed
        self.mb_batch_size = mb_batch_size
        self.mb_iter = mb_iter

        self.centroids_ = None  # (k, D) CPU tensor
        self.patch_dim_ = None  # 3 * patch * patch

    def _extract_dilated_patches(self, x: torch.Tensor, dilation: int) -> torch.Tensor:
        """Genişletmeli (dilated) yamaları çıkar.

        Args:
            x: (N, 3, 32, 32)
            dilation: dilation rate
        Returns:
            (N, L, D) – L: yama sayısı/görüntü, D: 3*patch*patch
        """
        patches = F.unfold(
            x,
            kernel_size=self.patch,
            dilation=dilation,
            padding=0,
            stride=self.stride,
        )  # (N, D, L)
        patches = patches.permute(0, 2, 1)  # (N, L, D)
        return patches

    def _normalize_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Yama başına normalize et (sıfır ortalama, birim varyans)."""
        mean = patches.mean(dim=-1, keepdim=True)
        var = patches.var(dim=-1, unbiased=False, keepdim=True)
        patches = (patches - mean) / torch.sqrt(var + 1e-2)
        return patches

    def fit(self, x_train: torch.Tensor) -> "MultiDilationPatchDict":
        """Eğitim verisinden sözlüğü öğren (self döndürür).

        Bellek dostu: tüm yamaları biriktirmez. Rastgele görüntü sırası ile
        yama toplayıp n_patches_fit'e ulaşınca durur.
        """
        device = get_device()
        # x_train'i GPU'ya komple taşımak yerine CPU'da tut, chunk'ları taşı.
        if x_train.device.type != "cpu":
            x_train = x_train.cpu()

        N = x_train.shape[0]
        torch.manual_seed(self.seed)
        order = torch.randperm(N)

        # Hedef: her dilation için kabaca eşit pay
        target_per_dil = max(self.n_patches_fit // max(len(self.dilation_rates), 1), 5000)
        collected: List[torch.Tensor] = []
        total = 0

        CHUNK = 256  # küçük tut – OOM'u engelle

        for dil in self.dilation_rates:
            dil_collected = 0
            for i in range(0, N, CHUNK):
                if dil_collected >= target_per_dil:
                    break
                idx = order[i : i + CHUNK]
                batch = x_train[idx].to(device)  # sadece bu chunk GPU'ya
                patches = self._extract_dilated_patches(batch, dil)
                patches = self._normalize_patches(patches)
                patches = patches.reshape(-1, patches.shape[-1]).cpu()  # hemen CPU

                # Fazlasını kes
                remain = target_per_dil - dil_collected
                if patches.shape[0] > remain:
                    patches = patches[:remain]

                collected.append(patches)
                dil_collected += patches.shape[0]
                total += patches.shape[0]

                del batch, patches
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if not collected:
            raise RuntimeError("No patches collected in fit")

        all_patches = torch.cat(collected, dim=0)
        del collected
        self.patch_dim_ = all_patches.shape[1]

        # Son örnekleme (güvenlik)
        M = all_patches.shape[0]
        if M > self.n_patches_fit:
            torch.manual_seed(self.seed)
            sel = torch.randperm(M)[: self.n_patches_fit]
            fit_patches = all_patches[sel]
        else:
            fit_patches = all_patches

        del all_patches

        # MiniBatch K-Means
        fit_device = get_device()
        fit_patches = fit_patches.to(fit_device)
        self.centroids_ = self._mini_batch_kmeans(
            fit_patches,
            self.k,
            batch_size=self.mb_batch_size,
            max_iter=self.mb_iter,
            seed=self.seed,
        )
        self.centroids_ = self.centroids_.cpu()

        del fit_patches
        if fit_device.type == "cuda":
            torch.cuda.empty_cache()

        return self

    def _mini_batch_kmeans(
        self,
        X: torch.Tensor,
        k: int,
        batch_size: int = 1024,
        max_iter: int = 20,
        seed: int = 0,
    ) -> torch.Tensor:
        device = X.device
        M, D = X.shape
        torch.manual_seed(seed)

        indices = torch.randperm(M, device=device)[:k]
        centroids = X[indices].clone()
        counts = torch.zeros(k, device=device)

        for _ in range(max_iter):
            perm = torch.randperm(M, device=device)
            X_shuffled = X[perm]

            for i in range(0, M, batch_size):
                batch = X_shuffled[i : i + batch_size]

                x_norm = (batch ** 2).sum(dim=1, keepdim=True)
                c_norm = (centroids ** 2).sum(dim=1, keepdim=True).t()
                cross = batch @ centroids.t()
                dists_sq = x_norm + c_norm - 2 * cross

                labels = torch.argmin(dists_sq, dim=1)

                # Küme başına toplam ve sayaç (Python döngüsü yok)
                n = torch.zeros(k, device=device).index_add_(
                    0, labels, torch.ones(len(labels), device=device))
                total = torch.zeros_like(centroids).index_add_(0, labels, batch)
                hit = n > 0
                counts += n
                lr = (1.0 / counts[hit]).unsqueeze(1)
                mean = total[hit] / n[hit].unsqueeze(1)
                centroids[hit] = (1 - lr) * centroids[hit] + lr * mean

            # Hiç örnek almamış kümeleri rastgele örneklerle yeniden başlat
            empty = counts == 0
            n_empty = int(empty.sum())
            if n_empty:
                pick = torch.randint(0, M, (n_empty,), device=device)
                centroids[empty] = X[pick]

        return centroids

    def transform(self, x: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
        """Veriyi çoklu-dilation soft-assignment kodlarına dönüştür.

        Default batch_size 128'e düşürüldü (OOM koruması).
        """
        if self.centroids_ is None:
            raise RuntimeError("MultiDilationPatchDict not fitted yet.")

        device = get_device()
        centroids = self.centroids_.to(device)
        N = x.shape[0]
        all_encodings: List[torch.Tensor] = []

        for dilation in self.dilation_rates:
            encodings_list: List[torch.Tensor] = []
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch = x[start:end].to(device)
                patches = self._extract_dilated_patches(batch, dilation)
                patches = self._normalize_patches(patches)
                B, L, D = patches.shape

                x_norm_sq = (patches ** 2).sum(dim=2, keepdim=True)
                c_norm_sq = (centroids ** 2).sum(dim=1)
                cross = patches @ centroids.t()
                dists_sq = x_norm_sq - 2 * cross + c_norm_sq
                dists = torch.sqrt(torch.clamp(dists_sq, min=0.0))

                logits = -self.alpha * dists
                logits_max = logits.max(dim=2, keepdim=True)[0]
                exp_logits = torch.exp(logits - logits_max)
                soft_assign = exp_logits / exp_logits.sum(dim=2, keepdim=True)
                encoding = soft_assign.mean(dim=1)
                encodings_list.append(encoding.cpu())

                del batch, patches, x_norm_sq, cross, dists_sq, dists, logits, soft_assign, encoding
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            dilation_encoding = torch.cat(encodings_list, dim=0)
            all_encodings.append(dilation_encoding)

        result = torch.cat(all_encodings, dim=1)
        return result.float()


def build(params: Dict[str, Any]) -> MultiDilationPatchDict:
    """Eklentiyi oluştur.

    `params` içinde `_DEFAULTS` anahtarları bulunabilir; tip dönüşümleri yapılır.
    """
    kw = dict(_DEFAULTS)
    for key, value in params.items():
        if key in _DEFAULTS:
            if key == "alpha":
                kw[key] = float(value)
            elif key == "dilation_rates":
                kw[key] = list(value)
            else:
                kw[key] = int(value)
    return MultiDilationPatchDict(**kw)
