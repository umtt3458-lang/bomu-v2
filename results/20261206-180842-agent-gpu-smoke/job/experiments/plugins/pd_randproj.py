import torch
from src.understand.patch_dict import PatchDictionary
from src.understand.common import get_device

SMOKE_PARAMS = {"k": 8, "pool": 2, "n_random": 6000, "seed": 0}

class RandomProj:
    def __init__(self, k: int, pool: int, n_random: int, seed: int):
        self.k = k
        self.pool = pool
        self.n_random = n_random
        self.seed = seed
        self.D = k * pool * pool  # 3200 for k=800, pool=2
        self.device = get_device()
        # create reproducible Gaussian matrix R (D x n_random) / sqrt(D)
        generator = torch.Generator().manual_seed(seed)
        R = torch.randn(self.D, n_random, dtype=torch.float32, generator=generator)
        R = R / (self.D ** 0.5)
        self.R = R.to(self.device)

    def fit(self, x_train: torch.Tensor) -> None:
        # create PatchDictionary with required settings and fit on training data
        pd = PatchDictionary(k=self.k, pool=self.pool,
                             n_patches=50000, seed=self.seed)
        pd.fit(x_train)
        self.pd = pd

    def _signed_sqrt(self, x: torch.Tensor) -> torch.Tensor:
        # element‑wise signed sqrt: sign(x) * sqrt(|x| + eps)
        eps = 1e-12
        return torch.sign(x) * torch.sqrt(torch.abs(x) + eps)

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, 32, 32) float32
        feats = self.pd.transform(x)                # (N, D) CPU, float32
        feats = feats.to(self.device)                # move to same device as R
        feats = self._signed_sqrt(feats)             # signed sqrt
        proj = torch.matmul(feats, self.R)           # (N, n_random)
        proj = torch.relu(proj)                     # ReLU
        out = torch.cat([feats, proj], dim=1)        # (N, D + n_random)
        return out.cpu()                            # ensure CPU output

def build(params):
    # merge defaults with supplied parameters, cast to int
    defaults = {"k": 8, "pool": 2, "n_random": 6000, "seed": 0}
    # ensure all keys are present and integer
    kw = {str(k): int(v) for k, v in defaults.items()}
    kw.update({str(k): int(v) for k, v in params.items() if str(k) in defaults})
    return RandomProj(**kw)