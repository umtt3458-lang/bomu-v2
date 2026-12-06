import torch
from src.understand.patch_dict import PatchDictionary, get_device

SMOKE_PARAMS = {
    "k": 8,
    "pool": 2,
    "n_patches": 400,
    "seed": 0,
    "mode": "mean"
}

_DEFAULTS = {
    "k": 1600,
    "pool": 2,
    "n_patches": 50000,
    "seed": 0,
    "mode": "mean"
}

class FlipPatchFeatures:
    def __init__(self, **kwargs):
        params = {**_DEFAULTS, **kwargs}
        self.pd = PatchDictionary(k=params["k"], pool=params["pool"],
                                  n_patches=params["n_patches"], seed=params["seed"])
        self.mode = params["mode"]

    def fit(self, x_train):
        # Yatay çevirme ile veriyi genişlet
        x_flipped = torch.cat([x_train, x_train.flip(3)], dim=0)
        self.pd.fit(x_flipped)
        return self

    def transform(self, x):
        device = get_device()
        x = x.to(device)
        # Orijinal ve çevrilmiş özellikler
        orig_features = self.pd.transform(x)
        flipped_features = self.pd.transform(x.flip(3))
        # Ortalama veya elementwise max
        if self.mode == "mean":
            combined = (orig_features + flipped_features) / 2
        elif self.mode == "max":
            combined = torch.maximum(orig_features, flipped_features)
        else:
            raise ValueError("Invalid mode. Use 'mean' or 'max'")
        return combined.cpu()

def build(params):
    return FlipPatchFeatures(**params)