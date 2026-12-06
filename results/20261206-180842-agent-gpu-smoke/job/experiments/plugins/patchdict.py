"""Eğitimsiz yama sözlüğü (beyazlatılmış k-means, üçgen aktivasyon, uzamsal havuzlama).

Parametreler: k=400, patch=6, stride=1, pool=3, n_patches=50000, seed=0.
Bilinen: Coates & Ng tarzı tek katman, k büyüdükçe doğruluk belirgin artar.
"""
from src.understand.patch_dict import PatchDictionary

SMOKE_PARAMS = {"k": 8, "pool": 2, "n_patches": 400}
_DEFAULTS = {"k": 400, "patch": 6, "stride": 1, "pool": 3, "n_patches": 50000, "seed": 0}


class PatchFeatures:
    def __init__(self, **kw):
        self.pd = PatchDictionary(**kw)

    def fit(self, x_train):
        self.pd.fit(x_train)
        return self

    def transform(self, x):
        return self.pd.transform(x).cpu()


def build(params):
    kw = {**_DEFAULTS, **{k: int(v) for k, v in params.items() if k in _DEFAULTS}}
    return PatchFeatures(**kw)
