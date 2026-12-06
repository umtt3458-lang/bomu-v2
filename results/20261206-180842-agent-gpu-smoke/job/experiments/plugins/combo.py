"""Matematik özellikleri + yama sözlüğü birleşimi (patchdict ile aynı parametreler)."""
import torch

from experiments.plugins import mathfeat, patchdict

SMOKE_PARAMS = dict(patchdict.SMOKE_PARAMS)


class Combo:
    def __init__(self, params):
        self.m = mathfeat.build(params)
        self.p = patchdict.build(params)

    def fit(self, x_train):
        self.m.fit(x_train)
        self.p.fit(x_train)
        return self

    def transform(self, x):
        return torch.cat([self.m.transform(x).cpu(), self.p.transform(x).cpu()], dim=1)


def build(params):
    return Combo(params)
