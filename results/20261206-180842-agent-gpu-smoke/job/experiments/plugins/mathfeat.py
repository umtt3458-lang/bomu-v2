"""Hızlı matematik özellikleri: renk + Haar dalgacık + Sobel kenar (244 boyut)."""
from src.understand.features_math import extract_math_features

SMOKE_PARAMS = {}


class MathFeatures:
    def __init__(self, batch_size=512):
        self.batch_size = batch_size

    def fit(self, x_train):
        return self

    def transform(self, x):
        return extract_math_features(x, batch_size=self.batch_size)


def build(params):
    return MathFeatures(batch_size=int(params.get("batch_size", 512)))
