import torch

from src.understand.patch_dict import PatchDictionary


# Küçük duman testi parametreleri: CPU'da saniyeler içinde biter.
SMOKE_PARAMS = {
    'k': 8,
    'patch_small': 5,
    'patch_large': 8,
    'pool': 2,
    'n_patches': 300,
    'seed': 0,
}

_DEFAULTS = {
    'k': 800,
    'patch_small': 5,
    'patch_large': 8,
    'pool': 2,
    'n_patches': 50000,
    'seed': 0,
}


class MultiScalePatchFeatures:
    '''Çok ölçekli yama sözlüğü özellik çıkarıcı.

    İki adet PatchDictionary kullanır: küçük yama (patch_small) ve büyük
    yama (patch_large). Her iki sözlüğün çıktıları özellik ekseninde
    birleştirilir.
    '''

    def __init__(self, k=800, patch_small=5, patch_large=8, pool=2,
                 n_patches=50000, seed=0):
        self.k = int(k)
        self.patch_small = int(patch_small)
        self.patch_large = int(patch_large)
        self.pool = int(pool)
        self.n_patches = int(n_patches)
        self.seed = int(seed)

        self.pd_small = PatchDictionary(
            k=self.k,
            patch=self.patch_small,
            stride=1,
            pool=self.pool,
            n_patches=self.n_patches,
            seed=self.seed,
        )
        self.pd_large = PatchDictionary(
            k=self.k,
            patch=self.patch_large,
            stride=1,
            pool=self.pool,
            n_patches=self.n_patches,
            seed=self.seed + 1,
        )

    def fit(self, x_train):
        '''Etiketsiz eğitim: iki yama sözlüğünü de x_train üzerinde eğitir.'''
        x_train = x_train.detach().float()
        self.pd_small.fit(x_train)
        self.pd_large.fit(x_train)
        return self

    def transform(self, x):
        '''(N,3,32,32) girdiden (N,D) float32 CPU tensörü üretir.'''
        x = x.detach().float()
        f_small = self.pd_small.transform(x)
        f_large = self.pd_large.transform(x)
        out = torch.cat((f_small, f_large), dim=1)
        return out.to(dtype=torch.float32, device='cpu')


def build(params):
    '''Eklenti sözleşmesi: parametrelerden özellik çıkarıcı üretir.'''
    params = params or {}
    kw = dict(_DEFAULTS)
    for key in _DEFAULTS:
        if key in params:
            kw[key] = int(params[key])
    return MultiScalePatchFeatures(**kw)
