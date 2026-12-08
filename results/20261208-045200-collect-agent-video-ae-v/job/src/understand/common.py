import random
import time
from typing import Dict

import numpy as np
import torch


def get_device() -> torch.device:
    """CUDA varsa cuda, yoksa cpu döndürür."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed: int) -> None:
    """random, numpy, torch tohumlarını ayarlar."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Timer:
    """Bağlam yöneticisi; with Timer() as t: ...; t.seconds"""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._end = time.time()
        self.seconds = self._end - self._start
        return False


def _to_tensor(data: np.ndarray) -> torch.Tensor:
    """(N,32,32,3) uint8 -> (N,3,32,32) float32 [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(data)).permute(0, 3, 1, 2).float().div_(255.0).contiguous()


def split_cifar_arrays(train_data, train_targets, test_data, test_targets,
                       n_train: int, n_val: int, n_test: int, seed: int) -> Dict[str, torch.Tensor]:
    """Ham CIFAR dizilerini böler: eğitim kümesi tohumlu permütasyonla karıştırılır,
    ilk n_train eğitim, sonraki n_val doğrulama; test kümesinden ilk n_test örnek alınır."""
    if n_train + n_val > len(train_data):
        raise ValueError(f"n_train+n_val={n_train + n_val} > {len(train_data)}")
    if n_test > len(test_data):
        raise ValueError(f"n_test={n_test} > {len(test_data)}")
    perm = np.random.RandomState(seed).permutation(len(train_data))
    tr = perm[:n_train]
    va = perm[n_train:n_train + n_val]
    y_all = np.asarray(train_targets, dtype=np.int64)
    return {
        'x_train': _to_tensor(train_data[tr]), 'y_train': torch.from_numpy(y_all[tr]),
        'x_val': _to_tensor(train_data[va]), 'y_val': torch.from_numpy(y_all[va]),
        'x_test': _to_tensor(test_data[:n_test]),
        'y_test': torch.from_numpy(np.asarray(test_targets, dtype=np.int64)[:n_test]),
    }


def _load_real_cifar10(root: str, n_train: int, n_val: int, n_test: int, seed: int) -> Dict[str, torch.Tensor]:
    """torchvision ile gerçek CIFAR-10'u indirir; ham numpy dizileri üzerinden böler (hızlı, PIL yok)."""
    from torchvision import datasets  # tembel içe aktarma: yalnız gerçek modda gerekir

    import os
    import time as _time
    last = None
    for attempt in range(4):  # yavaş/yarım indirme olursa bozuk arşivi silip yeniden dene
        try:
            tr = datasets.CIFAR10(root=root, train=True, download=True)
            te = datasets.CIFAR10(root=root, train=False, download=True)
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"CIFAR indirme denemesi {attempt + 1} başarısız: {str(exc)[:80]}", flush=True)
            try:
                os.remove(os.path.join(root, "cifar-10-python.tar.gz"))
            except OSError:
                pass
            _time.sleep(5)
    else:
        raise last
    return split_cifar_arrays(tr.data, tr.targets, te.data, te.targets, n_train, n_val, n_test, seed)


def _load_synthetic_cifar10(n_train: int, n_val: int, n_test: int, seed: int) -> Dict[str, torch.Tensor]:
    """Deterministik sahte CIFAR-10 verisi üretir.
    Her sınıf için farklı ortalama renk ve basit desen oluşturulur, üzerine gürültü eklenir.
    """
    total = n_train + n_val + n_test
    rng = np.random.RandomState(seed)

    # Sınıf başına ortalama renk (3, 1, 1) aralığı [0,1]
    class_means = rng.rand(10, 3, 1, 1).astype(np.float32)

    # Etiketler deterministik olarak döngüsel dağıtılır
    labels = np.arange(total) % 10

    # Gürültü parametreleri
    noise_std = 0.1

    images = np.empty((total, 3, 32, 32), dtype=np.float32)
    for i, cls in enumerate(labels):
        base = class_means[cls]
        # Basit desen: sınıfın indeksine göre bir kare ekleyelim (örnek amaçlı)
        pattern = np.zeros((3, 32, 32), dtype=np.float32)
        start = (cls * 2) % 28
        end = start + 4
        pattern[:, start:end, start:end] = 0.2  # küçük kare
        img = base + pattern + rng.randn(3, 32, 32).astype(np.float32) * noise_std
        img = np.clip(img, 0.0, 1.0)
        images[i] = img

    images_tensor = torch.from_numpy(images)
    labels_tensor = torch.from_numpy(labels).long()

    # Bölme
    x_train = images_tensor[:n_train]
    y_train = labels_tensor[:n_train]
    x_val = images_tensor[n_train:n_train + n_val]
    y_val = labels_tensor[n_train:n_train + n_val]
    x_test = images_tensor[n_train + n_val:]
    y_test = labels_tensor[n_train + n_val:]

    return {
        'x_train': x_train,
        'y_train': y_train,
        'x_val': x_val,
        'y_val': y_val,
        'x_test': x_test,
        'y_test': y_test,
    }


def load_cifar10(root: str, n_train: int, n_val: int, n_test: int, seed: int = 0, synthetic: bool = False) -> Dict[str, torch.Tensor]:
    """CIFAR-10 veri setini yükler.
    synthetic=True ise internet/torchvision kullanılmaz, deterministik sahte veri üretilir.
    """
    set_seed(seed)
    if synthetic:
        return _load_synthetic_cifar10(n_train, n_val, n_test, seed)
    else:
        return _load_real_cifar10(root, n_train, n_val, n_test, seed)
