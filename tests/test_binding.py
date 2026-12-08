import pytest

torch = pytest.importorskip("torch")

from experiments import binding_test as b  # noqa: E402


def test_pairs_have_different_classes():
    x = torch.rand(100, 3, 32, 32)
    y = torch.randint(0, 3, (100,))
    img, a, c = b.make_pairs(x, y, 50, torch.Generator().manual_seed(0))
    assert img.shape == (50, 3, 32, 64) and (a != c).all()


def test_bag_vs_bound_tokens():
    a, c = torch.tensor([1, 5]), torch.tensor([5, 1])
    bag = b.Cond(8, bound=False)(a, c)
    assert torch.allclose(bag[0], bag[1])            # torba: sıra bilgisi yok
    bound = b.Cond(8, bound=True)(a, c)
    assert not torch.allclose(bound[0], bound[1])    # bağlı: sol/sağ ayrışır


def test_smoke(tmp_path):
    assert b.main(["--smoke", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "metrics.json").is_file()


def test_real_data_sizes_fit_cifar():
    assert b.N_TRAIN + b.N_VAL <= 50000   # gerçek veri sınırı; smoke sentetik veriyle bunu yakalayamaz
