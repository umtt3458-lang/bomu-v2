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


def test_region_mask_blocks_other_half():
    from src.diffusion.model_xattn import CrossAttentionBlock, set_layout
    blk = CrossAttentionBlock(16, 8, n_heads=2)
    set_layout(blk, [(0.0, 0.5), (0.5, 1.0)])
    m = blk.region_mask(2, 4, torch.device("cpu"))[0, 0]   # (8 piksel, 2 token)
    cols = torch.arange(8) % 4
    assert (m[cols < 2] == torch.tensor([True, False])).all() and (m[cols >= 2] == torch.tensor([False, True])).all()
    out = blk(torch.randn(1, 16, 2, 4), torch.randn(1, 2, 8))
    assert out.shape == (1, 16, 2, 4)
