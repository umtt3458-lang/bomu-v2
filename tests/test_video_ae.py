import json

import numpy as np
import torch

from experiments.video_ae import main as ae_main
from experiments.video_latent import main as latent_main
from src.video.ae import VideoAE, ae_loss, psnr


def test_ae_shapes_and_compression():
    ae = VideoAE(ch=16, latent=4)
    x = torch.randn(2, 4, 3, 32, 32)
    z = ae.encode(x)
    assert z.shape == (2, 2, 4, 8, 8)                       # zaman 2x, uzay 4x
    assert ae.decode(z).shape == x.shape
    loss, parts = ae_loss(x, ae(x))
    assert loss.item() > 0 and set(parts) == {"l1", "grad", "temporal"}
    loss.backward()
    assert all(p.grad is not None for p in ae.parameters())


def test_psnr_orders_quality():
    x = torch.rand(2, 4, 3, 8, 8) * 2 - 1
    assert psnr(x, x) > psnr(x, x + 0.3) > psnr(x, x + 0.8)


def test_ae_then_latent_diffusion_smoke(tmp_path):
    arr = (np.random.rand(24, 4, 32, 32, 3) * 255).astype(np.uint8)
    np.save(tmp_path / "pexels_24.npy", arr)
    o1, o2 = tmp_path / "ae", tmp_path / "lat"
    assert ae_main(["--smoke", "--real-dir", str(tmp_path), "--out", str(o1)]) == 0
    assert (o1 / "ae_video.pt").is_file() and (o1 / "strips_eval1.png").is_file()
    m1 = json.loads((o1 / "metrics.json").read_text(encoding="utf-8"))
    assert "psnr" in m1["summary"]
    assert latent_main(["--smoke", "--tconv", "--ae-file", str(o1 / "ae_video.pt"), "--real-dir", str(tmp_path),
                        "--out", str(o2)]) == 0
    m2 = json.loads((o2 / "metrics.json").read_text(encoding="utf-8"))
    assert "flicker" in m2["summary"] and "mean_change" in m2["ae_ceiling"]
    assert (o2 / "samples_eval1.gif").is_file() and (o2 / "strips_ae_ceiling.png").is_file()


def test_latent_topic_conditioning_smoke(tmp_path):
    arr = (np.random.rand(24, 4, 32, 32, 3) * 255).astype(np.uint8)
    np.save(tmp_path / "ufo_24.npy", arr)
    (tmp_path / "ufo_24.json").write_text(json.dumps([f"VideoUFO/v.{i}.mp4" for i in range(24)]), encoding="utf-8")
    csv = tmp_path / "t.csv"
    csv.write_text("ID,Topic,Dynamic Degree\n" + "".join(f"v.{i},{'a' if i % 2 else 'b'},1\n" for i in range(24)), encoding="utf-8")
    o1, o2 = tmp_path / "ae", tmp_path / "lat"
    assert ae_main(["--smoke", "--real-dir", str(tmp_path), "--out", str(o1)]) == 0
    assert latent_main(["--smoke", "--tconv", "--ae-file", str(o1 / "ae_video.pt"), "--real-dir", str(tmp_path), "--out", str(o2),
                        "--topic-cond", "2", "--topic-min", "3", "--dynamic-only", "--csv", str(csv)]) == 0
    assert sorted(json.loads((o2 / "topics.json").read_text(encoding="utf-8"))) == ["a", "b"]
    assert (o2 / "samples_eval1.gif").is_file()


def test_latent_concept_conditioning_smoke(tmp_path):
    arr = (np.random.rand(24, 4, 32, 32, 3) * 255).astype(np.uint8)
    np.save(tmp_path / "ufo_24.npy", arr)
    (tmp_path / "ufo_24.json").write_text(json.dumps([f"VideoUFO/v.{i}.mp4" for i in range(24)]), encoding="utf-8")
    csv = tmp_path / "t.csv"
    caps = ["a dog runs on green grass", "a red car drives on the road"]
    csv.write_text("ID,Topic,Detailed Caption,Dynamic Degree\n" + "".join(
        f'v.{i},a,"{caps[i % 2]} number{i}",1\n' for i in range(24)), encoding="utf-8")
    o1, o2 = tmp_path / "ae", tmp_path / "lat"
    assert ae_main(["--smoke", "--real-dir", str(tmp_path), "--out", str(o1)]) == 0
    assert latent_main(["--smoke", "--tconv", "--ae-file", str(o1 / "ae_video.pt"), "--real-dir", str(tmp_path), "--out", str(o2),
                        "--concept-cond", "16", "--concept-min", "3", "--concept-max-df", "0.9", "--dynamic-only",
                        "--csv", str(csv)]) == 0
    cj = json.loads((o2 / "concepts.json").read_text(encoding="utf-8"))
    assert "dog" in cj["vocab"] and "car" in cj["vocab"]
    assert (o2 / "samples_eval1.gif").is_file()
