#!/usr/bin/env python3
"""Gizli uzayda video difüzyonu: 3B AE (video_ae.py çıktısı) ile sıkıştırılmış gerçek Pexels klipleri üzerinde akış eşleştirme.

Üretim: gürültüden gizli video örnekle -> AE çözücüsüyle 64x64x16 kareye aç. Koşulsuz (komutsuz).
Metrikler: temporal_stats (kare farkı, titreme) gerçek klipler ve AE yeniden kurma tavanıyla karşılaştırmalı.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiments.video_toy import _find, save_gif, save_strips  # noqa: E402
from src.diffusion.flow import sample_heun  # noqa: E402
from src.diffusion.memory import EMA, autocast_ctx  # noqa: E402
from src.diffusion.train_utils import cosine_warmup_lr  # noqa: E402
from src.understand.common import get_device, set_seed  # noqa: E402
from src.video.ae import VideoAE  # noqa: E402
from src.video.model import NULL, VideoUNet  # noqa: E402
from src.video.synth import load_real_clips, temporal_stats  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ae-file", default="ae_video.pt")
    ap.add_argument("--real-dir", default="/kaggle/input")
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--attn", choices=["mid", "all", "none"], default="none")
    ap.add_argument("--tconv", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--train-min", type=float, default=60.0)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--sample-steps", type=int, default=25)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--out", default="out_video_latent")
    ap.add_argument("--topic-cond", type=int, default=0, help=">0: en sık N konuya göre koşullu eğitim (UFO Topic), 0=koşulsuz")
    ap.add_argument("--topic-min", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--concept-min", type=int, default=20)
    ap.add_argument("--concept-max-df", type=float, default=0.12)
    ap.add_argument("--concept-cond", type=int, default=0, help=">0: altyazı kavramlarından çok-sıcak koşul (bu kadar sözcük); konu koşuluna alternatif")
    ap.add_argument("--dynamic-only", action="store_true", help="yalnızca VideoUFO Dynamic Degree=1 (hareketli) kliplerle eğit; --topic-cond gerekir")
    ap.add_argument("--csv", default="https://huggingface.co/datasets/WenhaoWang/VideoUFO/resolve/main/VideoUFO.csv")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


@torch.no_grad()
def encode_all(ae, x, mu, sd, dev, chunk=16):
    zs = []
    for i in range(0, len(x), chunk):
        with autocast_ctx(dev.type, "fp16"):
            z = ae.encode(x[i:i + chunk].float().div(127.5).sub(1))
        zs.append(((z.float() - mu) / sd).half())
    return torch.cat(zs)


@torch.no_grad()
def generate(ev, ae, a, dev, shape, mu, sd, n, chunk=4, n_topics=0, cvecs=None):
    """n_topics>0: i. örnek konu (i % n_topics) ile üretilir, CFG ağırlığı a.cfg; yoksa koşulsuz."""
    gen = torch.Generator(device=dev).manual_seed(7)
    vids = []
    model = ev
    if cvecs is not None:
        n = min(n, len(cvecs))
        class _CfgF(nn.Module):
            def __init__(s):
                super().__init__()
                s.m = ev

            def forward(s, x, t, c):
                cond = s.m(x, t, c)
                un = s.m(x, t, torch.zeros_like(c))
                return un + a.cfg * (cond - un)
        model = _CfgF()
    elif n_topics:
        class _Cfg(nn.Module):
            def __init__(s):
                super().__init__()
                s.m = ev

            def forward(s, x, t, c):
                cond = s.m(x, t, c)
                un = s.m(x, t, torch.full_like(c, n_topics))
                return un + a.cfg * (cond - un)
        model = _Cfg()
    for i in range(0, n, chunk):
        k = min(chunk, n - i)
        if cvecs is not None:
            c = cvecs[i:i + k].float()
        else:
            c = (torch.arange(i, i + k, device=dev) % n_topics) if n_topics else torch.full((k,), NULL, device=dev)
        with autocast_ctx(dev.type, "fp16"):
            z = sample_heun(model, (k, *shape), steps=a.sample_steps, cond=c, device=str(dev), generator=gen)
            vids.append(ae.decode(z.float() * sd + mu).float().clamp(-1, 1))
    return torch.cat(vids)


def main(argv=None):
    a = parse_args(argv)
    if a.smoke:
        a.base, a.batch, a.train_min, a.evals, a.sample_steps, a.n_eval = 16, 4, 0.05, 2, 2, 4
    set_seed(0)
    dev = get_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.ae_file) if Path(a.ae_file).is_file() else _find(Path(a.ae_file).name, out)
    if src is None:
        raise SystemExit(f"AE dosyası bulunamadı: {a.ae_file}")
    blob = torch.load(src, map_location="cpu", weights_only=True)
    cfg = blob["cfg"]
    ae = VideoAE(cfg["ch"], cfg["latent"]).to(dev)
    ae.load_state_dict(blob["state"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    mu = blob["mu"].view(1, 1, -1, 1, 1).to(dev)
    sd = blob["sd"].view(1, 1, -1, 1, 1).to(dev)
    train, held = load_real_clips(a.real_dir, cfg["frames"], cfg["size"], dev)
    K, cls_all, topics = 0, None, []
    C_all = C_held = None
    keep_dyn = None
    if a.concept_cond > 0:
        from src.video.labels import concept_matrix, load_names, member_id, topic_table_from_csv
        names = load_names(a.real_dir)
        if len(names) != len(train) + len(held):
            raise SystemExit(f"klip adı sayısı ({len(names)}) klip sayısıyla ({len(train) + len(held)}) eşleşmiyor")
        tab = topic_table_from_csv(a.csv, {member_id(n) for n in names})
        rows, vocab = concept_matrix(names, tab, vocab_size=a.concept_cond, min_clips=a.concept_min, max_df=a.concept_max_df)
        V = len(vocab)
        if V < 8:
            raise SystemExit("kavram sözlüğü çok küçük (altyazı eşleşmesi yok?)")
        M = torch.zeros(len(names), V)
        for i, ws in enumerate(rows):
            if ws:
                M[i, ws] = 1.0
        M = M / M.sum(1, keepdim=True).clamp(min=1).sqrt()   # klip başına birim ölçek
        C_all, C_held = M[:len(train)].to(dev), M[len(train):].to(dev)
        (out / "concepts.json").write_text(json.dumps({"vocab": vocab, "held_concepts": [[vocab[j] for j in ws] for ws in rows[len(train):][:a.n_eval]]}, ensure_ascii=False), encoding="utf-8")
        print(f"kavram koşullu: {V} sözcük, kavramı olan klip {sum(1 for r in rows if r)}/{len(rows)}; örnek {vocab[:15]}", flush=True)
        if a.dynamic_only:
            keep_dyn = torch.tensor([str(tab.get(member_id(n), {}).get("dyn", "0")).strip() in ("1", "1.0", "True", "true") for n in names[:len(train)]], device=dev)
    elif a.topic_cond > 0:
        from src.video.labels import load_names, topic_classes, topic_table_from_csv
        names = load_names(a.real_dir)
        n_total = len(train) + len(held)
        if len(names) != n_total:
            raise SystemExit(f"klip adı sayısı ({len(names)}) klip sayısıyla ({n_total}) eşleşmiyor; yalnızca ufo_* verisiyle kullanılır")
        from src.video.labels import member_id
        tab = topic_table_from_csv(a.csv, {member_id(n) for n in names})
        cls, topics = topic_classes(names[:len(train)], tab, top_k=a.topic_cond, min_clips=a.topic_min)
        K = len(topics)
        if K == 0:
            raise SystemExit("hiç konu seçilemedi (topic-min çok yüksek ya da eşleşme yok)")
        cls_all = torch.tensor([K if c < 0 else c for c in cls], device=dev)   # seçilmeyen konu = koşulsuz sınıf K
        if a.dynamic_only:
            keep_dyn = torch.tensor([str(tab.get(member_id(n), {}).get("dyn", "0")).strip() in ("1", "1.0", "True", "true")
                                     for n in names[:len(train)]], device=dev)
            print(f"hareketli klip: {int(keep_dyn.sum())}/{len(keep_dyn)}", flush=True)
        (out / "topics.json").write_text(json.dumps(topics, ensure_ascii=False), encoding="utf-8")
        print(f"konu koşullu: {K} konu {topics[:10]}, etiketli klip {int((cls_all < K).sum())}/{len(cls_all)}", flush=True)
    z_all = encode_all(ae, train, mu, sd, dev)
    if keep_dyn is not None and int(keep_dyn.sum()) > 100:   # hareketsiz klipler atılır
        z_all = z_all[keep_dyn]
        if K:
            cls_all = cls_all[keep_dyn]
        if C_all is not None:
            C_all = C_all[keep_dyn]
    del train   # uint8 klipler (128px'te ~8 GB) GPU'da kalmasın; eğitim yalnızca gizli kodları kullanır
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shape = tuple(z_all.shape[1:])
    print(f"klipler {len(z_all)}, gizli şekil {shape}, AE: {src}", flush=True)
    with torch.no_grad(), autocast_ctx(dev.type, "fp16"):
        ceiling = ae(held[:8].to(dev)).float().clamp(-1, 1)
    m = {"config": vars(a), "ae": cfg, "real_clips": temporal_stats(held), "ae_ceiling": temporal_stats(ceiling), "curve": []}
    nc = (K + 1) if K else NULL + 1
    model = VideoUNet(base=a.base, attn=a.attn, tconv=a.tconv, io_ch=shape[1], n_classes=nc, feat_dim=C_all.shape[1] if C_all is not None else 0).to(dev)
    ev = VideoUNet(base=a.base, attn=a.attn, tconv=a.tconv, io_ch=shape[1], n_classes=nc, feat_dim=C_all.shape[1] if C_all is not None else 0).to(dev).eval()
    ema = EMA(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    budget = a.train_min * 60
    marks = [budget * (i + 1) / a.evals for i in range(a.evals)]
    step, trained, tick = 0, 0.0, time.time()
    loss = torch.zeros(())
    while marks:
        model.train()
        idx = torch.randint(0, len(z_all), (a.batch,), device=dev)
        x1 = z_all[idx].float()
        x1 = torch.where(torch.rand(a.batch, 1, 1, 1, 1, device=dev) < 0.5, x1.flip(-1), x1)
        t = torch.rand(len(x1), device=dev)
        tv = t.view(-1, 1, 1, 1, 1)
        x0 = torch.randn_like(x1)
        xt = (1 - tv) * x0 + tv * x1
        if C_all is not None:
            d = C_all[idx] * (torch.rand(len(x1), 1, device=dev) >= 0.1)   # %10 sıfır vektör = koşulsuz (CFG)
        elif K:
            d = torch.where(torch.rand(len(x1), device=dev) < 0.1, torch.full_like(idx, K), cls_all[idx])   # %10 koşulsuz (CFG için)
        else:
            d = torch.full((len(x1),), NULL, device=dev)
        progress = min(1.0, (trained + time.time() - tick) / budget)
        if step < 300:
            for pg in opt.param_groups:
                pg["lr"] = a.lr * (step + 1) / 300
        else:
            for pg in opt.param_groups:
                pg["base_lr"] = a.lr
            cosine_warmup_lr(opt, int(progress * 10000), 10000, 0, min_ratio=0.1)
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(dev.type, "fp16"):
            loss = F.mse_loss(model(xt, t, d).float(), x1 - x0)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.decay = min(0.999, (step + 1) / (step + 10))
        ema.update(model)
        step += 1
        if step % 500 == 0:
            print(f"adım {step} kayıp {loss.item():.4f} dk {(trained + time.time() - tick) / 60:.1f}", flush=True)
            if not torch.isfinite(loss):
                raise SystemExit(f"kayip sonlu degil, adim {step}")
        if trained + time.time() - tick >= marks[0]:
            trained += time.time() - tick
            marks.pop(0)
            ema.copy_to(ev)
            vid = generate(ev, ae, a, dev, shape, mu, sd, a.n_eval, n_topics=K, cvecs=C_held)
            r = temporal_stats(vid)
            r.update(step=step, train_minutes=trained / 60, loss=float(loss))
            m["curve"].append(r)
            k = len(m["curve"])
            save_strips(vid, out / f"strips_eval{k}.png")
            save_gif(vid, out / f"samples_eval{k}.gif")
            (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
            print("DEĞERLENDİRME", r, flush=True)
            tick = time.time()
    m["summary"] = m["curve"][-1]
    save_strips(held[:8], out / "strips_real.png")
    save_strips(ceiling[:8], out / "strips_ae_ceiling.png")
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
