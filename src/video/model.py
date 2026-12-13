"""Uzay-zaman U-Net: kare başına paylaşılan 2B U-Net (TinyUNet) + zamansal katmanlar.

Kareler batch boyutuna katlanır (B*T); 2B U-Net her kareyi işler. Zamansal katmanlar, U-Net bloklarının çıkışına
forward kancası (hook) ile eklenir ve her uzamsal konum için kareler arasında çalışır:
  - dikkat (attn): kareler arası öz-dikkat, "mid" (yalnız darboğaz) ya da "all" (tüm çözünürlük seviyeleri);
  - evrişim (tconv): 3 karelik zamansal evrişim, hareketi komşu karelerden okur.
Zamansal çıkış projeksiyonları sıfırla başlar: başlangıçta model kare başına bağımsız bir görüntü modelidir
(görüntü ağırlıklarıyla başlatmak ve görüntü+video birlikte eğitmek mümkün), eğitimle zamansal bağ öğrenilir.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.diffusion.model import TinyUNet

NULL = 10  # koşulsuz sınıf (CFG)


class TemporalAttn(nn.Module):
    def __init__(self, ch, t_max=64, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(ch)
        self.qkv = nn.Linear(ch, ch * 3)
        self.proj = nn.Linear(ch, ch)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.pos = nn.Parameter(torch.zeros(1, t_max, ch))

    def forward(self, h, B, T):
        BT, C, H, W = h.shape
        x = h.view(B, T, C, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        y = self.norm(x) + self.pos[:, :T]
        q, k, v = self.qkv(y).view(B * H * W, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B * H * W, T, C)
        x = x + self.proj(a)
        return x.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).reshape(BT, C, H, W)


class TemporalConv(nn.Module):
    """Kareler arası 3 tepeli evrişim (kanal başına), artık bağlantılı, sıfırla başlar."""

    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8 if ch % 8 == 0 else 1, ch)
        self.conv = nn.Conv3d(ch, ch, (3, 3, 3), padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, h, B, T):
        BT, C, H, W = h.shape
        x = F.silu(self.norm(h)).view(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        x = self.conv(x).permute(0, 2, 1, 3, 4).reshape(BT, C, H, W)
        return h + x


class TemporalStage(nn.Module):
    def __init__(self, ch, attn, tconv):
        super().__init__()
        self.attn = TemporalAttn(ch, heads=4 if ch % 4 == 0 else 1) if attn else None
        self.tconv = TemporalConv(ch) if tconv else None

    def forward(self, h, B, T):
        if self.attn is not None:
            h = self.attn(h, B, T)
        if self.tconv is not None:
            h = self.tconv(h, B, T)
        return h


class VideoUNet(nn.Module):
    """attn: "mid" | "all" | "none";  tconv: True ise aynı noktalara zamansal evrişim de eklenir."""

    def __init__(self, base=48, mults=(1, 2, 4), n_classes=NULL + 1, attn="mid", tconv=False, layers=2, io_ch=3, feat_dim=0):
        super().__init__()
        assert attn in ("mid", "all", "none")
        self.spatial = TinyUNet(base=base, mults=mults, n_classes=n_classes, io_ch=io_ch, feat_dim=feat_dim)
        self._bt = (1, 1)
        self.temporal = nn.ModuleList()
        chans = [base] + [base * m for m in mults]
        points = [(self.spatial.mid_attn, chans[-1])]
        if attn == "all" or (attn == "none" and tconv):
            points += [(blk, base * m) for blk, m in zip(self.spatial.down_blocks, mults)]
            points += [(blk, chans[i]) for blk, i in zip(self.spatial.up_blocks, reversed(range(len(mults))))]
        for module, ch in points:
            stage = TemporalStage(ch, attn != "none", tconv)
            self.temporal.append(stage)
            module.register_forward_hook(lambda mod, inp, out, s=stage: s(out, *self._bt))
        if attn == "mid" and layers > 1:   # eski sürümle uyum: darboğazda ikinci dikkat katmanı
            extra = TemporalStage(chans[-1], True, False)
            self.temporal.append(extra)
            self.spatial.mid_attn.register_forward_hook(lambda mod, inp, out, s=extra: s(out, *self._bt))

    def forward(self, x, t, cond=None):
        """x (B, T, 3, H, W), t (B,), cond (B,) -> hız tahmini (B, T, 3, H, W)."""
        B, T = x.shape[:2]
        self._bt = (B, T)
        if t.dim() == 0:
            t = t.expand(B)
        c = None if cond is None else cond.repeat_interleave(T, dim=0)   # (B,) sınıf ya da (B,F) öznitelik koşulu
        out = self.spatial(x.flatten(0, 1), t.repeat_interleave(T), c)
        return out.view(B, T, *out.shape[1:])


class VideoCFG(nn.Module):
    """Sınıf koşulsuz karışımıyla yönlendirme (classifier-free guidance), video için."""

    def __init__(self, model, w):
        super().__init__()
        self.model, self.w = model, w

    def forward(self, x, t, c):
        # Run conditional and unconditional passes separately to avoid duplicating tensors and blowing up memory.
        cond = self.model(x, t, c)
        uncond = self.model(x, t, torch.full_like(c, NULL))
        return uncond + self.w * (cond - uncond)


def load_body(net, blob, prefix="spatial."):
    """Görüntü modelinin (TinyUNet) ağırlıklarını VideoUNet'in kare-başı gövdesine yükler.

    blob: durum sözlüğü. "spatial." önekli (video ckpt) ya da öneksiz (düz TinyUNet) anahtarlar kabul edilir.
    Yalnız adı VE şekli uyan ağırlıklar yüklenir; (yüklenen, toplam gövde parametresi sayısı) döner.
    Zamansal katmanlar dokunulmadan, yani sıfır başlatılı kalır.
    """
    own = net.spatial.state_dict()
    src = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in blob.items() if not k.startswith("temporal.")}
    ok = {k: v.to(own[k].dtype) for k, v in src.items() if k in own and own[k].shape == v.shape}
    net.spatial.load_state_dict(ok, strict=False)
    return len(ok), len(own)
