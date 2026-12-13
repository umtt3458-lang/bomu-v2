import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        if t.dim() == 0:
            t = t.unsqueeze(0)
        half_dim = self.dim // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=t.device) / max(half_dim - 1, 1)
        emb = torch.exp(exponent)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        t = self.time_mlp(t_emb)
        h = h + t[:, :, None, None]
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, ch, use_sdpa=True):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.to_qkv = nn.Conv2d(ch, ch * 3, 1)
        self.to_out = nn.Conv2d(ch, ch, 1)
        self.use_sdpa = use_sdpa

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.to_qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(B, C, H * W).permute(0, 2, 1)
        k = k.reshape(B, C, H * W).permute(0, 2, 1)
        v = v.reshape(B, C, H * W).permute(0, 2, 1)

        if self.use_sdpa:
            h = F.scaled_dot_product_attention(q, k, v)
        else:
            scale = math.sqrt(C)
            attn = torch.bmm(q, k.transpose(1, 2)) / scale
            attn = F.softmax(attn, dim=-1)
            h = torch.bmm(attn, v)

        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        h = self.to_out(h)
        return x + h


class TinyUNet(nn.Module):
    """Küçük, VRAM dostu U-Net. Few-step + düşük base için optimize."""

    def __init__(self, base=32, mults=(1, 2, 4), n_classes=0, attn_res=8,
                 use_sdpa=True, checkpoint=False, feat_dim=0, io_ch=3):
        super().__init__()
        self.base = base
        self.mults = mults
        self.n_classes = n_classes
        self.attn_res = attn_res
        self.checkpoint = checkpoint

        time_dim = base * 4
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        if n_classes > 0:
            self.class_embed = nn.Embedding(n_classes, time_dim)
        else:
            self.class_embed = None

        self.feat_dim = feat_dim
        self.feat_proj = (nn.Sequential(
            nn.Linear(feat_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        ) if feat_dim > 0 else None)

        self.input_conv = nn.Conv2d(io_ch, base, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        channels = [base]
        for i, mult in enumerate(mults):
            out_ch = base * mult
            self.down_blocks.append(ResBlock(channels[-1], out_ch, time_dim))
            if i < len(mults) - 1:
                self.down_convs.append(nn.Conv2d(out_ch, out_ch, 2, stride=2))
            else:
                self.down_convs.append(nn.Identity())
            channels.append(out_ch)

        self.mid_block = ResBlock(channels[-1], channels[-1], time_dim)
        # Her zaman bottleneck'te attention koy (kalite için kritik)
        self.mid_attn = AttentionBlock(channels[-1], use_sdpa)

        self.up_blocks = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for i in reversed(range(len(mults))):
            out_ch = channels[i]
            self.up_convs.append(
                nn.ConvTranspose2d(channels[i + 1], out_ch, 2, stride=2) if i > 0 else nn.Identity()
            )
            self.up_blocks.append(ResBlock(out_ch * 2, out_ch, time_dim))

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, io_ch, 3, padding=1)

    def forward(self, x, t, cond=None):
        if t.dim() == 0:
            t = t.unsqueeze(0)
        B = x.shape[0]
        if t.shape[0] == 1 and B > 1:
            t = t.expand(B)

        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)

        if self.feat_proj is not None and cond is not None and cond.is_floating_point():
            t_emb = t_emb + self.feat_proj(cond.to(t_emb.dtype))
        elif self.class_embed is not None and cond is not None:
            t_emb = t_emb + self.class_embed(cond)

        h = self.input_conv(x)
        skips = [h]
        for i, block in enumerate(self.down_blocks):
            if self.checkpoint:
                h = torch_checkpoint(block, h, t_emb, use_reentrant=False)
            else:
                h = block(h, t_emb)
            if i < len(self.down_blocks) - 1:
                skips.append(h)
            h = self.down_convs[i](h)

        if self.checkpoint:
            h = torch_checkpoint(self.mid_block, h, t_emb, use_reentrant=False)
            h = torch_checkpoint(self.mid_attn, h, use_reentrant=False)
        else:
            h = self.mid_block(h, t_emb)
            h = self.mid_attn(h)

        for i, block in enumerate(self.up_blocks):
            skip = skips.pop()
            h = self.up_convs[i](h)
            h = torch.cat([h, skip], dim=1)
            if self.checkpoint:
                h = torch_checkpoint(block, h, t_emb, use_reentrant=False)
            else:
                h = block(h, t_emb)

        h = F.silu(self.out_norm(h))
        h = self.out_conv(h)
        return h


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
