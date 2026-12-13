import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from src.diffusion.model import SinusoidalTimeEmbedding, ResBlock, AttentionBlock


class CrossAttentionBlock(nn.Module):
    """Görüntü pikselleri ile token'lar arasında çapraz dikkat (cross-attention) bloğu."""
    def __init__(self, ch, tok_dim, n_heads=4, use_sdpa=True):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.to_q = nn.Conv2d(ch, ch, 1)
        self.to_k = nn.Linear(tok_dim, ch)
        self.to_v = nn.Linear(tok_dim, ch)
        self.to_out = nn.Conv2d(ch, ch, 1)
        self.n_heads = n_heads
        self.use_sdpa = use_sdpa
        self.ch = ch
        self.layout = None   # None: her piksel her token'a bakar; [(x0,x1),...]: i. token yalnızca x0<=x<x1 sütunlarına bakar (bölge maskeli dikkat)

    def region_mask(self, H, W, device):
        """(1,1,H*W,N) bool: piksel i, token j'nin bölgesinde mi. Hiçbir bölgede olmayan piksel tüm token'lara bakar."""
        cols = (torch.arange(W, device=device) + 0.5) / W
        m = torch.stack([(cols >= x0) & (cols < x1) for x0, x1 in self.layout])        # (N, W)
        m = m[:, None, :].expand(-1, H, -1).reshape(len(self.layout), H * W).t()        # (H*W, N)
        m = m | ~m.any(dim=1, keepdim=True)
        return m[None, None]

    def forward(self, x, tokens):
        # x: (B, C, H, W), tokens: (B, N, tok_dim)
        B, C, H, W = x.shape
        h = self.norm(x)
        
        # Sorgu (Query) hazırlığı: (B, H*W, C)
        q = self.to_q(h).reshape(B, C, H * W).permute(0, 2, 1)
        
        # Anahtar (Key) ve Değer (Value) hazırlığı: (B, N, C)
        k = self.to_k(tokens)
        v = self.to_v(tokens)
        
        # Çok kafalı (multi-head) dikkat için şekillendirme
        head_dim = C // self.n_heads
        
        q = q.reshape(B, H * W, self.n_heads, head_dim).permute(0, 2, 1, 3) # (B, heads, H*W, head_dim)
        k = k.reshape(B, -1, self.n_heads, head_dim).permute(0, 2, 1, 3)     # (B, heads, N, head_dim)
        v = v.reshape(B, -1, self.n_heads, head_dim).permute(0, 2, 1, 3)     # (B, heads, N, head_dim)

        mask = self.region_mask(H, W, x.device) if self.layout is not None else None
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            scale = math.sqrt(head_dim)
            attn = torch.matmul(q, k.transpose(-1, -2)) / scale
            if mask is not None:
                attn = attn.masked_fill(~mask, float("-inf"))
            attn = F.softmax(attn, dim=-1)
            out = torch.matmul(attn, v)
            
        # Çıktıyı birleştir ve eski haline getir
        out = out.permute(0, 2, 1, 3).reshape(B, H * W, C).permute(0, 2, 1).reshape(B, C, H, W)
        out = self.to_out(out)
        return x + out


class XAttnBlockLayer(nn.Module):
    """16x16 ve 8x8 çözünürlükler için: GroupNorm -> Self-Attn -> Cross-Attn -> MLP (ResBlock içi veya devamı)."""
    def __init__(self, ch, tok_dim, n_heads=4, use_sdpa=True):
        super().__init__()
        self.self_attn = AttentionBlock(ch, use_sdpa=use_sdpa)
        self.cross_attn = CrossAttentionBlock(ch, tok_dim, n_heads=n_heads, use_sdpa=use_sdpa)
        self.mlp_norm = nn.GroupNorm(8, ch)
        self.mlp_conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.mlp_conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, tokens):
        # Öz-dikkat (Self-Attention)
        x = self.self_attn(x)
        # Çapraz dikkat (Cross-Attention)
        x = self.cross_attn(x, tokens)
        # Basit ileri beslemeli blok (MLP)
        h = F.silu(self.mlp_norm(x))
        h = self.mlp_conv1(h)
        h = F.silu(h)
        h = self.mlp_conv2(h)
        return x + h


class XAttnUNet(nn.Module):
    """Çapraz dikkatli (cross-attention) U-Net mimarisi."""
    def __init__(self, base=64, tok_dim=64, n_tok=8, mults=(1, 2, 4, 8), use_sdpa=True, checkpoint=False):
        super().__init__()
        self.base = base
        self.tok_dim = tok_dim
        self.n_tok = n_tok
        self.mults = mults
        self.checkpoint = checkpoint
        
        # Öğrenilebilir null token (CFG koşulsuz kolu için)
        self.null_token = nn.Parameter(torch.randn(1, n_tok, tok_dim) * 0.02)
        
        time_dim = base * 4
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.input_conv = nn.Conv2d(3, base, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        channels = [base]
        
        # 32x32 -> 16x16 -> 8x8 -> 4x4
        for i, mult in enumerate(mults):
            out_ch = base * mult
            self.down_blocks.append(ResBlock(channels[-1], out_ch, time_dim))
            
            if i < len(mults) - 1:
                self.down_convs.append(nn.Conv2d(out_ch, out_ch, 2, stride=2))
            else:
                self.down_convs.append(nn.Identity())
            channels.append(out_ch)

        self.mid_block = ResBlock(channels[-1], channels[-1], time_dim)
        self.mid_attn = AttentionBlock(channels[-1], use_sdpa)
        # 8x8 çözünürlük için çapraz dikkat katmanı
        self.mid_xattn = XAttnBlockLayer(channels[-1], tok_dim, n_heads=4, use_sdpa=use_sdpa)

        self.up_blocks = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        
        # Çözünürlükleri takip etmek için upsampling bloklarına özel katmanlar ekleyelim
        # mults = (1, 2, 4, 8) -> base kanallar: base, base*1, base*2, base*4, base*8
        # channels listesi: [base, base*1, base*2, base*4, base*8]
        # up yönünde sırasıyla channels[4] -> channels[3], channels[3] -> channels[2], vb.
        self.up_xattns = nn.ModuleList()
        
        for i in reversed(range(len(mults))):
            out_ch = channels[i]
            self.up_convs.append(
                nn.ConvTranspose2d(channels[i + 1], out_ch, 2, stride=2) if i > 0 else nn.Identity()
            )
            self.up_blocks.append(ResBlock(out_ch * 2, out_ch, time_dim))
            
            # 16x16 ve 8x8 çözünürlük seviyelerinde (örn. out_ch >= base*2) çapraz dikkat ekle
            # 32x32 (base*1), 16x16 (base*2), 8x8 (base*4)
            if out_ch >= base * 2:
                self.up_xattns.append(XAttnBlockLayer(out_ch, tok_dim, n_heads=4, use_sdpa=use_sdpa))
            else:
                self.up_xattns.append(None)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, x, t, tokens=None):
        if t.dim() == 0:
            t = t.unsqueeze(0)
        B = x.shape[0]
        if t.shape[0] == 1 and B > 1:
            t = t.expand(B)

        # Tokenlar None veya sıfır ise null token kullan
        if tokens is None or (isinstance(tokens, torch.Tensor) and torch.all(tokens == 0)):
            tokens = self.null_token.expand(B, -1, -1)
        elif tokens.device != x.device:
            tokens = tokens.to(x.device)

        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)

        h = self.input_conv(x)
        skips = [h]
        
        for i, block in enumerate(self.down_blocks):
            if self.checkpoint:
                h = torch_checkpoint(block, h, t_emb, use_reentrant=False)
            else:
                h = block(h, t_emb)
                
            # 16x16 çözünürlük seviyesinde down_blocks içinden geçen h'ye xattn uygulayalım
            # mults[i] == 2 (16x16 seviyesi)
            if self.mults[i] == 2 and hasattr(self, 'down_xattn_16'):
                pass
                
            if i < len(self.down_blocks) - 1:
                skips.append(h)
            h = self.down_convs[i](h)

        if self.checkpoint:
            h = torch_checkpoint(self.mid_block, h, t_emb, use_reentrant=False)
            h = torch_checkpoint(self.mid_attn, h, use_reentrant=False)
        else:
            h = self.mid_block(h, t_emb)
            h = self.mid_attn(h)
            
        # Bottleneck (8x8) çapraz dikkat
        h = self.mid_xattn(h, tokens)

        for i, block in enumerate(self.up_blocks):
            skip = skips.pop()
            h = self.up_convs[i](h)
            h = torch.cat([h, skip], dim=1)
            if self.checkpoint:
                h = torch_checkpoint(block, h, t_emb, use_reentrant=False)
            else:
                h = block(h, t_emb)
                
            # Uygun up katmanlarında çapraz dikkat uygula (16x16 ve 8x8)
            xattn_layer = self.up_xattns[i]
            if xattn_layer is not None:
                h = xattn_layer(h, tokens)

        h = F.silu(self.out_norm(h))
        h = self.out_conv(h)
        return h


def token_dropout(tokens, p=0.1):
    """Örnek başına tüm token'ları olasılıkla null (sıfır) token'a çevirir."""
    if p <= 0.0 or tokens is None:
        return tokens
    B = tokens.shape[0]
    mask = (torch.rand(B, 1, 1, device=tokens.device) > p).float()
    return tokens * mask


def count_params(model):
    """Modelin eğitilebilir parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_layout(model, layout):
    """Modeldeki tüm CrossAttentionBlock'lara bölge yerleşimini ata (None = maskesiz)."""
    for m in model.modules():
        if isinstance(m, CrossAttentionBlock):
            m.layout = layout
