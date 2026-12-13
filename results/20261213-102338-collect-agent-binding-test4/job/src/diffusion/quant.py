import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# Quantizasyon sınıfları -----------------------------------------------------

class _BaseQuantModule(nn.Module):
    """Ortak nicemleme mantığını tutan temel sınıf.
    """

    def __init__(self, bits: int, per_channel: bool):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self._quant_bits = bits
        self._per_channel = per_channel
        # scale ve quantized weight buffer'ları alt sınıflarda tanımlanır.

    def _dequant_weight(self) -> torch.Tensor:
        """int8 weight'ı float32'a geri dönüştürür.
        """
        # weight_int: int8, weight_scale: float32 (broadcastable)
        return self.weight_int.float() * self.weight_scale


class QuantLinear(_BaseQuantModule):
    """Linear katmanının nicemlenmiş versiyonu.
    """

    def __init__(self, linear: nn.Linear, bits: int, per_channel: bool):
        super().__init__(bits, per_channel)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        # bias'ı parametre olarak kaydet
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.data.clone())
        else:
            self.bias = None
        
        # ağırlıkları nicemle
        w = linear.weight.data
        if per_channel:
            # out_features bazında kanal başına
            max_abs = w.abs().max(dim=1, keepdim=True)[0]
        else:
            max_abs = w.abs().max()
        
        # sıfır ağırlık durumunda bölme hatasını önlemek için 1 ekliyoruz
        max_abs = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs)
        scale = max_abs / (2 ** (bits - 1) - 1)
        
        q = torch.clamp((w / scale).round(), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1).to(torch.int8)
        
        # buffer'ları kaydet
        self.register_buffer("weight_int", q)
        self.register_buffer("weight_scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequant_weight()
        return F.linear(x, w, self.bias)


class QuantConv2d(_BaseQuantModule):
    """Conv2d katmanının nicemlenmiş versiyonu.
    """

    def __init__(self, conv: nn.Conv2d, bits: int, per_channel: bool):
        super().__init__(bits, per_channel)
        # temel konfigürasyonları kopyala
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        
        # bias'ı parametre olarak kaydet
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.data.clone())
        else:
            self.bias = None

        # ağırlıkları nicemle
        w = conv.weight.data
        if per_channel:
            # out_channels bazında
            max_abs = w.abs().reshape(w.size(0), -1).max(dim=1)[0].reshape(-1, 1, 1, 1)
        else:
            max_abs = w.abs().max()
        
        max_abs = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs)
        scale = max_abs / (2 ** (bits - 1) - 1)
        
        q = torch.clamp((w / scale).round(), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1).to(torch.int8)
        
        self.register_buffer("weight_int", q)
        self.register_buffer("weight_scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequant_weight()
        return F.conv2d(
            x,
            w,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

# --------------------------------------------------------------------------

def quantize_weights(
    model: nn.Module,
    bits: int = 8,
    per_channel: bool = True,
    skip: tuple = ("time", "emb"),
) -> nn.Module:
    """Modeldeki Linear ve Conv2d katmanlarını nicemler.

    Args:
        model: Nicemlenecek model.
        bits: 8 ya da 4.
        per_channel: Kanal bazlı ölçekleme.
        skip: Katman isimlerinde bu alt‑stringlerden biri bulunursa atla.
    Returns:
        Nicemlenmiş bir model (kopya).
    """
    model = copy.deepcopy(model)

    def _replace(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if any(s in full_name for s in skip):
                continue
            if isinstance(child, nn.Linear):
                setattr(module, name, QuantLinear(child, bits, per_channel))
            elif isinstance(child, nn.Conv2d):
                setattr(module, name, QuantConv2d(child, bits, per_channel))
            else:
                _replace(child, full_name)

    _replace(model)
    return model


def model_bytes(model: nn.Module) -> int:
    """Modelin toplam bellek tüketimini bayt cinsinden döndürür.
    Nicemlenmiş ağırlıklar için gerçek bit sayısı (4 veya 8) dikkate alınır.
    """
    total_bytes = 0
    
    # float32 parametreler ve buffer'lar
    for p in model.parameters():
        if p.dtype == torch.float32:
            total_bytes += p.numel() * 4
        else:
            # int8 parametreler (genelde olmayacak) – 1 byte
            total_bytes += p.numel()
    
    # buffer'lar (weight_int, weight_scale, vs.)
    for name, buf in model.named_buffers():
        if "weight_int" in name:
            # ilgili modülü bul ve bit sayısını al
            module_name = name.rsplit(".", 1)[0]
            module = dict(model.named_modules())[module_name]
            bits = getattr(module, "_quant_bits", 8)
            total_bytes += buf.numel() * (bits // 8)
        else:
            # float32 buffer (scale vb.)
            total_bytes += buf.numel() * 4
    
    return total_bytes


def max_error(fp_model: nn.Module, q_model: nn.Module, x: torch.Tensor, t: torch.Tensor) -> float:
    """İki modelin çıktıları arasındaki maksimum göreli hatayı hesaplar.
    """
    fp_model.eval()
    q_model.eval()
    with torch.no_grad():
        fp_out = fp_model(x, t)
        q_out = q_model(x, t)
    diff = (fp_out - q_out).abs().max().item()
    denom = fp_out.abs().max().item()
    if denom == 0:
        return float(diff)
    return diff / (denom + 1e-12)
