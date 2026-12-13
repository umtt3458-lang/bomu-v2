import torch
import contextlib
from typing import Any


def autocast_ctx(device: str, dtype: str = "bf16") -> Any:
    """Return a context manager for automatic mixed precision.

    Parameters
    ----------
    device: str
        Target device name, e.g., ``"cpu"`` or ``"cuda"``.
    dtype: str, optional
        Desired dtype for CUDA autocasting. Supported values are ``"bf16"`` and ``"fp16"``.
        If ``"bf16"`` is requested but not supported, it falls back to ``"fp16"``.

    Returns
    -------
    context manager
        ``torch.autocast`` on CUDA, ``nullcontext`` on CPU.
    """
    if str(device).lower().startswith("cuda") and torch.cuda.is_available():
        # Determine which dtype to use.
        if dtype == "bf16" and torch.cuda.is_bf16_supported():
            chosen_dtype = torch.bfloat16
        else:
            # Fallback to fp16 for any other case.
            chosen_dtype = torch.float16
        return torch.autocast(device_type="cuda", dtype=chosen_dtype)
    # CPU veya CUDA bulunmuyorsa, hiçbir şey yapmaz.
    return contextlib.nullcontext()


class EMA:
    """Exponential Moving Average helper for model parameters and buffers.

    The class keeps a shadow copy of all parameters and buffers of a model.
    ``update`` blends the current model state into the shadow copy using the
    provided decay factor. ``copy_to`` copies the shadow values back to a target
    model.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        # Shadow copies are stored as a dict {name: tensor.clone().detach()}
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            self.shadow[name] = param.detach().clone()
        for name, buf in model.named_buffers():
            self.shadow[name] = buf.detach().clone()

    def update(self, model: torch.nn.Module) -> None:
        """Update the EMA shadow parameters with the current model.

        For each parameter/buffer ``p`` and its shadow ``s`` the update rule is:
        ``s = decay * s + (1 - decay) * p``.
        """
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
        for name, buf in model.named_buffers():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(buf.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: torch.nn.Module) -> None:
        """Copy the EMA shadow values back to ``model``.

        This overwrites the model's parameters and buffers in-place.
        """
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])
        for name, buf in model.named_buffers():
            if name in self.shadow:
                buf.data.copy_(self.shadow[name])


def peak_memory_mb(device: str) -> float:
    """Return the peak memory allocated on the given device in megabytes.

    For CUDA devices, ``torch.cuda.max_memory_allocated`` is used. For CPU the
    function returns ``0.0`` because there is no reliable way to query peak RAM
    usage from PyTorch.
    """
    if str(device).lower().startswith("cuda") and torch.cuda.is_available():
        # ``max_memory_allocated`` returns bytes.
        bytes_used = torch.cuda.max_memory_allocated()
        return bytes_used / (1024.0 ** 2)
    return 0.0


def enable_channels_last(model: torch.nn.Module) -> torch.nn.Module:
    """Convert a model to use the *channels_last* memory format.

    The conversion is performed in-place and the same model instance is
    returned for convenience. This is safe for ``nn.Conv2d`` layers and does not
    alter the functional behavior of the network.
    """
    return model.to(memory_format=torch.channels_last)
