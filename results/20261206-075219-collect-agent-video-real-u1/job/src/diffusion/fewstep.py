import torch
from torch import Tensor
from .flow import sample_euler

def reflow_pairs(
    teacher,
    n: int,
    shape: tuple,
    steps: int,
    device: str,
    cond=None,
) -> tuple:
    """Öğretmen örnekleyici ile (x0 gürültü, x1 örnek) çiftleri oluşturur.

    Args:
        teacher: ``__call__(x, t, cond)`` imzasına sahip bir model.
        n: Örnek sayısı.
        shape: Tek örnek şekli ``(C, H, W)``.
        steps: Euler adım sayısı (sample_euler içinde kullanılmaz).
        device: Çalışma cihazı.
        cond: Koşul tensörü (isteğe bağlı).
    Returns:
        Tuple ``(x0, x1)``; ``x0`` rastgele gürültü, ``x1`` öğretmen tarafından
        örneklenmiş tensör.
    """
    x0 = torch.randn(n, *shape, device=device)
    x1 = sample_euler(
        teacher, (n, *shape), steps=steps, cond=cond, device=device
    )
    return x0, x1


def reflow_loss(
    student,
    x0: Tensor,
    x1: Tensor,
    cond=None,
) -> Tensor:
    """Yeniden akış kaybını hesaplar. Hedef ``x1 - x0``'dır.

    Args:
        student: Model, ``__call__(xt, t, cond)`` imzasına sahip.
        x0: Başlangıç gürültüsü.
        x1: Hedef örnek.
        cond: Koşul tensörü (isteğe bağlı).
    Returns:
        Skaler MSE kaybı.
    """
    n = x0.size(0)
    t = torch.rand(n, device=x0.device)
    # t'yi (B, 1, 1, ...) şekline getirerek broadcast yap
    t_shape = (-1,) + (1,) * (x0.dim() - 1)
    t_reshaped = t.reshape(*t_shape)
    xt = (1 - t_reshaped) * x0 + t_reshaped * x1
    v_pred = student(xt, t, cond)
    v_target = x1 - x0
    return torch.mean((v_pred - v_target) ** 2)


def consistency_distill_loss(
    student,
    ema_student,
    teacher,
    x1: Tensor,
    cond=None,
    steps: int = 8,
) -> Tensor:
    """Tutarlılık damıtma kaybını hesaplar.

    Öğrenci ve EMA öğrenci arasındaki farkı minimize eder.
    ``x_s`` öğretmenin bir adımda ürettiği örnekle elde edilir.
    """
    n = x1.size(0)
    with torch.no_grad():
        x_s = sample_euler(
            teacher, (n, *x1.shape[1:]), steps=steps, cond=cond, device=x1.device
        )
    t = torch.rand(n, device=x1.device)
    t_shape = (-1,) + (1,) * (x1.dim() - 1)
    t_reshaped = t.reshape(*t_shape)
    xt = (1 - t_reshaped) * x1 + t_reshaped * x_s
    v_student = student(xt, t, cond)
    with torch.no_grad():
        v_ema = ema_student(xt, t, cond)
    return torch.mean((v_student - v_ema) ** 2)
