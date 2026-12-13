"""Video otokodlayıcı (3B AE): (B,T,3,H,W) -> gizli kod (B,T/2,C,H/4,W/4) -> yeniden kurma.

Uzayda 4x, zamanda 2x sıkıştırır. 64x64x16 kare (196 bin değer) -> 16x16x8 kare x 8 kanal (16 bin değer), ~12x.
Gizli uzayda difüzyon eğitmek pikselde eğitmekten ucuzdur ve bulanıklığın ana sebebi olan düşük kapasiteyi azaltır.
Kayıp: L1 + gradyan (keskinlik) + zamansal fark (hareket) kayıpları; GAN yok (ilk sürüm).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Res3d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv3d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv3d(ch, ch, 3, padding=1)

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        return x + self.c2(F.silu(self.n2(h)))


class VideoAE(nn.Module):
    def __init__(self, ch=48, latent=8):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(
            nn.Conv3d(3, ch, 3, padding=1), Res3d(ch),
            nn.Conv3d(ch, ch * 2, (4, 4, 4), stride=(2, 2, 2), padding=1), Res3d(ch * 2),     # zaman 2x, uzay 2x
            nn.Conv3d(ch * 2, ch * 4, (3, 4, 4), stride=(1, 2, 2), padding=1), Res3d(ch * 4),   # uzay 2x
            nn.GroupNorm(8, ch * 4), nn.SiLU(), nn.Conv3d(ch * 4, latent, 3, padding=1))
        self.dec = nn.Sequential(
            nn.Conv3d(latent, ch * 4, 3, padding=1), Res3d(ch * 4),
            nn.ConvTranspose3d(ch * 4, ch * 2, (3, 4, 4), stride=(1, 2, 2), padding=1), Res3d(ch * 2),
            nn.ConvTranspose3d(ch * 2, ch, (4, 4, 4), stride=(2, 2, 2), padding=1), Res3d(ch),
            nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv3d(ch, 3, 3, padding=1))

    def encode(self, x):          # (B,T,3,H,W) -> (B,T/2,C,H/4,W/4)
        return self.enc(x.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4)

    def decode(self, z):          # (B,T/2,C,h,w) -> (B,T,3,4h,4w)
        return self.dec(z.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4)

    def forward(self, x):
        return self.decode(self.encode(x))


def ae_loss(x, xr):
    """(toplam, ayrıntı): L1 + 0.5*gradyan L1 + zamansal fark L1."""
    l1 = F.l1_loss(xr, x)
    gx = F.l1_loss(xr[..., 1:] - xr[..., :-1], x[..., 1:] - x[..., :-1])
    gy = F.l1_loss(xr[..., 1:, :] - xr[..., :-1, :], x[..., 1:, :] - x[..., :-1, :])
    gt = F.l1_loss(xr[:, 1:] - xr[:, :-1], x[:, 1:] - x[:, :-1])
    return l1 + 0.5 * (gx + gy) + gt, {"l1": float(l1), "grad": float(gx + gy) / 2, "temporal": float(gt)}


def psnr(x, xr):
    """[-1,1] aralığındaki videolar için ortalama PSNR (dB)."""
    mse = ((x.float() - xr.float().clamp(-1, 1)) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return float((10 * torch.log10(4.0 / mse)).mean())
