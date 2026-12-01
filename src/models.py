import torch
import torch.nn as nn


def weights_init(m: nn.Module) -> None:
    """Standard DCGAN weight initialization (Radford et al., 2015)."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """DCGAN Generator: (B, latent_dim, 1, 1) -> (B, 1, 32, 32) in [-1, 1]."""

    def __init__(self, latent_dim: int = 100, ngf: int = 64, channels: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # (latent_dim, 1, 1) -> (ngf*4, 4, 4)
            nn.ConvTranspose2d(latent_dim, ngf * 4, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # (ngf*4, 4, 4) -> (ngf*2, 8, 8)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # (ngf*2, 8, 8) -> (ngf, 16, 16)
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # (ngf, 16, 16) -> (channels, 32, 32)
            nn.ConvTranspose2d(ngf, channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.unsqueeze(-1).unsqueeze(-1)
        return self.net(z)


class Discriminator(nn.Module):
    """DCGAN Discriminator: (B, 1, 32, 32) -> (B,) raw logits."""

    def __init__(self, ndf: int = 64, channels: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            # (channels, 32, 32) -> (ndf, 16, 16)
            nn.Conv2d(channels, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf, 16, 16) -> (ndf*2, 8, 8)
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*2, 8, 8) -> (ndf*4, 4, 4)
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*4, 4, 4) -> (1, 1, 1)
            nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1)
