import torch
from torch.utils.data import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets

from src.data import get_transforms
from src.models import Generator


def _to_rgb_01(imgs: torch.Tensor) -> torch.Tensor:
    """Convert [-1, 1] 1-channel tensors to [0, 1] 3-channel tensors for InceptionV3."""
    imgs_01 = ((imgs + 1.0) / 2.0).clamp(0.0, 1.0)
    if imgs_01.size(1) == 1:
        imgs_01 = imgs_01.repeat(1, 3, 1, 1)
    return imgs_01


class FIDCalculator:
    """Caches real Fashion-MNIST test-set Inception features and scores GAN checkpoints."""

    def __init__(
        self,
        device: torch.device,
        image_size: int = 32,
        data_dir: str = "data",
        batch_size: int = 64,
    ) -> None:
        self.device = device
        self.fid = FrechetInceptionDistance(
            feature=2048,
            reset_real_features=False,
            normalize=True,
        ).to(device)

        test_ds = datasets.FashionMNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=get_transforms(image_size=image_size),
        )
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        with torch.no_grad():
            for imgs, _ in test_loader:
                self.fid.update(_to_rgb_01(imgs.to(device, non_blocking=True)), real=True)

        print("Real Fashion-MNIST Inception features cached.", flush=True)

    @torch.no_grad()
    def compute(
        self,
        net_g: Generator,
        latent_dim: int,
        n_samples: int = 5000,
        batch_size: int = 64,
        seed: int = 0,
    ) -> float:
        net_g.eval()
        self.fid.reset()  # Only clears fake features because reset_real_features=False
        rng = torch.Generator(device=self.device).manual_seed(seed)

        remaining = n_samples
        while remaining > 0:
            bsz = min(batch_size, remaining)
            z = torch.randn(bsz, latent_dim, 1, 1, generator=rng, device=self.device)
            fake = net_g(z)
            self.fid.update(_to_rgb_01(fake), real=False)
            remaining -= bsz

        return float(self.fid.compute().item())
