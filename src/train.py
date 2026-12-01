import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torchvision.utils import save_image

from src.data import get_dataloaders
from src.models import Discriminator, Generator, weights_init


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(
    subset_size: int,
    seed: int,
    cfg: dict,
    epochs_override: int | None = None,
    checkpoint_every_override: int | None = None,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_cfg = cfg["training"]
    epochs = epochs_override if epochs_override is not None else t_cfg["epochs"]
    ckpt_every = (
        checkpoint_every_override
        if checkpoint_every_override is not None
        else t_cfg["checkpoint_every"]
    )
    latent_dim = t_cfg["latent_dim"]
    batch_size = t_cfg["batch_size"]
    lr = t_cfg["lr"]
    betas = tuple(t_cfg["betas"])

    train_loader, _, _ = get_dataloaders(
        subset_size=subset_size,
        seed=seed,
        batch_size=batch_size,
        image_size=cfg["image_size"],
    )

    net_g = Generator(latent_dim=latent_dim).to(device)
    net_d = Discriminator().to(device)
    net_g.apply(weights_init)
    net_d.apply(weights_init)

    criterion = nn.BCEWithLogitsLoss()
    opt_d = torch.optim.Adam(net_d.parameters(), lr=lr, betas=betas)
    opt_g = torch.optim.Adam(net_g.parameters(), lr=lr, betas=betas)

    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)

    run_tag = f"n{subset_size}_seed{seed}"
    ckpt_dir = Path("checkpoints") / run_tag
    sample_dir = Path("results/samples") / run_tag
    log_dir = Path("results/logs")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / f"train_{run_tag}.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "d_loss", "g_loss", "d_real_prob", "d_fake_prob"])

    print(f"Training DCGAN [{run_tag}] on {device} for {epochs} epochs ({len(train_loader)} batches/epoch)")

    for epoch in range(1, epochs + 1):
        net_g.train()
        net_d.train()

        d_loss_sum, g_loss_sum = 0.0, 0.0
        d_real_sum, d_fake_sum = 0.0, 0.0
        n_batches = 0

        for real_imgs, _ in train_loader:
            real_imgs = real_imgs.to(device, non_blocking=True)
            bsz = real_imgs.size(0)

            real_labels = torch.ones(bsz, device=device)
            fake_labels = torch.zeros(bsz, device=device)

            # 1) Update Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            opt_d.zero_grad(set_to_none=True)
            real_logits = net_d(real_imgs)
            loss_d_real = criterion(real_logits, real_labels)

            z = torch.randn(bsz, latent_dim, 1, 1, device=device)
            fake_imgs = net_g(z)
            fake_logits = net_d(fake_imgs.detach())
            loss_d_fake = criterion(fake_logits, fake_labels)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_d.step()

            # 2) Update Generator: maximize log(D(G(z)))
            opt_g.zero_grad(set_to_none=True)
            gen_logits = net_d(fake_imgs)
            loss_g = criterion(gen_logits, real_labels)
            loss_g.backward()
            opt_g.step()

            d_loss_sum += loss_d.item()
            g_loss_sum += loss_g.item()
            d_real_sum += torch.sigmoid(real_logits).mean().item()
            d_fake_sum += torch.sigmoid(fake_logits).mean().item()
            n_batches += 1

        avg_d = d_loss_sum / n_batches
        avg_g = g_loss_sum / n_batches
        avg_dr = d_real_sum / n_batches
        avg_df = d_fake_sum / n_batches

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{avg_d:.4f}", f"{avg_g:.4f}", f"{avg_dr:.4f}", f"{avg_df:.4f}"])

        if epoch == 1 or epoch % ckpt_every == 0 or epoch == epochs:
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] "
                f"D_loss: {avg_d:.4f} | G_loss: {avg_g:.4f} | "
                f"D(x): {avg_dr:.3f} | D(G(z)): {avg_df:.3f}"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "subset_size": subset_size,
                    "seed": seed,
                    "latent_dim": latent_dim,
                    "net_g_state_dict": net_g.state_dict(),
                    "net_d_state_dict": net_d.state_dict(),
                },
                ckpt_dir / f"epoch_{epoch:03d}.pt",
            )
            net_g.eval()
            with torch.no_grad():
                samples = net_g(fixed_noise)
                save_image(
                    samples,
                    sample_dir / f"epoch_{epoch:03d}.png",
                    nrow=8,
                    normalize=True,
                    value_range=(-1, 1),
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DCGAN on Fashion-MNIST subsets.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--subset-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train(
        subset_size=args.subset_size,
        seed=args.seed,
        cfg=cfg,
        epochs_override=args.epochs,
        checkpoint_every_override=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
