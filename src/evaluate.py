import argparse
import csv
from pathlib import Path

import torch
import yaml

from src.attacks import evaluate_blackbox, evaluate_whitebox
from src.data import get_dataloaders
from src.metrics import FIDCalculator
from src.models import Discriminator, Generator


def evaluate_run(
    subset_size: int,
    seed: int,
    cfg: dict,
    n_gen: int = 5000,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_tag = f"n{subset_size}_seed{seed}"
    ckpt_dir = Path("checkpoints") / run_tag
    ckpts = sorted(ckpt_dir.glob("epoch_*.pt"))

    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    _, member_eval_loader, non_member_eval_loader = get_dataloaders(
        subset_size=subset_size,
        seed=seed,
        batch_size=cfg["training"]["batch_size"],
        image_size=cfg["image_size"], num_workers=0,
    )

    print(f"Precomputing real Fashion-MNIST Inception features for FID on {device}...")
    fid_calc = FIDCalculator(device=device, image_size=cfg["image_size"])

    out_dir = Path("results/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"eval_{run_tag}.csv"

    fieldnames = [
        "subset_size",
        "seed",
        "epoch",
        "fid",
        "wb_auroc",
        "bb_auroc",
        "d_logit_gap",
        "d_prob_gap",
        "d_member_logit_mean",
        "d_nonmember_logit_mean",
        "bb_member_dist_mean",
        "bb_nonmember_dist_mean",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for ckpt_path in ckpts:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            epoch = ckpt["epoch"]
            latent_dim = ckpt["latent_dim"]

            net_g = Generator(latent_dim=latent_dim).to(device)
            net_d = Discriminator().to(device)
            net_g.load_state_dict(ckpt["net_g_state_dict"])
            net_d.load_state_dict(ckpt["net_d_state_dict"])

            wb = evaluate_whitebox(net_d, member_eval_loader, non_member_eval_loader, device)
            bb = evaluate_blackbox(
                net_g,
                latent_dim,
                member_eval_loader,
                non_member_eval_loader,
                device,
                n_gen=n_gen,
                seed=seed,
            )
            fid_score = fid_calc.compute(net_g, latent_dim, n_samples=n_gen, seed=seed)

            row = {
                "subset_size": subset_size,
                "seed": seed,
                "epoch": epoch,
                "fid": f"{fid_score:.4f}",
                **{k: f"{v:.4f}" for k, v in wb.items()},
                **{k: f"{v:.4f}" for k, v in bb.items()},
            }
            writer.writerow(row)
            f.flush()

            print(
                f"[{run_tag} | ep {epoch:03d}] "
                f"FID: {fid_score:6.2f} | WB AUROC: {wb['wb_auroc']:.4f} | "
                f"BB AUROC: {bb['bb_auroc']:.4f} | D-gap: {wb['d_logit_gap']:+.4f}"
            )

    print(f"Saved evaluation metrics to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved DCGAN checkpoints (FID + MIA).")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--subset-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-gen", type=int, default=5000)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    evaluate_run(subset_size=args.subset_size, seed=args.seed, cfg=cfg, n_gen=args.n_gen)


if __name__ == "__main__":
    main()
