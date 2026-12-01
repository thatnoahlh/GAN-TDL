import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    500: "#d62728",
    2000: "#ff7f0e",
    10000: "#2ca02c",
    60000: "#1f77b4",
}


def load_metrics(metrics_dir: str = "results/metrics") -> dict:
    """Load all eval_n*_seed*.csv files grouped by subset_size -> epoch -> list[row]."""
    data = defaultdict(lambda: defaultdict(list))
    seeds_seen = set()

    for path in sorted(Path(metrics_dir).glob("eval_n*_seed*.csv")):
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                size = int(row["subset_size"])
                seed = int(row["seed"])
                epoch = int(row["epoch"])
                seeds_seen.add(seed)
                data[size][epoch].append({
                    "fid": float(row["fid"]),
                    "wb_auroc": float(row["wb_auroc"]),
                    "bb_auroc": float(row["bb_auroc"]),
                    "d_logit_gap": float(row["d_logit_gap"]),
                    "d_prob_gap": float(row["d_prob_gap"]),
                })

    if not data:
        raise FileNotFoundError(f"No eval CSVs found in {metrics_dir}/")

    return data, sorted(seeds_seen)


def aggregate_series(epoch_map: dict, key: str):
    """Return sorted epochs, normalized progress (0-100%), means, and stds."""
    epochs = sorted(epoch_map.keys())
    max_ep = max(epochs)
    progress = np.array([ep / max_ep * 100.0 for ep in epochs])
    means = np.array([np.mean([r[key] for r in epoch_map[ep]]) for ep in epochs])
    stds = np.array([np.std([r[key] for r in epoch_map[ep]]) for ep in epochs])
    return np.array(epochs), progress, means, stds


def print_summary_table(data: dict, seeds: list) -> None:
    print(f"\nSummary across seeds: {seeds}")
    print("-" * 92)
    print(
        f"{'Subset':>8} | {'Final Ep':>8} | {'Best FID':>10} | "
        f"{'Final WB AUROC':>14} | {'Peak WB AUROC':>13} | {'Final BB AUROC':>14} | {'Final D-Gap':>11}"
    )
    print("-" * 92)

    for size in sorted(data.keys()):
        ep_map = data[size]
        epochs, _, fid_m, _ = aggregate_series(ep_map, "fid")
        _, _, wb_m, wb_s = aggregate_series(ep_map, "wb_auroc")
        _, _, bb_m, bb_s = aggregate_series(ep_map, "bb_auroc")
        _, _, dg_m, _ = aggregate_series(ep_map, "d_logit_gap")

        print(
            f"{size:>8d} | {epochs[-1]:>8d} | {fid_m.min():>10.2f} | "
            f"{wb_m[-1]:>6.4f} ± {wb_s[-1]:.3f} | {wb_m.max():>13.4f} | "
            f"{bb_m[-1]:>6.4f} ± {bb_s[-1]:.3f} | {dg_m[-1]:>+11.4f}"
        )
    print("-" * 92 + "\n")


def plot_auroc_over_training(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    panels = [
        (axes[0], "wb_auroc", "White-Box Attack (Discriminator Logits)"),
        (axes[1], "bb_auroc", "Black-Box Attack (Nearest-Neighbor L2)"),
    ]

    for ax, metric, title in panels:
        for size in sorted(data.keys()):
            _, prog, mean, std = aggregate_series(data[size], metric)
            color = COLORS.get(size, None)
            ax.plot(prog, mean, marker="o", markersize=4, linewidth=2, color=color, label=f"n = {size:,}")
            if np.any(std > 0):
                ax.fill_between(prog, mean - std, mean + std, color=color, alpha=0.15)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=1.2, label="Random Guessing (0.5)")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Training Progress (% of Total Epochs)")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Membership Inference AUROC")
    axes[1].legend(loc="best", frameon=True)
    fig.suptitle("GAN Membership Inference Vulnerability Across Subset Sizes", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_auroc_vs_training.png", dpi=300)
    plt.close(fig)


def plot_fid_over_training(data: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for size in sorted(data.keys()):
        _, prog, mean, std = aggregate_series(data[size], "fid")
        color = COLORS.get(size, None)
        ax.plot(prog, mean, marker="o", markersize=4, linewidth=2, color=color, label=f"n = {size:,}")
        if np.any(std > 0):
            ax.fill_between(prog, mean - std, mean + std, color=color, alpha=0.15)

    ax.set_title("Sample Quality (FID) Across Training Progress", fontsize=13, fontweight="bold")
    ax.set_xlabel("Training Progress (% of Total Epochs)")
    ax.set_ylabel("FID (Lower is Better)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_fid_vs_training.png", dpi=300)
    plt.close(fig)


def plot_leakage_vs_fid(data: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    panels = [
        (axes[0], "wb_auroc", "White-Box AUROC vs. FID"),
        (axes[1], "bb_auroc", "Black-Box AUROC vs. FID"),
    ]

    for ax, metric, title in panels:
        for size in sorted(data.keys()):
            _, _, fid_m, _ = aggregate_series(data[size], "fid")
            _, _, auc_m, _ = aggregate_series(data[size], metric)
            color = COLORS.get(size, None)
            # Skip epoch 1 if FID is extreme (>200) so the main trajectory is readable
            mask = fid_m < 200
            if mask.sum() < 2:
                mask = np.ones_like(fid_m, dtype=bool)
            ax.plot(
                fid_m[mask],
                auc_m[mask],
                marker="o",
                markersize=5,
                linewidth=1.8,
                color=color,
                label=f"n = {size:,}",
            )
            # Mark final checkpoint with a larger star
            ax.scatter(fid_m[-1], auc_m[-1], marker="*", s=160, color=color, edgecolor="black", zorder=5)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=1.2)
        ax.invert_xaxis()  # Better quality (lower FID) moves right
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("FID (Lower / Better Quality →)")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Membership Inference AUROC")
    axes[1].legend(loc="best", frameon=True)
    fig.suptitle("Does Leakage Track Sample Quality? (★ = Final Checkpoint)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_leakage_vs_fid.png", dpi=300)
    plt.close(fig)


def plot_d_gap_baseline(data: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for size in sorted(data.keys()):
        _, prog, mean, std = aggregate_series(data[size], "d_logit_gap")
        color = COLORS.get(size, None)
        ax.plot(prog, mean, marker="o", markersize=4, linewidth=2, color=color, label=f"n = {size:,}")
        if np.any(std > 0):
            ax.fill_between(prog, mean - std, mean + std, color=color, alpha=0.15)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero Gap (No Overfitting)")
    ax.set_title("Baseline: Train vs. Test Discriminator Logit Gap", fontsize=13, fontweight="bold")
    ax.set_xlabel("Training Progress (% of Total Epochs)")
    ax.set_ylabel("Mean D(member) − Mean D(non-member)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_d_logit_gap.png", dpi=300)
    plt.close(fig)


def main() -> None:
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    data, seeds = load_metrics()
    print_summary_table(data, seeds)

    plot_auroc_over_training(data, out_dir)
    plot_fid_over_training(data, out_dir)
    plot_leakage_vs_fid(data, out_dir)
    plot_d_gap_baseline(data, out_dir)

    print(f"Saved 4 figures to {out_dir}/")


if __name__ == "__main__":
    main()
