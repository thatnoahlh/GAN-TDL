import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_transforms(image_size: int = 32) -> transforms.Compose:
    """Resize Fashion-MNIST to 32x32 and normalize to [-1, 1] for DCGAN Tanh output."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def create_and_save_splits(
    subset_sizes: List[int],
    seeds: List[int],
    data_dir: str = "data",
    splits_dir: str = "results/splits",
) -> None:
    """Download Fashion-MNIST and generate deterministic member/non-member index JSONs."""
    train_ds = datasets.FashionMNIST(root=data_dir, train=True, download=True)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=True)

    n_train = len(train_ds)
    n_test = len(test_ds)
    out_path = Path(splits_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for size in subset_sizes:
            if size > n_train:
                raise ValueError(f"Requested subset size {size} exceeds train set ({n_train}).")

            rng = np.random.default_rng(seed)
            member_indices = rng.choice(n_train, size=size, replace=False).tolist()

            # Balanced eval set: match subset size up to the full 10,000 test set
            eval_size = min(size, n_test)
            member_eval_indices = member_indices[:eval_size]
            non_member_eval_indices = rng.choice(n_test, size=eval_size, replace=False).tolist()

            split_payload: Dict[str, object] = {
                "seed": seed,
                "subset_size": size,
                "eval_size_per_class": eval_size,
                "member_train_indices": member_indices,
                "member_eval_indices": member_eval_indices,
                "non_member_eval_indices": non_member_eval_indices,
            }

            file_path = out_path / f"split_n{size}_seed{seed}.json"
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(split_payload, f)

    print(f"Saved {len(seeds) * len(subset_sizes)} split files to {out_path}/")


def get_dataloaders(
    subset_size: int,
    seed: int,
    batch_size: int = 128,
    image_size: int = 32,
    data_dir: str = "data",
    splits_dir: str = "results/splits",
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train_loader, member_eval_loader, non_member_eval_loader)."""
    split_file = Path(splits_dir) / f"split_n{subset_size}_seed{seed}.json"
    if not split_file.exists():
        raise FileNotFoundError(
            f"Split file {split_file} not found. Run `python -m src.data` first."
        )

    with open(split_file, "r", encoding="utf-8") as f:
        split = json.load(f)

    tfm = get_transforms(image_size=image_size)
    train_ds = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=tfm)

    train_subset = Subset(train_ds, split["member_train_indices"])
    member_eval_subset = Subset(train_ds, split["member_eval_indices"])
    non_member_eval_subset = Subset(test_ds, split["non_member_eval_indices"])

    train_loader = DataLoader(
        train_subset,
        batch_size=min(batch_size, len(train_subset)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=len(train_subset) >= batch_size,
    )
    member_eval_loader = DataLoader(
        member_eval_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    non_member_eval_loader = DataLoader(
        non_member_eval_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, member_eval_loader, non_member_eval_loader


if __name__ == "__main__":
    with open("configs/base.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    create_and_save_splits(
        subset_sizes=cfg["subset_sizes"],
        seeds=cfg["seeds"],
    )
