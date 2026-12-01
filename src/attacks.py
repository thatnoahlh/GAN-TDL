from typing import Dict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.models import Discriminator, Generator


@torch.no_grad()
def _collect_d_scores(net_d: Discriminator, loader: DataLoader, device: torch.device) -> np.ndarray:
    scores = []
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = net_d(imgs)
        scores.append(logits.cpu().numpy())
    return np.concatenate(scores, axis=0)


@torch.no_grad()
def evaluate_whitebox(
    net_d: Discriminator,
    member_loader: DataLoader,
    non_member_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """White-box MIA using discriminator logits + train-vs-test gap baseline."""
    net_d.eval()
    member_logits = _collect_d_scores(net_d, member_loader, device)
    non_member_logits = _collect_d_scores(net_d, non_member_loader, device)

    labels = np.concatenate([np.ones(len(member_logits)), np.zeros(len(non_member_logits))])
    scores = np.concatenate([member_logits, non_member_logits])
    auroc = float(roc_auc_score(labels, scores))

    member_probs = 1.0 / (1.0 + np.exp(-np.clip(member_logits, -50, 50)))
    non_member_probs = 1.0 / (1.0 + np.exp(-np.clip(non_member_logits, -50, 50)))

    return {
        "wb_auroc": auroc,
        "d_member_logit_mean": float(member_logits.mean()),
        "d_nonmember_logit_mean": float(non_member_logits.mean()),
        "d_logit_gap": float(member_logits.mean() - non_member_logits.mean()),
        "d_prob_gap": float(member_probs.mean() - non_member_probs.mean()),
    }


@torch.no_grad()
def _min_l2_distances(
    loader: DataLoader,
    gen_flat: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    min_dists = []
    for imgs, _ in loader:
        imgs_flat = imgs.to(device, non_blocking=True).view(imgs.size(0), -1)
        dists = torch.cdist(imgs_flat, gen_flat, p=2.0)
        min_dists.append(dists.min(dim=1).values.cpu().numpy())
    return np.concatenate(min_dists, axis=0)


@torch.no_grad()
def evaluate_blackbox(
    net_g: Generator,
    latent_dim: int,
    member_loader: DataLoader,
    non_member_loader: DataLoader,
    device: torch.device,
    n_gen: int = 5000,
    gen_batch_size: int = 256,
    seed: int = 0,
) -> Dict[str, float]:
    """Black-box MIA using nearest-neighbor L2 distance to generated samples."""
    net_g.eval()
    rng = torch.Generator(device=device).manual_seed(seed)

    gen_chunks = []
    remaining = n_gen
    while remaining > 0:
        bsz = min(gen_batch_size, remaining)
        z = torch.randn(bsz, latent_dim, 1, 1, generator=rng, device=device)
        fake = net_g(z)
        gen_chunks.append(fake.view(bsz, -1))
        remaining -= bsz

    gen_flat = torch.cat(gen_chunks, dim=0)

    member_dists = _min_l2_distances(member_loader, gen_flat, device)
    non_member_dists = _min_l2_distances(non_member_loader, gen_flat, device)

    # Smaller distance to a generated image => higher likelihood of being a training member
    labels = np.concatenate([np.ones(len(member_dists)), np.zeros(len(non_member_dists))])
    scores = np.concatenate([-member_dists, -non_member_dists])
    auroc = float(roc_auc_score(labels, scores))

    return {
        "bb_auroc": auroc,
        "bb_member_dist_mean": float(member_dists.mean()),
        "bb_nonmember_dist_mean": float(non_member_dists.mean()),
    }
