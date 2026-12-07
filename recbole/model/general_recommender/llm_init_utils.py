# -*- coding: utf-8 -*-
r"""
LLMPRO Utilities
################################################
Shared utilities for learning LLM-embedding based initializations.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def validate_initialization_config(config):
    """Reject obsolete experimental settings rather than silently ignoring them."""
    if config["emb_selection"] not in ("llmpro", "rand", "uni", "var"):
        raise ValueError("Supported initializations are llmpro, rand, uni, and var.")
    if config["user_agg"] not in (None, "mean"):
        raise ValueError("User semantic embeddings use mean aggregation.")
    if config["emb_selection"] == "llmpro" and (
        config["ae_hidden_dims"] or config["ae_pca_init"] is False
        or config["ae_no_user_uniformity"]
    ):
        raise ValueError("LLMPRO uses an SVD-initialized linear autoencoder with both uniformity terms.")


class LLMAE(nn.Module):
    """Linear encoder and decoder for the LLMPRO semantic projection."""

    def __init__(self, input_dim, latent_dim):
        super(LLMAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(nn.Linear(input_dim, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, input_dim))

    def forward(self, x):
        r"""Return bottleneck and reconstruction."""
        b = self.encoder(x)
        c = self.decoder(b)
        return b, c

    def encode(self, x):
        r"""Return bottleneck only."""
        return self.encoder(x)


def _weighted_uniformity_loss(emb, weights, t=2.0):
    r"""Degree-weighted uniformity loss.

    Embeddings with higher weight contribute more to the uniformity objective.

    Args:
        emb (torch.Tensor): [n, d] embeddings (L2-normalized internally).
        weights (torch.Tensor): [n] per-embedding weights (e.g., 1/deg^p).
        t (float): kernel temperature.

    Returns:
        torch.Tensor: scalar weighted uniformity loss.
    """
    emb = F.normalize(emb, p=2, dim=1)
    sq_dist = 2.0 - 2.0 * (emb @ emb.t())  # [n, n]
    kernels = torch.exp(-t * sq_dist)       # [n, n]

    # w_ij = sqrt(w_i * w_j)
    w_pair = torch.sqrt(weights.unsqueeze(0) * weights.unsqueeze(1))
    # Weighted mean: Σ w_ij * k_ij / Σ w_ij
    weighted_mean = (w_pair * kernels).sum() / w_pair.sum().clamp(min=1.0)

    return torch.log(weighted_mean + 1e-8)


# ---------------------------------------------------------------------------
# Degree-Adaptive Uniformity Autoencoder (LLMPRO)
# ---------------------------------------------------------------------------

def llmpro_pretrain(
    item_embedding_context,
    interaction_matrix,
    latent_dim,
    uniform_weight=1.0,
    tail_power=0.5,
    epochs=100,
    lr=1e-3,
    batch_size=1024,
    uniform_temperature=2.0,
    device=None,
    l2_reg=0.0,
    weight_decay=0.0,
    cache_dir=None,
    model_name=None,
    dataset_name=None,
    seed=None,
):
    r"""SVD-anchored autoencoder with degree-adaptive uniformity loss (LLMPRO).

    Stage-1 pretraining of LLMPRO: an autoencoder projects LLM item embeddings
    into the recommendation embedding space, jointly optimizing a
    reconstruction loss and a degree-adaptive uniformity loss,

        L = L_rec / L_rec_initial + lambda_uni * (L_uni_user + L_uni_item)
            + lambda_reg * mean_i ||z_i||^2

    where the uniformity terms use inverse-degree weights w = 1/deg^p so that
    long-tail items and sparse users receive higher uniformity weight. User
    embeddings are mean-pooled from their interacted item embeddings.

    Args:
        item_embedding_context (torch.Tensor): [n_items, input_dim] LLM embeddings.
        interaction_matrix (scipy.sparse.coo_matrix): training interactions.
        latent_dim (int): target bottleneck dimension.
        uniform_weight (float): weight b for the uniformity loss.
        tail_power (float): exponent p of the inverse-degree weighting.
        epochs (int): pretraining epochs.
        lr (float): learning rate.
        batch_size (int): mini-batch size.
        uniform_temperature (float): temperature t for the uniformity kernel.
        device (torch.device): computation device.
        l2_reg (float): L2 regularization weight on item bottleneck norms.
        weight_decay (float): Adam weight decay on AE encoder/decoder parameters.
        cache_dir (str, optional): directory to cache/save the pretrained
            init embeddings.
        model_name (str, optional): model name, stored in the cache metadata.
        dataset_name (str, optional): dataset name, used in the cache key.
        seed (int, optional): random seed. Used in the cache key to prevent
            cross-seed contamination, since the data split depends on the seed.

    Returns:
        tuple: (item_init, user_init) on CPU.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def cache_key():
        seed_str = f"_seed{seed}" if seed is not None else ""
        return (
            f"{dataset_name}"
            f"_p{tail_power:.3f}_b{uniform_weight:.3f}"
            f"_hlinear_l2_{l2_reg:.4f}{seed_str}_pca"
            f"{'_wd' + str(weight_decay) if weight_decay else ''}"
            f"{'_ae' + str(epochs) if epochs and epochs != 100 else ''}"
        )

    # ---- Embedding cache: check for saved init embeddings ----
    if cache_dir is not None and dataset_name is not None:
        import os as _os
        _os.makedirs(cache_dir, exist_ok=True)
        cache_path = _os.path.join(cache_dir, cache_key() + ".pt")
        if _os.path.exists(cache_path):
            print(f"[llmpro] Loading cached init embeddings from {cache_path}")
            cached = torch.load(cache_path, map_location="cpu")
            return cached["item_init"], cached["user_init"]

    n_items, input_dim = item_embedding_context.shape
    n_users = interaction_matrix.shape[0]
    item_emb_full = item_embedding_context.to(device).float()

    # ---- Degree-based inverse-degree weights ----
    pos_u = interaction_matrix.row.astype(np.int64)
    pos_i = interaction_matrix.col.astype(np.int64)
    n_pos = len(pos_u)

    user_deg_arr = np.bincount(pos_u, minlength=n_users).astype(np.float32)
    item_deg_arr = np.bincount(pos_i, minlength=n_items).astype(np.float32)

    # w = 1/deg^p with smoothing for deg=0, normalized to mean=1
    user_weights_np = 1.0 / np.power(np.maximum(user_deg_arr, 1.0), tail_power)
    item_weights_np = 1.0 / np.power(np.maximum(item_deg_arr, 1.0), tail_power)
    user_weights_np = user_weights_np / user_weights_np.mean()
    item_weights_np = item_weights_np / item_weights_np.mean()

    item_weights_t = torch.tensor(item_weights_np, dtype=torch.float32, device=device)
    user_weights_t = torch.tensor(user_weights_np, dtype=torch.float32, device=device)

    print(f"[llmpro] tail_power={tail_power} "
          f"item_weight: mean={item_weights_np.mean():.2f} "
          f"min={item_weights_np.min():.3f} max={item_weights_np.max():.3f} "
          f"user_weight: mean={user_weights_np.mean():.2f} "
          f"min={user_weights_np.min():.3f} max={user_weights_np.max():.3f}")

    # ---- Model ----
    model = LLMAE(input_dim, latent_dim).to(device)

    # Compute PCA on training items (exclude padding item 0)
    emb_np = item_embedding_context.cpu().numpy()[1:]  # [n_items-1, input_dim]
    pca_mean = emb_np.mean(axis=0)  # [input_dim]
    emb_centered = emb_np - pca_mean
    _, s, Vt = np.linalg.svd(emb_centered, full_matrices=False)
    proj = Vt[:latent_dim, :].T  # [input_dim, latent_dim]
    # Initialize linear encoder/decoder to PCA:
    # encoder(x) = V^T (x - mu), decoder(z) = V z (bias randomly initialized)
    with torch.no_grad():
        model.encoder[0].weight.copy_(
            torch.tensor(proj.T, dtype=torch.float32, device=device)
        )
        model.encoder[0].bias.copy_(
            torch.tensor(-proj.T @ pca_mean, dtype=torch.float32, device=device)
        )
        model.decoder[-1].weight.copy_(
            torch.tensor(proj, dtype=torch.float32, device=device)
        )
    explained = (s[:latent_dim] ** 2).sum() / (s ** 2).sum()
    print(f"[llmpro] PCA init: explained variance top-{latent_dim} = {explained:.4f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos_u_t = torch.tensor(pos_u, dtype=torch.long, device=device)
    pos_i_t = torch.tensor(pos_i, dtype=torch.long, device=device)
    ones_inter = torch.ones(n_pos, dtype=torch.float32, device=device)

    rng = np.random.default_rng(seed=seed if seed is not None else 2020)

    # Reconstruction loss is normalized by its initial value
    with torch.no_grad():
        sample_idx = rng.choice(n_items, size=min(batch_size, n_items), replace=False)
        sample = item_emb_full[torch.tensor(sample_idx, dtype=torch.long, device=device)]
        _, c_sample = model(sample)
        rec_init = max(F.mse_loss(c_sample, sample).item(), 1e-8)

    max_n_batches = max(n_pos // batch_size + 1, 1)
    recon_item_seeds = rng.integers(1, n_items, size=(epochs, max_n_batches, batch_size))

    pretrain_t0 = time.time()
    for epoch in range(epochs):
        perm = rng.permutation(n_pos)
        epoch_rec = 0.0
        epoch_uni_user = 0.0
        epoch_uni_item = 0.0
        n_batches = 0

        for start in range(0, n_pos, batch_size):
            end = min(start + batch_size, n_pos)
            batch_idx = perm[start:end]
            n = end - start

            # All item bottlenecks
            item_bn_full = model.encode(item_emb_full)

            # User embeddings: mean-pooled over interacted items
            user_sum = torch.zeros(n_users, latent_dim, device=device)
            user_sum.index_add_(0, pos_u_t, item_bn_full[pos_i_t])
            user_cnt = torch.zeros(n_users, dtype=torch.float32, device=device)
            user_cnt.index_add_(0, pos_u_t, ones_inter)
            e_u_all = user_sum / user_cnt.unsqueeze(1).clamp(min=1.0)

            # Reconstruction
            recon_ids = recon_item_seeds[epoch, n_batches % recon_item_seeds.shape[1], :n]
            recon_ids = np.where(recon_ids == 0, 1, recon_ids)
            recon_ids_t = torch.tensor(recon_ids, dtype=torch.long, device=device)
            recon_input = item_emb_full[recon_ids_t]
            bn_recon, recon_out = model(recon_input)
            rec_loss = F.mse_loss(recon_out, recon_input)

            # ---- Degree-adaptive uniformity ----
            u_batch = torch.tensor(pos_u[batch_idx], dtype=torch.long, device=device)
            u_weights_batch = user_weights_t[u_batch]
            i_weights_batch = item_weights_t[recon_ids_t]

            uni_user = _weighted_uniformity_loss(e_u_all[u_batch], u_weights_batch, t=uniform_temperature)
            uni_item = _weighted_uniformity_loss(bn_recon, i_weights_batch, t=uniform_temperature)

            loss = rec_loss / rec_init + uniform_weight * uni_item
            loss = loss + uniform_weight * uni_user

            # L2 regularization on item norms (prevents unbounded growth)
            if l2_reg > 0:
                l2_item = item_bn_full.pow(2).sum(dim=1).mean()
                loss = loss + l2_reg * l2_item

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_rec += rec_loss.item()
            epoch_uni_user += uni_user.item()
            epoch_uni_item += uni_item.item()
            n_batches += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"[llmpro] epoch {epoch + 1}/{epochs} "
                f"rec={epoch_rec / n_batches:.6f} "
                f"uni_user={epoch_uni_user / n_batches:.6f} "
                f"uni_item={epoch_uni_item / n_batches:.6f}"
            )
    print(f"[llmpro] pretrain time: {time.time() - pretrain_t0:.1f}s")

    # ---- Final output ----
    model.eval()
    with torch.no_grad():
        item_init = model.encode(item_emb_full).detach()

        # User embeddings: mean-pooled over interacted items
        user_sum = torch.zeros(n_users, latent_dim, device=device)
        user_sum.index_add_(0, pos_u_t, item_init[pos_i_t])
        user_cnt = torch.zeros(n_users, dtype=torch.float32, device=device)
        user_cnt.index_add_(0, pos_u_t, ones_inter)
        user_init = user_sum / user_cnt.unsqueeze(1).clamp(min=1.0)

        item_init = item_init.cpu()
        user_init = user_init.cpu()

    # ---- Save to embedding cache ----
    if cache_dir is not None and dataset_name is not None:
        import os as _os
        _os.makedirs(cache_dir, exist_ok=True)
        cache_path = _os.path.join(cache_dir, cache_key() + ".pt")
        metadata = {
            "model": model_name, "dataset": dataset_name,
            "tail_power": tail_power, "uniform_weight": uniform_weight,
            "l2_reg": l2_reg, "weight_decay": weight_decay, "hidden_dims": [],
            "pca_init": True, "seed": seed,
        }
        torch.save({
            "item_init": item_init,
            "user_init": user_init,
            "metadata": metadata,
            "ae_state_dict": model.state_dict(),
        }, cache_path)
        print(f"[llmpro] Saved init embeddings to {cache_path}")

    return item_init, user_init
