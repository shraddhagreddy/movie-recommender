"""Rating-prediction models: biased matrix factorisation and a hybrid NeuMF."""
from __future__ import annotations

import torch
import torch.nn as nn


class BiasedMF(nn.Module):
    """Classic matrix factorisation: r_hat = mu + b_u + b_i + p_u . q_i"""

    def __init__(self, n_users: int, n_items: int, dim: int = 32, global_mean: float = 3.5):
        super().__init__()
        self.P = nn.Embedding(n_users, dim)
        self.Q = nn.Embedding(n_items, dim)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        self.mu = nn.Parameter(torch.tensor(global_mean), requires_grad=False)
        for e in (self.P, self.Q):
            nn.init.normal_(e.weight, std=0.05)
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)

    def l2(self, u, i):
        """Squared norm of the embeddings touched by this batch (per-example mean)."""
        return ((self.P(u) ** 2).sum(-1) + (self.Q(i) ** 2).sum(-1)
                + self.bu(u).squeeze(-1) ** 2 + self.bi(i).squeeze(-1) ** 2).mean()

    def forward(self, u, i):
        dot = (self.P(u) * self.Q(i)).sum(-1)
        return self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1) + dot


class HybridNeuMF(nn.Module):
    """Hybrid recommender that fuses a matrix-factorisation branch with a neural branch.

    * GMF branch  - element-wise product of user/item latent factors (generalised MF)
    * MLP branch  - deep network over concatenated user/item embeddings, which can
                    learn non-linear user-item interactions that a dot product misses
    * Content     - optional item genre vector, projected into the MLP's item input,
                    which helps items with few ratings (cold-ish start)
    * Biases      - global mean + user bias + item bias, as in biased MF

    The two branches are concatenated and a final linear layer predicts the rating.
    """

    def __init__(self, n_users: int, n_items: int, mf_dim: int = 32, mlp_dim: int = 32,
                 layers=(64, 32, 16), dropout: float = 0.2, global_mean: float = 3.5,
                 item_genres: torch.Tensor | None = None):
        super().__init__()
        self.P_gmf = nn.Embedding(n_users, mf_dim)
        self.Q_gmf = nn.Embedding(n_items, mf_dim)
        self.P_mlp = nn.Embedding(n_users, mlp_dim)
        self.Q_mlp = nn.Embedding(n_items, mlp_dim)
        self.bu = nn.Embedding(n_users, 1)
        self.bi = nn.Embedding(n_items, 1)
        self.mu = nn.Parameter(torch.tensor(global_mean), requires_grad=False)

        if item_genres is not None:
            self.register_buffer("genres", item_genres)
            self.genre_proj = nn.Linear(item_genres.shape[1], mlp_dim, bias=False)
        else:
            self.genres = None

        mlp, in_dim = [], 2 * mlp_dim
        for h in layers:
            mlp += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        self.mlp = nn.Sequential(*mlp)
        self.out = nn.Linear(mf_dim + in_dim, 1)

        for e in (self.P_gmf, self.Q_gmf, self.P_mlp, self.Q_mlp):
            nn.init.normal_(e.weight, std=0.05)
        for e in (self.bu, self.bi):
            nn.init.zeros_(e.weight)

    def l2(self, u, i):
        """Squared norm of the embeddings touched by this batch (per-example mean)."""
        return ((self.P_gmf(u) ** 2).sum(-1) + (self.Q_gmf(i) ** 2).sum(-1)
                + (self.P_mlp(u) ** 2).sum(-1) + (self.Q_mlp(i) ** 2).sum(-1)
                + self.bu(u).squeeze(-1) ** 2 + self.bi(i).squeeze(-1) ** 2).mean()

    def forward(self, u, i):
        gmf = self.P_gmf(u) * self.Q_gmf(i)
        item_vec = self.Q_mlp(i)
        if self.genres is not None:
            item_vec = item_vec + self.genre_proj(self.genres[i])
        mlp = self.mlp(torch.cat([self.P_mlp(u), item_vec], dim=-1))
        interaction = self.out(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)
        return self.mu + self.bu(u).squeeze(-1) + self.bi(i).squeeze(-1) + interaction


def build_model(name: str, ds, **kw) -> nn.Module:
    if name == "mf":
        return BiasedMF(ds.n_users, ds.n_items, dim=kw.get("dim", 32), global_mean=ds.global_mean)
    if name == "neumf":
        genres = None
        if kw.get("use_genres", True) and ds.item_genres is not None:
            genres = torch.tensor(ds.item_genres)
        return HybridNeuMF(ds.n_users, ds.n_items, mf_dim=kw.get("dim", 32),
                           mlp_dim=kw.get("dim", 32), dropout=kw.get("dropout", 0.2),
                           global_mean=ds.global_mean, item_genres=genres)
    raise ValueError(f"unknown model {name!r} (choose 'mf' or 'neumf')")


def init_from_mf(neumf: HybridNeuMF, mf: BiasedMF) -> HybridNeuMF:
    """Warm-start the hybrid's GMF branch and biases from a trained MF model
    (the pre-training step recommended in the NeuMF paper, He et al. 2017)."""
    if neumf.P_gmf.weight.shape != mf.P.weight.shape:
        raise ValueError("MF and NeuMF factor dimensions must match to warm-start")
    with torch.no_grad():
        neumf.P_gmf.weight.copy_(mf.P.weight)
        neumf.Q_gmf.weight.copy_(mf.Q.weight)
        neumf.bu.weight.copy_(mf.bu.weight)
        neumf.bi.weight.copy_(mf.bi.weight)
        # start the output layer so the GMF part reproduces the MF dot product
        d = mf.P.weight.shape[1]
        neumf.out.weight[:, :d] = 1.0
        neumf.out.weight[:, d:] = 0.0
        neumf.out.bias.zero_()
    return neumf
