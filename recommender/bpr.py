"""Ranking model trained on implicit feedback: BPR matrix factorisation.

The rating models (MF, NeuMF) learn to predict *how many stars* a user gives a movie.
That is not the same as choosing *which* movies to show: a film with two 5-star
ratings can get a high predicted rating even though almost nobody watches it.

BPR (Bayesian Personalised Ranking, Rendle et al. 2009) trains for the ranking task
directly. Every movie a user rated counts as a positive ("they chose to watch it").
For each positive (u, i) we sample a movie j the user has not rated, and push the
score of i above the score of j:

    loss = -log sigmoid(x_ui - x_uj) + reg * (|p_u|^2 + |q_i|^2 + |q_j|^2 + b_i^2 + b_j^2)

with x_ui = p_u . q_i + b_i. The item bias b_i lets the model learn popularity,
and the dot product learns each user's taste on top of it.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import ranking_full_catalog


class BPRMF(nn.Module):
    """Matrix factorisation scored for ranking: x_ui = p_u . q_i + b_i."""

    def __init__(self, n_users: int, n_items: int, dim: int = 64):
        super().__init__()
        self.P = nn.Embedding(n_users, dim)
        self.Q = nn.Embedding(n_items, dim)
        self.bi = nn.Embedding(n_items, 1)
        nn.init.normal_(self.P.weight, std=0.1)
        nn.init.normal_(self.Q.weight, std=0.1)
        nn.init.zeros_(self.bi.weight)

    def forward(self, u, i):
        return (self.P(u) * self.Q(i)).sum(-1) + self.bi(i).squeeze(-1)

    @torch.no_grad()
    def score_matrix(self) -> np.ndarray:
        """Scores for every (user, movie) pair, shape (n_users, n_items)."""
        return (self.P.weight @ self.Q.weight.T + self.bi.weight.T).numpy()


def seen_matrix(train, n_users: int, n_items: int) -> torch.Tensor:
    """Boolean (n_users, n_items) matrix: True where the user rated the movie in training."""
    seen = torch.zeros(n_users, n_items, dtype=torch.bool)
    seen[torch.as_tensor(train.user.values), torch.as_tensor(train.item.values)] = True
    return seen


def sample_negatives(users: torch.Tensor, seen: torch.Tensor, n_items: int,
                     gen: torch.Generator, tries: int = 10) -> torch.Tensor:
    """For each user, a random movie they have not rated in training.

    Draws uniformly and redraws the few that hit a rated movie. Users in MovieLens
    have rated at most ~44% of the catalogue, so a handful of redraws is plenty.
    """
    neg = torch.randint(n_items, (len(users),), generator=gen)
    for _ in range(tries):
        clash = seen[users, neg]
        if not clash.any():
            break
        neg[clash] = torch.randint(n_items, (int(clash.sum()),), generator=gen)
    return neg


def train_bpr(model: BPRMF, ds, epochs: int = 100, lr: float = 5e-3, reg: float = 1e-4,
              batch_size: int = 1024, patience: int = 8, k: int = 10, seed: int = 42,
              verbose: bool = True):
    """Train with the BPR loss; keep the epoch with the best validation Recall@K.

    Validation ranks every movie the user has not rated in training, exactly like the
    full-catalogue test protocol, so early stopping optimises what we report.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    users = torch.as_tensor(ds.train.user.values, dtype=torch.long)
    items = torch.as_tensor(ds.train.item.values, dtype=torch.long)
    seen = seen_matrix(ds.train, ds.n_users, ds.n_items)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad, history = -1.0, None, 0, []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(users), generator=gen)
        total = 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            u, i = users[idx], items[idx]
            j = sample_negatives(u, seen, ds.n_items, gen)
            x_uij = model(u, i) - model(u, j)
            bpr = -F.logsigmoid(x_uij).mean()
            l2 = ((model.P(u) ** 2).sum(-1) + (model.Q(i) ** 2).sum(-1) + (model.Q(j) ** 2).sum(-1)
                  + model.bi(i).squeeze(-1) ** 2 + model.bi(j).squeeze(-1) ** 2).mean()
            loss = bpr + reg * l2
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += bpr.item() * len(idx)

        model.eval()
        scores = model.score_matrix()
        val = ranking_full_catalog(lambda uu: scores[uu], ds.train, ds.val, ds.n_items, k=k)
        recall = val[f"recall@{k}"]
        history.append({"epoch": ep, "train_bpr_loss": total / len(perm), f"val_recall@{k}": recall})
        if verbose:
            print(f"  epoch {ep:3d}  BPR loss {total / len(perm):.4f}  val Recall@{k} {recall:.4f}"
                  f"  ({time.time() - t0:.1f}s)")
        if recall > best + 1e-4:
            best, best_state, bad = recall, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stop - best val Recall@{k} {best:.4f}")
                break

    model.load_state_dict(best_state)
    return model, history
