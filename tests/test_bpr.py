"""BPR learns a planted preference and its negative sampler avoids watched movies."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from recommender.bpr import BPRMF, sample_negatives, seen_matrix, train_bpr


def _two_taste_dataset(seed=0):
    """40 users and 40 movies. Even users only watch movies 0-19, odd users only 20-39."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(40):
        pool = np.arange(0, 20) if u % 2 == 0 else np.arange(20, 40)
        for i in rng.choice(pool, size=12, replace=False):
            rows.append((u, int(i), 5.0))
    df = pd.DataFrame(rows, columns=["user", "item", "rating"])
    val = df.groupby("user").head(2)
    train = df.drop(val.index)
    return SimpleNamespace(train=train.reset_index(drop=True), val=val.reset_index(drop=True),
                           n_users=40, n_items=40)


def test_negative_sampler_never_returns_a_watched_movie():
    ds = _two_taste_dataset()
    seen = seen_matrix(ds.train, ds.n_users, ds.n_items)
    users = torch.as_tensor(ds.train.user.values, dtype=torch.long).repeat(20)
    neg = sample_negatives(users, seen, ds.n_items, torch.Generator().manual_seed(0))
    assert not seen[users, neg].any()


def test_bpr_ranks_each_users_own_taste_first():
    ds = _two_taste_dataset()
    model = BPRMF(ds.n_users, ds.n_items, dim=8)
    model, history = train_bpr(model, ds, epochs=60, lr=0.05, reg=1e-4, batch_size=64,
                               patience=60, k=5, verbose=False)
    scores = model.score_matrix()
    seen = seen_matrix(ds.train, ds.n_users, ds.n_items).numpy()
    scores[seen] = -np.inf
    top = np.argsort(-scores, axis=1)[:, :5]
    own_taste = np.array([[(i < 20) == (u % 2 == 0) for i in row] for u, row in enumerate(top)])
    assert own_taste.mean() > 0.9
    assert history[-1]["train_bpr_loss"] < history[0]["train_bpr_loss"]
