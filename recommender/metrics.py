"""Rating accuracy (RMSE / MAE) and top-K ranking metrics (Precision / Recall / NDCG @K)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def _ndcg(hits: np.ndarray, n_relevant: int, k: int) -> float:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((hits[:k] * discounts[: len(hits[:k])]).sum())
    idcg = float(discounts[: min(n_relevant, k)].sum())
    return dcg / idcg if idcg > 0 else 0.0


def ranking_on_test_items(test: pd.DataFrame, preds: np.ndarray, k: int = 10,
                          threshold: float = 4.0) -> dict:
    """Rank each user's *held-out* movies by predicted rating.

    A movie is relevant if the user actually rated it >= threshold. Precision@K is
    the share of the top-K that are relevant. Users with no relevant test movies are
    skipped. This is the standard protocol for explicit-rating models (e.g. Surprise).
    """
    df = test[["user", "rating"]].copy()
    df["pred"] = preds
    p, r, n = [], [], []
    for _, g in df.groupby("user"):
        rel = (g.rating.values >= threshold)
        if rel.sum() == 0:
            continue
        order = np.argsort(-g.pred.values)
        hits = rel[order][:k].astype(float)
        p.append(hits.sum() / min(k, len(g)))
        r.append(hits.sum() / rel.sum())
        n.append(_ndcg(rel[order].astype(float), int(rel.sum()), k))
    return {f"precision@{k}": float(np.mean(p)), f"recall@{k}": float(np.mean(r)),
            f"ndcg@{k}": float(np.mean(n)), "users_evaluated": len(p)}


def ranking_full_catalog(score_fn, train: pd.DataFrame, test: pd.DataFrame, n_items: int,
                         k: int = 10, threshold: float = 4.0) -> dict:
    """Harder protocol: rank *every* movie the user has not rated in training.

    `score_fn(user_idx) -> np.ndarray[n_items]` returns scores for all items.
    This mirrors how the recommender is actually used (pick K movies from the catalogue).
    """
    seen = train.groupby("user").item.apply(set).to_dict()
    relevant = test[test.rating >= threshold].groupby("user").item.apply(set).to_dict()
    p, r, n = [], [], []
    for u, rel in relevant.items():
        scores = score_fn(u).astype(float).copy()
        scores[list(seen.get(u, ()))] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        hits = np.array([1.0 if i in rel else 0.0 for i in top])
        p.append(hits.sum() / k)
        r.append(hits.sum() / len(rel))
        n.append(_ndcg(hits, len(rel), k))
    return {f"precision@{k}": float(np.mean(p)), f"recall@{k}": float(np.mean(r)),
            f"ndcg@{k}": float(np.mean(n)), "users_evaluated": len(p)}
