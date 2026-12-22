"""Top-N movie recommendations for a user from a trained model.

    python recommend.py --user 196
    python recommend.py --user 196 --model mf --n 5 --min-ratings 50
    python recommend.py --user 196 --model bpr
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from recommender.bpr import BPRMF
from recommender.data import build_dataset
from recommender.models import build_model
from recommender.trainer import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, required=True, help="MovieLens user id (1-943)")
    ap.add_argument("--model", default="neumf", choices=["mf", "neumf", "bpr"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min-ratings", type=int, default=20,
                    help="only recommend movies with at least this many training ratings "
                         "(avoids obscure films whose high scores rest on 1-2 ratings)")
    ap.add_argument("--artifacts", default="artifacts")
    args = ap.parse_args()

    ckpt = torch.load(os.path.join(args.artifacts, f"{args.model}.pt"), weights_only=False)
    targs = ckpt["args"]
    # rebuilding with the same seed reproduces the exact id mapping and train split
    ds = build_dataset(targs["data_dir"], seed=targs["seed"])
    if args.model == "bpr":
        model = BPRMF(ds.n_users, ds.n_items, dim=targs["bpr_dim"])
    else:
        model = build_model(args.model, ds, dim=targs["dim"], dropout=targs["dropout"],
                            use_genres=not targs["no_genres"])
    model.load_state_dict(ckpt["state_dict"])

    if args.user not in ds.user2idx:
        raise SystemExit(f"unknown user {args.user}")
    u = ds.user2idx[args.user]
    idx2item = {v: k for k, v in ds.item2idx.items()}
    titles = (dict(zip(ds.movies.item_id, ds.movies.title)) if ds.movies is not None else {})

    if args.model == "bpr":
        scores = model.score_matrix()[u]  # a ranking score, not a star rating
    else:
        scores = predict(model, np.full(ds.n_items, u), np.arange(ds.n_items))
    counts = np.bincount(ds.train.item.values, minlength=ds.n_items)
    seen = set(ds.train[ds.train.user == u].item)
    mask = np.array([(i not in seen) and counts[i] >= args.min_ratings for i in range(ds.n_items)])
    scores = np.where(mask, scores, -np.inf)
    top = np.argsort(-scores)[: args.n]

    liked = ds.train[(ds.train.user == u)].sort_values("rating", ascending=False).head(5)
    print(f"User {args.user} rated {len(seen)} movies in training. Some favourites:")
    for _, row in liked.iterrows():
        mid = idx2item[row["item"]]
        print(f"   {row['rating']:.0f}*  {titles.get(mid, f'movie {mid}')}")
    print(f"\nTop {args.n} recommendations ({args.model}):")
    for rank, i in enumerate(top, 1):
        mid = idx2item[i]
        label = "score" if args.model == "bpr" else "predicted"
        print(f"{rank:3d}. {titles.get(mid, f'movie {mid}'):55s} {label} {scores[i]:.2f}")


if __name__ == "__main__":
    main()
