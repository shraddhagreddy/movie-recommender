"""Train and evaluate the recommenders on MovieLens 100K.

    python train.py                 # trains MF, the hybrid NeuMF and BPR; prints a results table
    python train.py --k 5 --seed 7
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from recommender.bpr import BPRMF, train_bpr
from recommender.data import build_dataset
from recommender.metrics import mae, ranking_full_catalog, ranking_on_test_items, rmse
from recommender.models import build_model, init_from_mf
from recommender.trainer import predict, train


def evaluate(name, score_all, test_pred, ds, k):
    t = ds.test
    res = {"model": name}
    if test_pred is not None:
        res["rmse"] = rmse(t.rating.values, test_pred)
        res["mae"] = mae(t.rating.values, test_pred)
        res["test_items"] = ranking_on_test_items(t, test_pred, k=k)
    res["full_catalog"] = ranking_full_catalog(score_all, ds.train, t, ds.n_items, k=k)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dim", type=int, default=32, help="latent factor size")
    ap.add_argument("--epochs", type=int, default=40, help="max epochs (early stopping on val RMSE)")
    ap.add_argument("--mf-lr", type=float, default=2e-3)
    ap.add_argument("--mf-reg", type=float, default=0.1, help="L2 on MF embeddings used per batch")
    ap.add_argument("--neumf-lr", type=float, default=1e-3)
    ap.add_argument("--neumf-reg", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2, help="dropout in the MLP branch")
    ap.add_argument("--no-pretrain", action="store_true",
                    help="train the hybrid from scratch instead of warm-starting from MF")
    ap.add_argument("--no-genres", action="store_true", help="hybrid model without genre features")
    ap.add_argument("--bpr-dim", type=int, default=64, help="latent factor size for BPR")
    ap.add_argument("--bpr-lr", type=float, default=5e-3)
    ap.add_argument("--bpr-reg", type=float, default=1e-4, help="L2 on BPR embeddings used per batch")
    ap.add_argument("--bpr-epochs", type=int, default=100,
                    help="max epochs (early stopping on validation Recall@K)")
    ap.add_argument("--no-bpr", action="store_true", help="skip the BPR ranking model")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ds = build_dataset(args.data_dir, seed=args.seed)
    print(f"MovieLens 100K: {ds.n_users} users, {ds.n_items} movies | "
          f"train {len(ds.train)}  val {len(ds.val)}  test {len(ds.test)} | "
          f"genre features: {'yes' if ds.item_genres is not None else 'no (u.item missing)'}")
    os.makedirs(args.out, exist_ok=True)

    results = []
    # --- baselines -------------------------------------------------------------
    # item average rating (rating + test-item ranking) and popularity (catalogue ranking)
    item_mean = ds.train.groupby("item").rating.mean()
    base_pred = ds.test.item.map(item_mean).fillna(ds.global_mean).values
    pop = np.bincount(ds.train.item.values, minlength=ds.n_items).astype(float)
    results.append(evaluate("Baseline: item average / most popular",
                            lambda u: pop, base_pred, ds, args.k))

    # --- learned models --------------------------------------------------------
    all_items = np.arange(ds.n_items)

    def finish(name, label, model, hist):
        test_pred = predict(model, ds.test.user.values, ds.test.item.values)
        score_all = lambda u: predict(model, np.full(ds.n_items, u), all_items)
        res = evaluate(label, score_all, test_pred, ds, args.k)
        res["epochs_trained"] = len(hist)
        results.append(res)
        torch.save({"state_dict": model.state_dict(), "model": name, "args": vars(args)},
                   os.path.join(args.out, f"{name}.pt"))

    print("\nTraining biased matrix factorisation ...")
    mf = build_model("mf", ds, dim=args.dim)
    mf, hist = train(mf, ds, epochs=args.epochs, lr=args.mf_lr, reg=args.mf_reg, seed=args.seed)
    finish("mf", "Biased matrix factorisation", mf, hist)

    print("\nTraining hybrid NeuMF ...")
    neumf = build_model("neumf", ds, dim=args.dim, dropout=args.dropout,
                        use_genres=not args.no_genres)
    if not args.no_pretrain:
        init_from_mf(neumf, mf)
        print("  (GMF branch warm-started from the trained MF model)")
    neumf, hist = train(neumf, ds, epochs=args.epochs, lr=args.neumf_lr, reg=args.neumf_reg,
                        seed=args.seed)
    label = "Hybrid NeuMF (MF + neural net" + (" + genres)" if neumf.genres is not None else ")")
    finish("neumf", label, neumf, hist)

    if not args.no_bpr:
        print("\nTraining BPR (ranking loss on implicit feedback) ...")
        bpr = BPRMF(ds.n_users, ds.n_items, dim=args.bpr_dim)
        bpr, hist = train_bpr(bpr, ds, epochs=args.bpr_epochs, lr=args.bpr_lr, reg=args.bpr_reg,
                              k=args.k, seed=args.seed)
        scores = bpr.score_matrix()
        # BPR scores are not star ratings, so it is only judged on the ranking protocol
        res = evaluate("BPR matrix factorisation (ranking loss)", lambda u: scores[u], None, ds, args.k)
        res["epochs_trained"] = len(hist)
        results.append(res)
        torch.save({"state_dict": bpr.state_dict(), "model": "bpr", "args": vars(args)},
                   os.path.join(args.out, "bpr.pt"))

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    k = args.k
    print(f"\n{'Model':52s} {'RMSE':>7s} {'MAE':>7s} {'P@'+str(k):>7s} {'NDCG@'+str(k):>8s}"
          f" | {'P@'+str(k)+' (catalog)':>15s} {'R@'+str(k)+' (catalog)':>15s}")
    for r in results:
        ti = r.get("test_items", {})
        fc = r["full_catalog"]
        print(f"{r['model']:52s} {r.get('rmse', float('nan')):7.4f} {r.get('mae', float('nan')):7.4f}"
              f" {ti.get(f'precision@{k}', float('nan')):7.4f} {ti.get(f'ndcg@{k}', float('nan')):8.4f}"
              f" | {fc[f'precision@{k}']:15.4f} {fc[f'recall@{k}']:15.4f}")
    print(f"\nSaved models and results.json to {args.out}/")


if __name__ == "__main__":
    main()
