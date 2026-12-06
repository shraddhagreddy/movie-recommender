"""Training loop with early stopping on a validation split."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn


def _tensors(df):
    return (torch.tensor(df.user.values, dtype=torch.long),
            torch.tensor(df.item.values, dtype=torch.long),
            torch.tensor(df.rating.values, dtype=torch.float32))


@torch.no_grad()
def predict(model: nn.Module, users, items, batch: int = 8192) -> np.ndarray:
    model.eval()
    users = torch.as_tensor(np.array(users), dtype=torch.long)
    items = torch.as_tensor(np.array(items), dtype=torch.long)
    out = [model(users[s:s + batch], items[s:s + batch]) for s in range(0, len(users), batch)]
    return torch.cat(out).clamp(1.0, 5.0).numpy()


def train(model: nn.Module, ds, epochs: int = 40, lr: float = 2e-3, reg: float = 0.05, weight_decay: float = 0.0,
          batch_size: int = 512, patience: int = 4, seed: int = 42, verbose: bool = True):
    torch.manual_seed(seed)
    u_tr, i_tr, r_tr = _tensors(ds.train)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    best, best_state, bad, history = float("inf"), None, 0, []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(r_tr))
        total = 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad()
            ub, ib, rb = u_tr[idx], i_tr[idx], r_tr[idx]
            mse = loss_fn(model(ub, ib), rb)
            loss = mse + reg * model.l2(ub, ib)  # L2 on the embeddings used in this batch
            loss.backward()
            opt.step()
            total += mse.item() * len(idx)
        train_rmse = (total / len(perm)) ** 0.5
        val_pred = predict(model, ds.val.user.values, ds.val.item.values)
        val_rmse = float(np.sqrt(np.mean((ds.val.rating.values - val_pred) ** 2)))
        history.append({"epoch": ep, "train_rmse": train_rmse, "val_rmse": val_rmse})
        if verbose:
            print(f"  epoch {ep:2d}  train RMSE {train_rmse:.4f}  val RMSE {val_rmse:.4f}"
                  f"  ({time.time() - t0:.1f}s)")
        if val_rmse < best - 1e-4:
            best, best_state, bad = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stop - best val RMSE {best:.4f}")
                break

    model.load_state_dict(best_state)
    return model, history
