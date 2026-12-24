"""Loading, encoding and splitting the MovieLens 100K dataset."""
from __future__ import annotations

import hashlib
import io
import os
import ssl
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ML100K_MD5 = "0e33842e24a9c977be4e0107933c0723"  # published by GroupLens next to the zip
GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def download_ml100k(data_dir: str = "data") -> str:
    """Download and unzip MovieLens 100K into data_dir/ml-100k if it is missing."""
    target = os.path.join(data_dir, "ml-100k")
    if os.path.exists(os.path.join(target, "u.data")):
        return target
    os.makedirs(data_dir, exist_ok=True)
    print(f"Downloading MovieLens 100K from {ML100K_URL} ...")
    zipfile.ZipFile(io.BytesIO(_fetch_ml100k())).extractall(data_dir)
    return target


def _fetch_ml100k() -> bytes:
    """Download the zip and check it against the MD5 that GroupLens publishes.

    The GroupLens server sometimes sends an incomplete certificate chain, which
    some machines (GitHub's runners, for one) cannot verify. In that case the file
    is fetched without certificate checks, and the MD5 check guarantees it is the
    genuine, unchanged dataset; anything else is rejected.
    """
    try:
        with urllib.request.urlopen(ML100K_URL, timeout=60) as resp:
            data = resp.read()
    except urllib.error.URLError as err:
        if not isinstance(err.reason, ssl.SSLCertVerificationError):
            raise
        print("  certificate chain could not be verified; checking the file's MD5 instead")
        with urllib.request.urlopen(ML100K_URL, timeout=60,
                                    context=ssl._create_unverified_context()) as resp:
            data = resp.read()
    digest = hashlib.md5(data).hexdigest()
    if digest != ML100K_MD5:
        raise RuntimeError(f"MovieLens download has MD5 {digest}, expected {ML100K_MD5}")
    return data


def load_ratings(ml_dir: str) -> pd.DataFrame:
    return pd.read_csv(
        os.path.join(ml_dir, "u.data"), sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )


def load_movies(ml_dir: str) -> pd.DataFrame | None:
    """Movie titles and genre flags from u.item (None if the file is absent)."""
    path = os.path.join(ml_dir, "u.item")
    if not os.path.exists(path):
        return None
    cols = ["item_id", "title", "release_date", "video_release_date", "url"] + GENRES
    return pd.read_csv(path, sep="|", names=cols, encoding="latin-1")


@dataclass
class Dataset:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    n_users: int
    n_items: int
    user2idx: dict
    item2idx: dict
    item_genres: np.ndarray | None  # (n_items, n_genres) multi-hot, indexed by item idx
    movies: pd.DataFrame | None
    global_mean: float


def per_user_split(df: pd.DataFrame, frac: float, rng: np.random.Generator):
    """Hold out `frac` of each user's ratings (at least one, never all of them)."""
    held = []
    for _, g in df.groupby("user"):
        n = len(g)
        k = int(round(n * frac))
        k = min(max(k, 1), n - 1) if n > 1 else 0
        if k:
            held.append(rng.choice(g.index.values, size=k, replace=False))
    held_idx = np.concatenate(held) if held else np.array([], dtype=int)
    mask = df.index.isin(held_idx)
    return df[~mask], df[mask]


def build_dataset(data_dir: str = "data", test_frac: float = 0.2,
                  val_frac: float = 0.1, seed: int = 42) -> Dataset:
    ml_dir = download_ml100k(data_dir)
    ratings = load_ratings(ml_dir)
    movies = load_movies(ml_dir)

    user_ids = np.sort(ratings.user_id.unique())
    item_ids = np.sort(ratings.item_id.unique())
    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {m: i for i, m in enumerate(item_ids)}
    ratings["user"] = ratings.user_id.map(user2idx)
    ratings["item"] = ratings.item_id.map(item2idx)

    rng = np.random.default_rng(seed)
    train_full, test = per_user_split(ratings, test_frac, rng)
    # validation set (for early stopping) is carved out of the training data only
    train, val = per_user_split(train_full, val_frac, rng)

    item_genres = None
    if movies is not None:
        m = movies[movies.item_id.isin(item2idx)].copy()
        m["item"] = m.item_id.map(item2idx)
        item_genres = np.zeros((len(item_ids), len(GENRES)), dtype=np.float32)
        item_genres[m["item"].values] = m[GENRES].values.astype(np.float32)

    return Dataset(
        train=train.reset_index(drop=True), val=val.reset_index(drop=True),
        test=test.reset_index(drop=True), n_users=len(user_ids), n_items=len(item_ids),
        user2idx=user2idx, item2idx=item2idx, item_genres=item_genres, movies=movies,
        global_mean=float(train.rating.mean()),
    )
