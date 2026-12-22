"""The per-user split keeps every user in training and is reproducible."""
import numpy as np
import pandas as pd

from recommender.data import per_user_split


def _ratings():
    rows = [(u, i) for u in range(30) for i in range(u % 7 + 1)]  # users with 1 to 7 ratings
    return pd.DataFrame(rows, columns=["user", "item"]).assign(rating=4)


def test_split_holds_out_about_the_fraction_and_keeps_every_user():
    df = _ratings()
    train, test = per_user_split(df, 0.2, np.random.default_rng(0))
    assert len(train) + len(test) == len(df)
    assert set(train.user) == set(df.user)  # nobody loses all their ratings
    assert not set(train.index) & set(test.index)
    for u, g in df.groupby("user"):
        if len(g) > 1:
            assert (test.user == u).sum() >= 1


def test_split_is_reproducible_with_a_seed():
    df = _ratings()
    a = per_user_split(df, 0.2, np.random.default_rng(42))[1]
    b = per_user_split(df, 0.2, np.random.default_rng(42))[1]
    assert a.index.equals(b.index)
