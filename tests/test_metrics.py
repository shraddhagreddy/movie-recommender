"""Checks of the evaluation code on small cases worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from recommender.metrics import mae, ranking_full_catalog, ranking_on_test_items, rmse


def test_rmse_and_mae():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert mae([0, 0], [3, -4]) == pytest.approx(3.5)


def test_ranking_on_test_items_perfect_and_worst_order():
    test = pd.DataFrame({"user": [0, 0, 0, 0], "item": [0, 1, 2, 3], "rating": [5, 4, 1, 2]})
    best = ranking_on_test_items(test, np.array([5.0, 4.0, 1.0, 2.0]), k=2)
    assert best["precision@2"] == 1.0
    assert best["ndcg@2"] == pytest.approx(1.0)
    worst = ranking_on_test_items(test, np.array([1.0, 2.0, 5.0, 4.0]), k=2)
    assert worst["precision@2"] == 0.0
    assert worst["ndcg@2"] == 0.0


def test_users_without_liked_test_movies_are_skipped():
    test = pd.DataFrame({"user": [0, 0, 1], "item": [0, 1, 2], "rating": [5, 1, 2]})
    res = ranking_on_test_items(test, np.array([5.0, 1.0, 3.0]), k=2)
    assert res["users_evaluated"] == 1


def test_full_catalog_never_recommends_training_movies():
    train = pd.DataFrame({"user": [0, 0], "item": [0, 1], "rating": [5, 5]})
    test = pd.DataFrame({"user": [0], "item": [2], "rating": [5]})
    # the model loves the movies the user already rated; they must be excluded
    scores = np.array([10.0, 9.0, 1.0, 0.0])
    res = ranking_full_catalog(lambda u: scores, train, test, n_items=4, k=1)
    assert res["precision@1"] == 1.0
    assert res["recall@1"] == 1.0


def test_full_catalog_precision_counts_hits_in_top_k():
    train = pd.DataFrame({"user": [0], "item": [0], "rating": [4]})
    test = pd.DataFrame({"user": [0, 0], "item": [1, 2], "rating": [5, 4]})
    scores = np.array([0.0, 3.0, 1.0, 2.0])  # ranks 1, 3, 2 -> one hit in the top 2
    res = ranking_full_catalog(lambda u: scores, train, test, n_items=4, k=2)
    assert res["precision@2"] == 0.5
    assert res["recall@2"] == 0.5
