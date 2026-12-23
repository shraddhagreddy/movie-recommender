"""Streamlit web app for the hybrid movie recommender.

    streamlit run app.py

On first launch it downloads MovieLens 100K and trains both models (about a minute);
after that everything is cached in memory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import torch

from recommender.bpr import BPRMF, train_bpr
from recommender.data import GENRES, build_dataset
from recommender.metrics import mae, ranking_full_catalog, ranking_on_test_items, rmse
from recommender.models import build_model, init_from_mf
from recommender.trainer import predict, train
import ui

st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Downloading MovieLens 100K and training the three models (first launch only, about a minute)...")
def load():
    torch.manual_seed(42)
    ds = build_dataset("data", seed=42)
    mf, _ = train(build_model("mf", ds), ds, lr=2e-3, reg=0.1, verbose=False)
    neumf = init_from_mf(build_model("neumf", ds, dropout=0.2), mf)
    neumf, _ = train(neumf, ds, lr=1e-3, reg=0.05, verbose=False)
    bpr, _ = train_bpr(BPRMF(ds.n_users, ds.n_items, dim=64), ds, verbose=False)
    bpr_scores = bpr.score_matrix()

    items = np.arange(ds.n_items)
    rows = []
    item_mean = ds.train.groupby("item").rating.mean()
    base = ds.test.item.map(item_mean).fillna(ds.global_mean).values
    pop = np.bincount(ds.train.item.values, minlength=ds.n_items).astype(float)
    candidates = [("Baseline (item average / most popular)", base, lambda u: pop)]
    for name, m in [("Matrix factorisation", mf), ("Hybrid NeuMF", neumf)]:
        p = predict(m, ds.test.user.values, ds.test.item.values)
        candidates.append((name, p, lambda u, m=m: predict(m, np.full(ds.n_items, u), items)))
    # BPR ranks movies instead of predicting stars, so it has no rating error
    candidates.append(("Ranking model (BPR)", None, lambda u: bpr_scores[u]))
    for name, p, score_fn in candidates:
        fc = ranking_full_catalog(score_fn, ds.train, ds.test, ds.n_items, k=10)
        row = {"Model": name, "RMSE": np.nan, "MAE": np.nan,
               "Precision@10 (held-out movies)": np.nan, "NDCG@10 (held-out movies)": np.nan,
               "Precision@10 (full catalogue)": fc["precision@10"],
               "Recall@10 (full catalogue)": fc["recall@10"]}
        if p is not None:
            ti = ranking_on_test_items(ds.test, p, k=10)
            row.update({"RMSE": rmse(ds.test.rating, p), "MAE": mae(ds.test.rating, p),
                        "Precision@10 (held-out movies)": ti["precision@10"],
                        "NDCG@10 (held-out movies)": ti["ndcg@10"]})
        rows.append(row)

    idx2item = {v: k for k, v in ds.item2idx.items()}
    movies = pd.DataFrame({"item": items, "item_id": [idx2item[i] for i in items]})
    if ds.movies is not None:
        movies = movies.merge(ds.movies[["item_id", "title"] + GENRES], on="item_id", how="left")
        movies["genres"] = movies[GENRES].apply(
            lambda r: ", ".join(g for g in GENRES if r[g] == 1 and g != "unknown"), axis=1)
    else:
        movies["title"] = "Movie " + movies.item_id.astype(str)
        movies["genres"] = ""
    all_ratings = pd.concat([ds.train, ds.val])
    stats = all_ratings.groupby("item").rating.agg(["count", "mean"])
    movies["n_ratings"] = movies.item.map(stats["count"]).fillna(0).astype(int)
    movies["avg_rating"] = movies.item.map(stats["mean"]).round(2)
    models = {"Ranking model (BPR)": bpr, "Hybrid NeuMF": neumf, "Matrix factorisation": mf}
    return ds, models, pd.DataFrame(rows), movies


ds, models, results, movies = load()

REPO_URL = "https://github.com/shraddhagreddy/movie-recommender"
PORTFOLIO_URL = "https://shraddhagreddy.github.io"

n_ratings = len(ds.train) + len(ds.val) + len(ds.test)
base_rmse = results.RMSE.iloc[0]
best_rmse = results.RMSE.iloc[1:].min()
st.markdown(ui.hero(n_ratings, ds.n_users, ds.n_items, 100 * (base_rmse - best_rmse) / base_rmse),
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Settings")
    st.caption("These apply to both recommendation tabs.")
    model_name = st.radio("Model", list(models), index=0,
                          help="The ranking model is best at choosing which films to show. "
                               "The other two predict star ratings.")
    n = st.slider("Number of recommendations", 5, 25, 10)
    min_ratings = st.slider("Only recommend movies with at least this many ratings", 1, 100, 20,
                            help="Filters out obscure films whose predicted score rests on one or two ratings.")

model = models[model_name]
tab_user, tab_like, tab_about = st.tabs(["For a viewer", "More like these", "How it works"])

with tab_user:
    st.markdown('<p class="mr-lead">Each of the 943 MovieLens viewers rated at least 20 movies. Pick one '
                "to see what the model recommends, next to the films they loved most. "
                "Open the sidebar (top left) to switch models or change how many results you get.</p>",
                unsafe_allow_html=True)
    pick_col, _ = st.columns([1, 2])
    with pick_col:
        user_id = st.number_input("Viewer id (1 to 943)", min_value=1, max_value=ds.n_users, value=196)
    u = ds.user2idx[int(user_id)]
    seen = ds.train[ds.train.user == u]
    is_ranker = isinstance(model, BPRMF)
    if is_ranker:
        scores = model.score_matrix()[u]
    else:
        scores = predict(model, np.full(ds.n_items, u), np.arange(ds.n_items))
    mask = (~movies.item.isin(seen.item)) & (movies.n_ratings >= min_ratings)
    recs = movies[mask].assign(predicted=scores[mask.values]).nlargest(n, "predicted")
    if is_ranker:  # show how strongly each pick beats the other candidates, from 0 to 1
        cand = scores[mask.values]
        recs = recs.assign(match=[(cand < s).mean() for s in recs.predicted])

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f'<div class="mr-h">Viewer {int(user_id)} loved</div>'
                    '<p class="mr-note">Their highest-rated films in the training data</p>',
                    unsafe_allow_html=True)
        fav = seen.sort_values("rating", ascending=False).head(10).merge(movies, on="item")
        rows = [ui.movie_row(i + 1, r.title, r.genres, ui.stars(r.rating))
                for i, r in enumerate(fav.itertuples())]
        st.markdown(ui.movie_list(rows), unsafe_allow_html=True)
    with right:
        st.markdown(f'<div class="mr-h">Top {n} picks for them</div>'
                    f'<p class="mr-note">Films they haven\'t rated yet, ranked by {model_name}</p>',
                    unsafe_allow_html=True)
        if is_ranker:
            rows = [ui.movie_row(i + 1, r.title, r.genres,
                                 ui.score_block(r.match, "match", r.match))
                    for i, r in enumerate(recs.itertuples())]
        else:
            rows = [ui.movie_row(i + 1, r.title, r.genres,
                                 ui.score_block(r.predicted, "predicted", (r.predicted - 1) / 4))
                    for i, r in enumerate(recs.itertuples())]
        st.markdown(ui.movie_list(rows), unsafe_allow_html=True)

with tab_like:
    st.markdown('<p class="mr-lead">Pick a few films you enjoy. The app finds the films whose learned '
                "embeddings sit closest to yours (item-to-item similarity from the matrix "
                "factorisation model).</p>", unsafe_allow_html=True)
    popular = movies[movies.n_ratings >= 50].sort_values("n_ratings", ascending=False)
    picks = st.multiselect("Films you like", popular.title.tolist(), max_selections=10,
                           placeholder="Start typing a title, for example Star Wars")
    if picks:
        Q = models["Matrix factorisation"].Q.weight.detach().numpy()
        Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
        chosen = movies[movies.title.isin(picks)].item.values
        sim = Qn @ Qn[chosen].mean(0)
        cand = movies[(~movies.item.isin(chosen)) & (movies.n_ratings >= min_ratings)]
        cand = cand.assign(similarity=sim[cand.item.values]).nlargest(n, "similarity")
        st.markdown(f'<div class="mr-h">{len(cand)} films like your picks</div>'
                    '<p class="mr-note">Similarity runs from 0 to 1; the bar shows it</p>',
                    unsafe_allow_html=True)
        rows = [ui.movie_row(i + 1, r.title, r.genres,
                             ui.score_block(r.similarity, f"avg {r.avg_rating:.1f}★", r.similarity))
                for i, r in enumerate(cand.itertuples())]
        st.markdown(ui.movie_list(rows), unsafe_allow_html=True)
    else:
        st.markdown('<div class="mr-empty">Choose one or more films above to get recommendations.</div>',
                    unsafe_allow_html=True)

with tab_about:
    st.markdown('<div class="mr-h">The model</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="mr-cards">
  <div class="mr-card"><h4>Matrix factorisation</h4><p>rating ≈ global mean + user bias + movie bias
  + user · movie factors. The classic baseline.</p></div>
  <div class="mr-card"><h4>Hybrid NeuMF</h4><p>A matrix factorisation branch and a neural branch that
  learns non-linear user–movie patterns, fused by a final layer. Genres feed into the movie side.</p></div>
  <div class="mr-card"><h4>Ranking model (BPR)</h4><p>Trained to rank, not to predict stars: for
  every film a viewer rated, it learns to score it above a film they haven't rated (Rendle et al., 2009).
  It is the best of the three at picking films from the whole catalogue.</p></div>
  <div class="mr-card"><h4>Training</h4><p>Adam, MSE loss, L2 regularisation and early stopping on a
  validation split. The hybrid starts from the trained MF weights (He et al., 2017).</p></div>
  <div class="mr-card"><h4>Evaluation</h4><p>20% of each viewer's ratings are held out. A film counts
  as relevant if it was rated 4 or higher.</p></div>
</div>""", unsafe_allow_html=True)
    st.markdown('<div class="mr-h" style="margin-top:22px">Test-set results</div>'
                '<p class="mr-note">Best value in each column is highlighted. Lower is better for RMSE and MAE. A dash means the measure doesn\'t apply.</p>',
                unsafe_allow_html=True)
    table = results.rename(columns={
        "Precision@10 (held-out movies)": "P@10 held-out",
        "NDCG@10 (held-out movies)": "NDCG@10 held-out",
        "Precision@10 (full catalogue)": "P@10 full catalogue",
        "Recall@10 (full catalogue)": "R@10 full catalogue"})
    st.markdown(ui.results_table(table, {"RMSE", "MAE"}), unsafe_allow_html=True)
    st.caption("“Held-out” ranks each viewer's test movies. “Full catalogue” ranks every unseen "
               "movie, which is much harder. Popularity is a strong baseline there because rating-trained "
               "models over-score rarely rated films. The ranking model is trained for exactly this "
               "task, which is why it wins there.")

st.markdown(ui.footer(REPO_URL, PORTFOLIO_URL), unsafe_allow_html=True)
