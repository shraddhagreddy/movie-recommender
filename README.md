# Hybrid Movie Recommender (MovieLens 100K)

[![tests](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/tests.yml) [![benchmark](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/benchmark.yml/badge.svg)](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/benchmark.yml) [![demo app](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/demo.yml/badge.svg)](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/demo.yml)

**🔗 Live demo: [movie-recommender-shraddha.streamlit.app](https://movie-recommender-shraddha.streamlit.app/)**

<!-- To add a screenshot: save it as screenshot.png in this folder and delete the arrows around the next line -->
![App screenshot](screenshot.png)

A movie recommendation engine that combines **matrix factorisation** with a **neural network** (a hybrid Neural Matrix Factorisation / NeuMF model), trained on the MovieLens 100K dataset and evaluated with **RMSE** (rating accuracy) and **Precision@K** (top-K recommendation quality). A third model, **BPR**, is trained with a ranking loss instead of a rating loss, and it is the best of the four at picking movies from the full catalogue.

## Quick start

```bash
pip install -r requirements.txt
python train.py                # downloads MovieLens 100K, trains all three models (~20 s on a laptop CPU)
python recommend.py --user 196 # top-10 movies for user 196
```

`train.py` downloads the dataset from GroupLens into `data/ml-100k/` the first time it runs. It saves the trained models and a `results.json` file in `artifacts/`.

## Web app

```bash
streamlit run app.py   # opens http://localhost:8501
```

The app has three tabs, and a sidebar to switch between the three models (the BPR ranking model is the default, because it is the best at picking films):
- **Recommend for a user:** any of the 943 MovieLens users, with their favourite movies shown beside their recommendations.
- **Movies like the ones I pick:** choose films you enjoy and get similar ones, based on the learned movie embeddings.
- **How it works & results:** the model and the test-set metrics.

On first launch it downloads the data and trains all three models (about a minute), then caches everything. The `demo app` workflow runs the app headless with Streamlit's AppTest on every change, so a broken page fails on GitHub before it reaches the live demo.

The app is deployed on Streamlit Community Cloud: **[movie-recommender-shraddha.streamlit.app](https://movie-recommender-shraddha.streamlit.app/)**. If it has been idle, it takes about a minute to wake up and retrain.

## How it works

```
                   user id          movie id        movie genres (19-dim multi-hot)
                      │                │                     │
        ┌─────────────┴──────┐  ┌──────┴─────────────┐       │
        │ GMF embeddings     │  │ MLP embeddings     │◄──────┘ (projected & added
        │ p_u, q_i (32-d)    │  │ p'_u, q'_i (32-d)  │          to the item vector)
        └─────────┬──────────┘  └─────────┬──────────┘
            p_u ⊙ q_i              concat → 64 → 32 → 16  (ReLU + dropout)
                  └──────────┬─────────────┘
                       concat → linear
                             │
   predicted rating = global mean + user bias + movie bias + interaction score
```

| Component | File | What it does |
|---|---|---|
| Biased MF | `recommender/models.py` | `r̂ = μ + b_u + b_i + p_u·q_i`. The classic Netflix-prize model and the baseline. |
| Hybrid NeuMF | `recommender/models.py` | A **GMF branch** (matrix factorisation) and an **MLP branch** that learns non-linear user–movie interactions. Their outputs are fused by a final layer. When `u.item` is available, genre features are fed into the item side (content-based signal). |
| Warm start | `init_from_mf()` | The GMF branch and the biases start from the trained MF model. This is the pre-training step from the NeuMF paper (He et al., 2017). The hybrid therefore starts at MF's accuracy, and the neural branch learns what MF misses. |
| BPR ranking model | `recommender/bpr.py` | Matrix factorisation trained to **rank**, not to predict stars. Every rated movie counts as a positive; for each one, a movie the user hasn't rated is sampled and the model learns to score the positive higher (Bayesian Personalised Ranking, Rendle et al., 2009). Early stopping on validation Recall@10 over the full catalogue. |
| Training | `recommender/trainer.py` | Adam with MSE loss. L2 regularisation applies only to the embeddings used in each mini-batch. Early stopping on a validation split. |
| Metrics | `recommender/metrics.py` | RMSE, MAE, Precision@K, Recall@K and NDCG@K, under two ranking protocols (below). |

**Data split:** 20% of each user's ratings are held out for testing. A further 10% of the remainder is used for validation and early stopping. Every user appears in training, and the split is seeded so it can be reproduced.

## Results

Mean ± std over 3 random splits (seeds 42, 1, 2), K = 10, and a movie counts as "relevant" if the user rated it ≥ 4. These numbers come from the [benchmark workflow](https://github.com/shraddhagreddy/movie-recommender/actions/workflows/benchmark.yml), which reruns `python tools/benchmark.py` on GitHub whenever the models change.

| Model | RMSE ↓ | MAE ↓ | Precision@10 (test items) | NDCG@10 (test items) | Precision@10 (full catalogue) | Recall@10 (full catalogue) | NDCG@10 (full catalogue) |
|---|---|---|---|---|---|---|---|
| Baseline: item average / most popular | 1.025 ± 0.002 | 0.817 ± 0.001 | 0.678 ± 0.004 | 0.834 ± 0.004 | 0.123 ± 0.001 | 0.133 ± 0.002 | 0.161 ± 0.002 |
| Biased matrix factorisation | 0.916 ± 0.004 | 0.723 ± 0.002 | **0.692 ± 0.005** | **0.855 ± 0.006** | 0.069 ± 0.000 | 0.052 ± 0.001 | 0.080 ± 0.002 |
| Hybrid NeuMF (MF + neural net + genres) | **0.914 ± 0.004** | **0.719 ± 0.003** | 0.691 ± 0.004 | 0.854 ± 0.007 | 0.068 ± 0.001 | 0.052 ± 0.002 | 0.079 ± 0.003 |
| BPR matrix factorisation (ranking loss) | n/a | n/a | n/a | n/a | **0.180 ± 0.002** | **0.204 ± 0.001** | **0.242 ± 0.004** |

BPR scores are not star ratings, so it has no RMSE and isn't scored on the test-items protocol, which ranks movies the user has already chosen to watch.

**The two Precision@K protocols**

* **Test items:** each user's held-out movies are ranked by predicted rating. This measures whether the model puts the movies the user actually liked first. It's the standard protocol for explicit-rating models (it's the one the Surprise library uses).
* **Full catalogue:** for each user, all movies they haven't rated in training are ranked. This is closer to real use, and much harder.

**Reading the results**

* Both rating models cut RMSE by about 11% compared with the item-average baseline. The hybrid is consistently, but only slightly, ahead of plain MF on RMSE and MAE. On MovieLens 100K, an RMSE of about 0.91 is in line with well-tuned published MF results.
* On the full-catalogue protocol, simple popularity beats both rating models. This is a well-known effect: a model trained to predict ratings can give a high score to an obscure film with two 5-star ratings, even though few people will ever watch it. `recommend.py` handles this with `--min-ratings` (default 20).
* Training for the ranking task fixes this. BPR beats popularity by about **46% on Precision@10** (0.180 vs 0.123) and **53% on Recall@10** (0.204 vs 0.133) over the full catalogue, while the rating models fall well behind it. Its item bias learns popularity, and its user and movie vectors learn each user's taste on top of that.
* The lesson: the loss should match how the system is used. Use the rating models to answer "how much will this user like this movie?" and BPR to answer "which 10 movies should we show?".

## Usage

```bash
python train.py --dim 64 --dropout 0.3 --k 5   # change hyperparameters / K
python train.py --no-pretrain                  # train the hybrid from scratch (no MF warm start)
python train.py --no-genres                    # hybrid without genre features
python recommend.py --user 42 --model mf --n 5 --min-ratings 50
python recommend.py --user 42 --model bpr      # recommendations from the ranking model
python train.py --no-bpr                       # skip BPR
python tools/benchmark.py                      # all models over seeds 42, 1, 2 (mean ± std)
pytest                                         # unit tests
```

Run `python train.py --help` to see every option.

## Project structure

```
movie-recommender/
├── train.py              # train + evaluate, prints a results table, writes artifacts/results.json
├── recommend.py          # top-N recommendations for a user (command line)
├── app.py                # Streamlit web app
├── recommender/
│   ├── data.py           # download, load, id encoding, per-user train/val/test split
│   ├── models.py         # BiasedMF, HybridNeuMF, MF warm start
│   ├── trainer.py        # training loop, early stopping, batched prediction
│   ├── bpr.py            # BPR ranking model, negative sampling, training on Recall@K
│   └── metrics.py        # RMSE, MAE, Precision/Recall/NDCG@K
├── tools/benchmark.py    # runs train.py over several seeds and reports mean ± std
├── tools/app_smoke.py    # runs the Streamlit app headless and checks every model renders
├── tests/                # pytest: metrics, data split, BPR
├── .github/workflows/    # tests on every push; benchmark when the models change
└── requirements.txt
```

## Reference

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). *Neural Collaborative Filtering*. WWW '17.
Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI '09.
Dataset: F. Maxwell Harper and Joseph A. Konstan (2015). *The MovieLens Datasets: History and Context*. ACM TiiS.

## Author

Shraddha Girish Reddy · [LinkedIn](https://www.linkedin.com/in/shraddha-girish-reddy-630b48246)