# Hybrid Movie Recommender (MovieLens 100K)

**🔗 Live demo: [movie-recommender-shraddha.streamlit.app](https://movie-recommender-shraddha.streamlit.app/)**

<!-- To add a screenshot: save it as screenshot.png in this folder and delete the arrows around the next line -->
![App screenshot](screenshot.png)

A movie recommendation engine that combines **matrix factorisation** with a **neural network** (a hybrid Neural Matrix Factorisation / NeuMF model), trained on the MovieLens 100K dataset and evaluated with **RMSE** (rating accuracy) and **Precision@K** (top-K recommendation quality).

## Quick start

```bash
pip install -r requirements.txt
python train.py                # downloads MovieLens 100K, trains both models (~15 s on a laptop CPU)
python recommend.py --user 196 # top-10 movies for user 196
```

`train.py` downloads the dataset from GroupLens into `data/ml-100k/` the first time it runs. It saves the trained models and a `results.json` file in `artifacts/`.

## Web app

```bash
streamlit run app.py   # opens http://localhost:8501
```

The app has three tabs:
- **Recommend for a user:** any of the 943 MovieLens users, with their favourite movies shown beside their recommendations.
- **Movies like the ones I pick:** choose films you enjoy and get similar ones, based on the learned movie embeddings.
- **How it works & results:** the model and the test-set metrics.

On first launch it downloads the data and trains both models (about a minute), then caches everything.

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
| Training | `recommender/trainer.py` | Adam with MSE loss. L2 regularisation applies only to the embeddings used in each mini-batch. Early stopping on a validation split. |
| Metrics | `recommender/metrics.py` | RMSE, MAE, Precision@K, Recall@K and NDCG@K, under two ranking protocols (below). |

**Data split:** 20% of each user's ratings are held out for testing. A further 10% of the remainder is used for validation and early stopping. Every user appears in training, and the split is seeded so it can be reproduced.

## Results

Mean ± std over 3 random splits (seeds 42, 1, 2), K = 10, and a movie counts as "relevant" if the user rated it ≥ 4.

| Model | RMSE ↓ | MAE ↓ | Precision@10 (test items) | NDCG@10 (test items) | Precision@10 (full catalogue) | Recall@10 (full catalogue) |
|---|---|---|---|---|---|---|
| Baseline: item average / most popular | 1.025 ± 0.002 | 0.817 ± 0.001 | 0.678 ± 0.004 | 0.834 ± 0.004 | **0.123 ± 0.001** | **0.133 ± 0.002** |
| Biased matrix factorisation | 0.916 ± 0.004 | 0.723 ± 0.002 | **0.692 ± 0.005** | **0.855 ± 0.006** | 0.069 ± 0.000 | 0.052 ± 0.001 |
| Hybrid NeuMF (MF + neural net) | **0.914 ± 0.004** | **0.719 ± 0.003** | 0.691 ± 0.004 | 0.853 ± 0.006 | 0.068 ± 0.001 | 0.052 ± 0.002 |

*These numbers come from the ratings only (no genre features). The genre branch switches on automatically when the full dataset is downloaded, so a fresh run of `python train.py` (and the live demo) may give slightly different numbers.*

**The two Precision@K protocols**

* **Test items:** each user's held-out movies are ranked by predicted rating. This measures whether the model puts the movies the user actually liked first. It's the standard protocol for explicit-rating models (it's the one the Surprise library uses).
* **Full catalogue:** for each user, all movies they haven't rated in training are ranked. This is closer to real use, and much harder.

**Reading the results**

* Both learned models cut RMSE by about 11% compared with the item-average baseline. The hybrid is consistently, but only slightly, ahead of plain MF on RMSE and MAE. On MovieLens 100K, an RMSE of about 0.91 is in line with well-tuned published MF results.
* On the full-catalogue protocol, simple popularity beats both rating models. This is a well-known effect: a model trained to predict ratings can give a high score to an obscure film with two 5-star ratings, even though few people will ever watch it. `recommend.py` handles this with `--min-ratings` (default 20). The natural next step is to train with a ranking loss on implicit feedback (BPR, or NeuMF with negative sampling, as in the original paper).

## Usage

```bash
python train.py --dim 64 --dropout 0.3 --k 5   # change hyperparameters / K
python train.py --no-pretrain                  # train the hybrid from scratch (no MF warm start)
python train.py --no-genres                    # hybrid without genre features
python recommend.py --user 42 --model mf --n 5 --min-ratings 50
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
│   └── metrics.py        # RMSE, MAE, Precision/Recall/NDCG@K
└── requirements.txt
```

## Reference

He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). *Neural Collaborative Filtering*. WWW '17.
Dataset: F. Maxwell Harper and Joseph A. Konstan (2015). *The MovieLens Datasets: History and Context*. ACM TiiS.

## Author

Shraddha Girish Reddy · [LinkedIn](https://www.linkedin.com/in/shraddha-g-reddy-630b48246)