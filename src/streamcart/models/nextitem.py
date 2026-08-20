"""Next-item models: popularity, co-visitation, first-order Markov + eval ladder.

Usage (train):
    python -m streamcart.models.nextitem
"""

from __future__ import annotations

import logging
import pickle

import mlflow
import numpy as np
import pandas as pd

from streamcart.settings import get_config, get_settings, resolve_path

logger = logging.getLogger(__name__)


def fit_models(train: pd.DataFrame, n_items: int) -> dict:
    popularity = np.bincount(train["item"], minlength=n_items).astype(float)
    popularity /= popularity.sum()

    covis = np.zeros((n_items, n_items))
    markov = np.zeros((n_items, n_items))
    for _, session in train.groupby("session_id"):
        items = session.sort_values("position")["item"].to_numpy()
        for i in range(len(items)):
            for j in range(i + 1, min(i + 4, len(items))):  # proximity-weighted co-vis
                weight = 1.0 / (j - i)
                covis[items[i], items[j]] += weight
                covis[items[j], items[i]] += weight
            if i + 1 < len(items):
                markov[items[i], items[i + 1]] += 1.0
    return {"popularity": popularity, "covis": covis, "markov": markov}


def recommend(models: dict, current_item: int, model_name: str, top_k: int) -> list[int]:
    if model_name == "popularity":
        scores = models["popularity"].copy()
    else:
        scores = models[model_name][current_item].copy()
        if scores.sum() == 0:
            scores = models["popularity"].copy()
    scores[current_item] = -1
    return np.argsort(-scores)[:top_k].tolist()


def evaluate(models: dict, test: pd.DataFrame, top_k: int) -> dict:
    hits = {name: 0 for name in ["popularity", "covis", "markov"]}
    rr = dict.fromkeys(hits, 0.0)
    n = 0
    for _, session in test.groupby("session_id"):
        items = session.sort_values("position")["item"].to_numpy()
        for i in range(len(items) - 1):
            current, nxt = int(items[i]), int(items[i + 1])
            n += 1
            for name in hits:
                recs = recommend(models, current, name, top_k)
                if nxt in recs:
                    hits[name] += 1
                    rr[name] += 1.0 / (recs.index(nxt) + 1)
    return {
        **{f"hit{top_k}_{name}": round(hits[name] / n, 4) for name in hits},
        **{f"mrr_{name}": round(rr[name] / n, 4) for name in hits},
        "n_eval_transitions": n,
    }


def train() -> dict:
    cfg = get_config()
    df = pd.read_parquet(resolve_path(cfg["data"]["processed_dir"]) / "sessions.parquet")
    n_items = cfg["data"]["n_items"]

    session_ids = df["session_id"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(session_ids)
    n_test = int(len(session_ids) * cfg["recs"]["test_frac"])
    test_ids = set(session_ids[:n_test].tolist())
    train_df = df[~df["session_id"].isin(test_ids)]
    test_df = df[df["session_id"].isin(test_ids)]

    models = fit_models(train_df, n_items)
    metrics = evaluate(models, test_df, cfg["recs"]["top_k"])

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(cfg["eval"]["experiment_name"])
    with mlflow.start_run(run_name="next-item"):
        mlflow.log_params({"n_items": n_items, "n_sessions": int(df["session_id"].nunique())})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, int | float)})
    logger.info("next-item %s", metrics)

    artifacts = resolve_path(cfg["data"]["artifacts_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)
    with open(artifacts / "models.pkl", "wb") as f:
        pickle.dump({"models": models, "metrics": metrics, "n_items": n_items}, f)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train()
