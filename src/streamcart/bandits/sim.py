"""Bandit slot-allocation simulator: epsilon-greedy vs UCB1 vs Thompson vs baselines.

Usage:
    python -m streamcart.bandits.sim
"""

from __future__ import annotations

import logging
import pickle

import mlflow
import numpy as np

from streamcart.settings import get_config, get_settings, resolve_path

logger = logging.getLogger(__name__)


def run_policy(
    policy: str, ctrs: np.ndarray, horizon: int, rng, epsilon: float = 0.1
) -> np.ndarray:
    """Returns per-step regret; policies share the same reward randomness style."""
    k = len(ctrs)
    best = ctrs.max()
    pulls = np.zeros(k)
    wins = np.zeros(k)
    regret = np.zeros(horizon)

    for t in range(horizon):
        if policy == "random":
            arm = int(rng.integers(k))
        elif policy == "epsilon_greedy":
            if t < k or rng.random() < epsilon:
                arm = int(rng.integers(k))
            else:
                arm = int(np.argmax(wins / np.maximum(pulls, 1)))
        elif policy == "ucb1":
            if t < k:
                arm = t
            else:
                means = wins / np.maximum(pulls, 1)
                bonus = np.sqrt(2 * np.log(t + 1) / np.maximum(pulls, 1))
                arm = int(np.argmax(means + bonus))
        elif policy == "thompson":
            samples = rng.beta(wins + 1, pulls - wins + 1)
            arm = int(np.argmax(samples))
        else:
            raise ValueError(policy)

        reward = float(rng.random() < ctrs[arm])
        pulls[arm] += 1
        wins[arm] += reward
        regret[t] = best - ctrs[arm]
    return regret


def simulate() -> dict:
    cfg = get_config()["bandit"]
    ctrs = np.array(cfg["true_ctrs"], dtype=float)
    horizon, reps = cfg["horizon"], cfg["reps"]
    policies = ["random", "epsilon_greedy", "ucb1", "thompson"]

    curves, summary = {}, {}
    checkpoints = np.unique(np.geomspace(10, horizon, 40, dtype=int))
    for policy in policies:
        cumulative = np.zeros((reps, horizon))
        for rep in range(reps):
            rng = np.random.default_rng(1000 + rep)
            cumulative[rep] = np.cumsum(run_policy(policy, ctrs, horizon, rng, cfg["epsilon"]))
        mean_curve = cumulative.mean(axis=0)
        curves[policy] = {
            "t": checkpoints.tolist(),
            "regret": np.round(mean_curve[checkpoints - 1], 2).tolist(),
        }
        summary[f"regret_{policy}"] = round(float(mean_curve[-1]), 1)
    return {"curves": curves, "summary": summary, "true_ctrs": ctrs.tolist()}


def main() -> dict:
    cfg = get_config()
    result = simulate()

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(cfg["eval"]["experiment_name"])
    with mlflow.start_run(run_name="bandit-sim"):
        mlflow.log_params({"horizon": cfg["bandit"]["horizon"], "reps": cfg["bandit"]["reps"]})
        mlflow.log_metrics(result["summary"])
    logger.info("bandit-sim %s", result["summary"])

    artifacts = resolve_path(cfg["data"]["artifacts_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)
    with open(artifacts / "bandits.pkl", "wb") as f:
        pickle.dump(result, f)
    return result["summary"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
