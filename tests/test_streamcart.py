"""Planted transitions, model ladder, bandit regret ordering, API contract."""

from __future__ import annotations

import numpy as np

from streamcart.bandits.sim import run_policy


def test_generator_follows_planted_kernel(sessions):
    df, kernel, _ = sessions
    transitions = np.zeros_like(kernel)
    for _, session in df.groupby("session_id"):
        items = session.sort_values("position")["item"].to_numpy()
        import itertools

        for a, b in itertools.pairwise(items):
            transitions[a, b] += 1
    row_sums = transitions.sum(axis=1, keepdims=True)
    observed = transitions / np.maximum(row_sums, 1)
    busy = row_sums[:, 0] > 50
    corr = np.corrcoef(observed[busy].ravel(), kernel[busy].ravel())[0, 1]
    assert corr > 0.6  # noise (15% random jumps) keeps it below perfect


def test_model_ladder_ordering(trained):
    m = trained["metrics"]
    assert m["hit5_markov"] > m["hit5_covis"] > m["hit5_popularity"]
    assert m["hit5_markov"] <= 0.9  # exploration noise is irreducible
    assert m["hit5_popularity"] >= 0.01


def test_bandit_regret_ordering(trained):
    b = trained["bandits"]
    assert b["regret_thompson"] < b["regret_random"] * 0.35
    assert b["regret_ucb1"] < b["regret_random"]
    assert b["regret_epsilon_greedy"] < b["regret_random"]


def test_thompson_converges_to_best_arm():
    ctrs = np.array([0.02, 0.05, 0.09])
    rng = np.random.default_rng(0)
    regret = run_policy("thompson", ctrs, horizon=4000, rng=rng)
    late = regret[-500:]
    assert late.mean() < 0.01  # mostly pulling the best arm by the end


def test_api_contract(api_client):
    assert api_client.get("/health").json() == {"status": "ok"}

    recs = api_client.post("/recommend", json={"session": [3, 17], "top_k": 5}).json()
    assert set(recs["recommendations"]) == {"popularity", "covis", "markov"}
    assert len(recs["recommendations"]["markov"]) == 5
    assert api_client.post("/recommend", json={"session": [99999]}).status_code == 422

    summary = api_client.get("/models/summary").json()
    assert "hit5_markov" in summary["metrics"]

    bandits = api_client.get("/bandit/results").json()
    assert set(bandits["curves"]) == {"random", "epsilon_greedy", "ucb1", "thompson"}
