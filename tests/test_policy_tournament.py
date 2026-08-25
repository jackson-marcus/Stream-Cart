"""Unit tests for Table-Driven Policy Tournament in StreamCart."""

from __future__ import annotations

import numpy as np
import pytest

from streamcart.tournament import (
    POLICY_TABLE,
    PolicyTournamentRunner,
    get_policy,
    run_policy_from_spec,
)


@pytest.fixture
def three_arm_ctrs() -> np.ndarray:
    return np.array([0.05, 0.20, 0.35])


def test_policy_table_contains_required_policies():
    names = {p.name for p in POLICY_TABLE}
    assert "random" in names
    assert "epsilon_greedy" in names
    assert "ucb1" in names
    assert "thompson" in names


def test_get_policy_found_and_not_found():
    spec = get_policy("ucb1")
    assert spec.name == "ucb1"

    with pytest.raises(KeyError):
        get_policy("nonexistent_policy")


def test_run_policy_from_spec_returns_correct_length(three_arm_ctrs):
    spec = get_policy("epsilon_greedy")
    rng = np.random.default_rng(99)
    regret = run_policy_from_spec(spec, three_arm_ctrs, horizon=500, rng=rng)
    assert regret.shape == (500,)
    assert all(r >= 0.0 for r in regret)


def test_tournament_runner_ranks_all_policies(three_arm_ctrs):
    runner = PolicyTournamentRunner(
        ctrs=three_arm_ctrs,
        horizon=500,
        replications=5,
        base_seed=7,
    )
    results = runner.run()

    assert len(results) == len(POLICY_TABLE)
    ranks = [r.final_rank for r in results]
    assert sorted(ranks) == list(range(1, len(POLICY_TABLE) + 1))


def test_thompson_beats_random_in_tournament(three_arm_ctrs):
    runner = PolicyTournamentRunner(
        ctrs=three_arm_ctrs,
        horizon=2000,
        replications=10,
        base_seed=42,
    )
    results = runner.run()

    by_name = {r.policy_name: r for r in results}
    assert by_name["thompson"].final_rank < by_name["random"].final_rank
    assert by_name["thompson"].cumulative_regret_mean < by_name["random"].cumulative_regret_mean
