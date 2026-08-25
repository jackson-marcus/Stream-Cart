"""Table-Driven Policy Tournament - Policy Declaration Table.

Policies are registered as plain data records in a table; the generic runner
executes every policy row against the same reward randomness for fair comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PolicySpec:
    """Declarative record for a single bandit exploration policy."""

    name: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)


# ─── Global Policy Table ───────────────────────────────────────────────────
POLICY_TABLE: list[PolicySpec] = [
    PolicySpec(
        name="random",
        description="Uniform random arm selection. Baseline with O(K) asymptotic regret.",
        params={},
    ),
    PolicySpec(
        name="epsilon_greedy",
        description="Exploit best arm with probability 1-ε; explore uniformly with probability ε.",
        params={"epsilon": 0.10},
    ),
    PolicySpec(
        name="ucb1",
        description="Upper Confidence Bound 1: selects arm maximizing µ̂ + √(2 ln t / Nᵢ).",
        params={},
    ),
    PolicySpec(
        name="thompson",
        description="Thompson Sampling: samples from Beta(wins+1, losses+1) posterior per arm.",
        params={},
    ),
]


def get_policy(name: str) -> PolicySpec:
    """Retrieves a policy spec by name from the global table."""
    for p in POLICY_TABLE:
        if p.name == name:
            return p
    available = [p.name for p in POLICY_TABLE]
    raise KeyError(f"Policy '{name}' not found in table. Available: {available}")


def run_policy_from_spec(
    spec: PolicySpec,
    ctrs: np.ndarray,
    horizon: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generic runner executing a PolicySpec row against the bandit environment."""
    k = len(ctrs)
    best_ctr = ctrs.max()
    pulls = np.zeros(k)
    wins = np.zeros(k)
    regret = np.zeros(horizon)
    epsilon = float(spec.params.get("epsilon", 0.10))

    for t in range(horizon):
        if spec.name == "random":
            arm = int(rng.integers(k))

        elif spec.name == "epsilon_greedy":
            if t < k or rng.random() < epsilon:
                arm = int(rng.integers(k))
            else:
                arm = int(np.argmax(wins / np.maximum(pulls, 1)))

        elif spec.name == "ucb1":
            if t < k:
                arm = t
            else:
                means = wins / np.maximum(pulls, 1)
                bonus = np.sqrt(2.0 * np.log(t + 1) / np.maximum(pulls, 1))
                arm = int(np.argmax(means + bonus))

        elif spec.name == "thompson":
            alpha = wins + 1.0
            beta_vals = pulls - wins + 1.0
            samples = rng.beta(alpha, beta_vals)
            arm = int(np.argmax(samples))

        else:
            raise ValueError(f"Unknown policy name in spec: '{spec.name}'")

        reward = float(rng.random() < ctrs[arm])
        pulls[arm] += 1
        wins[arm] += reward
        regret[t] = best_ctr - ctrs[arm]

    return regret
