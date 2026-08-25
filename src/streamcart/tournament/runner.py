"""Table-Driven Policy Tournament Runner.

Executes every PolicySpec row from the policy table against identical reward randomness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from streamcart.tournament.table import POLICY_TABLE, PolicySpec, run_policy_from_spec


@dataclass(frozen=True)
class TournamentResult:
    """Aggregate result for a single policy across Monte Carlo replications."""

    policy_name: str
    cumulative_regret_mean: float
    cumulative_regret_std: float
    final_rank: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy_name,
            "cumulative_regret_mean": round(self.cumulative_regret_mean, 2),
            "cumulative_regret_std": round(self.cumulative_regret_std, 2),
            "rank": self.final_rank,
        }


class PolicyTournamentRunner:
    """Generic tournament runner that benchmarks all registered policy table rows."""

    def __init__(
        self,
        ctrs: np.ndarray,
        horizon: int = 2000,
        replications: int = 20,
        base_seed: int = 42,
        policy_table: list[PolicySpec] | None = None,
    ) -> None:
        self.ctrs = ctrs
        self.horizon = horizon
        self.replications = replications
        self.base_seed = base_seed
        self.policy_table = policy_table if policy_table is not None else POLICY_TABLE

    def run(self) -> list[TournamentResult]:
        """Executes all policies in the table using identical per-replication seeds."""
        cumulative_by_policy: dict[str, list[float]] = {p.name: [] for p in self.policy_table}

        for rep in range(self.replications):
            for spec in self.policy_table:
                rng = np.random.default_rng(self.base_seed + rep)
                regret = run_policy_from_spec(spec, self.ctrs, self.horizon, rng)
                cumulative_by_policy[spec.name].append(float(np.sum(regret)))

        results: list[tuple[str, float, float]] = []
        for spec in self.policy_table:
            vals = np.array(cumulative_by_policy[spec.name])
            results.append((spec.name, float(vals.mean()), float(vals.std())))

        # Sort by ascending cumulative regret (lower is better)
        results.sort(key=lambda r: r[1])

        return [
            TournamentResult(
                policy_name=name,
                cumulative_regret_mean=mean,
                cumulative_regret_std=std,
                final_rank=rank,
            )
            for rank, (name, mean, std) in enumerate(results, 1)
        ]
