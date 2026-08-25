"""Table-Driven Policy Tournament Package for StreamCart.

Provides PolicySpec, POLICY_TABLE, PolicyTournamentRunner, and TournamentResult.
"""

from streamcart.tournament.runner import PolicyTournamentRunner, TournamentResult
from streamcart.tournament.table import (
    POLICY_TABLE,
    PolicySpec,
    get_policy,
    run_policy_from_spec,
)

__all__ = [
    "POLICY_TABLE",
    "PolicySpec",
    "PolicyTournamentRunner",
    "TournamentResult",
    "get_policy",
    "run_policy_from_spec",
]
