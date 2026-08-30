<div align="center">

<img src="docs/brand/banner.svg" alt="StreamCart — Session Recommendations & Bandit Slot Allocation" width="720">

</div>

# StreamCart — Session Recommendations & Bandit Slot Allocation

**Decide what to show a shopper next, and which product slot to bet on.** StreamCart pairs two classic e-commerce problems on one synthetic clickstream: a session-based **next-item recommender** (popularity, co-visitation, first-order Markov) and a **multi-armed bandit** that learns which homepage slots convert best while it runs. Exploration policies are declared as plain data rows in a policy table, so a new policy is a new row — not a new branch in the simulation loop.

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

> **Portfolio project.** Built to demonstrate recommendation baselines, bandit methodology, and a table-driven simulation pattern on synthetic clickstream data. Not hardened for production use.

---

## The problem

Two everyday storefront decisions, one code base:

1. **"What should this session see next?"** A shopper clicks a few items. Which items should we recommend? Simple, strong baselines — what's popular, what's co-viewed, what usually follows — are often the honest starting point before anything fancier.
2. **"Which slot should we bet on?"** A homepage has a handful of product slots with unknown click-through rates. Show the wrong one and you lose conversions; over-explore and you also lose conversions. A bandit balances the two automatically, and the fair way to compare bandit policies is to run them all against *identical* reward randomness.

StreamCart implements both on a generated clickstream with a **planted transition structure**, so the recommenders have real (partially learnable) signal and the bandit has known true CTRs to measure regret against.

## What it does

- Generates synthetic shopping sessions whose "next click" follows a planted item-to-item transition kernel (category affinity + bought-together links + popularity + exploration noise).
- Fits three next-item models and scores them on held-out session transitions with `hit@k` and MRR.
- Runs an epsilon-greedy / UCB1 / Thompson / random bandit over many replications and records cumulative-regret curves.
- Serves everything over a small FastAPI service and a Streamlit demo with three tabs: next-item recommendations, the model ladder, and the bandit "regret race".

## How it works

```mermaid
flowchart TD
    G["scripts/make_sessions.py<br/>synthetic clickstream + planted kernel"] --> P["data/processed/sessions.parquet"]
    P --> M["models.nextitem<br/>popularity · co-visitation · Markov"]
    P --> B["bandits.sim<br/>random · ε-greedy · UCB1 · Thompson"]
    M --> A1["data/artifacts/models.pkl"]
    B --> A2["data/artifacts/bandits.pkl"]
    A1 --> API["FastAPI service"]
    A2 --> API
    API --> UI["Streamlit demo<br/>recs · ladder · regret race"]
    M -.-> ML["MLflow runs"]
    B -.-> ML
```

The recommenders and bandit are trained offline, pickled into `data/artifacts/`, and the API loads them lazily (returning `503` until the artifacts exist). MLflow logs metrics for each run.

### Table-Driven Policy Tournament

The bandit side also ships a small architectural idea worth its own module. Instead of embedding `if policy == "ucb1"` branches throughout the simulation, every exploration policy is a declarative row in a single `POLICY_TABLE`:

```python
POLICY_TABLE = [
    PolicySpec(name="random",         description="Uniform random baseline", params={}),
    PolicySpec(name="epsilon_greedy", description="ε-greedy exploration",     params={"epsilon": 0.10}),
    PolicySpec(name="ucb1",           description="UCB1 upper confidence bound", params={}),
    PolicySpec(name="thompson",       description="Thompson sampling (Beta posterior)", params={}),
]
```

A generic `PolicyTournamentRunner` iterates the table, giving each policy the **same per-replication RNG seed** so comparisons are fair — differences reflect the algorithm, not the luck of the draw. Results come back ranked by mean cumulative regret. Adding a policy means appending a row (plus its branch in `run_policy_from_spec`), not rewriting the runner.

## Methodology

The recommenders are deliberately simple, interpretable baselines:

- **Popularity** — global item frequency, session-agnostic.
- **Co-visitation** — proximity-weighted counts of items seen together within a short window of the session.
- **First-order Markov** — empirical `P(next | current)` transition matrix, falling back to popularity for unseen contexts.

The bandit policies operate on Bernoulli (click / no-click) rewards.

**UCB1** selects, at timestep $t$, the arm maximising an optimism bonus:

$$i^\* = \arg\max_i \left( \hat{\mu}_i + \sqrt{\frac{2 \ln t}{N_i}} \right)$$

**Thompson sampling** draws from the Beta-conjugate posterior after $w_i$ wins and $l_i$ losses and picks the arm with the highest sample:

$$\theta_i \sim \text{Beta}(w_i + 1,\; l_i + 1)$$

**Cumulative regret** over horizon $T$, the quantity the tournament ranks by (lower is better):

$$R(T) = \sum_{t=1}^{T} \left( \mu^\* - \mu_{a_t} \right), \qquad \mu^\* = \max_i \text{CTR}_i$$

## Getting started

```bash
make install                 # uv sync --group dev

uv run python scripts/make_sessions.py     # generate synthetic sessions
uv run python -m streamcart.models.nextitem   # train + score recommenders
uv run python -m streamcart.bandits.sim       # run the bandit simulation

make api                     # FastAPI on http://localhost:8420
make ui                      # Streamlit demo on http://localhost:8921
```

Optional MLflow UI for the logged runs:

```bash
make mlflow                  # http://localhost:5043
```

Or with Docker:

```bash
make docker-up               # docker compose up --build -d  (API 8420, UI 8921)
make docker-down
```

### Use the tournament directly

```python
import numpy as np
from streamcart.tournament import PolicyTournamentRunner

ctrs = np.array([0.02, 0.03, 0.05, 0.09])   # illustrative slot CTRs (synthetic)
runner = PolicyTournamentRunner(ctrs=ctrs, horizon=5000, replications=30, base_seed=42)

for r in runner.run():   # ranked by mean cumulative regret, lower is better
    print(f"#{r.final_rank} {r.policy_name:15s} "
          f"regret {r.cumulative_regret_mean:.1f} ± {r.cumulative_regret_std:.1f}")
```

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/recommend` | Next-item recommendations for a session, from all three models |
| `GET` | `/models/summary` | Held-out evaluation metrics for the recommenders |
| `GET` | `/bandit/results` | Regret curves and summary per bandit policy |

`/recommend`, `/models/summary`, and `/bandit/results` return `503` until the training artifacts exist (run the pipeline commands above first).

## Evaluation

Everything is measured on synthetic data with a known planted structure, so there is a real ground truth to score against — but the numbers depend on the seed and config and are not benchmarks, so they are not reproduced here.

- **Recommenders** — held out 20% of sessions and score every `current → next` transition with `hit@5` and MRR per model. Reproduce with `uv run python -m streamcart.models.nextitem`; metrics are printed, logged to MLflow, and served at `/models/summary`.
- **Bandit** — 8 synthetic slot CTRs, horizon 20,000, averaged over 20 replications; cumulative-regret curves per policy. Reproduce with `uv run python -m streamcart.bandits.sim` (served at `/bandit/results`).

The test suite additionally asserts the *ordering* expectations that make these methods correct (e.g. the Markov model beats popularity, and the smart bandit policies beat the random baseline) rather than any fixed magnitude.

## Testing

```bash
make test                    # uv run pytest --cov
```

- `test_streamcart.py` — clickstream generator follows the planted kernel, model-ladder ordering, bandit regret ordering, Thompson convergence, and the API contract.
- `test_policy_tournament.py` — policy table contents, `get_policy` lookup, per-policy regret length, tournament ranking, and Thompson beating random in the tournament.

## Limitations

- Data is fully synthetic; the planted kernel makes the task learnable by construction, so metrics do not transfer to real clickstreams.
- Recommenders are frequency-based baselines (no embeddings, sequence models, or session context beyond the last item).
- The bandit assumes stationary CTRs and Bernoulli rewards — no drift, seasonality, or contextual features.
- The API serves pre-computed artifacts; there is no online learning loop or model retraining service.

## Project structure

```
src/streamcart/
├── models/       # next-item recommenders (popularity, co-visitation, Markov) + eval
├── bandits/      # bandit slot-allocation simulator and regret curves
├── tournament/   # table-driven policy declaration (table.py) + generic runner (runner.py)
├── api/          # FastAPI app (main:app) and routes
├── ui/           # Streamlit demo
└── settings.py   # config + path resolution
scripts/          # make_sessions.py — synthetic clickstream generator
configs/          # config.yaml — items, sessions, bandit CTRs, horizon
```

## License

MIT

---

<div align="center">

**Jackson Marcus** · Senior AI & Machine Learning Engineer

[![GitHub](https://img.shields.io/badge/GitHub-jackson--marcus-181717?logo=github&logoColor=white)](https://github.com/jackson-marcus)
[![Email](https://img.shields.io/badge/Email-contact-D14836?logo=gmail&logoColor=white)](mailto:wajahatanees41@gmail.com)

</div>
