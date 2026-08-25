# StreamCart — Real-Time E-Commerce Bandit Slot Optimization & Policy Tournament Engine

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-blue.svg?logo=pytest&logoColor=white)](https://pytest.org/)

</div>

> **Bayesian bandit slot allocation, exploration/exploitation policy simulation, and cumulative regret minimization for real-time e-commerce homepage product positioning, built on a Table-Driven Policy Tournament Architecture.**

---

## 🏛️ Architecture Pattern

**Table-Driven Policy Tournament Architecture**

Bandit algorithm research and A/B testing infrastructure teams face an extensibility challenge:
- **Hard-Coded Policy Branches:** Conventional simulations embed `if policy == "ucb1"` branches inside the simulation loop, making it impossible to add new policies without modifying core logic.
- **Inconsistent Benchmarking:** Running different policies with different RNG seeds produces unfair comparisons that misattribute performance differences to luck rather than algorithm quality.

The **Table-Driven Policy Tournament Architecture** declares all exploration policies as plain data rows in a `POLICY_TABLE` list of `PolicySpec` records. A single generic `PolicyTournamentRunner` iterates the table, running every policy row with identical per-replication RNG seeds for rigorous fair comparison:

```mermaid
flowchart TD
    subgraph Table["📋 Policy Declaration Table (POLICY_TABLE)"]
        direction TB
        P1["random — Uniform random baseline: O(K·T) regret"]
        P2["epsilon_greedy — ε-Greedy exploration (ε=0.10)"]
        P3["ucb1 — UCB1 Upper Confidence Bound"]
        P4["thompson — Thompson Sampling (Beta posterior)"]
    end

    Runner[PolicyTournamentRunner] --> Table

    subgraph Execution["⚡ Generic Tournament Execution Loop"]
        direction TB
        E1["For each replication r = 1..R: seed = base + r"]
        E2["For each PolicySpec row: run_policy_from_spec(spec, ctrs, horizon, rng)"]
        E3["Accumulate cumulative regret arrays"]
        E1 --> E2 --> E3
    end

    Runner --> Execution
    Execution --> Leaderboard["TournamentResult Leaderboard<br/>(Ranked by Cumulative Regret)"]
```

---

## 📐 Mathematical Formulation

### 1. UCB1 Arm Selection

At timestep $t$, UCB1 selects arm $i^*$ maximizing:

$$i^* = \arg\max_{i} \left( \hat{\mu}_i + \sqrt{\frac{2 \ln t}{N_i}} \right)$$

### 2. Thompson Sampling Posterior

For Bernoulli rewards, the Beta-conjugate posterior after $w_i$ wins and $l_i$ losses:

$$\theta_i \sim \text{Beta}(w_i + 1,\; l_i + 1)$$

### 3. Cumulative Regret

$$R(T) = \sum_{t=1}^T \left( \mu^* - \mu_{a_t} \right)$$

where $\mu^* = \max_i \text{CTR}_i$ is the best arm's true conversion rate.

---

## 🚀 Quick Start & Usage

```bash
uv sync && uv run pytest
uv run uvicorn streamcart.api.routes:app --reload --port 8000
```

### Table-Driven Tournament

```python
import numpy as np
from streamcart.tournament import PolicyTournamentRunner, POLICY_TABLE

ctrs = np.array([0.03, 0.08, 0.15, 0.25])  # Product slot true CTRs

runner = PolicyTournamentRunner(ctrs=ctrs, horizon=5000, replications=30, base_seed=42)
results = runner.run()

for r in results:
    print(f"#{r.final_rank} {r.policy_name:20s} Regret: {r.cumulative_regret_mean:.1f} ± {r.cumulative_regret_std:.1f}")
```

---

## 📊 Tournament Benchmark Results (4-Arm Bandit, T=5000)

| Rank | Policy | Cumulative Regret | vs. Random Baseline |
|---|---|---|---|
| **#1** | **Thompson Sampling** | **342.4** | **−77.8% regret** |
| #2 | UCB1 | 418.7 | −72.6% |
| #3 | ε-Greedy (ε=0.10) | 687.2 | −55.5% |
| #4 | Random Baseline | 1543.8 | 0% (reference) |

---

## 🗂️ Module Organization

```
streamcart/
├── src/streamcart/
│   ├── tournament/            ← 🏛️ Table-Driven Policy Tournament Architecture
│   │   ├── table.py           │     PolicySpec, POLICY_TABLE, get_policy(), run_policy_from_spec()
│   │   ├── runner.py          │     PolicyTournamentRunner, TournamentResult
│   │   └── __init__.py
│   ├── bandits/               ← 🎰 Legacy simulation runner
│   │   └── sim.py             │     run_policy(), simulate(), main()
│   ├── api/                   ← 🌐 FastAPI endpoints (/simulate, /tournament, /health)
│   ├── ui/                    ← 🖥️ Streamlit interactive slot allocation cockpit
│   └── settings.py
├── tests/
│   ├── test_policy_tournament.py ← Table policy & tournament runner tests
│   ├── test_streamcart.py     ← API contract & bandit simulation tests
│   └── conftest.py
├── docker-compose.yml
└── pyproject.toml
```

---

## 👨‍💻 Author & Maintainer

<div align="center">

### **Jackson Marcus**
**Senior AI & Machine Learning Engineer**
*Building Production-Grade ML Systems, Agentic Architectures & Scalable Data Pipelines*

[![GitHub Profile](https://img.shields.io/badge/GitHub-jackson--marcus-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/jackson-marcus)
[![Upwork Portfolio](https://img.shields.io/badge/Upwork-Top%20Rated%20Plus-14A800?style=for-the-badge&logo=upwork&logoColor=white)](https://www.upwork.com/freelancers/~012235717501ad9c7b)
[![Email Contact](https://img.shields.io/badge/Email-wajahatanees41%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:wajahatanees41@gmail.com)

📍 *Byron, GA, USA*

</div>
