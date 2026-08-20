# StreamCart — Session Recommendations & Bandit Slot Allocation

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-blue.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

> **Two e-commerce optimization loops in one system: a session-based next-item recommendation ladder (popularity → co-visitation → Markov) evaluated on held-out transitions, and a promo-slot bandit race (ε-greedy vs UCB1 vs Thompson) with measured cumulative-regret curves.**

---

## 📖 Executive Summary & Value Proposition

**`streamcart`** is a production-grade, end-to-end machine learning system built with strict engineering discipline, reproducible pipelines, and enterprise MLOps best practices. It bridges the gap between theoretical statistical rigor and high-availability operational microservices.

## 🛒 Core Methodologies & Online Commerce ML

### 1. Session-Based Next-Item Ladder
- 52k clicks across 8k sessions generated from a **planted item-level Markov kernel** (category affinity + bought-together links + 15% exploration noise).

| Model | hit@5 | MRR |
|---|---|---|
| Popularity | 13.0% | 0.072 |
| Co-visitation (proximity-weighted) | 17.5% | 0.087 |
| **First-order Markov** | **21.5%** | **0.109** |

Evaluated on 8,942 held-out transitions; the noise floor keeps every rung honest.

### 2. Bandit Slot Allocation Race
- One promo slot, 8 campaigns with hidden CTRs (2%–9%); 20k impressions × 20 reps:

| Policy | Cumulative regret |
|---|---|
| **Thompson sampling** | **91** |
| ε-greedy (0.1) | 173 |
| UCB1 | 643 |
| Random | 925 |

Thompson wins as theory predicts. UCB1's log-bonus **over-explores at this horizon and gap structure** — a well-known finite-sample behavior, reported rather than hidden.

## 📊 Architecture & Pipeline

```mermaid
flowchart LR
    Gen[Clickstream Generator<br/>planted Markov kernel] --> Fit[Popularity / Co-vis / Markov]
    Fit --> Eval[Held-Out Transition Ladder<br/>hit@5, MRR]
    CTRs[Hidden Campaign CTRs] --> Race[Bandit Simulator<br/>eps-greedy, UCB1, Thompson]
    Race --> Regret[Cumulative Regret Curves]
    Eval & Regret --> M[(MLflow)]
    Fit & Race --> API[FastAPI :8420] --> UI[Streamlit Commerce Lab :8921]
```

## 🛠️ Tech Stack & Engineering Standards
- **Core Engine:** Python 3.12, NumPy, SciPy, Pandas — hand-rolled models and policies
- **Serving & UI:** FastAPI, Streamlit + Plotly regret race, MLflow
- **Testing:** Pytest verification of kernel recovery, ladder ordering, regret ordering, Thompson convergence to the best arm, and API contracts


---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites & Environment Setup
Using **[uv](https://docs.astral.sh/uv/)** for lightning-fast, reproducible dependency resolution:

```bash
# Clone the repository
git clone https://github.com/jackson-marcus/streamcart.git
cd streamcart

# Install dependencies and pre-commit hooks
uv sync --group dev
```

### 2. Generate, Train & Race
```bash
# Synthesize clickstreams from the planted kernel
uv run python scripts/make_sessions.py

# Fit + evaluate the next-item ladder; logs to MLflow
uv run python -m streamcart.models.nextitem

# Run the bandit race; logs regret summaries to MLflow
uv run python -m streamcart.bandits.sim
```

### 3. Run Test Suite & Code Quality Checks
```bash
# Run unit & integration tests with coverage
uv run pytest --cov

# Run ruff linter and formatting checks
uv run ruff check .
uv run ruff format --check .
```

### 4. Launch Services Locally
```bash
# Start FastAPI REST API (listening on port :8420)
make api
# Or: uv run uvicorn streamcart.api.main:app --reload --port 8420

# Start interactive Streamlit dashboard (listening on port :8921)
make ui

# Launch local MLflow Experiment Tracking UI (listening on port :5043)
make mlflow
```

### 5. Run with Docker Compose
```bash
# Spin up the complete microservice stack
docker compose up --build
```

---

## 📂 Repository Layout

```
streamcart/
├── .github/workflows/ci.yml       # GitHub Actions CI pipeline (lint, test, build)
├── configs/                      # Rec, bandit, and data configuration
├── data/                         # Generated sessions + model/bandit artifacts
├── scripts/                      # make_sessions.py planted-kernel generator
├── src/streamcart/               # Core Python package
│   ├── api/                      # FastAPI routes: /recommend /models/summary /bandit/results
│   ├── bandits/                  # Policy simulator with regret accounting
│   ├── models/                   # Popularity / co-visitation / Markov + evaluation
│   ├── ui/                       # Streamlit commerce lab application
│   └── settings.py               # Centralized configuration & environment loader
├── tests/                        # Comprehensive Pytest suite
├── docker-compose.yml            # Multi-service container orchestration
├── Dockerfile                    # Container definition for API service
├── Makefile                      # Standardized project tasks
└── pyproject.toml                # Pinned dependencies and tool configs
```

---

## 👤 Author & Contact

**Jackson Marcus**
- **Email:** [jackson.marcus.work@gmail.com](mailto:jackson.marcus.work@gmail.com)
- **Upwork:** [Jackson Marcus on Upwork](https://www.upwork.com/freelancers/~012235717501ad9c7b)
- **GitHub:** [@jackson-marcus](https://github.com/jackson-marcus)

*Available for machine learning engineering, MLOps, data science, and AI system architecture consulting and contract engagements.*
