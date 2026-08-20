"""Offline fixtures: generated sessions + bandit sim into tmp artifacts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from make_sessions import generate  # noqa: E402

from streamcart.settings import get_config, get_settings  # noqa: E402


@pytest.fixture(scope="session")
def sessions():
    df, kernel, categories = generate(n_items=120, n_sessions=3000, seed=7)
    return df, kernel, categories


@pytest.fixture(scope="session")
def trained(tmp_path_factory, sessions):
    df, kernel, _ = sessions
    tmp = tmp_path_factory.mktemp("streamcart")
    (tmp / "processed").mkdir()
    df.to_parquet(tmp / "processed" / "sessions.parquet", index=False)
    np.save(tmp / "processed" / "true_kernel.npy", kernel)

    cfg = get_config()
    originals = (
        cfg["data"]["processed_dir"],
        cfg["data"]["artifacts_dir"],
        cfg["data"]["n_items"],
        cfg["bandit"]["horizon"],
        cfg["bandit"]["reps"],
    )
    cfg["data"]["processed_dir"] = str(tmp / "processed")
    cfg["data"]["artifacts_dir"] = str(tmp / "artifacts")
    cfg["data"]["n_items"] = 120
    cfg["bandit"]["horizon"] = 5000
    cfg["bandit"]["reps"] = 8

    old_uri = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tmp / 'mlflow.db'}"
    get_settings.cache_clear()

    from streamcart.bandits.sim import main as bandit_main
    from streamcart.models.nextitem import train

    metrics = train()
    bandit_summary = bandit_main()
    yield {"metrics": metrics, "bandits": bandit_summary, "artifacts": tmp / "artifacts"}

    (
        cfg["data"]["processed_dir"],
        cfg["data"]["artifacts_dir"],
        cfg["data"]["n_items"],
        cfg["bandit"]["horizon"],
        cfg["bandit"]["reps"],
    ) = originals
    if old_uri is None:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    else:
        os.environ["MLFLOW_TRACKING_URI"] = old_uri
    get_settings.cache_clear()


@pytest.fixture
def api_client(trained):
    from fastapi.testclient import TestClient

    from streamcart.api import routes
    from streamcart.api.main import app

    routes._artifacts.cache_clear()
    try:
        yield TestClient(app)
    finally:
        routes._artifacts.cache_clear()
