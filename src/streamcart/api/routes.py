"""API routes: /recommend, /models/summary, /bandit/results, /health."""

from __future__ import annotations

import functools
import logging
import pickle

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from streamcart.models.nextitem import recommend
from streamcart.settings import get_config, resolve_path

logger = logging.getLogger(__name__)
router = APIRouter()


class RecommendRequest(BaseModel):
    session: list[int] = Field(min_length=1, max_length=50)
    top_k: int = Field(ge=1, le=20, default=5)


@functools.lru_cache(maxsize=1)
def _artifacts():
    art = resolve_path(get_config()["data"]["artifacts_dir"])
    if not (art / "models.pkl").exists() or not (art / "bandits.pkl").exists():
        raise FileNotFoundError(
            "Artifacts missing; run make_sessions.py + streamcart.models.nextitem + streamcart.bandits.sim"
        )
    with open(art / "models.pkl", "rb") as f:
        rec_bundle = pickle.load(f)
    with open(art / "bandits.pkl", "rb") as f:
        bandit_bundle = pickle.load(f)
    return rec_bundle, bandit_bundle


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/recommend")
def recommend_next(request: RecommendRequest) -> dict:
    try:
        rec_bundle, _ = _artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    n_items = rec_bundle["n_items"]
    if any(not 0 <= item < n_items for item in request.session):
        raise HTTPException(status_code=422, detail=f"items must be 0..{n_items - 1}")
    current = request.session[-1]
    return {
        "current_item": current,
        "recommendations": {
            name: recommend(rec_bundle["models"], current, name, request.top_k)
            for name in ["popularity", "covis", "markov"]
        },
    }


@router.get("/models/summary")
def models_summary() -> dict:
    try:
        rec_bundle, _ = _artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"metrics": rec_bundle["metrics"]}


@router.get("/bandit/results")
def bandit_results() -> dict:
    try:
        _, bandit_bundle = _artifacts()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return bandit_bundle
