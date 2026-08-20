"""FastAPI application factory."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from streamcart import __version__
from streamcart.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app() -> FastAPI:
    app = FastAPI(
        title="streamcart",
        description="Session-based recommendations plus bandit slot allocation: Markov and co-visitation next-item models on synthetic clickstreams, and an epsilon-greedy vs UCB vs Thompson simulator with measured regret curves.",
        version=__version__,
    )
    app.include_router(router)
    return app


app = create_app()
