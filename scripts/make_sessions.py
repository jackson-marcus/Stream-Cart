"""Synthetic clickstreams with planted Markov transition structure.

Items live in categories; the next click follows a planted item-level
transition kernel (strong 'bought-together' links + category affinity +
popularity) with exploration noise — so next-item models have a real,
partially-learnable signal.

Usage:
    uv run python scripts/make_sessions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from streamcart.settings import get_config, resolve_path


def build_kernel(n_items: int, rng) -> tuple[np.ndarray, np.ndarray]:
    categories = rng.integers(0, 8, n_items)
    popularity = rng.dirichlet(np.full(n_items, 0.6))
    kernel = np.tile(popularity, (n_items, 1))  # base: popularity draw

    same_cat = categories[:, None] == categories[None, :]
    kernel = kernel * np.where(same_cat, 4.0, 1.0)  # category affinity

    for i in range(n_items):  # planted strong bought-together links
        partners = rng.choice(n_items, size=3, replace=False)
        kernel[i, partners] += 0.08
    np.fill_diagonal(kernel, 0)
    kernel = kernel / kernel.sum(axis=1, keepdims=True)
    return kernel, categories


def generate(n_items: int, n_sessions: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    kernel, categories = build_kernel(n_items, rng)
    popularity = rng.dirichlet(np.full(n_items, 0.8))
    rows = []
    for session_id in range(1, n_sessions + 1):
        length = int(rng.integers(2, 12))
        item = int(rng.choice(n_items, p=popularity))
        for position in range(length):
            rows.append({"session_id": session_id, "position": position, "item": item})
            if rng.random() < 0.15:  # exploration noise: random jump
                item = int(rng.choice(n_items, p=popularity))
            else:
                item = int(rng.choice(n_items, p=kernel[item]))
    df = pd.DataFrame(rows)
    return df, kernel, categories


def main() -> None:
    cfg = get_config()["data"]
    df, kernel, categories = generate(cfg["n_items"], cfg["n_sessions"], cfg["seed"])
    out = resolve_path(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "sessions.parquet", index=False)
    np.save(out / "true_kernel.npy", kernel)
    np.save(out / "categories.npy", categories)
    print(json.dumps({"sessions": int(df["session_id"].nunique()), "clicks": len(df)}))


if __name__ == "__main__":
    main()
