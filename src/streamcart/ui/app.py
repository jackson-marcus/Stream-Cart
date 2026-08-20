"""Streamlit demo: next-item recs, model ladder, bandit regret race."""

from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.environ.get("STREAMCART_API_URL", "http://localhost:8420")

st.set_page_config(page_title="streamcart", page_icon="🛒", layout="wide")
st.title("🛒 streamcart")
st.caption("Session-based next-item recommendation ladder + bandit slot allocation race")


def _ok() -> bool:
    try:
        return httpx.get(f"{API_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


if not _ok():
    st.error(f"API not reachable at {API_URL}. Start it with `make api`.")
    st.stop()

tab_rec, tab_ladder, tab_bandit = st.tabs(["🔮 Next item", "🪜 Model ladder", "🎰 Bandit race"])

with tab_rec:
    session_text = st.text_input("Session (comma-separated item ids)", "12, 45, 101")
    top_k = st.slider("Top K", 3, 10, 5)
    if st.button("Recommend", type="primary"):
        try:
            session = [int(x.strip()) for x in session_text.split(",") if x.strip()]
        except ValueError:
            st.error("item ids must be integers")
            session = []
        if session:
            r = httpx.post(
                f"{API_URL}/recommend", json={"session": session, "top_k": top_k}, timeout=30
            )
            if r.status_code != 200:
                st.error(r.json().get("detail", r.text))
            else:
                body = r.json()
                cols = st.columns(3)
                for col, (name, recs) in zip(cols, body["recommendations"].items(), strict=True):
                    col.metric(name, ", ".join(map(str, recs[:3])))
                    col.caption(f"full: {recs}")

with tab_ladder:
    m = httpx.get(f"{API_URL}/models/summary", timeout=30).json()["metrics"]
    ladder = {k.removeprefix("hit5_"): v for k, v in m.items() if k.startswith("hit5_")}
    c1, c2, c3 = st.columns(3)
    c1.metric("Popularity hit@5", f"{ladder['popularity']:.1%}")
    c2.metric("Co-visitation hit@5", f"{ladder['covis']:.1%}")
    c3.metric("Markov hit@5", f"{ladder['markov']:.1%}")
    fig = go.Figure(go.Bar(x=list(ladder.keys()), y=list(ladder.values())))
    fig.update_layout(height=340, yaxis_title="hit@5", yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Evaluated on {m['n_eval_transitions']:,} held-out transitions.")

with tab_bandit:
    body = httpx.get(f"{API_URL}/bandit/results", timeout=30).json()
    st.caption(f"True CTRs: {body['true_ctrs']} — 20k impressions x 20 reps")
    fig = go.Figure()
    for policy, curve in body["curves"].items():
        fig.add_trace(go.Scatter(x=curve["t"], y=curve["regret"], name=policy, mode="lines"))
    fig.update_layout(
        height=420, xaxis_title="Impressions", yaxis_title="Cumulative regret", xaxis_type="log"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame([body["summary"]]), hide_index=True, use_container_width=True)
