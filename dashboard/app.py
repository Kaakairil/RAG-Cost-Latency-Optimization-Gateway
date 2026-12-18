"""RAG Gateway dashboard — read-only view of the `requests` log (plan Task 14).

Panes: cost over time, p50/p95 latency, cache hit rate, model distribution,
recent requests table, plus a refresh button. Reads straight off the Supabase
Postgres `requests` table via the gateway's own engine; no writes (Task 14:
"manual; dashboard is read-only").

Run: `streamlit run dashboard/app.py` (needs the gateway .env for the DB URL).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import sqlalchemy as sa
import streamlit as st

from gateway.db.session import engine

ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="RAG Gateway", page_icon="📡", layout="wide")
st.title("RAG Gateway — request dashboard")


def load_requests(limit: int = 5000) -> pd.DataFrame:
    """Latest `limit` requests, newest first, as a DataFrame."""
    q = sa.text(
        """
        SELECT created_at, route, model, cache_hit, fallback, cost_usd,
               latency_ms, retrieval_ms, generation_ms, input_tokens,
               output_tokens, query, user_id, namespace
        FROM requests
        ORDER BY created_at DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(q, conn, params={"limit": limit})
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


@st.cache_data(ttl=60, show_spinner=False)
def cached_load() -> pd.DataFrame:
    return load_requests()


st.caption(f"Data source: Supabase `requests` — {ROOT / '.env'} for connection.")
if st.button("🔄 Refresh", type="primary"):
    cached_load.clear()
df = cached_load()

if df.empty:
    st.info("No requests recorded yet — run the API or an eval first.")
    st.stop()

st.metric("Total requests (shown)", f"{len(df):,}")

# --- Summary tiles over everything shown ---
buckets = df.copy()
buckets["hour"] = buckets["created_at"].dt.floor("h").dt.tz_convert("Asia/Jakarta")
hourly = buckets.groupby("hour").agg(
    requests=("latency_ms", "size"),
    p50=("latency_ms", lambda s: s.quantile(0.50)),
    p95=("latency_ms", lambda s: s.quantile(0.95)),
    cache_hit_pct=("cache_hit", lambda s: 100 * s.mean()),
    cost=("cost_usd", "sum"),
).reset_index()

col_l, col_m, col_r = st.columns(3)
col_l.metric("p50 latency", f"{df['latency_ms'].quantile(0.50):,.0f} ms")
col_m.metric("p95 latency", f"{df['latency_ms'].quantile(0.95):,.0f} ms")
col_r.metric(
    "Cache hit rate",
    f"{100 * df['cache_hit'].mean():.1f}%",
)

st.subheader("Cost over time (USD)")
if hourly["cost"].sum() > 0:
    st.line_chart(hourly.set_index("hour")["cost"])
else:
    st.write("All-zero cost — models are locally hosted, no API spend recorded.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Latency p50 / p95 (ms)")
    st.line_chart(hourly.set_index("hour")[["p50", "p95"]])
with col2:
    st.subheader("Cache hit rate (%)")
    st.line_chart(hourly.set_index("hour")["cache_hit_pct"])

st.subheader("Route / model distribution")
route_counts = df["route"].value_counts()
model_counts = df["model"].value_counts()
col3, col4 = st.columns(2)
col3.bar_chart(route_counts)
col4.bar_chart(model_counts)

st.subheader("Recent requests")
columns = [
    "created_at",
    "route",
    "model",
    "cache_hit",
    "fallback",
    "latency_ms",
    "cost_usd",
    "query",
    "user_id",
    "namespace",
]
st.dataframe(
    df[columns].head(100),
    column_config={
        "created_at": st.column_config.DatetimeColumn("Created", format="YYYY-MM-DD HH:mm"),
        "cost_usd": st.column_config.NumberColumn("Cost (USD)", format="%.6f"),
        "query": st.column_config.TextColumn("Query", width="large"),
    },
    hide_index=True,
    width="stretch",
)
