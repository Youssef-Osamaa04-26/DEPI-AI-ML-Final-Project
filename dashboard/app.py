"""Streamlit monitoring dashboard (owner: Abanob).

Run from the project root:
    streamlit run dashboard/app.py

Shows: RAG vs baseline metrics, latency over time, number of queries,
user satisfaction (thumbs up/down saved in a CSV file).
Uses mock data until real MLflow runs / query logs exist.
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `dashboard` and `src` can be imported

from dashboard.mlflow_utils import load_runs  # noqa: E402
from src.interfaces import answer  # noqa: E402  (mock now, real pipeline later)

DATA_DIR = ROOT / "data" / "monitoring"
QUERY_LOG = DATA_DIR / "query_log.csv"   # timestamp, query, latency_ms
FEEDBACK = DATA_DIR / "feedback.csv"     # timestamp, query, rating (up/down)


# ---------- small CSV helpers ----------

def append_row(path: Path, row: dict) -> None:
    """Append one row to a CSV file (creates the file + header if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


# ---------- mock data ----------

def mock_runs() -> pd.DataFrame:
    return pd.DataFrame([
        {"use_rag": "True", "bleu": 14.2, "rouge1": 0.45, "rouge2": 0.21, "rougeL": 0.40,
         "recall_at_k": 0.82, "avg_latency_ms": 1100.0},
        {"use_rag": "False", "bleu": 6.1, "rouge1": 0.28, "rouge2": 0.09, "rougeL": 0.25,
         "recall_at_k": 0.0, "avg_latency_ms": 600.0},
    ])


def mock_latency(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "timestamp": pd.date_range(end=datetime.now(), periods=n, freq="h"),
        "latency_ms": rng.normal(1100, 150, n).clip(300),
    })


def mock_feedback() -> pd.DataFrame:
    return pd.DataFrame({"rating": ["up"] * 42 + ["down"] * 8})


# ---------- charts ----------

def metrics_long(runs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Latest run per mode (RAG / Baseline) in long format for plotly."""
    if "start_time" in runs.columns:
        runs = runs.sort_values("start_time")
    latest = runs.groupby("use_rag").tail(1).copy()
    latest["mode"] = latest["use_rag"].map({"True": "RAG", "False": "Baseline"})
    return latest.melt(id_vars="mode", value_vars=cols, var_name="metric", value_name="value")


def bar(df: pd.DataFrame, title: str):
    return px.bar(df, x="metric", y="value", color="mode", barmode="group", title=title)


# ---------- page ----------

st.set_page_config(page_title="RAG Support Chatbot - Monitoring", layout="wide")
st.title("RAG Customer Support Chatbot - Monitoring")

runs_real = load_runs()
use_mock = st.sidebar.toggle("Use mock data", value=runs_real.empty)
st.sidebar.caption("Mock data is used until real MLflow runs and query logs exist.")

# --- Try the chatbot (this is what creates real query + feedback data) ---
with st.expander("Try the chatbot", expanded=False):
    question = st.text_input("Ask a question")
    if st.button("Ask") and question.strip():
        res = answer(question)
        append_row(QUERY_LOG, {"timestamp": datetime.now().isoformat(timespec="seconds"),
                               "query": question, "latency_ms": res["latency_ms"]})
        st.session_state["last"] = (question, res["answer"])

    if "last" in st.session_state:
        q, a = st.session_state["last"]
        st.write(a)
        c1, c2, _ = st.columns([1, 1, 8])
        for col, label, rating in ((c1, "👍", "up"), (c2, "👎", "down")):
            if col.button(label, key=f"rate_{rating}"):
                append_row(FEEDBACK, {"timestamp": datetime.now().isoformat(timespec="seconds"),
                                      "query": q, "rating": rating})
                st.toast("Thanks for the feedback!")

# --- Load data (mock or real) ---
runs = mock_runs() if use_mock else runs_real
latency = mock_latency() if use_mock else read_csv(QUERY_LOG)
feedback = mock_feedback() if use_mock else read_csv(FEEDBACK)

# --- KPI row ---
ups = int((feedback["rating"] == "up").sum()) if not feedback.empty else 0
downs = int((feedback["rating"] == "down").sum()) if not feedback.empty else 0
satisfaction = ups / (ups + downs) * 100 if (ups + downs) else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Queries", len(latency))
k2.metric("👍 Thumbs up", ups)
k3.metric("👎 Thumbs down", downs)
k4.metric("Satisfaction", f"{satisfaction:.0f}%")

# --- RAG vs baseline ---
st.subheader("RAG vs Baseline")
if runs.empty:
    st.info("No MLflow runs yet. Run the evaluation, or turn on mock data.")
else:
    left, right = st.columns(2)
    # BLEU is 0-100 and ROUGE/recall are 0-1, so they get separate charts.
    left.plotly_chart(bar(metrics_long(runs, ["rouge1", "rouge2", "rougeL", "recall_at_k"]),
                          "ROUGE and recall@k (0-1)"), width="stretch")
    right.plotly_chart(bar(metrics_long(runs, ["bleu"]), "BLEU (0-100)"),
                       width="stretch")

# --- Latency over time ---
st.subheader("Latency over time")
if latency.empty:
    st.info("No queries logged yet. Ask something in 'Try the chatbot'.")
else:
    latency["timestamp"] = pd.to_datetime(latency["timestamp"])
    st.plotly_chart(px.line(latency, x="timestamp", y="latency_ms", markers=True,
                            title="Latency per query (ms)"), width="stretch")

# --- Raw runs table ---
with st.expander("All MLflow runs"):
    st.dataframe(runs, width="stretch")
