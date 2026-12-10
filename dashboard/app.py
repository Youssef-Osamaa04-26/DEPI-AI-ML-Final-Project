"""Streamlit monitoring dashboard (owner: Abanob) - REAL data, no mock.

Run from the project root:
    streamlit run dashboard/app.py

Data sources (all re-read on every refresh):
  docs/eval_results.csv                 latest RAG vs baseline result (Youssef's evaluation.py)
  docs/eval_results_*.csv               extra experiments
  docs/experiments/eval_results_*.csv   tuning experiments
  data/monitoring/query_log.csv         one row per /ask call: timestamp, query, latency_ms (API)
  data/monitoring/feedback.csv          thumbs up/down: timestamp, query, rating (API or this page)
  MLflow (mlflow.db)                    run table, filled by dashboard/import_results.py
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `dashboard` and `src` can be imported

from dashboard.mlflow_utils import load_runs  # noqa: E402

DOCS = ROOT / "docs"
EVAL_MAIN = DOCS / "eval_results.csv"
MONITORING = ROOT / "data" / "monitoring"
QUERY_LOG = MONITORING / "query_log.csv"
FEEDBACK = MONITORING / "feedback.csv"

SYSTEM_NAMES = {"rag": "RAG", "baseline": "Baseline"}
QUALITY_COLS = ["rouge1", "rouge2", "rougeL", "recall_at_k"]  # all on a 0-1 scale


# ---------- loading ----------

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


def append_row(path: Path, row: dict) -> None:
    """Append one row to a CSV (same format as the API writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def load_main() -> pd.DataFrame:
    df = read_csv(EVAL_MAIN)
    if not df.empty:
        df["system"] = df["system"].map(SYSTEM_NAMES).fillna(df["system"])
    return df


def load_experiments() -> pd.DataFrame:
    """All experiment result files in one table: experiment + system + metrics."""
    files = [("latest", EVAL_MAIN)]
    files += [(p.stem.replace("eval_results_", ""), p) for p in sorted(DOCS.glob("eval_results_*.csv"))]
    files += [(p.stem.replace("eval_results_", ""), p)
              for p in sorted((DOCS / "experiments").glob("eval_results_*.csv"))]
    frames = []
    for tag, path in files:
        df = read_csv(path)
        if not df.empty:
            df.insert(0, "experiment", tag)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["system"] = out["system"].map(SYSTEM_NAMES).fillna(out["system"])
    return out


def grouped_bar(df: pd.DataFrame, cols: list[str], title: str):
    long = df.melt(id_vars="system", value_vars=cols, var_name="metric", value_name="value").dropna()
    return px.bar(long, x="metric", y="value", color="system", barmode="group", title=title, text_auto=".3f")


# ---------- page ----------

st.set_page_config(page_title="RAG Support Chatbot - MLOps Dashboard", layout="wide")
st.title("RAG Customer Support Chatbot - MLOps Dashboard")
if st.sidebar.button("Refresh data"):
    st.rerun()
st.sidebar.caption("All numbers are read from the real files in docs/ and data/monitoring/.")

main = load_main()
experiments = load_experiments()
queries = read_csv(QUERY_LOG)
feedback = read_csv(FEEDBACK)

# --- Try the chatbot (creates real query + feedback rows, same format as the API) ---
with st.expander("Try the chatbot (logs query, latency and feedback)"):
    use_rag = st.toggle("Use RAG", value=True)
    question = st.text_input("Ask a question")
    if st.button("Ask") and question.strip():
        try:
            from src.generation import answer  # heavy import (models), so only when needed
        except ImportError as e:
            answer = None
            st.error(f"Could not load the real chatbot (src/generation.py): {e}. "
                     "Run `pip install -r requirements.txt` and try again.")
        if answer is not None:
            with st.spinner("Thinking... the first question loads the model and can take a while."):
                res = answer(question, use_rag=use_rag)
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
                st.toast("Thanks for the feedback! Press 'Refresh data' to update the counters.")

# --- 1. Evaluation: RAG vs baseline ---
st.header("1. RAG vs Baseline (docs/eval_results.csv)")
if main.empty:
    st.warning("docs/eval_results.csv not found. Run `git pull` or `python -m src.evaluation`.")
else:
    rag = main[main["system"] == "RAG"].iloc[0]
    base = main[main["system"] == "Baseline"].iloc[0]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("ROUGE-1 (RAG)", f"{rag['rouge1']:.3f}", f"{rag['rouge1'] - base['rouge1']:+.3f} vs baseline")
    k2.metric("BLEU (RAG)", f"{rag['bleu']:.2f}", f"{rag['bleu'] - base['bleu']:+.2f} vs baseline")
    k3.metric("Recall@k (RAG)", f"{rag['recall_at_k']:.2f}")
    k4.metric("Avg latency RAG", f"{rag['avg_latency_ms'] / 1000:.1f} s")
    k5.metric("Avg latency Baseline", f"{base['avg_latency_ms'] / 1000:.1f} s")

    left, mid, right = st.columns(3)
    # BLEU is 0-100 while ROUGE/recall are 0-1, so they get separate charts.
    left.plotly_chart(grouped_bar(main, QUALITY_COLS, "ROUGE and recall@k (0-1)"), width="stretch")
    mid.plotly_chart(grouped_bar(main, ["bleu"], "BLEU (0-100)"), width="stretch")
    right.plotly_chart(grouped_bar(main, ["avg_latency_ms", "p50_latency_ms"], "Latency (ms)"),
                       width="stretch")

# --- 2. Experiments ---
st.header("2. Experiments (docs/experiments/ and docs/eval_results_*.csv)")
if experiments.empty:
    st.info("No experiment files found.")
else:
    fig = px.bar(experiments, x="experiment", y="rouge1", color="system", barmode="group",
                 title="ROUGE-1 per experiment", text_auto=".3f")
    st.plotly_chart(fig, width="stretch")
    st.caption("RAG rows of every experiment:")
    rag_exp = experiments[experiments["system"] == "RAG"].drop(columns="system")
    st.dataframe(rag_exp, width="stretch", hide_index=True)

# --- 3. Monitoring ---
st.header("3. Monitoring (data/monitoring/)")
ups = int((feedback["rating"] == "up").sum()) if "rating" in feedback else 0
downs = int((feedback["rating"] == "down").sum()) if "rating" in feedback else 0
satisfaction = ups / (ups + downs) * 100 if (ups + downs) else 0.0

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Queries", len(queries))
m2.metric("Avg latency", f"{queries['latency_ms'].mean():.0f} ms" if len(queries) else "-")
m3.metric("👍 Thumbs up", ups)
m4.metric("👎 Thumbs down", downs)
m5.metric("Satisfaction", f"{satisfaction:.0f}%" if (ups + downs) else "-")

if queries.empty:
    st.info("No queries logged yet. Ask something in 'Try the chatbot', or use the chat UI with the API running "
            "(dashboard/chat_app.py), then press 'Refresh data'.")
else:
    queries["timestamp"] = pd.to_datetime(queries["timestamp"])
    st.plotly_chart(px.line(queries, x="timestamp", y="latency_ms", markers=True,
                            title="Latency per query (ms)"), width="stretch")

# --- 4. MLflow runs ---
with st.expander("4. MLflow runs (experiment: rag-vs-baseline)"):
    runs = load_runs()
    if runs.empty:
        st.info("No MLflow runs yet. Run `python -m dashboard.import_results` or `python -m src.evaluation`.")
    else:
        st.dataframe(runs, width="stretch", hide_index=True)
