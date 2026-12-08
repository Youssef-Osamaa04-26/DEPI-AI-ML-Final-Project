"""MLflow helpers (owner: Abanob).

Follows the MLflow contract in src/interfaces.py:
  params : chunk_size, k, model_name, use_rag
  metrics: bleu, rouge1, rouge2, rougeL, recall_at_k, avg_latency_ms

Usage (from Youssef's evaluation.py):
    from dashboard.mlflow_utils import log_run
    log_run(
        params={"chunk_size": 300, "k": 4, "model_name": "flan-t5-base", "use_rag": True},
        metrics={"bleu": 12.3, "rouge1": 0.41, "rouge2": 0.18, "rougeL": 0.37,
                 "recall_at_k": 0.82, "avg_latency_ms": 950.0},
    )
"""
from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pandas as pd

PARAM_KEYS = ("chunk_size", "k", "model_name", "use_rag")
METRIC_KEYS = ("bleu", "rouge1", "rouge2", "rougeL", "recall_at_k", "avg_latency_ms")

EXPERIMENT_NAME = "rag-customer-support"

# Always store the DB in the project root, whatever folder the script runs from.
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def _setup() -> None:
    """Point MLflow at our database and select our experiment."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(params: dict, metrics: dict, run_name: str | None = None) -> str:
    """Log one evaluation run to MLflow and return its run_id."""
    missing_p = [p for p in PARAM_KEYS if p not in params]
    missing_m = [m for m in METRIC_KEYS if m not in metrics]
    if missing_p or missing_m:
        raise ValueError(f"Missing params {missing_p} / metrics {missing_m}")

    _setup()
    if run_name is None:
        run_name = f"{'rag' if params['use_rag'] else 'baseline'}_k{params['k']}_cs{params['chunk_size']}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({p: str(params[p]) for p in PARAM_KEYS})
        mlflow.log_metrics({m: float(metrics[m]) for m in METRIC_KEYS})
        return run.info.run_id


def load_runs() -> pd.DataFrame:
    """Return all runs as a clean DataFrame (one row per run). Used by the dashboard."""
    _setup()
    df = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME])
    if df.empty:
        return df
    df = df.rename(columns=lambda c: c.split(".", 1)[1] if c.startswith(("params.", "metrics.")) else c)
    keep = ["run_id", "start_time", *PARAM_KEYS, *METRIC_KEYS]
    return df[[c for c in keep if c in df.columns]].sort_values("start_time")


if __name__ == "__main__":
    # Quick test: logs one RAG run and one baseline run with mock numbers.
    common = {"chunk_size": 300, "k": 4, "model_name": "flan-t5-base"}
    log_run({**common, "use_rag": True},
            {"bleu": 14.2, "rouge1": 0.45, "rouge2": 0.21, "rougeL": 0.40,
             "recall_at_k": 0.82, "avg_latency_ms": 1100.0})
    log_run({**common, "use_rag": False},
            {"bleu": 6.1, "rouge1": 0.28, "rouge2": 0.09, "rougeL": 0.25,
             "recall_at_k": 0.0, "avg_latency_ms": 600.0})
    print(load_runs())
