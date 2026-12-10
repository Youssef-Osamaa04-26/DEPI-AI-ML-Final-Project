# MLOps: experiment tracking, monitoring and embedding refresh

Owner: Abanob. This document covers the three MLOps pieces of the project:
(1) MLflow experiment tracking, (2) the monitoring dashboard, (3) the automatic refresh of the embeddings.

## 1. MLflow experiment tracking

**Experiment name:** `rag-vs-baseline` (the same name `src/evaluation.py` uses).

**What is logged for every run** (one run per system, `rag` or `baseline`, per evaluation):

| Kind | Names |
|---|---|
| Params | `use_rag`, `k`, `model_name`, `chunk_size`, plus `n_questions`, `num_beams`, `max_new_tokens` (logged by `src/evaluation.py`) |
| Metrics | `bleu`, `rouge1`, `rouge2`, `rougeL`, `avg_latency_ms`, `p50_latency_ms`, `idk_rate`, `recall_at_1`, `recall_at_k` (RAG only) |

**Files**

- `dashboard/mlflow_utils.py`: `log_run(params, metrics)` logs a run with the contract names from `src/interfaces.py`
  (it raises a clear error if a name is missing); `load_runs()` returns all runs as a DataFrame for the dashboard.
- `dashboard/import_results.py`: rebuilds MLflow runs from the committed result files
  (`docs/eval_results.csv`, `docs/eval_results_*.csv`, `docs/experiments/*.csv`). It is safe to run many times
  (existing runs are skipped). Needed because every machine has its own local `mlflow.db`, which is not in git.

**How to open the MLflow UI**

```powershell
python -m dashboard.import_results
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000, choose the experiment `rag-vs-baseline`, tick two runs (for example `rag-main`
and `baseline-main`) and press **Compare**.

> Note: `src/evaluation.py` logs to the default MLflow store (`mlruns/` in the folder where it is run). To make a
> fresh evaluation land in the same database as the dashboard, run it with
> `$env:MLFLOW_TRACKING_URI="sqlite:///mlflow.db"` first.

### Latest result (`docs/eval_results.csv`)

| system | bleu | rouge1 | rouge2 | rougeL | avg_latency_ms | p50_latency_ms | idk_rate | recall_at_1 | recall_at_k |
|---|---|---|---|---|---|---|---|---|---|
| rag | 3.5 | 0.3201 | 0.145 | 0.2306 | 3766 | 3097 | 0 | 0.96 | 0.96 |
| baseline | 0 | 0.101 | 0.0223 | 0.0784 | 908.2 | 882.7 | 0 |  |  |

RAG is better than the baseline on every quality metric (BLEU, ROUGE-1/2/L). The price is latency: RAG needs
retrieval plus a longer prompt, so it is slower than the baseline.

### Experiments (RAG rows)

The experiment name is the tag used in the file name (`--tag` option of `src.evaluation`).

| experiment | bleu | rouge1 | rouge2 | rougeL | avg_latency_ms | idk_rate | recall_at_k | file |
|---|---|---|---|---|---|---|---|---|
| tok128 | 3.5 | 0.3201 | 0.145 | 0.2306 | 3766 | 0 | 0.96 | docs/eval_results_tok128.csv |
| tok64 | 0.81 | 0.2735 | 0.1209 | 0.2042 | 2984 | 0 | 0.96 | docs/eval_results_tok64.csv |
| fix1 | 0.51 | 0.2165 | 0.0849 | 0.1589 | 5295 | 0.4 | 0.95 | docs/experiments/eval_results_fix1.csv |
| fix2 | 0.54 | 0.2356 | 0.097 | 0.1736 | 5372 | 0.25 | 0.95 | docs/experiments/eval_results_fix2.csv |
| g64 | 0.07 | 0.1735 | 0.0813 | 0.1373 | 2380 | 0 | 0.95 | docs/experiments/eval_results_g64.csv |
| g96 | 0.29 | 0.1904 | 0.0913 | 0.1456 | 2502 | 0 | 0.95 | docs/experiments/eval_results_g96.csv |

## 2. Monitoring dashboard

Run: `streamlit run dashboard/app.py` (file: `dashboard/app.py`). It reads real files only:

| Section | Source |
|---|---|
| RAG vs baseline (ROUGE, BLEU, recall@k, latency) | `docs/eval_results.csv` |
| Experiments comparison | `docs/eval_results_*.csv`, `docs/experiments/*.csv` |
| Number of queries, latency over time | `data/monitoring/query_log.csv` (`timestamp, query, latency_ms`) |
| User satisfaction (thumbs up / down) | `data/monitoring/feedback.csv` (`timestamp, query, rating`) |
| MLflow runs table | `mlflow.db` (filled by `dashboard/import_results.py`) |

The two CSV files in `data/monitoring/` are written by the API (`POST /ask` writes the query and latency,
`POST /feedback` writes the rating) and by the "Try the chatbot" box inside the dashboard, in the same format.
They are not committed to git (they are created at run time). The button **Refresh data** reloads all files.

## 3. Scheduled refresh of the embeddings

File: `src/refresh_embeddings.py`.

1. Compute a SHA-256 hash of `data/processed/chunks.jsonl`.
2. Compare it with the hash saved after the last successful build (`data/processed/.chunks.sha256`).
3. If it is different (or there is no saved hash, or `--force` is used), call `build_index()` from
   `src/retrieval.py`; otherwise log "unchanged" and skip.
4. The new hash is saved only after the build succeeds, so a failed build is retried at the next run.

```powershell
python -m src.refresh_embeddings           # rebuild only if chunks.jsonl changed
python -m src.refresh_embeddings --force   # rebuild anyway
```

**Scheduling** (all options run the same command):

| Where | How |
|---|---|
| Linux / Docker (cron) | `0 * * * * cd /app && python -m src.refresh_embeddings` (every hour) |
| Windows (local machine) | Task Scheduler: run `.venv\Scripts\python.exe` with arguments `-m src.refresh_embeddings` |
| Azure | Azure Functions Timer Trigger, an App Service WebJob, or a Container Apps Job on a schedule |

## 4. Screenshots

Saved in `docs/screenshots/`:

- `mlflow_runs.png`: the runs table of the experiment `rag-vs-baseline`
- `mlflow_compare.png`: Compare view of a RAG run and a baseline run
- `dashboard_evaluation.png`: dashboard sections 1 and 2
- `dashboard_monitoring.png`: dashboard section 3 (queries, latency, satisfaction)
