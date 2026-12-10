"""Import the saved evaluation CSVs into MLflow (owner: Abanob).

Run from the project root:
    python -m dashboard.import_results

Why: src/evaluation.py writes docs/eval_results*.csv and logs to MLflow, but every
teammate has their own local MLflow store. This script rebuilds the MLflow runs from the
committed CSV files (docs/eval_results.csv, docs/eval_results_*.csv, docs/experiments/*.csv),
one run per system (rag / baseline) per experiment, so anybody can open the MLflow UI and
see all experiments. It is safe to run many times: existing runs are skipped.
"""
from pathlib import Path

import pandas as pd

from dashboard.mlflow_utils import ROOT, EXPERIMENT_NAME, log_result_row


def result_files() -> list[tuple[str, Path]]:
    """(experiment tag, csv path). eval_results.csv is the latest committed result -> tag 'main'."""
    files = [("main", ROOT / "docs" / "eval_results.csv")]
    others = sorted((ROOT / "docs").glob("eval_results_*.csv")) + \
        sorted((ROOT / "docs" / "experiments").glob("eval_results_*.csv"))
    files += [(p.stem.replace("eval_results_", ""), p) for p in others]
    return [(tag, p) for tag, p in files if p.exists()]


def main() -> None:
    added = skipped = 0
    for tag, path in result_files():
        for _, row in pd.read_csv(path).iterrows():
            run_id = log_result_row(row["system"], row.to_dict(), tag, str(path.relative_to(ROOT)))
            if run_id:
                added += 1
            else:
                skipped += 1
    print(f"Experiment '{EXPERIMENT_NAME}': {added} runs added, {skipped} already existed.")


if __name__ == "__main__":
    main()
