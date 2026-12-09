"""Evaluation: RAG vs non-RAG baseline.  Owner: Youssef.

Usage (from the repo root):
  py -m src.evaluation --n 50 --k 4

What it does:
  1. Builds a test set from chunks.jsonl (stratified over intents), saved to
     data/eval/eval_set.jsonl. Each row = question + reference answer + gold intent.
  2. For every question, runs answer() with RAG and without (baseline).
     The test record itself is excluded from retrieval, so there is no leakage.
  3. Computes BLEU, ROUGE-1/2/L, latency, "I don't know" rate, and retrieval
     recall@K (a hit = at least one retrieved chunk has the gold intent).
  4. Saves docs/eval_results.csv (summary) and docs/eval_details.csv (per question),
     and logs both runs to MLflow if it is installed.
"""
import argparse
import csv
import json
import os
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

from src.generation import FALLBACK, MAX_NEW_TOKENS, MODEL_NAME, NUM_BEAMS, answer

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
EVAL_SET = ROOT / "data" / "eval" / "eval_set.jsonl"
RESULTS = ROOT / "docs" / "eval_results.csv"
DETAILS = ROOT / "docs" / "eval_details.csv"

QA_RE = re.compile(r"Question:\s*(.*?)\s*Answer:\s*(.*)", re.S)
INTENT_RE = re.compile(r"Intent:\s*(\S+)")


def record_prefix(chunk_id: str) -> str:
    """'faq_00012_01' -> 'faq_00012' (all chunks of one dataset record share it)."""
    return chunk_id.rsplit("_", 1)[0]


# ---------------------------------------------------------------- eval set

def build_eval_set(n: int, seed: int = 42) -> list[dict]:
    rows = [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]

    # records that were split into several chunks have a truncated answer -> skip them
    split_records = {
        record_prefix(r["chunk_id"]) for r in rows if r["metadata"].get("chunk_index", 1) > 1
    }

    by_intent = defaultdict(list)
    for r in rows:
        if r["metadata"].get("chunk_index") != 1:
            continue
        prefix = record_prefix(r["chunk_id"])
        if prefix in split_records:
            continue
        m = QA_RE.search(r["text"])
        if not m:
            continue
        question, reference = m.group(1).strip(), m.group(2).strip()
        if len(question.split()) < 3 or len(reference.split()) < 5:
            continue
        by_intent[r["metadata"]["intent"]].append(
            {
                "record": prefix,
                "question": question,
                "reference_answer": reference,
                "intent": r["metadata"]["intent"],
                "category": r["metadata"].get("category", ""),
            }
        )

    rng = random.Random(seed)
    for items in by_intent.values():
        rng.shuffle(items)

    picked, intents = [], sorted(by_intent)
    while len(picked) < n and any(by_intent.values()):  # round-robin over intents
        for intent in intents:
            if by_intent[intent] and len(picked) < n:
                picked.append(by_intent[intent].pop())

    EVAL_SET.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_SET.open("w", encoding="utf-8") as f:
        for row in picked:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return picked


def load_eval_set(n: int, rebuild: bool) -> list[dict]:
    if EVAL_SET.exists() and not rebuild:
        rows = [json.loads(line) for line in EVAL_SET.open(encoding="utf-8")]
        if len(rows) >= n:
            return rows[:n]
    return build_eval_set(n)


# ---------------------------------------------------------------- metrics

def intent_of(chunk: dict) -> str | None:
    m = INTENT_RE.search(chunk["text"])
    return m.group(1) if m else None


def run(rows: list[dict], k: int) -> list[dict]:
    records = []
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row['question'][:70]}", flush=True)
        rag = answer(row["question"], k=k, use_rag=True, exclude_records={row["record"]})
        base = answer(row["question"], k=k, use_rag=False)
        intents = [intent_of(c) for c in rag["sources"]]
        records.append(
            {
                "question": row["question"],
                "intent": row["intent"],
                "reference_answer": row["reference_answer"],
                "rag_answer": rag["answer"],
                "baseline_answer": base["answer"],
                "rag_latency_ms": rag["latency_ms"],
                "baseline_latency_ms": base["latency_ms"],
                "hit_at_1": bool(intents[:1] and intents[0] == row["intent"]),
                "hit_at_k": row["intent"] in intents,
            }
        )
    return records


def summarize(records: list[dict]) -> dict[str, dict]:
    import sacrebleu
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    refs = [r["reference_answer"] for r in records]
    out = {}
    for system in ("rag", "baseline"):
        hyps = [r[f"{system}_answer"] for r in records]
        scores = [scorer.score(ref, hyp) for ref, hyp in zip(refs, hyps)]
        out[system] = {
            "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "rouge1": round(statistics.mean(s["rouge1"].fmeasure for s in scores), 4),
            "rouge2": round(statistics.mean(s["rouge2"].fmeasure for s in scores), 4),
            "rougeL": round(statistics.mean(s["rougeL"].fmeasure for s in scores), 4),
            "avg_latency_ms": round(statistics.mean(r[f"{system}_latency_ms"] for r in records), 1),
            "p50_latency_ms": round(statistics.median(r[f"{system}_latency_ms"] for r in records), 1),
            "idk_rate": round(sum(h == FALLBACK for h in hyps) / len(hyps), 3),
        }
    out["rag"]["recall_at_1"] = round(statistics.mean(r["hit_at_1"] for r in records), 3)
    out["rag"]["recall_at_k"] = round(statistics.mean(r["hit_at_k"] for r in records), 3)
    return out


# ---------------------------------------------------------------- output

def save(records: list[dict], summary: dict[str, dict]) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    fields = ["system", "bleu", "rouge1", "rouge2", "rougeL",
              "avg_latency_ms", "p50_latency_ms", "idk_rate", "recall_at_1", "recall_at_k"]
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        for system, metrics in summary.items():
            writer.writerow({"system": system, **metrics})
    with DETAILS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def print_table(summary: dict[str, dict]) -> None:
    metrics = ["bleu", "rouge1", "rouge2", "rougeL", "avg_latency_ms",
               "p50_latency_ms", "idk_rate", "recall_at_1", "recall_at_k"]
    print("\n" + "metric".ljust(18) + "rag".rjust(12) + "baseline".rjust(12))
    for name in metrics:
        print(
            name.ljust(18)
            + str(summary["rag"].get(name, "-")).rjust(12)
            + str(summary["baseline"].get(name, "-")).rjust(12)
        )


def log_mlflow(summary: dict[str, dict], k: int, n: int, tag: str = "") -> None:
    try:
        import mlflow
    except ImportError:
        print("mlflow is not installed -> skipping experiment tracking")
        return
    mlflow.set_experiment("rag-vs-baseline")
    for system, metrics in summary.items():
        with mlflow.start_run(run_name=f"{system}-{tag}" if tag else system):
            mlflow.log_params(
                {
                    "use_rag": system == "rag",
                    "k": k,
                    "n_questions": n,
                    "model_name": MODEL_NAME,
                    "num_beams": NUM_BEAMS,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "chunk_size": os.getenv("CHUNK_SIZE", "see ingestion.py"),
                }
            )
            mlflow.log_metrics({key: float(v) for key, v in metrics.items()})
            mlflow.log_artifact(str(RESULTS))
            mlflow.log_artifact(str(DETAILS))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="number of test questions")
    parser.add_argument("--k", type=int, default=2, help="chunks retrieved per question")
    parser.add_argument("--rebuild", action="store_true", help="rebuild eval_set.jsonl")
    parser.add_argument("--tag", default="", help="experiment name; saves docs/eval_*_<tag>.csv")
    args = parser.parse_args()

    global RESULTS, DETAILS
    if args.tag:  # experiments don't overwrite the committed result files
        RESULTS = ROOT / "docs" / f"eval_results_{args.tag}.csv"
        DETAILS = ROOT / "docs" / f"eval_details_{args.tag}.csv"

    rows = load_eval_set(args.n, args.rebuild)
    records = run(rows, args.k)
    summary = summarize(records)
    save(records, summary)
    print_table(summary)
    print(f"\nSaved: {RESULTS}\n       {DETAILS}\n       {EVAL_SET}")
    log_mlflow(summary, args.k, len(rows), args.tag)


if __name__ == "__main__":
    main()
