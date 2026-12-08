"""Embeddings, FAISS vector index, retrieval, and Recall@K evaluation (Owner: BoRHoM).

Implements the shared `retrieve(query, k)` contract from `src/interfaces.py` and
provides `build_index()` (also used by `src/refresh_embeddings.py`) plus CLI commands:

    python -m src.retrieval --build
    python -m src.retrieval --query "How do I reset my password?" --k 4
    python -m src.retrieval --eval
    python -m src.retrieval --experiment
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.interfaces import Chunk, RetrievedChunk

# ---------- Paths & Constants ----------
ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_PATH = ROOT / "data" / "processed" / "chunks.faiss"
META_PATH = ROOT / "data" / "processed" / "chunks_meta.json"
EVAL_PATH = ROOT / "data" / "eval" / "retrieval_eval.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Module-level cache so FastAPI requests do not reload the model/index on every call
_MODEL: SentenceTransformer | None = None
_INDEX: faiss.Index | None = None
_CHUNKS_META: list[Chunk] | None = None


# ---------- Mock / Fallback Knowledge Base (used until Amr's real chunks.jsonl arrives) ----------
SAMPLE_KB_DOCS: list[dict[str, str]] = [
    {
        "source": "faq_password_reset",
        "category": "account",
        "text": (
            "To reset your forgotten account password, open the login page and click Forgot Password. "
            "Enter your registered email address to receive a one-time password reset link valid for 15 minutes. "
            "If the email does not arrive, check your spam folder or request a new link from account recovery."
        ),
    },
    {
        "source": "faq_two_factor_auth",
        "category": "security",
        "text": (
            "You can enable Two-Factor Authentication (2FA) under Settings > Security > Two-Step Verification. "
            "We support authenticator apps such as Google Authenticator and Authy as well as SMS verification codes. "
            "Save your 10 backup recovery codes in a safe place in case you lose access to your phone."
        ),
    },
    {
        "source": "faq_order_tracking",
        "category": "shipping",
        "text": (
            "To track your order status and shipment location, visit My Orders and select the order number. "
            "Once your package ships, a tracking link and carrier number are sent via email and SMS. "
            "Tracking updates may take up to 24 hours to appear after carrier pickup."
        ),
    },
    {
        "source": "faq_refund_policy",
        "category": "refunds",
        "text": (
            "Customers may request a full refund within 30 days of delivery for unused items in original packaging. "
            "Once our warehouse inspects the returned item, refunds are issued to the original payment method "
            "within 5 to 7 business days. Digital downloads are non-refundable once activated."
        ),
    },
    {
        "source": "faq_cancel_order",
        "category": "orders",
        "text": (
            "You can cancel an order free of charge within 2 hours of placing it, provided it has not entered "
            "shipping preparation. Go to My Orders, choose Cancel Order, and select a reason. "
            "If the package has already shipped, refuse delivery or initiate a standard return after arrival."
        ),
    },
    {
        "source": "faq_change_address",
        "category": "shipping",
        "text": (
            "Shipping addresses can only be modified before the order is dispatched from our fulfillment center. "
            "Open Order Details and click Edit Delivery Address, or contact customer support immediately. "
            "After dispatch, address redirection depends on the local courier policy."
        ),
    },
    {
        "source": "faq_damaged_item",
        "category": "returns",
        "text": (
            "If your order arrives damaged, defective, or missing parts, report the issue within 48 hours of delivery. "
            "Upload clear photos of the damaged product and shipping box in the Support Portal to receive "
            "a free prepaid return label and an immediate replacement or full refund."
        ),
    },
    {
        "source": "faq_payment_methods",
        "category": "billing",
        "text": (
            "We accept Visa, MasterCard, American Express, PayPal, Apple Pay, and bank wire transfers for enterprise plans. "
            "All card transactions are encrypted with PCI-DSS Level 1 compliance. "
            "Cash on delivery is available for eligible domestic orders under 200 USD."
        ),
    },
    {
        "source": "faq_billing_invoice",
        "category": "billing",
        "text": (
            "Official VAT and tax invoices are generated automatically after payment confirmation. "
            "To download a PDF invoice or update your company tax ID, navigate to Billing > Invoices "
            "and click Download PDF next to the transaction date."
        ),
    },
    {
        "source": "faq_subscription_cancel",
        "category": "subscriptions",
        "text": (
            "Monthly and annual subscriptions renew automatically unless canceled at least 24 hours before the renewal date. "
            "Go to Billing > Subscription Plan > Cancel Renewal. Your premium features remain active "
            "until the end of the current paid billing cycle with no early termination penalty."
        ),
    },
    {
        "source": "faq_promo_codes",
        "category": "promotions",
        "text": (
            "Apply promotional discount codes or gift vouchers on the checkout page inside the Promo Code box before paying. "
            "Only one promo code can be used per order, and codes cannot be combined with clearance bundles "
            "or applied retroactively after checkout is completed."
        ),
    },
    {
        "source": "faq_international_shipping",
        "category": "shipping",
        "text": (
            "We ship internationally to over 65 countries via DHL Express and FedEx International Priority. "
            "International delivery typically takes 5 to 10 business days. Import duties, customs taxes, "
            "and clearance fees are calculated at checkout or collected by the destination customs authority."
        ),
    },
    {
        "source": "faq_warranty_claim",
        "category": "warranty",
        "text": (
            "All electronic devices include a 12-month limited manufacturer warranty covering hardware defects. "
            "Accidental liquid damage, unauthorized repairs, and normal battery wear are excluded. "
            "Submit warranty claims with your serial number and proof of purchase under Support > Warranty."
        ),
    },
    {
        "source": "faq_account_deletion",
        "category": "privacy",
        "text": (
            "Under GDPR and data privacy regulations, you can permanently delete your account and personal data "
            "from Settings > Privacy > Delete Account. Account deletion requests have a 14-day grace period, "
            "after which all profile records are irreversibly anonymized."
        ),
    },
    {
        "source": "faq_live_agent_hours",
        "category": "support",
        "text": (
            "Our AI support assistant is available 24/7 for instant answers. Live human support agents are available "
            "Monday through Saturday from 8:00 AM to 10:00 PM UTC via live chat, ticket escalation, "
            "or phone hotline for urgent account and billing emergencies."
        ),
    },
]

SAMPLE_EVAL_QUESTIONS: list[dict[str, str]] = [
    {"question": "I forgot my password, how can I reset it?", "gold_source": "faq_password_reset", "gold_span": "forgot password"},
    {"question": "How long is the password reset link valid?", "gold_source": "faq_password_reset", "gold_span": "15 minutes"},
    {"question": "How do I save backup codes for 2FA?", "gold_source": "faq_two_factor_auth", "gold_span": "10 backup recovery codes"},
    {"question": "How long can carrier tracking updates take to appear?", "gold_source": "faq_order_tracking", "gold_span": "24 hours"},
    {"question": "What is your 30-day return policy for digital downloads?", "gold_source": "faq_refund_policy", "gold_span": "non-refundable"},
    {"question": "How many business days does it take to get my money back?", "gold_source": "faq_refund_policy", "gold_span": "5 to 7 business days"},
    {"question": "Within how many hours can I cancel an order for free?", "gold_source": "faq_cancel_order", "gold_span": "2 hours"},
    {"question": "How do I change my delivery address before shipping?", "gold_source": "faq_change_address", "gold_span": "edit delivery address"},
    {"question": "Within how many hours must I report a damaged item?", "gold_source": "faq_damaged_item", "gold_span": "48 hours"},
    {"question": "Is cash on delivery available and what is the order limit?", "gold_source": "faq_payment_methods", "gold_span": "200 usd"},
    {"question": "Where do I download my PDF tax invoice?", "gold_source": "faq_billing_invoice", "gold_span": "download pdf"},
    {"question": "How early must I cancel my subscription before renewal?", "gold_source": "faq_subscription_cancel", "gold_span": "24 hours before"},
    {"question": "Can I combine promo codes with clearance bundles?", "gold_source": "faq_promo_codes", "gold_span": "clearance bundles"},
    {"question": "How many business days does international DHL shipping take?", "gold_source": "faq_international_shipping", "gold_span": "5 to 10 business days"},
    {"question": "Does the 12-month warranty cover water or liquid damage?", "gold_source": "faq_warranty_claim", "gold_span": "liquid damage"},
    {"question": "How long is the grace period before account deletion is permanent?", "gold_source": "faq_account_deletion", "gold_span": "14-day grace period"},
    {"question": "What hours are live human customer support agents online?", "gold_source": "faq_live_agent_hours", "gold_span": "8:00 am to 10:00 pm"},
]


# ---------- Helpers ----------

def chunk_words(
    docs: list[dict[str, str]],
    chunk_size: int = 60,
    overlap: int = 15,
) -> list[Chunk]:
    """Split documents into word-based overlapping chunks matching `Chunk` TypedDict."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    step = max(1, chunk_size - overlap)
    chunks: list[Chunk] = []

    for doc in docs:
        words = doc["text"].split()
        source = doc["source"]
        category = doc.get("category", "general")
        if not words:
            continue
        part_idx = 0
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + chunk_size])
            if not piece:
                continue
            chunks.append(
                {
                    "chunk_id": f"{source}_{part_idx:02d}",
                    "text": piece,
                    "source": source,
                    "metadata": {"category": category, "chunk_size": chunk_size, "overlap": overlap},
                }
            )
            part_idx += 1
            if start + chunk_size >= len(words):
                break
    return chunks


def ensure_sample_data(chunks_path: Path = CHUNKS_PATH, eval_path: Path = EVAL_PATH) -> None:
    """Create mock chunks.jsonl and retrieval_eval.jsonl if Amr's/Youssef's files are not present yet."""
    if not chunks_path.exists() or chunks_path.stat().st_size == 0:
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        sample_chunks = chunk_words(SAMPLE_KB_DOCS, chunk_size=60, overlap=15)
        with open(chunks_path, "w", encoding="utf-8") as f:
            for ch in sample_chunks:
                f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    if not eval_path.exists() or eval_path.stat().st_size == 0:
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        with open(eval_path, "w", encoding="utf-8") as f:
            for item in SAMPLE_EVAL_QUESTIONS:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_chunks(chunks_path: Path | str = CHUNKS_PATH) -> list[Chunk]:
    """Read `data/processed/chunks.jsonl` (keys: chunk_id, text, source, metadata)."""
    path = Path(chunks_path)
    if not path.exists() or path.stat().st_size == 0:
        ensure_sample_data(path)

    chunks: list[Chunk] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            chunks.append(
                {
                    "chunk_id": str(obj["chunk_id"]),
                    "text": str(obj["text"]),
                    "source": str(obj["source"]),
                    "metadata": dict(obj.get("metadata") or {}),
                }
            )
    if not chunks:
        raise ValueError(f"No valid chunks found in {path}")
    return chunks


def get_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Lazy-load and cache the SentenceTransformer embedding model on CPU."""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(model_name, device="cpu")
    return _MODEL


# ---------- Core Indexing & Retrieval ----------

def build_index(
    chunks_path: Path | str = CHUNKS_PATH,
    index_path: Path | str = INDEX_PATH,
    meta_path: Path | str = META_PATH,
    model_name: str = MODEL_NAME,
) -> faiss.Index:
    """Encode chunks with `all-MiniLM-L6-v2`, build a normalized FAISS cosine index, and save to disk."""
    global _INDEX, _CHUNKS_META

    chunks = load_chunks(chunks_path)
    model = get_model(model_name)
    texts = [c["text"] for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    # Ensure exact unit L2 norm so Inner Product == Cosine Similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = Path(index_path)
    meta_path = Path(meta_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    _INDEX = index
    _CHUNKS_META = chunks
    return index


def load_index(
    index_path: Path | str = INDEX_PATH,
    meta_path: Path | str = META_PATH,
) -> tuple[faiss.Index, list[Chunk]]:
    """Load FAISS index and chunk metadata from disk (building automatically if missing)."""
    global _INDEX, _CHUNKS_META

    index_path = Path(index_path)
    meta_path = Path(meta_path)

    if not index_path.exists() or not meta_path.exists():
        build_index(index_path=index_path, meta_path=meta_path)

    if _INDEX is None or _CHUNKS_META is None:
        _INDEX = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            _CHUNKS_META = json.load(f)

    return _INDEX, _CHUNKS_META


def retrieve(query: str, k: int = 4) -> list[RetrievedChunk]:
    """Return the top-k most relevant chunks for `query` (matches `src/interfaces.py` contract)."""
    if not query or not query.strip() or k <= 0:
        return []

    index, chunks_meta = load_index()
    if index.ntotal == 0:
        return []

    model = get_model()
    q_emb = model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    faiss.normalize_L2(q_emb)

    top_k = min(k, index.ntotal)
    scores, indices = index.search(q_emb, top_k)

    results: list[RetrievedChunk] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks_meta):
            continue
        chunk = chunks_meta[idx]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "source": chunk["source"],
                "score": round(float(score), 4),
            }
        )
    return results


# ---------- Recall@K Evaluation & Experiments ----------

def evaluate_recall_at_k(
    eval_questions: list[dict[str, Any]] | None = None,
    ks: tuple[int, ...] = (1, 3, 5),
    retrieve_fn: Any = retrieve,
) -> dict[str, float]:
    """Compute Recall@K (default @1, @3, @5) over evaluation questions.

    Each question dict should specify `question` and either `gold_chunk_id` or `gold_source`
    (also accepts `chunk_id` / `source`).
    """
    if eval_questions is None:
        ensure_sample_data()
        eval_questions = []
        with open(EVAL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    eval_questions.append(json.loads(line))

    if not eval_questions:
        return {f"recall@{k}": 0.0 for k in ks}

    max_k = max(ks)
    hits = {k: 0 for k in ks}
    latencies_ms: list[float] = []

    for item in eval_questions:
        question = item["question"]
        gold_chunk = item.get("gold_chunk_id") or item.get("chunk_id")
        gold_source = item.get("gold_source") or item.get("source")
        gold_span = (item.get("gold_span") or "").strip().lower()
        ref_answer = (item.get("reference_answer") or "").strip().lower()

        t0 = time.perf_counter()
        retrieved = retrieve_fn(question, k=max_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for k in ks:
            top_k = retrieved[:k]
            matched = False
            for r in top_k:
                source_ok = (gold_chunk and r["chunk_id"] == gold_chunk) or (
                    gold_source and r["source"] == gold_source
                )
                if source_ok:
                    if not gold_span or gold_span in r["text"].lower():
                        matched = True
                        break
                if not gold_chunk and not gold_source and ref_answer:
                    ref_words = {w for w in ref_answer.split() if len(w) > 3}
                    chunk_words_set = set(r["text"].lower().split())
                    if ref_words and (len(ref_words & chunk_words_set) / len(ref_words)) >= 0.5:
                        matched = True
                        break
            if matched:
                hits[k] += 1

    total = len(eval_questions)
    metrics = {f"recall@{k}": round(hits[k] / total, 4) for k in ks}
    metrics["avg_latency_ms"] = round(float(np.mean(latencies_ms)), 2)
    return metrics


def run_chunk_size_experiments(
    chunk_sizes: tuple[int, ...] = (18, 35, 60),
    ks: tuple[int, ...] = (1, 3, 5),
) -> list[dict[str, Any]]:
    """Experiment across chunk_size and k values, returning a summary table of Recall@K & latency."""
    model = get_model()
    rows: list[dict[str, Any]] = []

    for c_size in chunk_sizes:
        overlap = max(4, c_size // 4)
        exp_chunks = chunk_words(SAMPLE_KB_DOCS, chunk_size=c_size, overlap=overlap)

        texts = [c["text"] for c in exp_chunks]
        embs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        faiss.normalize_L2(embs)

        temp_index = faiss.IndexFlatIP(embs.shape[1])
        temp_index.add(embs)

        def _temp_retrieve(q: str, k: int = 4) -> list[RetrievedChunk]:
            q_vec = model.encode([q], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
            faiss.normalize_L2(q_vec)
            scores, idxs = temp_index.search(q_vec, min(k, temp_index.ntotal))
            return [
                {
                    "chunk_id": exp_chunks[i]["chunk_id"],
                    "text": exp_chunks[i]["text"],
                    "source": exp_chunks[i]["source"],
                    "score": round(float(s), 4),
                }
                for s, i in zip(scores[0], idxs[0])
                if i >= 0
            ]

        metrics = evaluate_recall_at_k(SAMPLE_EVAL_QUESTIONS, ks=ks, retrieve_fn=_temp_retrieve)
        rows.append(
            {
                "chunk_size_words": c_size,
                "overlap_words": overlap,
                "num_chunks": len(exp_chunks),
                **metrics,
            }
        )
    return rows


# ---------- CLI (`python -m src.retrieval --build`) ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build and query the FAISS retrieval index.")
    parser.add_argument("--build", action="store_true", help="Build and save FAISS index from chunks.jsonl")
    parser.add_argument("--query", type=str, default=None, help="Run a test query against the index")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve (default: 4)")
    parser.add_argument("--eval", action="store_true", help="Run Recall@1, @3, @5 evaluation")
    parser.add_argument("--experiment", action="store_true", help="Run chunk_size vs k experiment table")
    args = parser.parse_args()

    if args.build:
        t0 = time.perf_counter()
        idx = build_index()
        elapsed = (time.perf_counter() - t0) * 1000.0
        print(f"[OK] Built FAISS index with {idx.ntotal} vectors in {elapsed:.1f} ms -> {INDEX_PATH}")

    if args.query:
        results = retrieve(args.query, k=args.k)
        print(f"\nTop-{args.k} results for: {args.query!r}")
        for rank, r in enumerate(results, start=1):
            print(f"  {rank}. [{r['score']:.4f}] ({r['source']} | {r['chunk_id']}) {r['text'][:110]}...")

    if args.eval:
        metrics = evaluate_recall_at_k()
        print("\nRecall@K Evaluation:")
        for key, val in metrics.items():
            print(f"  {key}: {val}")

    if args.experiment:
        rows = run_chunk_size_experiments()
        print("\nExperiment Results (chunk_size vs Recall@K):")
        header = f"{'chunk_size':>10} | {'overlap':>7} | {'chunks':>6} | {'Recall@1':>8} | {'Recall@3':>8} | {'Recall@5':>8} | {'Latency(ms)':>11}"
        print(header)
        print("-" * len(header))
        for r in rows:
            print(
                f"{r['chunk_size_words']:>10} | {r['overlap_words']:>7} | {r['num_chunks']:>6} | "
                f"{r['recall@1']:>8.4f} | {r['recall@3']:>8.4f} | {r['recall@5']:>8.4f} | {r['avg_latency_ms']:>11.2f}"
            )

    if not any([args.build, args.query, args.eval, args.experiment]):
        parser.print_help()


if __name__ == "__main__":
    main()
