"""Generation: answer(query, k, use_rag) -> Answer.  Owner: Youssef.

use_rag=True  -> retrieve top-k chunks, build a grounded prompt, generate.
use_rag=False -> baseline: same model, no retrieved context.

Env vars:
  GEN_MODEL=google/flan-t5-base      (use google/flan-t5-small if CPU is too slow)
  USE_MOCK_RETRIEVER=1               (use the mock retrieve() from interfaces.py,
                                      handy until chunks.jsonl + the index exist)
"""
import os
import time
from functools import lru_cache

from src.interfaces import Answer, RetrievedChunk
from src import interfaces as _mock

if os.getenv("USE_MOCK_RETRIEVER") == "1":
    retrieve = _mock.retrieve
else:
    from src.retrieval import retrieve

MODEL_NAME = os.getenv("GEN_MODEL", "google/flan-t5-base")
MAX_NEW_TOKENS = int(os.getenv("GEN_MAX_NEW_TOKENS", "128"))
NUM_BEAMS = int(os.getenv("GEN_BEAMS", "1"))  # 1 = greedy (fast); 2+ = beam search (slower)
MIN_NEW_TOKENS = int(os.getenv("GEN_MIN_NEW_TOKENS", "10"))  # avoids one-line non-answers
MAX_INPUT_TOKENS = 1024
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "700"))
MIN_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.40"))  # below this: refuse, no generation

FALLBACK = "I don't know based on the available information."

RAG_PROMPT = (
    "You are a customer support assistant. Reply to the customer's question in "
    "2-3 sentences, based on the information in the context below. If the "
    "context is about a different topic and does not help, reply exactly: "
    f"\"{FALLBACK}\"\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

BASELINE_PROMPT = (
    "Reply to the customer's question in 2-3 sentences.\n\n"
    "Question: {question}\n"
    "Answer:"
)


@lru_cache(maxsize=1)
def _load_model():
    """Load tokenizer + model once (first call is slow, later calls are fast)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def _generate(prompt: str) -> str:
    import torch

    tokenizer, model = _load_model()
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS
    )
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            min_new_tokens=MIN_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            no_repeat_ngram_size=3,  # stops loops like "I'm sorry to hear that." x12
        )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def _build_context(chunks: list[RetrievedChunk]) -> str:
    # No "[1]" numbering: the small model tends to copy those numbers as its answer.
    return "\n\n".join(c["text"][:MAX_CHUNK_CHARS] for c in chunks)


def _trim_to_sentence(text: str) -> str:
    """Cut a reply that stopped mid-sentence back to its last full sentence."""
    import re as _re
    t = text.strip()
    ends = list(_re.finditer(r"(?<!\d)[.!?](?=\s|$)", t))
    if not ends or t[-1] in ".!?":
        return t
    return t[: ends[-1].end()]


def _is_garbage(text: str) -> bool:
    """True for empty answers or ones with no real words, e.g. "[3]" or "..."."""
    return not any(ch.isalpha() for ch in text)


RAG_PROMPT = (
    "You are a customer support assistant. Reply to the customer's question in "
    "2-3 sentences, based on the information in the context below.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)


def answer(
    query: str,
    k: int = 2,  # recall@1 ~ recall@4 in our eval, and a shorter prompt is faster
    use_rag: bool = True,
    exclude_records: set[str] | None = None,
) -> Answer:
    """exclude_records: chunk-id prefixes (e.g. {"faq_00012"}) to leave out of the
    retrieved context. Used only by evaluation, so a test question can't retrieve
    its own record from the index (no leakage). Normal callers ignore it."""
    _load_model()  # load before the timer, so latency_ms excludes the one-time model load
    start = time.perf_counter()

    if use_rag:
        if exclude_records:
            pool = retrieve(query, k + len(exclude_records))
            chunks = [
                c for c in pool if c["chunk_id"].rsplit("_", 1)[0] not in exclude_records
            ][:k]
        else:
            chunks = retrieve(query, k)
        if not chunks or chunks[0]["score"] < MIN_SCORE:
            ms = (time.perf_counter() - start) * 1000
            return {"answer": FALLBACK, "sources": chunks, "latency_ms": round(ms, 1)}
        prompt = RAG_PROMPT.format(context=_build_context(chunks), question=query)
    else:
        chunks = []
        prompt = BASELINE_PROMPT.format(question=query)

    text = _generate(prompt)
    if _is_garbage(text):
        text = FALLBACK
    else:
        text = _trim_to_sentence(text)
    latency_ms = (time.perf_counter() - start) * 1000

    return {"answer": text, "sources": chunks, "latency_ms": round(latency_ms, 1)}


if __name__ == "__main__":
    import json
    import sys

    q = " ".join(sys.argv[1:]) or "How do I reset my password?"
    print("=== RAG ===")
    print(json.dumps(answer(q, use_rag=True), indent=2, ensure_ascii=False))
    print("=== BASELINE ===")
    print(json.dumps(answer(q, use_rag=False), indent=2, ensure_ascii=False))
