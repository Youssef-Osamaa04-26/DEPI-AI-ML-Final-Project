"""Shared contracts for the RAG support chatbot.

Everyone codes against these signatures. Do NOT change them without telling the team.
Until the real implementation is merged, the stubs return mock data so others can keep working.
"""
from typing import TypedDict


# ---------- Data formats ----------

class Chunk(TypedDict):
    chunk_id: str      # e.g. "faq_0012_03"
    text: str          # cleaned chunk text
    source: str        # file / ticket id / article title
    metadata: dict     # anything extra (category, date, ...)

# data/processed/chunks.jsonl  -> one Chunk (JSON) per line  (owner: Amr)
# data/eval/questions.jsonl    -> {"question": str, "reference_answer": str} per line (owner: Youssef)


class RetrievedChunk(TypedDict):
    chunk_id: str
    text: str
    source: str
    score: float


class Answer(TypedDict):
    answer: str
    sources: list[RetrievedChunk]
    latency_ms: float


# ---------- Functions ----------

def retrieve(query: str, k: int = 4) -> list[RetrievedChunk]:
    """Owner: BoRHoM. Return the top-k most relevant chunks for the query."""
    return [
        {"chunk_id": "mock_1", "text": "Mock chunk text.", "source": "mock.md", "score": 0.9}
        for _ in range(k)
    ]


def answer(query: str, k: int = 4, use_rag: bool = True) -> Answer:
    """Owner: Youssef. Generate an answer.

    use_rag=True  -> uses retrieve() and builds the prompt from the chunks.
    use_rag=False -> baseline: the model answers with no retrieval.
    """
    return {
        "answer": "This is a mock answer.",
        "sources": retrieve(query, k) if use_rag else [],
        "latency_ms": 0.0,
    }


# ---------- REST API contract (owner: Kerelos) ----------
# POST /ask
#   header: X-API-Key: <key>
#   body:   {"question": "How do I reset my password?"}
#   reply:  Answer (see above)
# GET /health -> {"status": "ok"}

# ---------- MLflow contract (owner: Abanob) ----------
# Log per evaluation run: params (chunk_size, k, model_name, use_rag)
# metrics (bleu, rouge1, rouge2, rougeL, recall_at_k, avg_latency_ms)
