# Retrieval: Embeddings, FAISS Index, and Experiments

**Owner:** BoRHoM — NLP Engineering  
**Project:** Customer Support RAG-Powered Intelligent Chatbot  
**Module:** [`src/retrieval.py`](../src/retrieval.py)  
**Experiments notebook:** [`notebooks/02_retrieval_experiments.ipynb`](../notebooks/02_retrieval_experiments.ipynb)

---

## 1. Role in the RAG pipeline

The retrieval layer connects the preprocessed knowledge base (`data/processed/chunks.jsonl`, 27,310 chunks from the Bitext Customer Support dataset) to the generator (`google/flan-t5-base` in `src/generation.py`).

```text
Customer Question
   │
   ▼
all-MiniLM-L6-v2 (384-d L2-normalized embedding, CPU)
   │
   ▼
FAISS IndexFlatIP (27,310 vectors, exact cosine similarity, ~16 ms)
   │
   ▼
Top-k RetrievedChunk records (default k = 2) ──► flan-t5-base ──► Cited Answer
```

It implements the shared contract from `src/interfaces.py`:

```python
retrieve(query: str, k: int = 4) -> list[RetrievedChunk]
# Each item: {"chunk_id": str, "text": str, "source": str, "score": float}
```

---

## 2. Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

| Property | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Architecture | 6-layer MiniLM Transformer (distilled from BERT/MiniLM) |
| Parameters | ~22.7M (~90 MB on disk) |
| Output dimension | **384** (`float32`) |
| Max sequence length | 256 WordPiece tokens |
| Inference device | CPU (no GPU required) |
| Query encoding + FAISS search | **~16.2 ms** median on CPU |

### Why we chose `all-MiniLM-L6-v2`

1. **Strong semantic matching for customer support:** Trained on over 1B sentence pairs for semantic similarity, so rephrased questions, slang, and typos still map close to the right support record.
2. **CPU-first speed and small footprint:** Fits cleanly inside our Docker image and 4 GB RAM target without needing a GPU. Retrieval takes ~16 ms, leaving almost the entire ~3 s latency budget for `flan-t5-base` generation.
3. **Compact 384-dimensional vectors:** Smaller than 768-d models (`all-mpnet-base-v2`, `bge-base`), cutting the prebuilt FAISS index size in half (~40 MB instead of ~80 MB) so it can be committed to the repo and loaded in ~0.4 s.

---

## 3. FAISS index architecture

The index is built in `build_index()` (`src/retrieval.py`) and saved to disk:

- **Index type:** `faiss.IndexFlatIP(384)` — exact exhaustive Inner Product search (no quantization loss, deterministic results).
- **Cosine similarity via L2 normalization:** Every chunk embedding and query embedding is normalized to unit L2 norm (`normalize_embeddings=True` + `faiss.normalize_L2()`). For unit vectors $u, v$, inner product equals cosine similarity:
  $$\text{IP}(u, v) = u \cdot v = \|u\|_2 \|v\|_2 \cos(\theta) = \cos(\theta) \in [-1, 1]$$
- **Prebuilt and committed artifacts:**
  - `data/processed/chunks.faiss`: **27,310 vectors × 384 dims** (`41,948,205` bytes / ~40.0 MB).
  - `data/processed/chunks_meta.json`: aligned chunk metadata (`chunk_id`, `text`, `source`, `metadata`) indexed by FAISS vector position.
- **Zero-rebuild runtime & caching:** The index and model are lazy-loaded once into module-level globals (`_MODEL`, `_INDEX`, `_CHUNKS_META`) so FastAPI requests never reload them from disk (~418 ms one-time load, ~16 ms per query).
- **Score-based refusal integration:** Cosine similarity scores feed directly into `src/generation.py`'s refusal gate (`MIN_RETRIEVAL_SCORE = 0.40`). In-scope Bitext questions average a top-1 cosine score of **0.7738**, giving a clean margin above the `0.40` refusal cutoff.

### CLI commands

```powershell
python -m src.retrieval --build                                   # Build & save chunks.faiss + chunks_meta.json
python -m src.retrieval --query "How do I cancel my order?" --k 2 # Run a quick retrieval check
python -m src.retrieval --eval                                    # Compute Recall@1, @3, @5 on eval file
python -m src.retrieval --experiment                              # Run chunk_size vs Recall@K sweep
```

Scheduled index refreshes are handled by `src/refresh_embeddings.py`, which checks the SHA-256 hash of `chunks.jsonl` and calls `build_index()` only when the knowledge base changes.

---

## 4. Retrieval experiments

### 4.1 Chunk size and overlap sweep (`notebooks/02_retrieval_experiments.ipynb`)

Before the full Bitext dataset was ingested, we ran a controlled chunk-size sweep on 15 multi-sentence customer-support FAQ documents (17 evaluation questions requiring exact source + answer-span match, `overlap = 25%`):

| `chunk_size` (words) | `overlap` (words) | Total chunks | Recall@1 | Recall@3 | Recall@5 | Avg latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 2 | 82 | 0.3529 | 0.8235 | 0.8235 | 9.64 |
| 20 | 5 | 45 | 0.7059 | 1.0000 | 1.0000 | 9.47 |
| **40** | **10** | **24** | **1.0000** | **1.0000** | **1.0000** | **9.55** |
| **70** | **17** | **15** | **1.0000** | **1.0000** | **1.0000** | **9.20** |

![Effect of chunk size and Top-K on retrieval Recall@K](screenshots/retrieval_chunk_size_experiment.png)

**Takeaways:**
- **Over-fragmentation hurts top-1 precision:** At `chunk_size = 10` words, sentences split mid-thought and `Recall@1` drops to `0.3529`.
- **Keeping full Q&A context wins:** Once chunks keep complete FAQ answers (`>= 40` words in the FAQ sweep; `300` words with `50`-word overlap in the production Bitext pipeline where median response length is 90 words), top-1 retrieval becomes highly accurate without adding search latency.

### 4.2 Choosing `k` on the full Bitext index (27,310 chunks)

We evaluated `k ∈ {1, 2, 3, 4, 5}` on the **50 held-out Bitext questions** (`data/eval/eval_set.jsonl`, stratified across all 27 intents) using **intent-based Recall@K** with **zero leakage** (the test question's own record is excluded from retrieval, matching `src/evaluation.py`):

| `k` | Intent-based Recall@K | Hits / 50 | Retrieval latency (P50) | End-to-end RAG latency (CPU) |
|---:|---:|---:|---:|---:|
| 1 | 0.96 | 48 / 50 | 16.2 ms | Fastest, no backup chunk |
| **2 (selected)** | **0.96** | **48 / 50** | **16.2 ms** | **~3.3 s median (~2.8–3.3 s)** |
| 3 | 0.96 | 48 / 50 | 16.2 ms | Higher prompt length |
| 4 (initial default) | 0.96 | 48 / 50 | 16.2 ms | 7–9 s (too slow on CPU) |
| 5 | 0.96 | 48 / 50 | 16.2 ms | Slower, more distractor text |

![Real Bitext index Recall@K on 50 held-out questions](screenshots/retrieval_recall_at_k.png)

**Why intent-based recall?** Every chunk in the Bitext dataset shares the same `source` string (`"Bitext Customer Support Dataset"`), so matching by `source` would trivially be `1.00`. Measuring whether at least one of the top-`k` chunks matches the question's gold `intent` (while excluding the test record itself) is a strict, leakage-free retrieval check.

**Why `k = 2` replaced `k = 4` as the API default:**
- `Recall@2` already reaches **0.96** (`48 / 50`), identical to `Recall@4`.
- Retrieval itself is only **~16 ms**, so the bottleneck is `flan-t5-base` encoding a longer prompt on CPU.
- Dropping from `k = 4` to `k = 2` kept retrieval recall at **0.96** while cutting end-to-end CPU response time from **7–9 seconds down to ~3 seconds** — while still giving the generator a second supporting chunk for context.

---

## 5. End-to-end impact: RAG vs. fair baseline (50 held-out questions, `k = 2`)

With `all-MiniLM-L6-v2` + FAISS (`k = 2`) grounding `flan-t5-base`, RAG outperforms the plain LLM baseline (same model and instructions, no retrieved context) on every quality metric:

| Metric | RAG (`k = 2`) | Plain LLM Baseline | Relative gain |
|---|---:|---:|---:|
| **ROUGE-1** | **0.292** | 0.102 | **2.9×** |
| **ROUGE-2** | **0.129** | 0.023 | **5.7×** |
| **ROUGE-L** | **0.215** | 0.079 | **2.7×** |
| **BLEU** | **1.45** | 0.00 | — |
| **Retrieval Recall@2** | **0.96** | n/a | 48 / 50 intents hit |
| **Median latency (CPU)** | ~3.3 s (~16 ms retrieval) | 0.9 s | +2.4 s for grounded context |

> *Note:* Raising `GEN_MAX_NEW_TOKENS` from 64 to 128 in the latest `docs/eval_results.csv` further increased RAG quality to ROUGE-1 `0.320`, ROUGE-2 `0.145`, BLEU `3.50` while keeping **Recall@2 = 0.96** and median latency at **3.1 s**.
