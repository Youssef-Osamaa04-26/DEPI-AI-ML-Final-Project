# Tasks and AI prompts per member

How to use: copy your section into Claude / ChatGPT / Copilot. Read and understand what it gives you, run it, and test it. In the discussion each of you will be asked about your own part.

Shared context (paste this before your own prompt):

```
We are building a Customer Support RAG chatbot (Python 3.10+). Pipeline:
data -> cleaning + chunking -> chunks.jsonl -> embeddings -> vector store -> retrieve(query, k) -> answer(query) -> FastAPI /ask -> Docker -> Azure, with MLflow tracking and a Streamlit dashboard.
Shared contracts are in src/interfaces.py (Chunk, RetrievedChunk, Answer, retrieve, answer). Keep those signatures exactly. We have 3 days, so keep it simple and working, CPU only.
```

---

## Amr: Data Engineer
**Deliverables:** `data/processed/chunks.jsonl`, EDA notebook `notebooks/01_eda.ipynb`, `src/ingestion.py`
**First sample of chunks.jsonl by Tuesday noon.**

```
Role: Data Engineer.
1. Load a public customer support dataset from Hugging Face (e.g. "bitext/Bitext-customer-support-llm-chatbot-training-dataset") with the `datasets` library.
2. Clean the text (lowercase where useful, remove HTML/extra whitespace/duplicates/empty rows).
3. Build knowledge-base documents: combine the instruction/response pairs into short FAQ-style documents with a source name and category.
4. Chunk the documents (default ~300 tokens, 50 overlap; make chunk_size and overlap parameters).
5. Save to data/processed/chunks.jsonl, one JSON per line with keys: chunk_id, text, source, metadata.
6. In a notebook, do EDA: top categories/intents, text length distribution, most common questions, with matplotlib/plotly charts and a short written conclusion for each chart.
Write clean functions in src/ingestion.py (load_data, clean_text, chunk_documents, save_chunks) and a main() that runs everything.
```

---

## BoRHoM: NLP Engineer
**Deliverables:** `src/retrieval.py` with `retrieve(query, k)`, recall@K evaluation
**Works on a tiny mock chunks file until Amr's real one arrives.**

```
Role: NLP Engineer.
1. Read data/processed/chunks.jsonl (keys: chunk_id, text, source, metadata).
2. Create embeddings with sentence-transformers (all-MiniLM-L6-v2) and build a FAISS index (cosine similarity via normalized vectors). Save and load the index from disk.
3. Implement retrieve(query: str, k: int = 4) -> list[RetrievedChunk] returning chunk_id, text, source, score. Keep it matching src/interfaces.py.
4. Implement a build_index() function and a CLI: `python -m src.retrieval --build`.
5. Implement recall@K evaluation: for each eval question, check whether the gold source/chunk is among the top-K results. Report recall@1, @3, @5.
6. Experiment with chunk_size and k, and write a small table of results.
Explain the code briefly so I can present it.
```

---

## Youssef: Team Lead / ML Engineer
**Deliverables:** `src/generation.py` with `answer()`, `src/evaluation.py`, evaluation question set, RAG vs baseline table

```
Role: ML Engineer.
1. Implement answer(query, k=4, use_rag=True) -> Answer in src/generation.py using a small Hugging Face instruction model that runs on CPU (e.g. google/flan-t5-base or Qwen2.5-0.5B-Instruct).
2. If use_rag=True: call retrieve(query, k), build a prompt that tells the model to answer ONLY from the context and say it does not know otherwise, and return the answer + sources + latency_ms.
3. If use_rag=False: baseline, same model with no context.
4. In src/evaluation.py, load data/eval/questions.jsonl (question, reference_answer) and compute BLEU (sacrebleu) and ROUGE-1/2/L (rouge-score) for RAG and for the baseline. Output a comparison table and save it to docs/eval_results.csv.
5. Make the script log params and metrics to MLflow following the contract at the bottom of src/interfaces.py.
Keep the code simple and explain each part.
```

---

## Kerelos: Cloud / Backend Engineer
**Deliverables:** `api/main.py`, `docker/Dockerfile`, Azure deployment, deployment notes in `docs/deployment.md`
**Priority: get a working local Docker run first. Azure second.**

```
Role: Cloud/Backend Engineer.
1. Build a FastAPI app in api/main.py with: POST /ask (body {"question": str}, returns the Answer dict from src/interfaces.py) and GET /health.
2. Secure it with an API key sent in the X-API-Key header (key read from an environment variable, never hard-coded). Return 401 if wrong.
3. Import answer() from src.interfaces for now (it returns mock data), so we can swap in the real pipeline later without changing the API.
4. Add request validation, error handling, CORS, and basic logging of latency.
5. Write docker/Dockerfile (python:3.10-slim, install requirements, run uvicorn) and a .dockerignore. Show me how to build and run it locally and test it with curl.
6. Then give me step-by-step instructions to deploy the container to Azure App Service (using Azure Container Registry or Docker Hub), including the app settings for the API key.
Also write a fallback plan in case Azure fails.
```

---

## Abanob: MLOps / Dashboard Engineer
**Deliverables:** `dashboard/app.py`, `dashboard/mlflow_utils.py`, `src/refresh_embeddings.py`, MLflow screenshots

```
Role: MLOps Engineer.
1. Create dashboard/mlflow_utils.py with helpers to log runs (params: chunk_size, k, model_name, use_rag; metrics: bleu, rouge1, rouge2, rougeL, recall_at_k, avg_latency_ms) to MLflow.
2. Build a Streamlit dashboard in dashboard/app.py showing: RAG vs baseline metrics (bar chart), latency over time (line chart), number of queries, and user satisfaction (thumbs up/down counter stored in a CSV or SQLite file). Use mock data until real results exist.
3. Write src/refresh_embeddings.py: detect whether data/processed/chunks.jsonl changed (hash or modified time) and rebuild the index only if it did, plus how to schedule it (cron / Azure scheduled job).
4. Explain how to open the MLflow UI and which screenshots to take for the slides.
Keep it simple and explain each part.
```

---

## Everyone, Thursday
- Each person prepares 3-4 slides about their part, including one screenshot or result.
- Do two full demo run-throughs.
- Record a backup demo video.
- Join the meeting at 6:05 PM.
