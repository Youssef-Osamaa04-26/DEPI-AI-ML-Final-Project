# Customer Support RAG-Powered Intelligent Chatbot

DEPI Round 5 graduation project. A customer support chatbot that answers from a real knowledge base (retrieval-augmented generation), returns the records it used as sources, refuses questions it cannot ground, and is evaluated against the same model without retrieval.

## Results

Evaluated on 50 held-out questions (round-robin across 27 intents, each question's own record excluded from retrieval, k = 2). The baseline is the same model with the same instructions and no context.

| Metric | RAG | Baseline |
|---|---:|---:|
| ROUGE-1 | **0.320** | 0.101 |
| ROUGE-2 | **0.145** | 0.022 |
| ROUGE-L | **0.231** | 0.078 |
| BLEU | **3.50** | 0.00 |
| Retrieval recall@2 (intent match) | **0.96** | n/a |
| Median latency (CPU) | 3.1 s | 0.9 s |
| Refusals on in-scope questions | 0% | 0% |

Per-experiment numbers are in `docs/eval_results_*.csv` and in the MLflow experiment `rag-vs-baseline`.

## How it works

```
question -> /ask (FastAPI, X-API-Key)
         -> retrieve(query, k=2): all-MiniLM-L6-v2 embedding + FAISS cosine search over 27,310 chunks
         -> best score < 0.40 ?  refuse ("I don't know ...") without calling the model
         -> otherwise flan-t5-base (CPU) writes a 2-3 sentence answer from the chunks
         -> {answer, sources, scores, latency_ms}
```

- Data: Bitext customer support dataset, 26,872 records, 11 categories, 27 intents, split into 27,310 chunks (300 words, 50 overlap).
- Refusal is decided by the retrieval score (`MIN_RETRIEVAL_SCORE`, default 0.40), calibrated on 10 probe questions.
- Answers stop at their last full sentence; the generation limit is 10 to 128 new tokens (`GEN_MAX_NEW_TOKENS`).

## Team

| Member | Role |
|---|---|
| Youssef | Team lead, generation, evaluation, chat UI |
| Amr | Data engineering |
| BoRHoM | Embeddings and retrieval |
| Kerelos | API, Docker, security, deployment |
| Abanob | MLOps, MLflow, dashboard |

## Repository layout

```
api/            FastAPI app (POST /ask, POST /feedback, GET /health)
src/            ingestion, retrieval, generation, evaluation, refresh_embeddings, interfaces
dashboard/      app.py (MLOps dashboard), chat_app.py (chat UI), MLflow helpers
docker/         Dockerfile for the API
data/processed  chunks.jsonl, FAISS index and metadata (prebuilt, committed)
data/eval       evaluation question set
notebooks/      EDA and retrieval experiments
docs/           documentation, evaluation CSVs, screenshots
```

## Run locally

Python 3.10 or newer is needed. Install everything once:

```bash
pip install -r requirements.txt
```

Start the API (the key is required, the app refuses to start without it):

```bash
export API_KEY=demo-key-123
python -m uvicorn api.main:app --port 8000
```

The first request is slow because the models load; later ones are faster. Quick check:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -H "X-API-Key: demo-key-123" -d '{"question":"How do I cancel my order?"}'
```

Start the chat UI (needs the API running):

```bash
python -m streamlit run dashboard/chat_app.py
```

Start the MLOps dashboard (evaluation results, experiments, monitoring, MLflow runs):

```bash
python -m streamlit run dashboard/app.py --server.port 8502
```

Open the MLflow UI:

```bash
mlflow ui
```

On Windows Git Bash, use `py` instead of `python`.

## Run the evaluation

```bash
python -m src.evaluation --n 50 --tag latest
```

The run logs its metrics to the MLflow experiment `rag-vs-baseline` and writes `docs/eval_results.csv` and `docs/eval_details.csv`.

## Docker

```bash
docker build -f docker/Dockerfile -t rag-support-api .
docker run --rm -p 8000:8000 -e API_KEY=dev-key rag-support-api
```

The image holds CPU-only dependencies and the prebuilt index; the models download on the first request. The real pipeline was tested against the local Docker API. Deployment to Azure App Service has not been verified; the steps and a fallback plan are in `docs/deployment.md`.

## Security

Protected endpoints need an `X-API-Key` header (401 otherwise). The key comes from the `API_KEY` environment variable and is never stored in the code or the image. Inputs are validated (422), and allowed origins are set with `CORS_ORIGINS`. Details are in `docs/security.md`.

## Documentation

| File | Content |
|---|---|
| `docs/data.md` | Dataset, preprocessing, EDA findings |
| `docs/retrieval.md` | Embeddings, FAISS index, chunk and k experiments |
| `docs/deployment.md` | Docker, Azure steps, fallback plan, verified tests |
| `docs/security.md` | Authentication, validation, secrets, CORS, limitations |
| `docs/mlops.md` | MLflow tracking, monitoring, dashboard, embedding refresh |

## Limitations

- Median latency is 3.1 s (average 3.8 s) on CPU, slightly above the 3 s target.
- Answers are cut at 128 tokens, so long procedures may lose steps.
- Template tags such as `{{Order Number}}` appear in answers because the dataset uses them.
- The 0.40 refusal threshold was tuned on 10 probe questions only.
- English only. Arabic needs multilingual embeddings and Arabic data.
