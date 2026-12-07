# Customer Support RAG-Powered Intelligent Chatbot

DEPI Round 5 final project. A support chatbot that retrieves answers from a company knowledge base (RAG), cites its sources, is evaluated against a non-RAG baseline, tracked with MLflow, and served as a REST API.

## Team
| Member | Role |
|---|---|
| Youssef | Team Lead / ML Engineer (generation + evaluation) |
| Amr | Data Engineer |
| BoRHoM | NLP Engineer (embeddings + retrieval) |
| Kerelos | Cloud / Backend Engineer |
| Abanob | MLOps / Dashboard Engineer |

## Architecture
```
raw data -> clean + chunk -> chunks.jsonl -> embeddings -> vector store
user question -> /ask (FastAPI) -> retrieve(query,k) -> answer(query) -> {answer, sources}
                                       |                    |
                                       +---- MLflow + dashboard (latency, quality)
```

## Repo layout
```
data/raw        original datasets (not committed if large)
data/processed  chunks.jsonl
data/eval       questions.jsonl (evaluation question set)
notebooks/      EDA + experiments
src/            interfaces.py, ingestion, retrieval, generation, evaluation
api/            FastAPI app
docker/         Dockerfile
dashboard/      Streamlit dashboard + MLflow helpers
docs/           report, slides, screenshots
```

## Git rules
1. Never push directly to `main`.
2. One branch per person: `amr/data`, `borhom/retrieval`, `kerelos/api`, `abanob/mlops`, `youssef/generation`.
3. Open a Pull Request, Youssef reviews and merges.
4. **Code freeze: Wednesday 11 PM.** Thursday is for demo and slides only.

## Contracts
All shared function signatures and data formats live in `src/interfaces.py`. Do not change them without telling the team.

## Run (once everything is merged)
```bash
pip install -r requirements.txt
uvicorn api.main:app --reload
streamlit run dashboard/app.py
mlflow ui
```
