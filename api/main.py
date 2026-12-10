"""REST API for the RAG customer-support chatbot (owner: Kerelos).

Endpoints
    GET  /health    public. Returns {"status": "ok"} (used by Docker / Azure health checks)
    POST /ask       needs X-API-Key. Body {"question": "..."} -> Answer (see src/interfaces.py)
    POST /feedback  needs X-API-Key. Body {"question": "...", "rating": "up" | "down"}

Environment variables
    API_KEY         REQUIRED. The secret clients must send in the X-API-Key header.
    PIPELINE        auto (default) | real | mock
                    auto = use src/generation.py when it exists, otherwise the mock in src/interfaces.py
    CORS_ORIGINS    comma-separated allowed origins (default "*")
    LOG_LEVEL       default INFO
    LOG_QUERY_TEXT  true (default) | false. false = question text is not written to the CSV logs
    MONITORING_DIR  folder for query_log.csv and feedback.csv (default data/monitoring)

Run locally from the project root:
    uvicorn api.main:app --reload        then open http://localhost:8000/docs
"""
import csv
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # optional local .env (git-ignored); real environment variables win

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("api")

# ---------- Settings ----------

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
LOG_QUERY_TEXT = os.getenv("LOG_QUERY_TEXT", "true").strip().lower() in ("1", "true", "yes")
MONITORING_DIR = Path(os.getenv("MONITORING_DIR") or ROOT / "data" / "monitoring")
QUERY_LOG = MONITORING_DIR / "query_log.csv"    # timestamp, query, latency_ms (read by Abanob's dashboard)
FEEDBACK_LOG = MONITORING_DIR / "feedback.csv"  # timestamp, query, rating     (read by Abanob's dashboard)


# ---------- Pipeline: real answer() if it exists, mock otherwise ----------

def load_pipeline():
    """Return (answer_function, mode). The API code never changes when the real pipeline is merged."""
    mode = os.getenv("PIPELINE", "auto").strip().lower()
    if mode not in ("auto", "real", "mock"):
        raise RuntimeError(f"PIPELINE must be auto, real or mock (got {mode!r})")
    if mode != "mock":
        try:
            from src.generation import answer as real_answer  # Youssef's implementation
            return real_answer, "real"
        except ModuleNotFoundError as e:
            # Fall back ONLY when generation.py itself is missing. If it exists but one of ITS imports
            # is missing (torch, src.retrieval, ...), fail loudly instead of silently serving mock answers.
            if mode == "real" or e.name != "src.generation":
                raise
            log.warning("src/generation.py not found -> serving the MOCK pipeline from src/interfaces.py")
    from src.interfaces import answer as mock_answer
    return mock_answer, "mock"


answer_fn, PIPELINE_MODE = load_pipeline()


# ---------- Request / response models ----------

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, examples=["How do I reset my password?"])
    k: int = Field(2, ge=1, le=10, description="How many chunks to retrieve")
    use_rag: bool = Field(True, description="false = baseline model without retrieval")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        return v


class SourceChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    latency_ms: float


class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    rating: Literal["up", "down"]


# ---------- Security: API key in the X-API-Key header ----------

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(key: str | None = Security(api_key_header)) -> None:
    """401 unless the X-API-Key header matches the API_KEY environment variable."""
    expected = os.getenv("API_KEY", "")
    if not key or not expected or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


# ---------- App ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.getenv("API_KEY"):  # fail closed: never start an open API by accident
        raise RuntimeError("API_KEY is not set. Set it as an environment variable (or in .env) and restart.")
    log.info("API started | pipeline=%s | cors=%s | monitoring_dir=%s", PIPELINE_MODE, CORS_ORIGINS, MONITORING_DIR)
    yield
    log.info("API stopped")


app = FastAPI(
    title="RAG Customer Support API",
    description="Answers customer questions from the company knowledge base (RAG) and returns its sources.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log method, path, status and duration of every request."""
    start = time.perf_counter()
    response = await call_next(request)
    if request.url.path != "/health":  # keep health-check noise out of the logs
        log.info("%s %s -> %d in %.1f ms", request.method, request.url.path,
                 response.status_code, (time.perf_counter() - start) * 1000)
    return response


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------- CSV logs (same layout as Abanob's dashboard reads) ----------

_csv_lock = threading.Lock()  # /ask runs in a thread pool, so serialise file writes (one uvicorn worker)


def _append_csv(path: Path, row: dict) -> bool:
    """Append one row, writing the header first if the file is new. Never raises."""
    try:
        with _csv_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not path.exists() or path.stat().st_size == 0
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        return True
    except Exception:
        log.warning("Could not write %s", path, exc_info=True)
        return False


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")  # same format the dashboard uses


def _clip(text: str) -> str:
    """The question as written to the CSV logs: one line, max 200 chars (or hidden)."""
    return " ".join(text.split())[:200] if LOG_QUERY_TEXT else "<hidden>"


# ---------- Routes ----------

@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": app.title, "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)], tags=["chatbot"])
def ask(req: AskRequest, response: Response) -> AskResponse:
    """Answer a customer question and return the sources the answer was based on."""
    start = time.perf_counter()
    try:
        result = answer_fn(req.question, k=req.k, use_rag=req.use_rag)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        reply = AskResponse(
            answer=str(result["answer"]),
            # explicit conversion: FAISS scores are numpy float32, which would break JSON serialisation
            sources=[
                SourceChunk(chunk_id=str(s["chunk_id"]), text=str(s["text"]),
                            source=str(s["source"]), score=float(s["score"]))
                for s in (result.get("sources") or [])
            ],
            latency_ms=latency_ms,
        )
    except Exception:
        log.exception("answer() failed")
        raise HTTPException(status_code=500, detail="Could not generate an answer. Please try again.")

    _append_csv(QUERY_LOG, {"timestamp": _now(), "query": _clip(req.question), "latency_ms": latency_ms})
    response.headers["X-Pipeline"] = PIPELINE_MODE  # "mock" or "real": handy to check what is deployed
    return reply


@app.post("/feedback", dependencies=[Depends(verify_api_key)], tags=["chatbot"])
def feedback(req: FeedbackRequest) -> dict:
    """Store a thumbs up / thumbs down (the user-satisfaction KPI shown in the dashboard)."""
    stored = _append_csv(FEEDBACK_LOG, {"timestamp": _now(), "query": _clip(req.question), "rating": req.rating})
    if not stored:
        raise HTTPException(status_code=503, detail="Could not store the feedback right now")
    return {"status": "ok"}