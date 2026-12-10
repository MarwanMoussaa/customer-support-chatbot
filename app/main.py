"""[PDF GUIDELINE 3] [PDF DELIVERABLE 2] FastAPI deployment.

PDF GUIDELINE 3: "Use Flask or FastAPI (or any suitable framework) to deploy the
model locally."

FastAPI was chosen over Flask for three concrete reasons:
  1. It generates interactive OpenAPI docs at /docs for free, which is the
     fastest way to demonstrate the API during the assessment.
  2. Pydantic response models make the four-stage output self-documenting --
     every stage's decision is a typed field, not an untyped dict.
  3. The models load once into a lifespan-managed singleton, so the ~2 s model
     load cost is paid at startup instead of on every request.

Run:
    python scripts/run_api.py
    # or: uvicorn app.main:app --reload --port 8000

Endpoints:
    GET  /          -> the chat UI
    POST /chat      -> run a message through all four stages
    GET  /health    -> component status
    GET  /docs      -> interactive OpenAPI documentation
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Allow `uvicorn app.main:app` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.config import ROUTE_LABELS  # noqa: E402
from src.pipeline import SupportChatbot  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("app")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Loaded once at startup by the lifespan handler below.
chatbot: SupportChatbot | None = None


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The customer's message, in any of the 20 supported languages.",
        examples=["My order still hasn't arrived and it's been three weeks!"],
    )


class LanguageInfo(BaseModel):
    code: str = Field(description="ISO 639-1 code, e.g. 'en'")
    name: str = Field(description="Human-readable language name")
    confidence: float = Field(
        description=(
            "Softmax over the LinearSVC decision margin -- a ranking score, not a "
            "calibrated probability, so absolute values run low."
        )
    )
    english_tiebreak: bool = Field(
        default=False,
        description=(
            "True if a non-English language won by a hair and the English tie-break "
            "overrode it. See ENGLISH_TIEBREAK_RATIO in src/config.py."
        ),
    )


class SentimentInfo(BaseModel):
    emotion: str = Field(description="One of the 6 dair-ai emotions")
    tone: str = Field(description="negative | neutral | positive")
    confidence: float
    scores: dict[str, float] = Field(default_factory=dict)
    tone_damped: bool = Field(
        default=False,
        description=(
            "True if the predicted emotion was below MIN_TONE_CONFIDENCE and the "
            "tone was forced to neutral. dair-ai/emotion has no neutral class, so "
            "low confidence is how the model signals a flatly factual message."
        ),
    )


class IntentInfo(BaseModel):
    intent: str = Field(description="One of the 27 gold Bitext intents")
    route: str = Field(description=f"One of: {', '.join(ROUTE_LABELS)}")
    confidence: float
    top_intents: list[tuple[str, float]] = Field(default_factory=list)


class SourceChunk(BaseModel):
    question: str = Field(description="The matched past customer question")
    answer: str = Field(description="The approved agent response used as grounding")
    intent: str
    category: str
    score: float = Field(description="Cosine similarity to the query")


class ChatResponse(BaseModel):
    answer: str

    # --- the four stages, each surfaced so the demo can show its working ---
    language: LanguageInfo          # [PDF STAGE 1]
    sentiment: SentimentInfo        # [PDF STAGE 2]
    intent: IntentInfo              # [PDF STAGE 3]
    route: str                      # [PDF STAGE 3] / [PDF GUIDELINE 4]
    sources: list[SourceChunk]      # [PDF STAGE 4]

    # --- [PDF GUIDELINE 4] the escalation decision ---
    escalate: bool = Field(description="True if a human agent should pick this up")
    priority: str = Field(description="low | normal | high | urgent")
    routing_reasons: list[str] = Field(
        default_factory=list,
        description="Human-readable trace of why this route/priority was chosen",
    )

    used_retrieval: bool
    translated_query: str | None = Field(
        default=None,
        description="English translation used for retrieval, if the message was not English",
    )
    llm_model: str
    used_llm_fallback: bool = Field(
        description="True if Groq was unavailable and the top KB answer was returned verbatim"
    )
    llm_error: str | None = None


class HealthResponse(BaseModel):
    status: str
    language_model: str
    sentiment_model: str
    intent_model: str
    embedding_model: str
    qdrant_connected: bool
    knowledge_base_size: int
    llm_available: bool
    llm_model: str
    top_k: int
    min_retrieval_score: float


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all four stages once, at startup."""
    global chatbot
    logger.info("Loading the four-stage pipeline (this takes a few seconds)...")
    try:
        chatbot = SupportChatbot()
        logger.info("Pipeline ready.")
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        logger.error(
            "Train the models first:\n"
            "  notebooks/01_language_detection.ipynb\n"
            "  notebooks/02_sentiment_classifier.ipynb\n"
            "  notebooks/03_intent_classifier.ipynb\n"
            "  python scripts/build_kb_index.py"
        )
        raise
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="RAG-Based E-commerce Customer Support Chatbot",
    description=(
        "Four-stage support chatbot: language detection -> sentiment/emotion -> "
        "intent classification -> Q&A RAG (Qdrant + sentence-transformers + Groq).\n\n"
        "Every response exposes each stage's decision, the retrieved grounding "
        "sources, and the escalation reasoning."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _require_chatbot() -> SupportChatbot:
    if chatbot is None:
        raise HTTPException(status_code=503, detail="Pipeline is still loading.")
    return chatbot


@app.get("/", include_in_schema=False)
async def index():
    """Serve the chat UI."""
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return {"message": "Chat UI not found. API docs are at /docs"}
    return FileResponse(str(page))


@app.post("/chat", response_model=ChatResponse, summary="Run a customer message through all four stages")
async def chat(request: ChatRequest) -> ChatResponse:
    """Process one customer message end to end.

    Stages, in order:
      1. `[PDF STAGE 1]` language detection (TF-IDF char n-grams + linear model)
      2. `[PDF STAGE 2]` sentiment / emotion (fine-tuned DistilBERT)
      3. `[PDF STAGE 3]` intent classification (TF-IDF + linear model, 27 intents)
      4. `[PDF STAGE 4]` routing, then Qdrant retrieval + Groq generation
    """
    bot = _require_chatbot()
    try:
        result = bot.chat(request.message)
    except Exception as exc:  # pragma: no cover - surfaced to the client
        logger.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc
    return ChatResponse(**result.as_dict())


@app.get("/health", response_model=HealthResponse, summary="Component status")
async def health() -> HealthResponse:
    """Report which components loaded, the KB size, and the active thresholds."""
    bot = _require_chatbot()
    return HealthResponse(**bot.health())
