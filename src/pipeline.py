"""End-to-end orchestration of the PDF's four pipeline stages.

PDF SYSTEM OVERVIEW: "The chatbot processes every customer message through four
stages before producing a final response." Each stage is tagged inline inside
`SupportChatbot.chat()` as [PDF STAGE 1] .. [PDF STAGE 4].

    customer message
        |
        1. language detection        (TF-IDF + linear model)
        |
        [translate to English if needed -- see note below]
        |
        2. sentiment / emotion       (fine-tuned DistilBERT)
        |
        3. intent classification     (TF-IDF + linear model, 27 gold intents)
        |
        4. routing decision          (hybrid escalation policy)
        |
        +-- small talk / out of scope --> templated reply, no retrieval
        |
        +-- everything else -----------> Qdrant retrieval --> Groq generation
                                             |
                                             +-- weak retrieval --> honest
                                                 "I don't know" + escalate

WHY TRANSLATE BEFORE STAGES 2 AND 3:
The sentiment model (DistilBERT fine-tuned on English tweets), the intent model
(TF-IDF over English support text) and the embedder (all-MiniLM-L6-v2) are all
English-only. Feeding them Spanish or Arabic directly produces noise. So once
stage 1 tells us the message is not English, we translate it once and run
stages 2-4 on the English text, while the final answer is generated back in the
customer's own language. That is exactly what makes stage 1 load-bearing rather
than decorative: it decides whether the translation hop is needed at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.config import MIN_RETRIEVAL_SCORE, TOP_K
from src.intent_classifier import IntentClassifier
from src.language_detector import LanguageDetector
from src.rag import Embedder, GroqGenerator, QdrantRetriever, RetrievedChunk
from src.routing import (
    ESCALATION_NOTE,
    apply_retrieval_outcome,
    decide,
    detect_small_talk,
)
from src.sentiment_classifier import SentimentClassifier

logger = logging.getLogger(__name__)


@dataclass
class ChatResponse:
    """Everything the API returns for one customer message."""

    answer: str
    language: dict
    sentiment: dict
    intent: dict
    route: str
    escalate: bool
    priority: str
    used_retrieval: bool
    sources: list[dict] = field(default_factory=list)
    routing_reasons: list[str] = field(default_factory=list)
    translated_query: str | None = None
    llm_model: str = ""
    used_llm_fallback: bool = False
    llm_error: str | None = None

    def as_dict(self) -> dict:
        return {
            "answer": self.answer,
            "language": self.language,
            "sentiment": self.sentiment,
            "intent": self.intent,
            "route": self.route,
            "escalate": self.escalate,
            "priority": self.priority,
            "used_retrieval": self.used_retrieval,
            "sources": self.sources,
            "routing_reasons": self.routing_reasons,
            "translated_query": self.translated_query,
            "llm_model": self.llm_model,
            "used_llm_fallback": self.used_llm_fallback,
            "llm_error": self.llm_error,
        }


class SupportChatbot:
    """The full four-stage customer-support chatbot."""

    def __init__(
        self,
        language_detector: LanguageDetector | None = None,
        sentiment_classifier: SentimentClassifier | None = None,
        intent_classifier: IntentClassifier | None = None,
        retriever: QdrantRetriever | None = None,
        generator: GroqGenerator | None = None,
        top_k: int = TOP_K,
    ):
        logger.info("Loading language detector...")
        self.language_detector = language_detector or LanguageDetector()
        logger.info("Loading sentiment classifier...")
        self.sentiment_classifier = sentiment_classifier or SentimentClassifier()
        logger.info("Loading intent classifier...")
        self.intent_classifier = intent_classifier or IntentClassifier()
        logger.info("Connecting to Qdrant and loading embedder...")
        self.retriever = retriever or QdrantRetriever(embedder=Embedder())
        self.generator = generator or GroqGenerator()
        self.top_k = top_k
        logger.info("Chatbot ready.")

    # ------------------------------------------------------------------
    def chat(self, message: str) -> ChatResponse:
        message = (message or "").strip()
        if not message:
            return ChatResponse(
                answer="Could you tell me a bit more about what you need help with?",
                language={"code": "en", "name": "English", "confidence": 0.0},
                sentiment={"emotion": "neutral", "tone": "neutral", "confidence": 0.0},
                intent={"intent": "out_of_scope", "route": "out_of_scope", "confidence": 0.0},
                route="out_of_scope",
                escalate=False,
                priority="low",
                used_retrieval=False,
                routing_reasons=["empty message"],
            )

        # ===== [PDF STAGE 1] Language Detection ========================
        # PDF: "identifies the language of the customer's message, so the
        #       system can search the knowledge base correctly and reply in
        #       the same language."
        language = self.language_detector.predict(message)

        # --- Small talk is checked on the ORIGINAL text, before translating.
        # A greeting needs no retrieval and no LLM, so paying for a translation
        # call to discover that "hi" means "hi" is pure waste -- and language
        # detection is least reliable on exactly these 1-2 word messages, so it
        # would often fire spuriously. Checked again post-translation below, so
        # a non-English greeting is still caught.
        small_talk = detect_small_talk(message)

        # --- Translation hop for the English-only downstream models -----
        working_text = message
        translated_query: str | None = None
        if language.code != "en" and small_talk is None:
            translated = self.generator.translate_to_english(message)
            if translated:
                working_text = translated
                translated_query = translated
            else:
                logger.warning(
                    "No translation available for %s; running English models on the "
                    "original text (degraded).",
                    language.code,
                )

        # ===== [PDF STAGE 2] Sentiment / Emotion Classification ========
        # PDF: "identifies whether the customer sounds frustrated, neutral,
        #       or satisfied -- critical for adjusting tone."
        sentiment = self.sentiment_classifier.predict(working_text)

        # ===== [PDF STAGE 3] Intent Classification =====================
        # PDF: "routes the message to the correct handling path based on
        #       what the customer actually wants."
        # Re-check on the translated text so non-English small talk is caught too.
        small_talk = small_talk or detect_small_talk(working_text)
        intent = self.intent_classifier.predict(working_text)

        # ===== [PDF STAGE 4] Routing + Q&A RAG =========================
        # PDF: "retrieves grounded information from the customer-support
        #       knowledge base to answer the query accurately."
        # Routing runs first so small talk can skip retrieval entirely, per
        # [PDF MODULE 3]: "a greeting needs no RAG and can be answered
        # directly".
        decision = decide(
            fine_intent=intent.intent,
            route=intent.route,
            tone=sentiment.tone,
            intent_confidence=intent.confidence,
            small_talk=small_talk,
        )

        chunks: list[RetrievedChunk] = []
        if decision.needs_retrieval:
            try:
                chunks = self.retriever.search(working_text, top_k=self.top_k)
            except Exception as exc:
                logger.error("Retrieval failed: %s", exc)
                chunks = []
            top_score = chunks[0].score if chunks else None
            decision = apply_retrieval_outcome(decision, top_score)

        # --- Answer composition -----------------------------------------
        llm_model = ""
        used_fallback = False
        llm_error: str | None = None

        if decision.canned_answer is not None:
            body = decision.canned_answer
        else:
            # The deterministic English prefixes only apply to an English
            # customer, so for any other language the same two obligations are
            # pushed into the prompt instead -- see `_compose`.
            non_english = language.code != "en"
            generated = self.generator.generate(
                user_message=message,
                chunks=chunks,
                sentiment=sentiment.tone,
                emotion=sentiment.emotion,
                intent=intent.intent,
                language_code=language.code,
                require_apology=non_english and bool(decision.empathy_prefix),
                require_escalation_note=non_english and decision.escalate,
                # English gets the deterministic prefix, so tell the model not
                # to apologise a second time.
                apology_already_prefixed=(not non_english)
                and bool(decision.empathy_prefix),
            )
            body = generated.answer
            llm_model = generated.model
            used_fallback = generated.used_fallback
            llm_error = generated.error

        answer = self._compose(body, decision, language_code=language.code)

        return ChatResponse(
            answer=answer,
            language=language.as_dict(),
            sentiment=sentiment.as_dict(),
            intent=intent.as_dict(),
            route=decision.route,
            escalate=decision.escalate,
            priority=decision.priority,
            used_retrieval=bool(chunks) and decision.canned_answer is None,
            sources=[chunk.as_dict() for chunk in chunks],
            routing_reasons=decision.reasons,
            translated_query=translated_query,
            llm_model=llm_model,
            used_llm_fallback=used_fallback,
            llm_error=llm_error,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _compose(body: str, decision: Any, language_code: str = "en") -> str:
        """Prefix the empathy acknowledgement and append the escalation note.

        For an **English** customer both are added deterministically rather than
        being left to the LLM, so a frustrated customer is *guaranteed* an
        apology and an escalated case is *guaranteed* to be told a human is
        coming -- regardless of how the model worded its answer.

        For any other language they are **not** prepended here. The canned
        sentences in src/routing.py are written in English, and end-to-end
        testing showed exactly what that produces: a Spanish customer received
        an English apology followed by a Spanish answer. Instead `generate()`
        is instructed to produce both obligations itself, in the customer's
        language -- see `APOLOGY_RULE` / `ESCALATION_RULE` in src/rag.py.

        The trade-off is explicit: for non-English we exchange a hard guarantee
        for a strong instruction. What stays deterministic in *both* cases is
        the part the business actually depends on -- the `escalate` flag and
        `priority`, which drive the ticket queue rather than the wording.

        The templated `canned_answer` replies stay English for a different
        reason: they are the honest-refusal path, and there the LLM is not
        involved at all.
        """
        english = language_code == "en"
        parts: list[str] = []
        if english and decision.empathy_prefix:
            parts.append(decision.empathy_prefix)
        parts.append(body)
        answer = "\n\n".join(part for part in parts if part)

        # The canned no-context / out-of-scope replies already say a human is
        # being brought in, so don't say it twice.
        if english and decision.escalate and decision.canned_answer is None:
            answer += ESCALATION_NOTE
        return answer

    # ------------------------------------------------------------------
    def health(self) -> dict:
        """Component status, surfaced by the API's /health endpoint."""
        try:
            kb_size = self.retriever.count()
            qdrant_ok = True
        except Exception as exc:
            kb_size = 0
            qdrant_ok = False
            logger.warning("Qdrant health check failed: %s", exc)

        return {
            "status": "ok" if qdrant_ok else "degraded",
            "language_model": str(self.language_detector.model_path.name),
            "sentiment_model": str(self.sentiment_classifier.model_dir.name),
            "intent_model": str(self.intent_classifier.model_path.name),
            "embedding_model": self.retriever.embedder.model_name,
            "qdrant_connected": qdrant_ok,
            "knowledge_base_size": kb_size,
            "llm_available": self.generator.available,
            "llm_model": self.generator.model if self.generator.available else "extractive-fallback",
            "top_k": self.top_k,
            "min_retrieval_score": MIN_RETRIEVAL_SCORE,
        }
