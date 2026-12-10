"""[PDF STAGE 2] [PDF MODULE 2] Sentiment / emotion -- serving wrapper.

PDF MODULE 2: "Build a multi-class classifier using either Recurrent Neural
Networks or Transformers to classify the emotional tone of the customer's message
(e.g. frustrated/negative, neutral, satisfied/positive)."

BOTH options the PDF offers are built in notebooks/02_sentiment_classifier.ipynb:
a Keras BiLSTM (the RNN option) and a fine-tuned DistilBERT (the Transformer
option). DistilBERT wins the head-to-head comparison, so it is the one served
here; the BiLSTM artefact stays on disk for the notebook's comparison.

The classifier predicts all 6 fine-grained dair-ai emotions, and the 3-way tone
bucket the PDF asks for ("frustrated/negative, neutral, satisfied/positive") is
derived from that prediction via ``EMOTION_TO_TONE`` in src/config.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    EMOTION_LABELS,
    EMOTION_TO_TONE,
    MIN_TONE_CONFIDENCE,
    SENTIMENT_TRANSFORMER_DIR,
)
from src.preprocessing import clean_for_sentiment


@dataclass
class SentimentResult:
    emotion: str
    tone: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)
    # True when the predicted emotion was too weak to trust and the tone was
    # forced to "neutral" -- see `_tone_for` below.
    tone_damped: bool = False

    def as_dict(self) -> dict:
        return {
            "emotion": self.emotion,
            "tone": self.tone,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "tone_damped": self.tone_damped,
        }


def _tone_for(emotion: str, confidence: float) -> tuple[str, bool]:
    """Map an emotion to a routing tone, damping low-confidence predictions.

    Why this exists: dair-ai/emotion has **no neutral class**, so the model is
    forced to label a flatly factual support question with one of 6 polarised
    emotions. Untreated, "Where is my order?" comes out as anger=0.481 and the
    routing layer prepends an apology to a perfectly calm question.

    Measured confidence on support-style messages (see MIN_TONE_CONFIDENCE in
    src/config.py) shows the model *does* signal this -- it just signals it
    through low confidence rather than through a label:

        genuinely negative   0.894 - 0.996
        neutral / factual    0.376 - 0.796
        genuinely positive   0.881 - 0.995

    So a confidence floor recovers the missing neutral class. The fine-grained
    `emotion` is still reported unchanged for analytics; only the `tone` that
    drives escalation is damped.
    """
    tone = EMOTION_TO_TONE.get(emotion, "neutral")
    if tone != "neutral" and confidence < MIN_TONE_CONFIDENCE:
        return "neutral", True
    return tone, False


class SentimentClassifier:
    """Fine-tuned DistilBERT emotion classifier with a 3-way tone mapping."""

    def __init__(
        self,
        model_dir: Path | str = SENTIMENT_TRANSFORMER_DIR,
        device: str | None = None,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Sentiment model not found at {self.model_dir}. "
                "Run notebooks/02_sentiment_classifier.ipynb first."
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

        # Prefer the label names stored in the model config; fall back to the
        # canonical dair-ai order if an older artefact lacks them.
        config_labels = getattr(self.model.config, "id2label", None) or {}
        if len(config_labels) == len(EMOTION_LABELS) and not str(
            config_labels.get(0, "")
        ).startswith("LABEL_"):
            self.labels = [config_labels[i] for i in range(len(config_labels))]
        else:
            self.labels = list(EMOTION_LABELS)

    @torch.no_grad()
    def predict(self, text: str) -> SentimentResult:
        cleaned = clean_for_sentiment(text)
        if not cleaned:
            return SentimentResult(emotion="neutral", tone="neutral", confidence=0.0)

        batch = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)

        logits = self.model(**batch).logits[0]
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        scores = dict(zip(self.labels, probabilities))
        emotion = max(scores, key=scores.get)
        confidence = float(scores[emotion])
        tone, damped = _tone_for(emotion, confidence)
        return SentimentResult(
            emotion=emotion,
            tone=tone,
            confidence=confidence,
            scores=scores,
            tone_damped=damped,
        )

    @torch.no_grad()
    def predict_batch(self, texts: list[str]) -> list[SentimentResult]:
        cleaned = [clean_for_sentiment(t) for t in texts]
        batch = self.tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        ).to(self.device)
        probabilities = torch.softmax(self.model(**batch).logits, dim=-1).cpu().tolist()

        results = []
        for row in probabilities:
            scores = dict(zip(self.labels, row))
            emotion = max(scores, key=scores.get)
            confidence = float(scores[emotion])
            tone, damped = _tone_for(emotion, confidence)
            results.append(
                SentimentResult(
                    emotion=emotion,
                    tone=tone,
                    confidence=confidence,
                    scores=scores,
                    tone_damped=damped,
                )
            )
        return results
