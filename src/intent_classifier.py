"""[PDF STAGE 3] [PDF MODULE 3] Intent classification -- serving wrapper.

PDF MODULE 3: "Build a multi-class classifier using either traditional ML on the
labeled intent column (recommended, since the dataset already provides gold intent
labels), or zero/few-shot LLM prompting, to classify the customer's intent."

We take the recommended path: supervised traditional ML on the gold `intent`
column. Trained in notebooks/03_intent_classifier.ipynb.

Serving wrapper around the scikit-learn pipeline trained in
``notebooks/03_intent_classifier.ipynb``. The model predicts one of the 27
fine-grained gold intents; the 7-bucket routing category is then derived
deterministically through ``INTENT_TO_ROUTE`` so the routing layer and the
analytics layer can never disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from src.config import INTENT_MODEL_PATH
from src.preprocessing import clean_for_intent
from src.routing import route_to_bucket


@dataclass
class IntentResult:
    intent: str
    route: str
    confidence: float
    top_intents: list[tuple[str, float]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "intent": self.intent,
            "route": self.route,
            "confidence": round(self.confidence, 4),
            "top_intents": [(name, round(score, 4)) for name, score in self.top_intents],
        }


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max()
    exponentiated = np.exp(scores)
    return exponentiated / exponentiated.sum()


class IntentClassifier:
    """27-class intent model plus the 7-bucket routing mapping."""

    def __init__(self, model_path: Path | str = INTENT_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Intent model not found at {self.model_path}. "
                "Run notebooks/03_intent_classifier.ipynb first."
            )
        self.pipeline = joblib.load(self.model_path)
        self.classes = list(self.pipeline.classes_)

    def _probabilities(self, cleaned: str) -> np.ndarray:
        if hasattr(self.pipeline, "predict_proba"):
            return np.asarray(self.pipeline.predict_proba([cleaned])[0], dtype=float)
        margins = np.asarray(self.pipeline.decision_function([cleaned])[0], dtype=float)
        return _softmax(margins)

    def predict(self, text: str, top_n: int = 3) -> IntentResult:
        cleaned = clean_for_intent(text)
        if not cleaned:
            return IntentResult(intent="out_of_scope", route="out_of_scope", confidence=0.0)

        probabilities = self._probabilities(cleaned)
        order = np.argsort(probabilities)[::-1]
        best = int(order[0])
        intent = str(self.classes[best])

        return IntentResult(
            intent=intent,
            route=route_to_bucket(intent),
            confidence=float(probabilities[best]),
            top_intents=[
                (str(self.classes[int(i)]), float(probabilities[int(i)]))
                for i in order[:top_n]
            ],
        )

    def predict_batch(self, texts: list[str]) -> list[IntentResult]:
        return [self.predict(text) for text in texts]
