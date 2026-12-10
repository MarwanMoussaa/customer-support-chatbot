"""[PDF STAGE 1] [PDF MODULE 1] Language detection -- serving wrapper.

PDF MODULE 1: "Build a multi-class classifier using traditional NLP (Count
Vectorizer or TF-IDF Vectorizer) to classify the language of the customer's
message. This is important for searching the right knowledge base entries and
replying in the same language the customer used. >>> do your enhancments"

Trained in notebooks/01_language_detection.ipynb -- TF-IDF + a linear model, no
neural network anywhere in this module, as the PDF requires. The enhancements the
PDF asks for are implemented and measured in that notebook.

Serving wrapper around the scikit-learn pipeline trained in
``notebooks/01_language_detection.ipynb``. The pipeline itself is a single
joblib artefact (vectoriser + classifier), so preprocessing at inference time
is guaranteed identical to training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from src.config import ENGLISH_TIEBREAK_RATIO, LANG_MODEL_PATH, language_name
from src.preprocessing import clean_for_language


@dataclass
class LanguageResult:
    code: str
    name: str
    confidence: float
    # True when the winner was a non-English language that English was nearly
    # tied with, and the tie-break overrode it. See `ENGLISH_TIEBREAK_RATIO`.
    english_tiebreak: bool = False

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "confidence": round(self.confidence, 4),
            "english_tiebreak": self.english_tiebreak,
        }


def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max()
    exponentiated = np.exp(scores)
    return exponentiated / exponentiated.sum()


class LanguageDetector:
    """Loads the trained TF-IDF language pipeline and classifies messages."""

    def __init__(self, model_path: Path | str = LANG_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Language model not found at {self.model_path}. "
                "Run notebooks/01_language_detection.ipynb first."
            )
        self.pipeline = joblib.load(self.model_path)
        self.classes = list(self.pipeline.classes_)
        self.english_index = self.classes.index("en") if "en" in self.classes else None

    def predict(self, text: str) -> LanguageResult:
        cleaned = clean_for_language(text)
        if not cleaned:
            # An empty/numeric-only message carries no language signal at all;
            # defaulting to English is the safe choice for an English KB.
            return LanguageResult(code="en", name="English", confidence=0.0)

        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba([cleaned])[0]
        else:
            # LinearSVC and friends expose only a margin; turn it into a
            # comparable [0, 1] score so the API surface stays the same.
            margins = self.pipeline.decision_function([cleaned])[0]
            probabilities = _softmax(np.asarray(margins, dtype=float))

        best = int(np.argmax(probabilities))
        code = str(self.classes[best])
        confidence = float(probabilities[best])

        # [PDF MODULE 1] English tie-break -- see ENGLISH_TIEBREAK_RATIO in
        # src/config.py for the measured justification. Short English support
        # phrases lose to other Latin-script languages by a hair, and that
        # particular error is expensive: it triggers a pointless translation
        # hop and answers an English speaker in the wrong language.
        if (
            self.english_index is not None
            and code != "en"
            and probabilities[best] > 0
            and probabilities[self.english_index] / probabilities[best]
            >= ENGLISH_TIEBREAK_RATIO
        ):
            return LanguageResult(
                code="en",
                name=language_name("en"),
                confidence=float(probabilities[self.english_index]),
                english_tiebreak=True,
            )

        return LanguageResult(
            code=code,
            name=language_name(code),
            confidence=confidence,
        )

    def predict_batch(self, texts: list[str]) -> list[LanguageResult]:
        return [self.predict(text) for text in texts]
