"""Central configuration: paths, model names, and label mappings.

Requirement tags in this file (grep for them):
    [PDF DATASET 1..3]   the three Hugging Face datasets the PDF names
    [PDF MODULE 4b]      the sentence-transformers embedding model
    [PDF MODULE 4c]      the Groq LLM
    [PDF MODULE 4a]      the Qdrant Cloud connection
    [PDF MODULE 1]       the English tie-break ratio
    [PDF MODULE 2]       the emotion labels, 3-way tone mapping, tone floor
    [PDF MODULE 3]       the 27 gold intents and the 7 routing categories

Everything that the notebooks and the deployed API both need to agree on lives
here, so a label mapping can never drift between training and serving.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

LANG_MODEL_DIR = MODELS_DIR / "language_detection"
SENTIMENT_MODEL_DIR = MODELS_DIR / "sentiment"
INTENT_MODEL_DIR = MODELS_DIR / "intent"

LANG_MODEL_PATH = LANG_MODEL_DIR / "language_detector.joblib"
INTENT_MODEL_PATH = INTENT_MODEL_DIR / "intent_classifier.joblib"

# The sentiment notebook trains two models; DistilBERT is the one we serve.
# The BiLSTM needs no companion tokenizer file: Keras 3 serialises its
# TextVectorization layer (vocabulary included) inside the .keras archive.
SENTIMENT_TRANSFORMER_DIR = SENTIMENT_MODEL_DIR / "distilbert_emotion"
SENTIMENT_BILSTM_PATH = SENTIMENT_MODEL_DIR / "bilstm_emotion.keras"

load_dotenv(PROJECT_ROOT / ".env")

# ===========================================================================
# [PDF DATASET 1..3] Hugging Face dataset identifiers, plus model names
# ===========================================================================

# [PDF DATASET 1] "papluca/language-identification -- 90k samples, 20 languages,
#                  pre-split train/val/test."  -> used by [PDF MODULE 1]
LANGUAGE_DATASET = "papluca/language-identification"

# [PDF DATASET 2] "dair-ai/emotion -- 20k English Twitter messages labeled with
#                  6 emotions."  -> used by [PDF MODULE 2]
EMOTION_DATASET = "dair-ai/emotion"

# [PDF DATASET 3] "bitext/Bitext-customer-support-llm-chatbot-training-dataset
#                  -- 26,872 instruction/response pairs across 27 intents."
# The PDF notes this one dataset "conveniently serves two purposes":
#   intent classifier training data  -> used by [PDF MODULE 3]
#   RAG knowledge base               -> used by [PDF MODULE 4]
SUPPORT_DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

# [PDF MODULE 2] Transformer option for the emotion classifier.
DISTILBERT_CHECKPOINT = "distilbert-base-uncased"

# [PDF MODULE 4b] "Embeddings: sentence-transformers (e.g. all-MiniLM-L6-v2)."
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ===========================================================================
# [PDF MODULE 4a] Qdrant Cloud  +  [PDF MODULE 4c] Groq LLM
# ===========================================================================

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "customer_support_kb")

# [PDF MODULE 4c] "LLM: free Groq account, using gpt-oss-120b or gpt-oss-20b."
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# ---------------------------------------------------------------------------
# Retrieval / routing thresholds
# ---------------------------------------------------------------------------

TOP_K = int(os.getenv("TOP_K", "3"))

# Cosine similarity below which we treat retrieval as "the KB does not cover
# this question" and escalate instead of letting the LLM improvise.
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.45"))

# [PDF MODULE 1] English wins a near-tie in language detection.
#
# Stage 1 decides both which language to answer in AND whether to run the
# translation hop, so misreading an *English* message is the costliest error in
# this pipeline: it wastes an English->English translation call and tells the LLM
# to answer an English speaker in the wrong language. Misreading a non-English
# message as English merely falls back to an English answer.
#
# Short, lowercase, unpunctuated English support phrases are systematically
# vulnerable, because they share nearly all their character n-grams with other
# Latin-script languages ("i want a refund now" -> Swahili). Measured
# English-score / top-score ratio:
#
#   actually English but misread     0.888   (English essentially tied, rank 2)
#   genuinely non-English            0.050 - 0.256
#
# So when English is within this ratio of the winner, we answer English. The
# rule can never override a confident non-English detection.
ENGLISH_TIEBREAK_RATIO = float(os.getenv("ENGLISH_TIEBREAK_RATIO", "0.70"))

# [PDF MODULE 2] Emotion confidence below which the tone is forced to "neutral".
#
# dair-ai/emotion has no `neutral` class, so the model MUST assign one of 6
# polarised emotions to a flatly factual support question. Measured on
# support-style messages:
#
#   genuinely negative ("your service is terrible")   0.894 - 0.996
#   neutral/factual    ("where is my order?")         0.376 - 0.796
#   genuinely positive ("thanks, it arrived!")        0.881 - 0.995
#
# So low confidence is exactly how this model expresses "no strong emotion".
# Reading it that way recovers the missing neutral class: without this floor,
# "Where is my order?" scores anger=0.481 and earns an unwarranted apology.
MIN_TONE_CONFIDENCE = float(os.getenv("MIN_TONE_CONFIDENCE", "0.85"))

# ===========================================================================
# Label spaces
# ===========================================================================

# [PDF MODULE 2] Emotion labels.
# dair-ai/emotion ships integer labels in this exact order.
EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# We train on all 6 fine-grained emotions, then collapse to a 3-way tone
# signal for routing. `surprise` is genuinely ambiguous in support text
# ("surprised my order arrived already" vs "surprised it's still not here"),
# so it maps to neutral rather than being forced into a polarity.
EMOTION_TO_TONE = {
    "sadness": "negative",
    "anger": "negative",
    "fear": "negative",
    "surprise": "neutral",
    "joy": "positive",
    "love": "positive",
}

TONE_LABELS = ["negative", "neutral", "positive"]

# [PDF MODULE 3] The 27 gold intents in the Bitext `intent` column.
# PDF: "the 'intent' column is already gold-labeled -- this is a supervised
#       classification task."
INTENT_LABELS = [
    "cancel_order",
    "change_order",
    "change_shipping_address",
    "check_cancellation_fee",
    "check_invoice",
    "check_payment_methods",
    "check_refund_policy",
    "complaint",
    "contact_customer_service",
    "contact_human_agent",
    "create_account",
    "delete_account",
    "delivery_options",
    "delivery_period",
    "edit_account",
    "get_invoice",
    "get_refund",
    "newsletter_subscription",
    "payment_issue",
    "place_order",
    "recover_password",
    "registration_problems",
    "review",
    "set_up_shipping_address",
    "switch_account",
    "track_order",
    "track_refund",
]

# [PDF MODULE 3] The 7 routing buckets the PDF recommends:
#   "greeting / goodbye / gratitude (small talk, no retrieval needed)"
#   "order_status (track_order, delivery_options, delivery_period)"
#   "order_management (cancel_order, change_order, place_order)"
#   "billing_and_refunds (check_invoice, get_refund, payment_issue)"
#   "account_management (create_account, edit_account, delete_account,
#                        switch_account, recover_password)"
#   "complaint (complaint, review -- should be flagged for priority handling
#               regardless of RAG)"
#   "out_of_scope"
#
# The PDF names 19 of the 27 fine intents explicitly. The remaining 8 are
# assigned to the bucket whose response path they share -- e.g. `track_refund`
# behaves like the other refund questions, `contact_human_agent` like a
# complaint. Every assignment below is one of the PDF's 7 categories.
INTENT_TO_ROUTE = {
    # --- order_status: "where is my stuff / how will it get here" ---
    "track_order": "order_status",
    "delivery_options": "order_status",
    "delivery_period": "order_status",
    "set_up_shipping_address": "order_status",
    "change_shipping_address": "order_status",
    # --- order_management: mutating an order ---
    "cancel_order": "order_management",
    "change_order": "order_management",
    "place_order": "order_management",
    "check_cancellation_fee": "order_management",
    # --- billing_and_refunds ---
    "check_invoice": "billing_and_refunds",
    "get_invoice": "billing_and_refunds",
    "get_refund": "billing_and_refunds",
    "track_refund": "billing_and_refunds",
    "check_refund_policy": "billing_and_refunds",
    "payment_issue": "billing_and_refunds",
    "check_payment_methods": "billing_and_refunds",
    # --- account_management ---
    "create_account": "account_management",
    "edit_account": "account_management",
    "delete_account": "account_management",
    "switch_account": "account_management",
    "recover_password": "account_management",
    "registration_problems": "account_management",
    "newsletter_subscription": "account_management",
    # --- complaint: priority handling regardless of RAG ---
    "complaint": "complaint",
    "review": "complaint",
    # --- explicit human requests behave like complaints for routing ---
    "contact_human_agent": "complaint",
    "contact_customer_service": "complaint",
}

ROUTE_LABELS = [
    "small_talk",
    "order_status",
    "order_management",
    "billing_and_refunds",
    "account_management",
    "complaint",
    "out_of_scope",
]

# `small_talk` and `out_of_scope` have no Bitext training rows: the dataset
# contains no greetings and, by construction, nothing out of its own scope.
# They are produced at inference time instead -- see src/routing.py.
SMALL_TALK_ROUTE = "small_talk"
OUT_OF_SCOPE_ROUTE = "out_of_scope"

# Languages in papluca/language-identification (ISO 639-1), with display names
# used to tell the LLM which language to answer in.
LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sw": "Swahili",
    "th": "Thai",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def language_name(code: str) -> str:
    """Human-readable language name for a detected ISO code."""
    return LANGUAGE_NAMES.get(code, code)
