"""[PDF GUIDELINE 2] Module-specific text preprocessing.

PDF GUIDELINE 2: "Choose the most suitable data pre-processing techniques for
each module."

One cleaning function per PDF module, each with its own documented rationale:

    clean_for_language()     -> [PDF MODULE 1]  language detection
    clean_for_sentiment()    -> [PDF MODULE 2]  sentiment / emotion
    clean_for_intent()       -> [PDF MODULE 3]  intent classification
    clean_for_embedding()    -> [PDF MODULE 4]  RAG knowledge base
    humanize_placeholders()  -> [PDF MODULE 4]  RAG grounding context

Each of the four modules gets its own cleaning function, because the "noise"
in one module is the *signal* in another. The single most important example:
language detection depends on accents, scripts and function words, so it must
NOT strip diacritics, transliterate, or remove stopwords -- exactly the steps
a naive shared pipeline would apply.

These functions are imported by both the notebooks and the serving code, so
train-time and inference-time preprocessing can never drift apart.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
MENTION_RE = re.compile(r"@\w+")
WHITESPACE_RE = re.compile(r"\s+")
PLACEHOLDER_RE = re.compile(r"\{\{\s*(.*?)\s*\}\}")
DIGIT_RUN_RE = re.compile(r"\d+")
NON_LETTER_RE = re.compile(r"[^a-z\s']")


def _collapse(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


# ===========================================================================
# [PDF MODULE 1] Language detection -- preprocessing
# ===========================================================================

def clean_for_language(text: str) -> str:
    """Minimal, script-preserving cleaning for language identification.

    Deliberately kept minimal. What we remove is language-neutral noise that
    would otherwise let identical features appear in every class:
      * URLs / e-mail addresses (mostly ASCII regardless of language)
      * digits (numerals look the same in most of these 20 languages)

    What we deliberately KEEP:
      * accents and non-Latin scripts -- the strongest signal there is
        ("ä ö ü" -> German, "ç ğ ş" -> Turkish, Devanagari -> Hindi/Urdu)
      * punctuation -- Greek ";", Spanish inverted "¿", CJK "。" are cues
      * stopwords / function words -- "the", "de", "и" are the highest-signal
        tokens for this task, the exact opposite of a topic-classification task

    Lowercasing is applied to halve the character n-gram vocabulary. It costs a
    little German signal (capitalised nouns) but the script/diacritic cues far
    outweigh that, and it makes the model robust to shouty customer messages.
    """
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = DIGIT_RUN_RE.sub(" ", text)
    return _collapse(text.lower())


# ===========================================================================
# [PDF MODULE 2] Sentiment / emotion -- preprocessing
# ===========================================================================

def clean_for_sentiment(text: str) -> str:
    """Light cleaning for emotion classification of user messages.

    dair-ai/emotion is Twitter text, so we drop the platform artefacts
    (mentions, URLs) that carry no emotion. Everything else stays light on
    purpose:

      * NO stopword removal -- "not", "never", "no" invert polarity, and
        removing them is the classic way to break a sentiment model.
      * NO stemming/lemmatisation -- DistilBERT's WordPiece tokenizer handles
        morphology better than a stemmer, and the BiLSTM learns its own
        embeddings, so aggressive normalisation only destroys information.

    The same function feeds both the BiLSTM and DistilBERT so the comparison
    between them is apples-to-apples.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    # Keep letters and apostrophes only: emotion in this corpus is carried by
    # words, and stray punctuation just fragments the BiLSTM's vocabulary.
    text = NON_LETTER_RE.sub(" ", text)
    return _collapse(text)


# ===========================================================================
# [PDF MODULE 3] Intent classification -- preprocessing
# ===========================================================================

def clean_for_intent(text: str) -> str:
    """Cleaning for intent classification on the Bitext `instruction` column.

    The critical step is stripping the ``{{Order Number}}``-style templating
    placeholders. 6,670 of the 26,872 training rows contain one, and they are
    intent-correlated by construction (``{{Order Number}}`` appears almost only
    in ORDER/REFUND rows). Leaving them in gives a model that scores brilliantly
    offline and then fails in production, because a real customer types
    "order 38291", never "order {{Order Number}}".

    So we remove the placeholder entirely and, symmetrically, remove digit runs
    from real user input. Both a template row and a real message therefore
    reduce to "question about cancelling order" -- the model has to learn the
    actual intent-bearing words.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = PLACEHOLDER_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = DIGIT_RUN_RE.sub(" ", text)
    text = NON_LETTER_RE.sub(" ", text)
    # Stopwords are KEPT: "how do i cancel" vs "cancel" vs "i cannot cancel"
    # differ mainly in function words, and TF-IDF already down-weights them.
    return _collapse(text)


# ===========================================================================
# [PDF MODULE 4] RAG knowledge base -- preprocessing
# ===========================================================================

def clean_for_embedding(text: str) -> str:
    """Prepare a KB question for embedding.

    Placeholders are removed for the same reason as above: the embedding of
    "how do i cancel order {{Order Number}}" should sit next to a real
    customer's "how do i cancel order 38291", and the literal braces only add
    noise the sentence-transformer has never seen in its pretraining data.
    Case and punctuation are preserved -- all-MiniLM-L6-v2 was trained on
    natural sentences, so over-cleaning hurts it.
    """
    if not isinstance(text, str):
        return ""
    text = PLACEHOLDER_RE.sub(" ", text)
    return _collapse(text)


def dedupe_key(text: str) -> str:
    """Normalised key for detecting redundant knowledge-base questions.

    The Bitext dataset carries three layers of near-duplication in the
    `instruction` column, each needing a different amount of normalisation to
    see:

      1. 2,595 questions repeat *verbatim*, differing only in their paired
         answer, which is a mere paraphrase ("It's great to hear from you!..."
         vs "We're all ears!..."). Deduplicating on the (question, answer)
         pair therefore removes nothing.
      2. A further 475 differ only by case or trailing punctuation
         ("assistance to check the ETA of the purchase" vs "...the eta...";
         "are charges reimbursable?" vs "...reimbursable").

    Both kinds are pure redundancy for retrieval: they push genuinely different
    knowledge-base entries out of the top-k and waste the LLM's context window
    on two phrasings of one answer. Lower-casing and stripping non-alphanumeric
    characters collapses them, taking the knowledge base from 26,872 rows to
    23,802 distinct entries.

    Only used as a *grouping key* -- the original text is what gets embedded and
    shown, since all-MiniLM-L6-v2 expects natural sentences.
    """
    if not isinstance(text, str):
        return ""
    lowered = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return _collapse(lowered)


def humanize_placeholders(text: str) -> str:
    """Turn ``{{Order Number}}`` into ``[Order Number]`` for LLM context.

    Applied to the agent `response` text that we inject as grounding context.
    We do NOT delete these placeholders: they mark real slots the answer needs
    filled. Converting them to single square brackets keeps them readable,
    stops the LLM from echoing raw ``{{...}}`` template syntax at the customer,
    and lets the generation prompt instruct the model to either fill the slot
    from the customer's own message or politely ask for the missing detail.
    """
    if not isinstance(text, str):
        return ""
    return _collapse(PLACEHOLDER_RE.sub(lambda m: f"[{m.group(1)}]", text))
