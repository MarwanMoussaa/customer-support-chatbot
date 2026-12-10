# PDF Requirement → Code Map

Every requirement in `Customer_Support_Chatbot_Task.pdf` is tagged in the source with a
searchable marker of the form `[PDF ...]`. Grep for a tag to jump straight to the code that
satisfies it:

```bash
grep -rn "\[PDF MODULE 2\]" notebooks/ src/ app/ scripts/
```

## Tag convention

| Tag family | Meaning |
|---|---|
| `[PDF STAGE n]` | One of the four pipeline stages from the PDF's *System Overview* |
| `[PDF MODULE n]` | One of the four numbered modules from *Project Modules* |
| `[PDF DATASET n]` | One of the three datasets from *Datasets* |
| `[PDF PROMPT TEMPLATE]` | The PDF's *Suggested Prompt Template (RAG Generation Step)* |
| `[PDF GUIDELINE n]` | One of the four bullets under *Guidelines* |
| `[PDF DELIVERABLE n]` | One of the three bullets under *Deliverables* |

---

## System Overview — the four stages

| Tag | PDF text | Where |
|---|---|---|
| `[PDF STAGE 1]` | "Language Detection: identifies the language of the customer's message" | [`src/pipeline.py`](src/pipeline.py) · stage 1 block |
| `[PDF STAGE 2]` | "Sentiment/Emotion Classification: identifies whether the customer sounds frustrated, neutral, or satisfied" | [`src/pipeline.py`](src/pipeline.py) · stage 2 block |
| `[PDF STAGE 3]` | "Intent Classification: routes the message to the correct handling path" | [`src/pipeline.py`](src/pipeline.py) · stage 3 block |
| `[PDF STAGE 4]` | "Q&A RAG: retrieves grounded information from the customer-support knowledge base" | [`src/pipeline.py`](src/pipeline.py) · stage 4 block |

The single function that chains all four is `SupportChatbot.chat()` in
[`src/pipeline.py`](src/pipeline.py).

---

## Project Modules

### `[PDF MODULE 1]` Language Detection

> "Build a multi-class classifier using traditional NLP (Count Vectorizer or TF-IDF Vectorizer)
> to classify the language of the customer's message. […] **>>> do your enhancments**"

| Sub-requirement | Where |
|---|---|
| Multi-class classifier, 20 languages | [`notebooks/01_language_detection.ipynb`](notebooks/01_language_detection.ipynb) §6 |
| Traditional NLP: CountVectorizer **and** TfidfVectorizer, both compared | notebook §4 |
| "do your enhancements" — 4 enhancements, each measured | notebook §4, §5 |
| Preprocessing | `clean_for_language()` in [`src/preprocessing.py`](src/preprocessing.py) |
| Serving | [`src/language_detector.py`](src/language_detector.py) |

### `[PDF MODULE 2]` Sentiment / Emotion Classifier

> "Build a multi-class classifier using either Recurrent Neural Networks or Transformers to
> classify the emotional tone […] (e.g. frustrated/negative, neutral, satisfied/positive)."

| Sub-requirement | Where |
|---|---|
| RNN option — BiLSTM built from scratch (Keras) | [`notebooks/02_sentiment_classifier.ipynb`](notebooks/02_sentiment_classifier.ipynb) §5 |
| Transformer option — fine-tuned DistilBERT | notebook §6 |
| Head-to-head comparison, winner deployed | notebook §7 |
| 3-bucket tone mapping (negative/neutral/positive) | `EMOTION_TO_TONE` in [`src/config.py`](src/config.py) |
| The `neutral` bucket, which the dataset has no class for | `_tone_for()` confidence floor in [`src/sentiment_classifier.py`](src/sentiment_classifier.py); measured in notebook §8 |
| "a frustrated customer's message should trigger a more empathetic, priority-flagged response path" | `EMPATHY_PREFIX` + priority escalation in [`src/routing.py`](src/routing.py) |
| Preprocessing | `clean_for_sentiment()` in [`src/preprocessing.py`](src/preprocessing.py) |
| Serving | [`src/sentiment_classifier.py`](src/sentiment_classifier.py) |

### `[PDF MODULE 3]` Intent Classifier

> "Build a multi-class classifier using either traditional ML on the labeled intent column
> (recommended…) […] Recommended intent categories, condensed from the dataset's 27 fine-grained
> intents into a manageable set for routing."

| Sub-requirement | Where |
|---|---|
| Traditional ML on the gold `intent` column (the recommended path) | [`notebooks/03_intent_classifier.ipynb`](notebooks/03_intent_classifier.ipynb) §4–6 |
| The 7 recommended routing categories | `INTENT_TO_ROUTE` / `ROUTE_LABELS` in [`src/config.py`](src/config.py) |
| `greeting / goodbye / gratitude` bucket (absent from the dataset) | `detect_small_talk()` in [`src/routing.py`](src/routing.py) |
| `out_of_scope` bucket (absent from the dataset) | retrieval-score floor in `apply_retrieval_outcome()` in [`src/routing.py`](src/routing.py) — the intuitive intent-confidence gate was measured, found unable to separate scope, and demoted (see `MIN_INTENT_CONFIDENCE`) |
| "a greeting needs no RAG and can be answered directly" | `RoutingDecision.needs_retrieval = False` for small talk |
| "a complaint might route to a human-escalation message" | `decide()` — complaint ⇒ `escalate=True` |
| Preprocessing | `clean_for_intent()` in [`src/preprocessing.py`](src/preprocessing.py) |
| Serving | [`src/intent_classifier.py`](src/intent_classifier.py) |

### `[PDF MODULE 4]` Q&A RAG

> "Build a RAG pipeline using the customer-support dataset […] Follow these components."

| Sub-requirement | PDF text | Where |
|---|---|---|
| `[PDF MODULE 4a]` Vector database | "free cloud Qdrant" | `QdrantRetriever` in [`src/rag.py`](src/rag.py); index built by [`scripts/build_kb_index.py`](scripts/build_kb_index.py) |
| `[PDF MODULE 4b]` Embeddings | "sentence-transformers (e.g. all-MiniLM-L6-v2)" | `Embedder` in [`src/rag.py`](src/rag.py); `EMBEDDING_MODEL` in [`src/config.py`](src/config.py) |
| `[PDF MODULE 4c]` LLM | "free Groq account, using gpt-oss-120b or gpt-oss-20b" | `GroqGenerator` in [`src/rag.py`](src/rag.py); `GROQ_MODEL` in [`src/config.py`](src/config.py) |
| Embed instructions, inject paired responses | "embed the instructions for retrieval, and inject the paired responses into the generation prompt as grounding context" | [`scripts/build_kb_index.py`](scripts/build_kb_index.py) + `GroqGenerator._format_context()` |

---

## Datasets

| Tag | Dataset | Used by |
|---|---|---|
| `[PDF DATASET 1]` | `papluca/language-identification` | Notebook 01 |
| `[PDF DATASET 2]` | `dair-ai/emotion` | Notebook 02 |
| `[PDF DATASET 3]` | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | Notebook 03 (intent labels) **and** Notebook 04 (RAG knowledge base) |

Dataset identifiers are declared once in [`src/config.py`](src/config.py) as `LANGUAGE_DATASET`,
`EMOTION_DATASET`, `SUPPORT_DATASET`.

---

## `[PDF PROMPT TEMPLATE]` Suggested Prompt Template

The PDF's suggested system prompt is implemented verbatim (with the placeholders filled) as
`SYSTEM_PROMPT` in [`src/rag.py`](src/rag.py), and its context/question section as `USER_PROMPT`.
Additions beyond the PDF text are grouped under an explicit "Additional rules:" heading in the
prompt so the original requirement stays visible.

---

## Guidelines

| Tag | PDF text | Where |
|---|---|---|
| `[PDF GUIDELINE 1]` | "You must use Python." | Entire project |
| `[PDF GUIDELINE 2]` | "Choose the most suitable data pre-processing techniques for each module." | [`src/preprocessing.py`](src/preprocessing.py) — one function per module, each with its rationale |
| `[PDF GUIDELINE 3]` | "Use Flask or FastAPI […] to deploy the model locally." | [`app/main.py`](app/main.py) (FastAPI) + [`app/static/index.html`](app/static/index.html) |
| `[PDF GUIDELINE 4]` | "Route complaint/negative-sentiment messages distinctly […] document whichever you pick and why." | [`src/routing.py`](src/routing.py) — module docstring states the choice (hybrid) and the rejected alternatives; also §"Escalation policy" in [`README.md`](README.md) |

---

## Deliverables

| Tag | PDF text | Where |
|---|---|---|
| `[PDF DELIVERABLE 1]` | "Four module-specific notebooks" | [`notebooks/01_language_detection.ipynb`](notebooks/01_language_detection.ipynb), [`02_sentiment_classifier.ipynb`](notebooks/02_sentiment_classifier.ipynb), [`03_intent_classifier.ipynb`](notebooks/03_intent_classifier.ipynb), [`04_rag_pipeline.ipynb`](notebooks/04_rag_pipeline.ipynb) |
| `[PDF DELIVERABLE 2]` | "Deployment scripts" | [`app/main.py`](app/main.py), [`scripts/build_kb_index.py`](scripts/build_kb_index.py), [`scripts/run_api.py`](scripts/run_api.py) |
| `[PDF DELIVERABLE 3]` | "Any additional files/documentation you need" | [`README.md`](README.md), this file, [`src/`](src/) package, [`requirements.txt`](requirements.txt), [`.env.example`](.env.example) |
