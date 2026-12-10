# RAG-Based E-commerce Customer Support Chatbot

**NLP Final Task 2026** — a four-stage customer-support chatbot that detects the customer's
language, reads their emotional tone, classifies their intent, and answers from a grounded
knowledge base using retrieval-augmented generation.

Every requirement from the task PDF is tagged in the source with a searchable `[PDF ...]` marker.
See **[REQUIREMENTS_MAP.md](REQUIREMENTS_MAP.md)** for the complete requirement → code map, or
grep for a tag directly:

```bash
grep -rn "\[PDF MODULE 2\]" notebooks/ src/ app/ scripts/
```

---

## 1. What it does

```
                          customer message
                                 │
      ┌──────────────────────────▼──────────────────────────┐
      │ [PDF STAGE 1]  Language detection                   │
      │ TF-IDF char n-grams + LinearSVC · 20 languages      │
      └──────────────────────────┬──────────────────────────┘
                                 │  not English?
                                 ├─────────────► translate to English (Groq)
                                 │
      ┌──────────────────────────▼──────────────────────────┐
      │ [PDF STAGE 2]  Sentiment / emotion                  │
      │ fine-tuned DistilBERT · 6 emotions → 3 tone buckets │
      └──────────────────────────┬──────────────────────────┘
                                 │
      ┌──────────────────────────▼──────────────────────────┐
      │ [PDF STAGE 3]  Intent classification                │
      │ TF-IDF + LinearSVC · 27 intents → 7 routing buckets │
      └──────────────────────────┬──────────────────────────┘
                                 │
      ┌──────────────────────────▼──────────────────────────┐
      │ [PDF STAGE 4]  Routing  ([PDF GUIDELINE 4] hybrid)  │
      └──┬──────────────┬───────────────┬──────────────────┬┘
         │ small talk   │ out of scope  │ everything else  │
         ▼              ▼               ▼                  │
      template      honest refusal   Qdrant retrieval      │
      (no RAG)      + escalate       (23,802 chunks)       │
                                        │                  │
                                  top score < 0.45? ───────┤
                                        │ no          yes  ▼
                                        ▼            refuse + escalate
                                  Groq gpt-oss
                                  grounded answer
                                        │
                                        ▼
                      apology prefix (if negative) + answer
                          + escalation note (if escalated)
```

The API returns every stage's decision, the retrieved sources with similarity scores, and a
human-readable trace of *why* it routed the way it did.

---

## 2. Quick start

### 2.1 Install

```bash
pip install -r requirements.txt
```

For GPU training (notebook 2), install CUDA PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 2.2 Credentials

Copy the template and fill in your own keys — `.env` is gitignored:

```bash
copy .env.example .env
```

| Variable | Where to get it |
|---|---|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) → API Keys → Create API Key (starts `gsk_`, shown once) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` (better) or `openai/gpt-oss-20b` (faster, fewer rate limits) |
| `QDRANT_URL` | [cloud.qdrant.io](https://cloud.qdrant.io) → Create Cluster (Free tier) → copy the URL **including** `https://` and `:6333` |
| `QDRANT_API_KEY` | Same cluster → Data Access Control → Create API Key |

Optional tuning variables (`TOP_K`, `MIN_RETRIEVAL_SCORE`, `MIN_TONE_CONFIDENCE`,
`ENGLISH_TIEBREAK_RATIO`) are documented in [`.env.example`](.env.example); the defaults are the
values reported in §3–4, each chosen from a measurement rather than picked.

The free Qdrant tier gives 1 GB; this knowledge base uses about 35 MB.

### 2.3 Train the models and build the index

Run the four notebooks in order, then build the vector index:

```bash
jupyter lab
```

| Notebook | Produces | Time (RTX 5050) |
|---|---|---|
| [`01_language_detection.ipynb`](notebooks/01_language_detection.ipynb) | `models/language_detection/` | ~5 min |
| [`02_sentiment_classifier.ipynb`](notebooks/02_sentiment_classifier.ipynb) | `models/sentiment/` | ~4 min (GPU) |
| [`03_intent_classifier.ipynb`](notebooks/03_intent_classifier.ipynb) | `models/intent/` | ~2 min |
| [`04_rag_pipeline.ipynb`](notebooks/04_rag_pipeline.ipynb) | Qdrant collection + full demo | ~9 min |

Notebook 4 builds the Qdrant collection itself. To (re)build it from the command line instead:

```bash
python scripts/build_kb_index.py --recreate
```

### 2.4 Run the API

```bash
python scripts/run_api.py
```

| URL | What |
|---|---|
| <http://127.0.0.1:8000/> | Chat UI with a live pipeline inspector |
| <http://127.0.0.1:8000/docs> | Interactive OpenAPI documentation |
| <http://127.0.0.1:8000/health> | Component status and knowledge-base size |

`run_api.py` runs preflight checks and tells you exactly which artifact or credential is missing
rather than failing with a stack trace.

---

## 3. Results

All figures are on held-out test splits. The test split was touched exactly once per module,
after model selection was complete on validation data.

### `[PDF MODULE 1]` Language detection — 20 languages

| Metric | Value |
|---|---|
| Test accuracy | **0.9981** |
| Test macro-F1 | **0.9981** |
| Test accuracy on **short** messages (3–10 words) | **0.9921** |
| English recall (most load-bearing class) | **1.0000** |
| Errors | 19 / 10,000 |

**The enhancement that mattered** — character n-grams over word n-grams:

| Features | Best val macro-F1 |
|---|---|
| `CountVectorizer` word (1,1) | 0.9152 |
| `TfidfVectorizer` word (1,2) | 0.9278 |
| `CountVectorizer` char_wb (1,3) | 0.9940 |
| **`TfidfVectorizer` char_wb (2,4)** | **0.9949** |

A **+6.7 point** macro-F1 jump. Word features cannot generalise to unseen vocabulary and collapse
entirely for Chinese/Japanese/Thai, which are not space-delimited.

**Short-text augmentation** closed the train/serve length gap (training texts median ~30 words,
real support messages ~8):

| | Normal-length val acc | Short-text val acc |
|---|---|---|
| Without augmentation | 0.9949 | 0.9822 |
| **With augmentation** | 0.9951 | **0.9869** |

**The English tie-break** (enhancement #5) came out of the qualitative sanity check, which caught
`"i want a refund now"` being classified as **Swahili**. That specific error is the expensive one
here: stage 1 decides whether to translate, so misreading English triggers a pointless
English→English translation call *and* tells the LLM to answer an English speaker in Swahili.
Misreading a non-English message as English merely falls back to an English answer.

Short, lowercase English support phrases are systematically vulnerable — they share nearly all
their character n-grams with other Latin-script languages and offer none of the accent or script
cues the model relies on. A plain confidence floor cannot fix it (these are uncalibrated SVC
margins; legitimate Japanese scores 0.214, barely above the 0.149 failure). The ratio of
English's score to the winner's does separate them cleanly:

| Case | English score ÷ top-1 score |
|---|---|
| Actually English, misread | **0.888** — a near-tie at rank 2 |
| Genuinely non-English (es, pt, nl, de, tr, sw) | **0.050 – 0.256** |

So when English is within 70% of the winner, English wins. The rule only ever *adds* English
predictions and can never override a confident non-English detection — verified: `pt`, `nl`,
`tr` and `sw` messages are all still detected correctly.

### `[PDF MODULE 2]` Sentiment / emotion — both PDF options built

| Model | Params | 6-class acc | 6-class macro-F1 | 3-class tone acc | 3-class tone macro-F1 | ms/msg |
|---|---|---|---|---|---|---|
| BiLSTM (RNN, from scratch) | 2.0 M | 0.8930 | 0.8626 | 0.9565 | **0.9073** | 0.58 |
| **DistilBERT (Transformer)** | 67.0 M | **0.9235** | **0.8788** | **0.9750** | 0.9021 | **0.06** |

**DistilBERT is deployed**, but the comparison is not one-sided, and the exception is the
interesting part. DistilBERT wins **5 of 6 classes** (+0.019 to +0.035 F1) and loses exactly one:
`surprise`, the rarest class (0.7402 vs 0.7972, on 66 test examples).

Those are the same fact. `surprise` is the **only** emotion mapping to the `neutral` tone bucket,
so losing it is precisely why DistilBERT's tone *macro*-F1 dips below the BiLSTM's while its tone
*accuracy* is 1.9 points higher — macro-F1 weights the tiny `neutral` bucket equally with the two
large ones.

DistilBERT ships because it wins the primary metric, wins tone accuracy (what a customer actually
experiences, one message at a time), and the 0.005 tone macro-F1 deficit sits inside noise on 66
examples. It is also ~10× faster, since the BiLSTM's recurrence is sequential while the
transformer batches on GPU.

### `[PDF MODULE 3]` Intent classification — 27 intents → 7 routing buckets

| Metric | 27-class | 7-class routing |
|---|---|---|
| Test accuracy | **1.0000** | **1.0000** |
| Test macro-F1 | **1.0000** | **1.0000** |

**A perfect score is a red flag, so it was investigated rather than reported.** It is not leakage:

| Check | Result |
|---|---|
| Test questions appearing verbatim in train | **0.00 %** |
| Test questions with an identical word set in train | **0.59 %** |
| Distinct questions per intent | 412 – 997 (median 959) |

The 27 intents own near-disjoint vocabularies (`cancel_order` → "cancel/order",
`recover_password` → "password/reset/login"), so a linear model on character n-grams genuinely
solves this. The honest conclusion is **"this benchmark is saturated"**, not "our model is
perfect": all 20 configurations scored between 0.982 and 0.999 macro-F1, so the benchmark cannot
discriminate between them, and production accuracy on messy real traffic will be lower.

### `[PDF MODULE 4]` Retrieval

| Query set | Top-1 cosine similarity |
|---|---|
| In-scope support questions | 0.880 – 0.974 (mean 0.923) |
| Out-of-scope questions | 0.163 – 0.426 (mean 0.282) |

A **0.454-wide** clean separation, which is what makes the `MIN_RETRIEVAL_SCORE = 0.45` floor a
principled constant rather than a magic number.

---

## 4. Design decisions

### 4.1 `[PDF GUIDELINE 4]` The escalation policy — hybrid

> *"Route complaint/negative-sentiment messages distinctly … depending on your design choice
> (document whichever you pick and why)."*

The PDF offers two options. **We do both, conditionally.** Implemented in
[`src/routing.py`](src/routing.py), whose module docstring is the primary documentation.

| Policy | Verdict |
|---|---|
| **Tone only** — reword, route identically | ❌ Ignores the PDF's "flagged for priority handling"; an angry customer gets no route to a human |
| **Hard escalation** — complaint/negative bypasses RAG | ❌ A **dead end**. "WHERE IS MY REFUND" gets no answer to a question the KB answers well |
| **Hybrid** — always answer **and** escalate in addition | ✅ **Chosen.** Customer is never left empty-handed; the business still gets its priority queue |

How it behaves:

| Tone | Intent | Apology prefix | Escalate | Priority | Answers? |
|---|---|---|---|---|---|
| negative | complaint | ✅ | ✅ | `urgent` | ✅ |
| negative | order_status | ✅ | ✗ | `high` | ✅ |
| neutral | complaint | ✅ | ✅ | `high` | ✅ |
| neutral | order_status | ✗ | ✗ | `normal` | ✅ |
| positive | complaint | ✅ | ✅ | `high` | ✅ |
| positive | order_status | ✗ | ✗ | `low` | ✅ |
| *any* | *weak retrieval* | — | ✅ | `high` | ❌ honest refusal |

Two details worth noting:

* **For an English customer, the apology and escalation note are added in code, not by the LLM.**
  A frustrated customer is *guaranteed* an acknowledgment, and an escalated case is *guaranteed*
  to be told a human is coming, regardless of how the model worded its answer.
* **For any other language they move into the prompt instead.** End-to-end testing showed why:
  the canned sentences are English, so a Spanish customer received an English apology followed by
  a Spanish answer —

  ```
  I'm sorry you're dealing with this, and I understand how frustrating it must be.   <- English
  Entiendo tu frustración. Por favor, indícanos tu [Order Number]...                 <- Spanish
  ```

  So for non-English messages `generate()` is instead *instructed* to open with an apology and
  close with the escalation notice, in the customer's own language. The trade-off is explicit: a
  hard guarantee is exchanged for a strong instruction. What stays deterministic in **both** cases
  is the part the business depends on — the `escalate` flag and `priority`, which drive the ticket
  queue rather than the wording. Verified:

  ```
  DE: "Es tut mir sehr leid, dass Sie so frustriert sind. … Ein menschlicher
       Support-Agent wird sich umgehend mit Ihnen in Verbindung setzen."
  ES: "Lo siento mucho por la frustración que esto te está causando. …"
  ```
* **The prefix and the prompt had to be reconciled.** The PDF's own template instructs the model
  to "acknowledge that before answering", and for English we *also* prepend an apology — so the
  reply apologised twice in consecutive sentences. `ALREADY_ACKNOWLEDGED_RULE` now tells the model
  the acknowledgement is handled. `gpt-oss-20b` still sometimes adds a brief sympathetic clause;
  it is a small model and instruction-following is imperfect, so this is a mitigation rather than
  a guarantee.
* **Leaked `[Order Number]` placeholders are stripped deterministically.** The prompt tells the
  model to fill those slots from the customer's message or ask for them, but the same Spanish test
  showed it occasionally echoes the brackets verbatim. `GroqGenerator._strip_placeholders()` is
  the safety net, applied to both generated and fallback answers.
* **The only case we refuse to answer is weak retrieval.** Guessing about someone's refund is the
  one failure mode worth hard-coding against.

### 4.2 The out-of-scope gate — where the intuitive design was wrong

The obvious mechanism is the intent classifier's confidence. **Measured, it does not work:**

| Signal | Out-of-scope | In-scope | Separable? |
|---|---|---|---|
| Intent confidence | 0.268 – **0.962** | **0.780** – 0.996 | ❌ overlapping |
| Retrieval cosine | 0.163 – **0.426** | **0.880** – 0.974 | ✅ 0.454-wide gap |

*"is the stock market open today"* scores **0.962** intent confidence — higher than the genuine
*"i want a refund"* at 0.780. The classifier has no `out_of_scope` class, so its softmax must
spread all mass across the 27 support intents whatever it is shown, and character n-grams fire on
any English text.

Worse, gating on it caused a **false refusal** in end-to-end testing:

```
CUSTOMER : "¿Dónde está mi pedido? Llevo tres semanas esperando y estoy muy enfadado."
translated: "Where is my order? I've been waiting three weeks and I'm very upset."
intent    : track_order   <- CORRECT
confidence: 0.268         <- below the old 0.30 gate
result    : refused as out_of_scope
```

Bitext's training questions are short and single-clause, so the 27-way probability spreads out on
anything verbose or compound — which is how real customers actually write.

**Final design:** `MIN_RETRIEVAL_SCORE` (0.45) is the **sole** out-of-scope gate, and
`MIN_INTENT_CONFIDENCE` is demoted to **0.05** — degenerate input only (a message that cleans to
nothing). `apply_retrieval_outcome()` also sets `route = "out_of_scope"` itself, so that bucket
is produced by the signal that can measure "nothing in the knowledge base is like this" rather
than by a classifier with no such class to predict.

The general lesson: the intuitive gate was not merely weak but *harmful*, and only running the
whole pipeline on realistic input revealed it — the classifier's own 100% unit-level accuracy
hid the defect completely.

### 4.3 The tone-confidence floor — recovering a class the dataset lacks

`dair-ai/emotion` has **no neutral class**, so the model must label a flatly factual support
question with one of 6 polarised emotions. Tested against the running API, that was a visible
defect, not a theoretical one:

```
POST /chat  {"message": "Where is my order?"}
  -> sentiment: anger (0.481), tone=negative
  -> answer:    "I'm sorry you're dealing with this, and I understand how frustrating..."
```

A calm question earned an apology and a `high` priority ticket.

The model does signal "no strong emotion" — through *confidence*, not through a label:

| Message group | Confidence range |
|---|---|
| Genuinely negative ("your service is terrible") | **0.894 – 0.996** |
| Neutral / factual ("where is my order?") | **0.376 – 0.796** |
| Genuinely positive ("thanks, it arrived!") | **0.881 – 0.995** |

The factual group sits entirely below both emotional groups, so a floor
(`MIN_TONE_CONFIDENCE = 0.85`) recovers the missing class: any prediction below it has its *tone*
damped to `neutral`, while the fine-grained `emotion` is still reported for analytics. The API
returns a `tone_damped` flag so the damping is visible rather than silent.

The split is clean — every factual question is damped, and no genuinely emotional message is:

| Group | Damped to neutral |
|---|---|
| Genuinely negative | **0 / 4** |
| Neutral / factual | **6 / 6** |
| Genuinely positive | **0 / 2** |

Implemented as `_tone_for()` in [`src/sentiment_classifier.py`](src/sentiment_classifier.py).
Note this does not weaken complaint handling: the complaint *intent* escalates independently of
tone, so a damped complaint is still flagged for priority handling.

### 4.4 `[PDF GUIDELINE 2]` Per-module preprocessing

One function per module in [`src/preprocessing.py`](src/preprocessing.py), because what is noise
in one module is the *signal* in another.

| Module | Key decision | Why |
|---|---|---|
| **1 · Language** | **Keep** accents, scripts, punctuation **and stopwords**; lowercase; drop URLs/digits | Diacritics and function words *are* the signal. "Strip accents, remove stopwords" — the standard recipe — destroys exactly what this task needs |
| **2 · Sentiment** | **No** stopword removal, **no** stemming; strip @mentions/URLs | `not`, `never`, `no` invert polarity. "I am *not* happy" → "happy" is the classic way to break a sentiment model |
| **3 · Intent** | **Strip `{{Order Number}}` placeholders and digit runs** | 6,670 of 26,872 rows contain one, and they are intent-correlated by construction. Keeping them scores brilliantly offline and fails in production, because a real customer types `order 38291`, never `order {{Order Number}}` |
| **4 · RAG** | Strip placeholders from the embedded *question*; **humanise** them to `[Order Number]` in the stored *answer* | The question must embed next to real phrasing; the answer's placeholders mark real slots the reply must fill, so the prompt tells the LLM to fill them or ask |

### 4.5 Label granularity — train fine, route coarse

Both classifiers train on the full fine-grained label space and derive the routing bucket
deterministically (`EMOTION_TO_TONE`, `INTENT_TO_ROUTE` in [`src/config.py`](src/config.py)).
Six emotions carry more supervision than three; 27 intents more than seven. And many 27-class
errors are *within* a bucket (`get_invoice` ↔ `check_invoice` both → `billing_and_refunds`) and
so cost the routing decision nothing.

### 4.6 Multilingual — one translation hop

The KB, the sentiment model, the intent model and the embedder are **all English-only**. When
stage 1 reports a non-English message, the pipeline translates it once via Groq and runs stages
2–4 on the English text, then generates the answer back in the customer's language.

That is what makes stage 1 load-bearing rather than decorative: it decides whether the
translation hop happens at all. Feeding Spanish straight into an English TF-IDF intent model
produces noise.

### 4.7 Two buckets that cannot be learned

`greeting / goodbye / gratitude` and `out_of_scope` have **zero training rows** — Bitext contains
no small talk, and no dataset can contain examples of being outside its own scope. Both are
handled outside the classifier in [`src/routing.py`](src/routing.py): a narrow keyword rule
capped at 5 words (so `"hi"` gets a greeting but `"hi, my order never arrived"` still gets
classified), and the retrieval floor described in §4.2.

The small-talk rule runs on the **original** message, before the translation hop. Paying for an
LLM call to discover that `"hi"` means `"hi"` is pure waste, and language detection is least
reliable on exactly these one-word messages. It is checked again after translation, so
non-English small talk is still caught.

### 4.8 Other choices

| Decision | Choice | Why |
|---|---|---|
| RAG framework | **From scratch**, no LangChain | Every step explicit and defensible in the assessment |
| Chunking | **None** | The PDF's dataset is pre-chunked into Q/A pairs; a fixed-size splitter would cut answers in half |
| What gets embedded | The *question*, not the answer | An incoming message is a question — question↔question similarity is the right comparison |
| Vector normalisation | L2 at encode time | Makes Qdrant's cosine score a true cosine similarity, so a fixed threshold is meaningful |
| Deduplication | Normalised key → 26,872 → 23,802 | Found by testing: the first index returned the same question twice as two "sources" |
| English tie-break | English wins near-ties (ratio ≥ 0.70), applied at serving time | Encodes a deployment asymmetry (our KB is English), not a fact about language ID |
| Reasoning tokens | `reasoning_effort="low"` | `gpt-oss` is a reasoning model; a small token budget returns **empty** answers. Measured 97 → 20 completion tokens with no quality loss |
| LLM outage | Extractive fallback | Returns the top KB answer verbatim — still fully grounded — so a demo degrades instead of failing |
| Deployment | FastAPI | Free OpenAPI docs at `/docs`, typed responses, models loaded once via lifespan |

---

## 5. API

### `POST /chat`

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "My order still has not arrived and it has been three weeks!"}'
```

Response (abridged):

```json
{
  "answer": "I'm sorry you're dealing with this...\n\nYour order can be tracked...",
  "language":  { "code": "en", "name": "English", "confidence": 0.99 },
  "sentiment": { "emotion": "anger", "tone": "negative", "confidence": 0.94 },
  "intent":    { "intent": "track_order", "route": "order_status", "confidence": 0.98 },
  "route": "order_status",
  "escalate": false,
  "priority": "high",
  "used_retrieval": true,
  "routing_reasons": ["negative sentiment -> apologetic tone"],
  "sources": [ { "question": "where is order", "answer": "...", "score": 0.89 } ],
  "llm_model": "openai/gpt-oss-20b",
  "used_llm_fallback": false
}
```

### `GET /health`

Reports which components loaded, whether Qdrant is reachable, the knowledge-base size, whether
the LLM is available, and the active thresholds.

---

## 6. Project structure

```
CHATBOT PROJECT/
├── README.md                      this file
├── REQUIREMENTS_MAP.md            [PDF ...] tag → code map
├── requirements.txt
├── .env.example                   credential template (copy to .env)
│
├── notebooks/                     [PDF DELIVERABLE 1] four module notebooks
│   ├── 01_language_detection.ipynb
│   ├── 02_sentiment_classifier.ipynb
│   ├── 03_intent_classifier.ipynb
│   └── 04_rag_pipeline.ipynb
│
├── src/                           shared by notebooks AND deployment
│   ├── config.py                  paths, model names, all label mappings
│   ├── preprocessing.py           [PDF GUIDELINE 2] one cleaner per module
│   ├── language_detector.py        [PDF STAGE 1]
│   ├── sentiment_classifier.py     [PDF STAGE 2]
│   ├── intent_classifier.py        [PDF STAGE 3]
│   ├── rag.py                      [PDF STAGE 4] embedder + Qdrant + Groq
│   ├── routing.py                  [PDF GUIDELINE 4] hybrid escalation policy
│   └── pipeline.py                 chains all four stages
│
├── app/                           [PDF GUIDELINE 3] [PDF DELIVERABLE 2]
│   ├── main.py                    FastAPI
│   └── static/index.html          chat UI + pipeline inspector
│
├── scripts/                       [PDF DELIVERABLE 2]
│   ├── build_kb_index.py          build the Qdrant collection
│   └── run_api.py                 preflight checks + start uvicorn
│
└── models/                        trained artifacts (gitignored)
```

**Why a `src/` package rather than putting everything in the notebooks:** preprocessing and label
mappings are imported by *both* the notebooks and the API, so train-time and serve-time
behaviour cannot drift apart — the most common source of "great in the notebook, broken in
production" bugs.

---

## 7. Known limitations

Stated openly, because they are the honest answers to "what would you improve?".

1. **Emotion domain shift.** `dair-ai/emotion` is Twitter text; we serve support text, and the
   PDF flags this. The concrete symptom — no `neutral` class, so factual questions come out
   polarised — is handled by the confidence floor in §4.3, which was added after the defect
   showed up in live API testing. That is a workaround, not a fix: a proper solution trains a
   real 3-class model on in-domain labelled support messages, which the PDF's chosen dataset
   does not provide. The residual risk is a genuinely frustrated customer whose message the
   model reads with confidence just under 0.85 and who therefore gets no apology — though the
   complaint *intent* would still escalate them.
2. **Intent benchmark is saturated.** 100% test accuracy is real (§3) but the dataset is
   machine-generated — consistent register, correct spelling, one intent per message. Real
   traffic has typos and compound requests ("cancel my order and refund me"), and accuracy there
   will be lower by an amount this dataset cannot reveal.
3. **English-only knowledge base.** Non-English messages cost one extra LLM call, and a
   translation error propagates straight into retrieval.
4. **Templated KB answers.** Bitext responses are synthetic and contain slot placeholders, so
   answers are generic where a real knowledge base would be specific.
5. **No conversation memory.** Each message is handled independently, as the PDF specifies. A
   follow-up like "what about the other one?" has no antecedent to resolve.
6. **Single-region cloud dependency.** Qdrant Cloud and Groq are both network calls; the
   extractive fallback covers an LLM outage, but a Qdrant outage degrades every RAG answer to an
   honest refusal.

---

## 8. Reproducibility

* Seeds fixed at 42 across numpy, random, torch and Keras.
* Official dataset splits used where provided (modules 1, 2); module 3 uses a stratified
  70/15/15 split with a fixed seed.
* Test splits touched exactly once per module, after model selection on validation.
* Model comparison tables saved to `models/*/model_comparison.csv` so the numbers survive
  outside the notebooks.
* Every notebook is committed **with its outputs**, so the reported figures are inspectable
  without re-running anything.
