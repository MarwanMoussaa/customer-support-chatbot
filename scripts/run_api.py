"""[PDF DELIVERABLE 2] [PDF GUIDELINE 3] Start the FastAPI server locally.

    python scripts/run_api.py                 # http://127.0.0.1:8000
    python scripts/run_api.py --port 8080
    python scripts/run_api.py --reload        # auto-reload on code changes

Before running, make sure the artifacts exist:
    notebooks/01_language_detection.ipynb   -> models/language_detection/
    notebooks/02_sentiment_classifier.ipynb -> models/sentiment/
    notebooks/03_intent_classifier.ipynb    -> models/intent/
    python scripts/build_kb_index.py         -> Qdrant collection
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    INTENT_MODEL_PATH,
    LANG_MODEL_PATH,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
    SENTIMENT_TRANSFORMER_DIR,
)


def preflight() -> bool:
    """Check every artifact and credential before uvicorn starts.

    Failing here with a clear message beats a stack trace from inside the
    lifespan handler.
    """
    checks = [
        (LANG_MODEL_PATH.exists(), f"language model: {LANG_MODEL_PATH}",
         "run notebooks/01_language_detection.ipynb"),
        (SENTIMENT_TRANSFORMER_DIR.exists(), f"sentiment model: {SENTIMENT_TRANSFORMER_DIR}",
         "run notebooks/02_sentiment_classifier.ipynb"),
        (INTENT_MODEL_PATH.exists(), f"intent model: {INTENT_MODEL_PATH}",
         "run notebooks/03_intent_classifier.ipynb"),
        (bool(QDRANT_URL), "QDRANT_URL in .env",
         "copy .env.example to .env and fill in your Qdrant Cloud credentials"),
    ]

    ok = True
    print("Preflight checks:")
    for passed, what, remedy in checks:
        print(f"  [{'OK ' if passed else 'MISSING'}] {what}")
        if not passed:
            print(f"           -> {remedy}")
            ok = False

    # The knowledge base is checked last and only if the credentials are there,
    # because it needs a live network call. An empty or missing collection is
    # worth catching here: the API would otherwise start happily and answer
    # every question with "I couldn't find anything in our knowledge base".
    if ok:
        try:
            from qdrant_client import QdrantClient

            client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=30)
            if not client.collection_exists(QDRANT_COLLECTION):
                print(f"  [MISSING] Qdrant collection '{QDRANT_COLLECTION}'")
                print("           -> run: python scripts/build_kb_index.py")
                ok = False
            else:
                count = client.count(collection_name=QDRANT_COLLECTION, exact=True).count
                if count == 0:
                    print(f"  [MISSING] Qdrant collection '{QDRANT_COLLECTION}' is empty")
                    print("           -> run: python scripts/build_kb_index.py --recreate")
                    ok = False
                else:
                    print(f"  [OK ]     knowledge base: {count:,} chunks in '{QDRANT_COLLECTION}'")
        except Exception as exc:
            print(f"  [FAIL]    could not reach Qdrant: {exc}")
            print("           -> check QDRANT_URL / QDRANT_API_KEY in .env")
            ok = False

    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the support chatbot API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    parser.add_argument("--skip-checks", action="store_true",
                        help="start even if preflight checks fail")
    args = parser.parse_args()

    if not preflight() and not args.skip_checks:
        print("\nPreflight failed. Fix the items above, or pass --skip-checks.")
        return 1

    import uvicorn

    print(f"\nStarting server on http://{args.host}:{args.port}")
    print(f"  Chat UI   : http://{args.host}:{args.port}/")
    print(f"  API docs  : http://{args.host}:{args.port}/docs")
    print(f"  Health    : http://{args.host}:{args.port}/health\n")

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
