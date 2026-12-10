"""[PDF DELIVERABLE 2] [PDF MODULE 4] Build the Qdrant Cloud knowledge base.

PDF MODULE 4: "RAG knowledge base: the 'instruction' (customer question) and
'response' (expected agent answer) columns form ready-made chunks -- embed the
instructions for retrieval, and inject the paired responses into the generation
prompt as grounding context."

This script does the "embed the instructions" half. The "inject the paired
responses" half happens at query time in src/rag.py.

Run once before starting the API:

    python scripts/build_kb_index.py

Options:
    --recreate     drop and rebuild the collection (default if it does not exist)
    --limit N      index only the first N chunks (for a quick smoke test)
    --batch-size N embedding batch size (default 256)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow `python scripts/build_kb_index.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from src.config import (  # noqa: E402
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    SUPPORT_DATASET,
)
from src.preprocessing import (  # noqa: E402
    clean_for_embedding,
    dedupe_key,
    humanize_placeholders,
)
from src.rag import Embedder, QdrantRetriever, build_points  # noqa: E402


def load_knowledge_base(limit: int | None = None):
    """Load and clean the Bitext dataset into KB chunks.

    Three preprocessing decisions, all documented in src/preprocessing.py:

    * The *question* we embed has its ``{{Order Number}}``-style placeholders
      removed, so a template question embeds next to a real customer's phrasing.
    * The *answer* we store keeps its placeholders, converted to readable
      ``[Order Number]`` form, because they mark real slots the reply needs
      filled. The generation prompt tells the LLM to fill them from the
      customer's message or ask for the detail.

    Redundant questions are dropped via ``dedupe_key`` (see its docstring for
    the measured breakdown), keeping the first answer for each. This matters for
    retrieval quality, not tidiness: the first build of this index returned the
    same question twice as two separate "sources", wasting a top-k slot and the
    LLM's context window on two paraphrases of one answer.
    26,872 rows -> 23,802 distinct knowledge-base entries.
    """
    print(f"Loading {SUPPORT_DATASET} ...")
    df = load_dataset(SUPPORT_DATASET)["train"].to_pandas()
    print(f"  {len(df):,} raw rows")

    df = df[["instruction", "response", "intent", "category"]].copy()
    df["question"] = df["instruction"].map(clean_for_embedding)
    df["answer"] = df["response"].map(humanize_placeholders)

    df = df[(df["question"].str.len() > 0) & (df["answer"].str.len() > 0)]
    df["_dedupe_key"] = df["question"].map(dedupe_key)

    before = len(df)
    df = df.drop_duplicates(subset=["_dedupe_key"]).reset_index(drop=True)
    print(f"  dropped {before - len(df):,} redundant questions (kept first answer)")

    if limit:
        df = df.head(limit).copy()
        print(f"  limited to {len(df):,} chunks")

    print(f"  {len(df):,} knowledge-base chunks ready")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Qdrant knowledge base")
    parser.add_argument("--recreate", action="store_true",
                        help="drop and rebuild the collection")
    parser.add_argument("--limit", type=int, default=None,
                        help="index only the first N chunks")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="embedding / upsert batch size")
    args = parser.parse_args()

    if not QDRANT_URL:
        print(
            "ERROR: QDRANT_URL is not set.\n"
            "  1. Copy .env.example to .env\n"
            "  2. Create a free cluster at https://cloud.qdrant.io\n"
            "  3. Paste the cluster URL and API key into .env",
            file=sys.stderr,
        )
        return 1

    df = load_knowledge_base(limit=args.limit)

    print(f"\nLoading embedding model {EMBEDDING_MODEL} ...")
    embedder = Embedder()
    print(f"  dimension: {embedder.dim}")

    retriever = QdrantRetriever(embedder=embedder)

    existing = {c.name for c in retriever.client.get_collections().collections}
    if args.recreate or QDRANT_COLLECTION not in existing:
        action = "Recreating" if QDRANT_COLLECTION in existing else "Creating"
        print(f"\n{action} collection '{QDRANT_COLLECTION}' "
              f"(dim={embedder.dim}, distance=COSINE) ...")
        retriever.recreate_collection()
    else:
        print(f"\nCollection '{QDRANT_COLLECTION}' already exists with "
              f"{retriever.count():,} points.")
        print("Pass --recreate to rebuild it from scratch. Nothing to do.")
        return 0

    print(f"\nEmbedding {len(df):,} questions ...")
    t0 = time.time()
    vectors = embedder.encode(
        df["question"].tolist(),
        batch_size=args.batch_size,
        show_progress=True,
    )
    print(f"  embedded in {time.time() - t0:.1f}s  -> shape {vectors.shape}")

    print("\nUpserting into Qdrant ...")
    t0 = time.time()
    points = build_points(
        ids=list(range(len(df))),
        vectors=vectors,
        questions=df["question"].tolist(),
        answers=df["answer"].tolist(),
        intents=df["intent"].tolist(),
        categories=df["category"].tolist(),
    )
    retriever.upsert(points, batch_size=args.batch_size)
    print(f"  upserted in {time.time() - t0:.1f}s")

    total = retriever.count()
    print(f"\nCollection '{QDRANT_COLLECTION}' now holds {total:,} points.")
    if total != len(df):
        print(f"  WARNING: expected {len(df):,} points", file=sys.stderr)

    # Smoke-test retrieval so a broken index fails here rather than at serve time.
    print("\nSmoke-testing retrieval:")
    for query in [
        "where is my order?",
        "i want a refund",
        "how do i reset my password",
    ]:
        hits = retriever.search(query, top_k=2)
        print(f"\n  query: {query!r}")
        for hit in hits:
            print(f"    [{hit.score:.3f}] ({hit.intent}) {hit.question[:66]}")

    print("\nDone. Start the API with:  python scripts/run_api.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
