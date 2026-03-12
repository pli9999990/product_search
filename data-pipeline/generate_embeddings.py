"""
Generate embeddings using SentenceTransformer('all-MiniLM-L6-v2').

No server required – the model runs directly in-process on CPU.
Model is downloaded automatically on first run (~90 MB).

Embedding dimension: 384
Vectors are L2-normalised, enabling cosine similarity via dot product.
"""

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, BATCH_SIZE


def build_embedding_text(record: dict) -> str:
    """
    Concatenate the most semantically meaningful CSV fields.

    Field priority:
      title       – primary search surface (always included)
      brand       – brand name aids brand-based queries
      features    – bullet points capture key product attributes
      description – longer contextual detail
      categories  – grounds the product in its taxonomy
      top_review  – captures real-world usage language from customers
    """
    parts = []
    if record.get("title"):
        parts.append(record["title"])
    if record.get("brand"):
        parts.append(record["brand"])

    features = record.get("features", [])
    if isinstance(features, list) and features:
        parts.append(" ".join(features)[:500])
    elif isinstance(features, str) and features:
        parts.append(features[:500])

    if record.get("description"):
        parts.append(record["description"][:400])

    categories = record.get("categories", [])
    if isinstance(categories, list) and categories:
        parts.append(" > ".join(categories))
    elif isinstance(categories, str) and categories:
        parts.append(categories)

    if record.get("top_review"):
        parts.append(record["top_review"][:300])

    return " | ".join(parts)


def generate_embeddings(products_path: str = "products.jsonl") -> str:
    records = [json.loads(l) for l in Path(products_path).read_text().splitlines() if l]
    print(f"Generating embeddings for {len(records):,} products ...")
    print(f"  Model      : {EMBEDDING_MODEL}")
    print(f"  Batch size : {BATCH_SIZE}")

    encoder = SentenceTransformer(EMBEDDING_MODEL)

    out_path = Path("products_with_embeddings.jsonl")
    with out_path.open("w") as fout:
        for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Embedding"):
            batch = records[i: i + BATCH_SIZE]
            texts = [build_embedding_text(r) for r in batch]
            vecs = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            for rec, vec in zip(batch, vecs):
                rec["embedding"] = vec.tolist()
                fout.write(json.dumps(rec) + "\n")

    print(f"  Saved to {out_path}")
    return str(out_path)


if __name__ == "__main__":
    generate_embeddings()
