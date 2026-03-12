"""
Prepare a retrieval fine-tuning dataset for Llama 3 using:
  - Amazon product metadata  (corpus)
  - Synthetic (query, relevant_product) pairs generated from product titles

Fine-tuning approach: Supervised fine-tuning (SFT) with LoRA using
TRL's SFTTrainer on the task of predicting whether a query matches
a product.  This improves the embedding model's retrieval relevance.

Alternatively, a contrastive / bi-encoder approach (e.g. MNRL loss) could
be used via sentence-transformers, which is the preferred production path.
Both approaches are shown here.

Output files:
  train.jsonl  – (query, pos_doc, neg_doc) triples for contrastive training
  sft_train.jsonl  – prompt-completion pairs for SFT / LoRA
"""

import json
import random
from pathlib import Path
import pandas as pd
from tqdm import tqdm

PRODUCTS_FILE = "../data-pipeline/products.jsonl"
OUTPUT_TRIPLETS = "train_triplets.jsonl"
OUTPUT_SFT = "sft_train.jsonl"
TRAIN_SIZE = 2000
NEG_PER_POS = 3
SEED = 42

random.seed(SEED)


def load_products(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l]


def make_query_from_title(title: str) -> str:
    """
    Simple heuristic: generate a plausible search query from a product title
    by removing brand tokens and trimming to core noun phrase.
    In production, use Llama 3 70B to generate diverse queries.
    """
    tokens = title.split()
    # Drop first token if it looks like a brand (all caps / short)
    if tokens and (tokens[0].isupper() or len(tokens[0]) <= 3):
        tokens = tokens[1:]
    # Take first 6 tokens as the query
    return " ".join(tokens[:6]).strip()


def build_doc_text(record: dict) -> str:
    parts = [record.get("title", "")]
    if record.get("brand"):
        parts.append(record["brand"])
    # features is a list in the CSV-derived records
    features = record.get("features", [])
    if isinstance(features, list) and features:
        parts.append(" ".join(features)[:300])
    elif isinstance(features, str) and features:
        parts.append(features[:300])
    if record.get("description"):
        parts.append(record["description"][:200])
    return " | ".join(p for p in parts if p)


def create_triplets(products: list[dict]) -> list[dict]:
    """Create (query, positive, negative) triplets."""
    by_category: dict[str, list[dict]] = {}
    for p in products:
        # Use root_category (first element of categories array) for grouping
        cat = p.get("root_category") or "general"
        by_category.setdefault(cat, []).append(p)

    triplets = []
    candidates = [p for p in products if p.get("title")]
    random.shuffle(candidates)
    for pos in tqdm(candidates[:TRAIN_SIZE], desc="Building triplets"):
        query = make_query_from_title(pos["title"])
        if not query:
            continue
        pos_doc = build_doc_text(pos)

        # Hard negatives: same root category, different product
        cat = pos.get("root_category") or "general"
        same_cat = [p for p in by_category.get(cat, []) if p is not pos]
        negs = random.sample(same_cat, min(NEG_PER_POS, len(same_cat)))
        if len(negs) < NEG_PER_POS:
            other = [p for p in products if p is not pos and p not in negs]
            negs += random.sample(other, min(NEG_PER_POS - len(negs), len(other)))

        for neg in negs:
            triplets.append({
                "query":    query,
                "positive": pos_doc,
                "negative": build_doc_text(neg),
            })

    random.shuffle(triplets)
    return triplets


def create_sft_pairs(triplets: list[dict]) -> list[dict]:
    """
    Convert triplets to prompt-completion SFT format.
    The model learns to output 'yes' for (query, positive) and
    'no' for (query, negative).  Fine-tuning this improves its
    semantic alignment between queries and product descriptions.
    """
    pairs = []
    for t in triplets:
        # Positive pair
        pairs.append({
            "prompt": (
                f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                f"Does this product match the search query?\n"
                f"Query: {t['query']}\n"
                f"Product: {t['positive']}\n"
                f"Answer with 'yes' or 'no'."
                f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ),
            "completion": "yes<|eot_id|>",
        })
        # Negative pair
        pairs.append({
            "prompt": (
                f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                f"Does this product match the search query?\n"
                f"Query: {t['query']}\n"
                f"Product: {t['negative']}\n"
                f"Answer with 'yes' or 'no'."
                f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ),
            "completion": "no<|eot_id|>",
        })
    return pairs


def main():
    print("Loading products ...")
    products = load_products(PRODUCTS_FILE)
    print(f"  Loaded {len(products):,} products")

    print("Building triplets ...")
    triplets = create_triplets(products)
    Path(OUTPUT_TRIPLETS).write_text("\n".join(json.dumps(t) for t in triplets))
    print(f"  Saved {len(triplets):,} triplets to {OUTPUT_TRIPLETS}")

    print("Building SFT pairs ...")
    sft = create_sft_pairs(triplets)
    Path(OUTPUT_SFT).write_text("\n".join(json.dumps(s) for s in sft))
    print(f"  Saved {len(sft):,} SFT pairs to {OUTPUT_SFT}")


if __name__ == "__main__":
    main()
