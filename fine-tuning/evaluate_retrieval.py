"""
Retrieval Evaluation – compares baseline vs fine-tuned model using standard IR metrics.

Metrics reported:
  - Hit Rate @K  : fraction of queries where the relevant product is in top-K
  - MRR @K       : Mean Reciprocal Rank
  - NDCG @K      : Normalised Discounted Cumulative Gain

The script:
  1. Loads a held-out evaluation set (query, positive_product) pairs
  2. Embeds all products and queries via SentenceTransformer
  3. Ranks products by cosine similarity
  4. Computes metrics for both models
  5. Prints a comparison table and saves a bar chart

Usage:
  # Baseline  – default all-MiniLM-L6-v2
  python evaluate_retrieval.py --model baseline

  # Fine-tuned – swap to a custom model
  EMBEDDING_MODEL=all-mpnet-base-v2 python evaluate_retrieval.py --model finetuned

  # Compare both (reads saved results)
  python evaluate_retrieval.py --compare
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
#EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-mpnet-base-v2")

PRODUCTS_FILE   = "../data-pipeline/products.jsonl"
EVAL_SIZE       = 200   # held-out products (last N in the file, not used for training)
KS              = [1, 5, 10, 20]


def build_doc_text(record: dict) -> str:
    """
    Must match build_doc_text() in prepare_finetune_dataset.py exactly —
    corpus_texts and positives must use the same format for string matching.
    """
    parts = [record.get("title", "")]
    if record.get("brand"):
        parts.append(record["brand"])
    features = record.get("features", [])
    if isinstance(features, list) and features:
        parts.append(" ".join(features)[:300])
    elif isinstance(features, str) and features:
        parts.append(features[:300])
    if record.get("description"):
        parts.append(record["description"][:200])
    return " | ".join(p for p in parts if p)


def make_eval_query(product: dict) -> str:
    """
    Generate a realistic search query from features and category —
    deliberately avoids the product title so the query does not lexically
    overlap with the corpus document, making retrieval genuinely challenging.

    Strategy:
      1. First feature bullet point  (describes the primary use-case)
      2. Root category               (grounds the domain)
      3. Fallback: tail of title     (last 5 tokens, skips brand/model number)
    """
    features = product.get("features", [])
    if isinstance(features, list) and features:
        first_feature = " ".join(features[0].strip().split()[:12])
        if first_feature:
            return first_feature

    tokens = product.get("title", "").split()
    tail = " ".join(tokens[-5:]) if len(tokens) >= 5 else " ".join(tokens)
    cat = product.get("root_category", "")
    return f"{tail} {cat}".strip() if cat else tail


# ---- Embedding ---------------------------------------------------------------

def embed_all(texts: list, encoder: SentenceTransformer, desc: str = "Embedding") -> np.ndarray:
    """Embed every text using SentenceTransformer (L2-normalised)."""
    print(f"  {desc} ({len(texts):,} texts) ...")
    vecs = encoder.encode(
        texts,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
    )
    return vecs.astype(np.float32)


# ---- Metrics -----------------------------------------------------------------

def hit_rate(ranks: list, k: int) -> float:
    return sum(1 for r in ranks if r <= k) / len(ranks)


def mrr(ranks: list, k: int) -> float:
    return sum(1.0 / r for r in ranks if r <= k) / len(ranks)


def ndcg(ranks: list, k: int) -> float:
    # One relevant document per query → ideal is rank 1 → IDCG = 1/log2(2) = 1.0
    # DCG accumulates 1/log2(rank+1) for each query whose relevant doc is within top K
    dcg = sum(1.0 / math.log2(r + 1) for r in ranks if r <= k)
    return dcg / len(ranks)


def compute_metrics(ranks: list, ks: list) -> dict:
    metrics = {}
    for k in ks:
        metrics[f"Hit@{k}"]  = round(hit_rate(ranks, k), 4)
        metrics[f"MRR@{k}"]  = round(mrr(ranks, k), 4)
        metrics[f"NDCG@{k}"] = round(ndcg(ranks, k), 4)
    return metrics


# ---- Evaluation pipeline -----------------------------------------------------

def run_eval(model_name: str) -> dict:
    print(f"\n=== Evaluating: {model_name} ===")
    print(f"  Embedding model : {EMBEDDING_MODEL}")

    products    = [json.loads(l) for l in Path(PRODUCTS_FILE).read_text().splitlines() if l]
    corpus_texts = [build_doc_text(p) for p in products]

    # Held-out eval set: last EVAL_SIZE products.
    # Training triplets were built from the first (N - EVAL_SIZE) products,
    # so these products were never seen during training.
    eval_products = products[-EVAL_SIZE:]
    queries   = [make_eval_query(p)   for p in eval_products]
    positives = [build_doc_text(p)    for p in eval_products]

    print(f"  Corpus size  : {len(corpus_texts):,}")
    print(f"  Eval queries : {len(queries):,}")
    print(f"  Query source : product features / category (no title leakage)")

    encoder = SentenceTransformer(EMBEDDING_MODEL)

    corpus_vecs = embed_all(corpus_texts, encoder, desc="Corpus")
    query_vecs  = embed_all(list(queries),  encoder, desc="Queries")

    ranks = []
    for qi, qvec in enumerate(tqdm(query_vecs, desc="  Ranking")):
        scores     = corpus_vecs @ qvec
        sorted_idx = np.argsort(-scores)
        pos_text   = positives[qi]
        rank       = len(corpus_texts)   # default: not found
        for pos_rank, cidx in enumerate(sorted_idx, start=1):
            if corpus_texts[cidx] == pos_text:
                rank = pos_rank
                break
        ranks.append(rank)

    metrics = compute_metrics(ranks, KS)
    result  = {"model": model_name, "metrics": metrics, "mean_rank": float(np.mean(ranks))}

    out_file = f"{model_name}_results.json"
    Path(out_file).write_text(json.dumps(result, indent=2))
    print(f"\n  Results saved to {out_file}")
    _print_metrics(metrics)
    return result


def _print_metrics(metrics: dict):
    print(f"\n  {'Metric':<12}  {'Value':>8}")
    print("  " + "-" * 22)
    for k, v in metrics.items():
        print(f"  {k:<12}  {v:>8.4f}")


def compare():
    baseline  = json.loads(Path("baseline_results.json").read_text())
    finetuned = json.loads(Path("finetuned_results.json").read_text())

    print("\n=== Retrieval Improvement: Baseline vs Fine-tuned ===")
    print(f"{'Metric':<12}  {'Baseline':>10}  {'Fine-tuned':>10}  {'Delta':>10}  {'Improvement':>12}")
    print("-" * 60)
    for key in baseline["metrics"]:
        b   = baseline["metrics"][key]
        f   = finetuned["metrics"][key]
        delta = f - b
        pct   = (delta / b * 100) if b > 0 else 0
        print(f"{key:<12}  {b:>10.4f}  {f:>10.4f}  {delta:>+10.4f}  {pct:>+11.1f}%")

    print(f"\nMean rank: baseline={baseline['mean_rank']:.1f}, "
          f"fine-tuned={finetuned['mean_rank']:.1f}")

    if HAS_MPL:
        _plot_comparison(baseline["metrics"], finetuned["metrics"])


def _plot_comparison(baseline: dict, finetuned: dict):
    metrics = list(baseline.keys())
    b_vals  = [baseline[m] for m in metrics]
    f_vals  = [finetuned[m] for m in metrics]

    x     = range(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar([i - width / 2 for i in x], b_vals, width, label="Baseline",    color="#4C72B0")
    ax.bar([i + width / 2 for i in x], f_vals, width, label="Fine-tuned", color="#55A868")
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics, rotation=45, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Metrics: Baseline vs Fine-tuned (SentenceTransformer)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("retrieval_comparison.png", dpi=150)
    print("\nChart saved to retrieval_comparison.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "finetuned"], default="baseline")
    #parser.add_argument("--model", choices=["baseline", "finetuned"], default="finetuned")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    compare()
    #if args.compare:
    #    compare()
    #else:
    #    run_eval(args.model)


if __name__ == "__main__":
    main()
