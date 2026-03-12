"""
Main entry point – runs the full data engineering pipeline end-to-end:
  1. Load and prepare products from local amazon-products.csv
  2. Generate embeddings via Llama 3 70B HuggingFace Inference Endpoint
  3. Ingest products + vectors into Qdrant
"""

import argparse
from pathlib import Path

from load_dataset import load_and_prepare
from generate_embeddings import generate_embeddings
from ingest_to_qdrant import ingest


def main():
    parser = argparse.ArgumentParser(description="Amazon Semantic Search – Data Pipeline")
    parser.add_argument("--skip-load", action="store_true",
                        help="Skip CSV loading (use existing products.jsonl)")
    parser.add_argument("--skip-embed", action="store_true",
                        help="Skip embedding generation (use existing products_with_embeddings.jsonl)")
    args = parser.parse_args()

    products_path = "products.jsonl"
    embeddings_path = "products_with_embeddings.jsonl"

    # Step 1
    if not args.skip_load or not Path(products_path).exists():
        print("\n=== Step 1: Loading CSV dataset ===")
        load_and_prepare()
    else:
        print("\n=== Step 1: Skipped (using existing products.jsonl) ===")

    # Step 2
    if not args.skip_embed or not Path(embeddings_path).exists():
        print("\n=== Step 2: Generating embeddings ===")
        generate_embeddings(products_path)
    else:
        print("\n=== Step 2: Skipped (using existing products_with_embeddings.jsonl) ===")

    # Step 3
    print("\n=== Step 3: Ingesting to Qdrant ===")
    ingest(embeddings_path)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
