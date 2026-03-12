"""
Load and prepare product data from the local amazon-products.csv file.

CSV columns used:
  - asin            : unique product identifier
  - title           : product title              [EMBEDDED]
  - brand           : brand name                 [EMBEDDED]
  - description     : product description        [EMBEDDED]
  - features        : JSON array of feature strings [EMBEDDED]
  - categories      : JSON array of category path   [EMBEDDED]
  - top_review      : most helpful review text    [EMBEDDED]
  - rating          : average star rating (float)
  - reviews_count   : number of reviews (int)
  - final_price     : sale price string
  - availability    : stock status
  - image_url       : primary product image URL
  - department      : product department/gender
"""

import csv
import json
from pathlib import Path
import pandas as pd
from config import CSV_PATH


# csv module default limit is 131072; products CSV has very long fields
csv.field_size_limit(10_000_000)


def _parse_json_list(value: str) -> list[str]:
    """Parse a JSON array string into a list of strings, returning [] on failure."""
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def _clean_price(value: str) -> str:
    """Strip extra surrounding quotes from price strings like '"57.79"'."""
    return value.strip().strip('"') if value else "N/A"


def load_and_prepare() -> list[dict]:
    path = Path(CSV_PATH)
    print(f"Loading products from {path.resolve()} ...")

    records = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            asin = row.get("asin", "").strip()
            title = row.get("title", "").strip()
            if not asin or not title:
                continue

            features_raw = row.get("features", "")
            categories_raw = row.get("categories", "")
            features_list = _parse_json_list(features_raw)
            categories_list = _parse_json_list(categories_raw)

            records.append({
                "asin":           asin,
                "title":          title,
                "brand":          row.get("brand", "").strip(),
                "description":    row.get("description", "").strip(),
                "features":       features_list,
                "categories":     categories_list,
                "top_review":     row.get("top_review", "").strip(),
                "rating":         _safe_float(row.get("rating", "")),
                "reviews_count":  _safe_int(row.get("reviews_count", "")),
                "final_price":    _clean_price(row.get("final_price", "")),
                "availability":   row.get("availability", "").strip(),
                "image_url":      row.get("image_url", "").strip(),
                "department":     row.get("department", "").strip(),
                # Root category = first element of categories array (e.g. "Clothing, Shoes & Jewelry")
                "root_category":  categories_list[0] if categories_list else "",
            })

    print(f"  Loaded {len(records):,} valid products")

    out_path = Path("products.jsonl")
    with out_path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"  Saved to {out_path}")
    return records


def _safe_float(value: str) -> float:
    try:
        return float(value.strip())
    except (ValueError, AttributeError):
        return 0.0


def _safe_int(value: str) -> int:
    try:
        return int(float(value.strip()))
    except (ValueError, AttributeError):
        return 0


if __name__ == "__main__":
    load_and_prepare()
