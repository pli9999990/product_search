"""
Ingest product embeddings into Qdrant vector database.

Collection schema:
  - vector field  : "embedding"  (float, cosine distance)
  - payload fields: asin, title, brand, description, features,
                    categories, root_category, rating, reviews_count,
                    final_price, availability, image_url, department

Qdrant is started via docker-compose (see repo root).
"""

import json
import uuid
from pathlib import Path
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    PayloadSchemaType, HnswConfigDiff,
)
from config import (
    QDRANT_HOST, QDRANT_PORT, QDRANT_COLLECTION,
    EMBEDDING_DIM, UPSERT_BATCH_SIZE,
)


def get_client() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def create_collection(client: QdrantClient, dim: int) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION in existing:
        print(f"  Collection '{QDRANT_COLLECTION}' already exists – skipping creation.")
        return

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(
            size=dim,
            distance=Distance.COSINE,
        ),
        hnsw_config=HnswConfigDiff(
            m=16,
            ef_construct=200,
            full_scan_threshold=10_000,
        ),
    )

    # Create payload indices for fast filtering
    for field, schema in [
        ("root_category", PayloadSchemaType.KEYWORD),
        ("department",    PayloadSchemaType.KEYWORD),
        ("rating",        PayloadSchemaType.FLOAT),
        ("reviews_count", PayloadSchemaType.INTEGER),
    ]:
        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name=field,
            field_schema=schema,
        )

    print(f"  Created collection '{QDRANT_COLLECTION}' with dim={dim}")


def ingest(embeddings_path: str = "products_with_embeddings.jsonl") -> None:
    records = [
        json.loads(line)
        for line in Path(embeddings_path).read_text().splitlines()
        if line
    ]
    print(f"Ingesting {len(records):,} records into Qdrant ...")

    # Detect actual dimension from first record
    dim = len(records[0]["embedding"])
    print(f"  Detected embedding dim: {dim}")

    client = get_client()
    create_collection(client, dim)

    total_upserted = 0
    for i in tqdm(range(0, len(records), UPSERT_BATCH_SIZE), desc="Upserting"):
        batch = records[i : i + UPSERT_BATCH_SIZE]
        points = []
        for rec in batch:
            vector = rec.pop("embedding")

            # Normalise list fields to joined strings for Qdrant keyword payload
            features = rec.get("features", [])
            features_str = " ".join(features)[:500] if isinstance(features, list) else str(features)[:500]

            categories = rec.get("categories", [])
            categories_str = " > ".join(categories) if isinstance(categories, list) else str(categories)

            point = PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, rec.get("asin", str(i)))),
                vector=vector,
                payload={
                    "asin":          rec.get("asin", ""),
                    "title":         rec.get("title", ""),
                    "brand":         rec.get("brand", ""),
                    "description":   rec.get("description", "")[:1000],
                    "features":      features_str,
                    "categories":    categories_str,
                    "root_category": rec.get("root_category", ""),
                    "rating":        float(rec.get("rating", 0.0)),
                    "reviews_count": int(rec.get("reviews_count", 0)),
                    "final_price":   rec.get("final_price", "N/A"),
                    "availability":  rec.get("availability", ""),
                    "image_url":     rec.get("image_url", ""),
                    "department":    rec.get("department", ""),
                },
            )
            points.append(point)

        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        total_upserted += len(points)

    info = client.get_collection(QDRANT_COLLECTION)
    print(f"  Upserted {total_upserted:,} points.")
    vectors_count = info.vectors_count or info.points_count or total_upserted
    print(f"  Collection vectors count: {vectors_count:,}")


if __name__ == "__main__":
    ingest()
