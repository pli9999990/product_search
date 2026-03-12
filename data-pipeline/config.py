import os
from dotenv import load_dotenv

load_dotenv()

# SentenceTransformer model – runs locally, no server required
# all-MiniLM-L6-v2 produces 384-dimensional L2-normalised vectors
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM   = int(os.getenv("EMBEDDING_DIM", "384"))

# Qdrant
QDRANT_HOST       = os.getenv("QDRANT_HOST",            "localhost")
QDRANT_PORT       = int(os.getenv("QDRANT_PORT",        "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "amazon_products")

# Dataset – local CSV file (relative to data-pipeline/ or absolute)
CSV_PATH = os.getenv("CSV_PATH", "../amazon-products.csv")

# Pipeline batch sizes
BATCH_SIZE        = int(os.getenv("BATCH_SIZE",        "64"))
UPSERT_BATCH_SIZE = int(os.getenv("UPSERT_BATCH_SIZE", "100"))
