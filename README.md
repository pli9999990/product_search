# Amazon Semantic Search

End-to-end semantic product search using **SentenceTransformer (`all-MiniLM-L6-v2`)** + Qdrant vector DB + Spring Boot API (Java 8) + Ollama LLM answer synthesis.

In this Assignment, all development and testing is performed on only on local Mac. 
There is no deployment to Cloud (E.g. Amazon an ECS Fargate cluster )
Services are simulated on localhost on a MaC are running using Docker Compose with docker image which contains  QDrant Db and embedding API service to create text embedding on products. 

For semantic search on product,  text Embedding is created to store text embedding in Vector DB (QDrant DB)
In RAG architectura, to answer question from user query on products, to synthesize the answer from top K fetch results from Vector DB,  llama3:70b / deepseek  LLM model was used. 


---

## Architecture

```
amazon-products.csv  (local file, 1000 products)
        │
        ▼
  Data Pipeline (Python)
  ┌─────────────────────────────────────────────────────┐
  │  1. Load & parse amazon-products.csv                │
  │  2. Embed text via SentenceTransformer              │
  │     (all-MiniLM-L6-v2, 384-dim, runs on CPU)       │
  │  3. Ingest vectors + metadata into Qdrant           │
  └─────────────────────────────────────────────────────┘
        │
        ▼
  Qdrant Vector DB  (Docker, REST :6333)
        │
        ▼
  Embedding Service (Python Flask, :5001)
  ┌─────────────────────────────────────────────────────┐
  │  POST /embed  ← { "text": "..." }                   │
  │  Returns: { "embedding": [float x 384] }            │
  │  GET  /health                                       │
  │  GET  /docs   → Swagger UI                          │
  └─────────────────────────────────────────────────────┘
        │
        ▼
  Search Engine (Spring Boot 2.7 / Java 8)          Ollama (local Mac, :11434)
  ┌──────────────────────────────────────────┐       ┌──────────────────────────┐
  │  POST /api/search                        │       │  llama3:70b / deepseek   │
  │    1. Embed query via embedding-service  │       │  POST /api/generate      │
  │    2. Vector search in Qdrant (cosine)   │       └──────────┬───────────────┘
  │    3. Return top-K results               │                  │
  │                                          │                  │
  │  POST /api/answer_from_query             │──────────────────┘
  │    1. Embed query via embedding-service  │  synthesise answer
  │    2. Vector search in Qdrant (cosine)   │  from top-K context
  │    3. Build grounded prompt              │
  │    4. Call Ollama → natural-language     │
  │       answer + top-K references         │
  │                                          │
  │  GET  /docs  → Swagger UI               │
  └──────────────────────────────────────────┘

  Fine-tuning (Bonus)
  ┌─────────────────────────────────────────────────────┐
  │  Swap EMBEDDING_MODEL env var for a different       │
  │  SentenceTransformer model (e.g. all-mpnet-base-v2) │
  │  Cloud LoRA fine-tuning via fine_tune_lora.py       │
  │  Evaluate with Hit@K, MRR@K, NDCG@K                │
  └─────────────────────────────────────────────────────┘
```

---

## Dataset

The pipeline reads directly from **`amazon-products.csv`** in the project root (1,000 products).

### CSV columns used

| Column          | Role                                | Used for embedding |
|-----------------|-------------------------------------|-------------------|
| `asin`          | Product ID                          |                   |
| `title`         | Product name                        | yes (primary)     |
| `brand`         | Brand name                          | yes               |
| `description`   | Long description                    | yes               |
| `features`      | JSON array of bullet-point features | yes               |
| `categories`    | JSON array of category path         | yes               |
| `top_review`    | Most helpful customer review        | yes               |
| `rating`        | Average star rating (float)         |                   |
| `reviews_count` | Number of reviews (int)             |                   |
| `final_price`   | Sale price string                   |                   |
| `availability`  | Stock status                        |                   |
| `image_url`     | Primary product image URL           |                   |
| `department`    | Product department/gender           |                   |

### Embedding text construction

```
title | brand | features (joined) | description | categories (joined with >) | top_review
```

---

## Prerequisites

| Tool   | Version | Install |
|--------|---------|---------|
| Java   | 1.8.0+  | (already installed) |
| Maven  | 3.6+    | `brew install maven` |
| Python | 3.11+   | `brew install python` |
| Docker | any     | Docker Desktop |
| Ollama | latest  | `brew install ollama` — required only for `POST /api/answer_from_query` |

> `all-MiniLM-L6-v2` runs on CPU and downloads automatically (~90 MB). No GPU needed.

### Ollama setup (for answer synthesis only)

```bash
ollama serve                        # keep running in a terminal tab
#ollama pull llama3:70b              # ~40 GB; or use a smaller model:
ollama pull deepseek-r1:8b       # ~5 GB alternative
```

Set the model in `application.yml` or via env var:
```bash
OLLAMA_MODEL=deepseek-r1:8b mvn spring-boot:run
```

---

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
# Defaults work out of the box – no changes needed
```

### 2. Start Qdrant + embedding service

```bash
docker compose up qdrant embedding-service -d
```

### 3. Run the data pipeline

```bash
cd data-pipeline
pip install -r requirements.txt
python pipeline.py
```

The pipeline will:
- Parse `amazon-products.csv` — no internet download required
- Embed each product with `all-MiniLM-L6-v2` locally (~30 seconds on CPU)
- Ingest 1,000 products + vectors into the `amazon_products` Qdrant collection

Skip steps you've already run:

```bash
python pipeline.py --skip-load    # skip CSV parsing, reuse products.jsonl
python pipeline.py --skip-embed   # skip embedding, reuse products_with_embeddings.jsonl
```

### 4. Start the Search API

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 1.8)
cd search-engine
mvn spring-boot:run
```

Or with Docker Compose (all services):

```bash
docker compose up --build
```

### 5. Open Swagger UI

| Service | URL |
|---------|-----|
| Search Engine API docs | `http://localhost:8080/docs` |
| Embedding Service API docs | `http://localhost:5001/docs` |
| Qdrant Dashboard | `http://localhost:6333/dashboard` |

---

## API Reference — Search Engine

### `POST /api/search`

Vector search — returns top-K products ranked by cosine similarity.

**Request:**

| Field            | Type   | Required | Default | Description |
|------------------|--------|----------|---------|-------------|
| `query`          | string | yes      |         | Natural-language search query |
| `topK`           | int    | no       | 10      | Number of results (max 100) |
| `minScore`       | double | no       | 0.0     | Minimum cosine similarity threshold |
| `categoryFilter` | string | no       |         | Filter by `root_category`, e.g. `"Clothing, Shoes & Jewelry"` |

**Example:**

```bash
curl -X POST http://localhost:8080/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "running shoes for men", "topK": 5}'
```

**Response:**

```json
{
  "query": "running shoes for men",
  "totalResults": 5,
  "latencyMs": 45,
  "results": [
    {
      "asin": "B09NQJFRW6",
      "title": "Saucony Men's Kinvara 13 Running Shoe",
      "brand": "Saucony",
      "rating": 4.6,
      "reviewsCount": 702,
      "finalPrice": "57.79",
      "availability": "In Stock",
      "rootCategory": "Clothing, Shoes & Jewelry",
      "department": "mens",
      "relevanceScore": 0.9312
    }
  ]
}
```

---

### `POST /api/answer_from_query`

Retrieves top-K products from Qdrant then asks Ollama (Llama 3 70B or configured model) to synthesise a natural-language answer grounded in those results. Each product is cited by reference number in the answer.

**Request:** same fields as `POST /api/search`

**Example:**

```bash
curl -X POST http://localhost:8080/api/answer_from_query \
  -H 'Content-Type: application/json' \
  -d '{"query": "best running shoes for flat feet", "topK": 5}'
```

**Response:**

```json
{
  "query": "best running shoes for flat feet",
  "answer": "Based on the search results, I recommend [1] Saucony Men's Kinvara 13 Running Shoe — it offers excellent arch support suitable for flat feet and is highly rated at 4.6/5. [2] New Balance Fresh Foam 860v13 is another strong option with motion-control features specifically designed for overpronation common with flat feet...",
  "references": [
    {
      "asin": "B09NQJFRW6",
      "title": "Saucony Men's Kinvara 13 Running Shoe",
      "brand": "Saucony",
      "rating": 4.6,
      "reviewsCount": 702,
      "finalPrice": "57.79",
      "availability": "In Stock",
      "relevanceScore": 0.9312
    }
  ],
  "totalReferences": 5,
  "latencyMs": 18400
}
```

> **Note:** Latency depends on the Ollama model. Llama 3 70B on Mac CPU typically takes 30–120 seconds. Use a smaller model like `deepseek-r1:8b` for faster responses.

---

### `GET /api/ping`

Health check — returns `"pong"`.

### `GET /actuator/health`

Spring Boot Actuator health details.

---

## API Reference — Embedding Service

### `POST /embed`

```bash
curl -X POST http://localhost:5001/embed \
  -H 'Content-Type: application/json' \
  -d '{"text": "running shoes for men"}'
```

Returns `{ "embedding": [float x 384] }`.

### `GET /health`

Returns `ok`.

---

## Bonus: Fine-tuning & Evaluation  (Completed)
### finetune the model to improve the relevancy of retrieval and show the improvement in relevancy using a metric


### Approach A – SentenceTransformer contrastive fine-tuning (implemented, GPU)

Fine-tunes `all-MiniLM-L6-v2` directly for product retrieval using **MultipleNegativesRankingLoss** (contrastive learning). This is the recommended approach — it trains the actual embedding model used in the pipeline, so improvements show up immediately in retrieval metrics.

**How it works:**
- Takes `(query, positive_product)` pairs from `train_triplets.jsonl`
- Treats all other positives in the same batch as in-batch negatives
- Optimises cosine similarity: pulls relevant query-document pairs together, pushes irrelevant pairs apart
- Trains only the embedding model — no LLM, no GPU required (GPU makes it faster)

```bash
# 1. Prepare training triplets (if not already done)
cd fine-tuning
pip install -r requirements.txt
python prepare_finetune_dataset.py   # → train_triplets.jsonl

# 2. Fine-tune all-MiniLM-L6-v2
python finetune_embeddings.py        # → ./minilm-finetuned/

# 3. Evaluate improvement
python evaluate_retrieval.py --model baseline
EMBEDDING_MODEL=./minilm-finetuned python evaluate_retrieval.py --model finetuned
python evaluate_retrieval.py --compare
```

**Key parameters in `finetune_embeddings.py`:**

| Parameter | Default | Notes |
|-----------|---------|-------|
| `BATCH_SIZE` | 64 | Larger = harder in-batch negatives = better quality |
| `EPOCHS` | 5 | More risks overfitting on small datasets |
| `scale` | 20.0 | Temperature for MNR softmax |

**Expected training time:**
- GPU (T4 GPU): for 1,000 products

### Fine Tune model: minilm-finetuned that is fine-tuned text emedding based on all-MiniLM-L6-v2 
{
  "model": "./minilm-finetuned",
  "metrics": {
    "Hit@1": 0.73,
    "MRR@1": 0.73,
    "NDCG@1": 0.73,
    "Hit@5": 0.855,
    "MRR@5": 0.7744,
    "NDCG@5": 0.7944,
    "Hit@10": 0.9,
    "MRR@10": 0.7806,
    "NDCG@10": 0.8092,
    "Hit@20": 0.925,
    "MRR@20": 0.7821,
    "NDCG@20": 0.8152
  },
  "mean_rank": 9.545
}


### Baseline model all-MiniLM-L6-v2"
{
  "model": "baseline",
  "metrics": {
    "Hit@1": 0.705,
    "MRR@1": 0.705,
    "NDCG@1": 0.705,
    "Hit@5": 0.82,
    "MRR@5": 0.7476,
    "NDCG@5": 0.7657,
    "Hit@10": 0.88,
    "MRR@10": 0.7559,
    "NDCG@10": 0.7854,
    "Hit@20": 0.93,
    "MRR@20": 0.7594,
    "NDCG@20": 0.798
  },
  "mean_rank": 8.53
}
### Results: Finetune Model has improvement over the baseline model=all-MiniLM-L6-v2 (in term of HIts, MRR and NDCG relevancy Metrics. 
### Please refer to Fine_TuneBaseSentenceTransformerEmbeddingModel.ipynb in fine-tuning directory

---

### Approach B – Cloud LoRA fine-tuning of Llama 3 (TBD)

> **Status:** Sample reference code written in `fine_tune_lora.py`. Not yet tested or executed.
> Requires a cloud GPU instance (A100/H100, 40–80 GB VRAM) and HuggingFace API token with access to gated Llama 3 models.

This approach fine-tunes the **Llama 3 LLM** (not the embedding model) to act as a relevance judge (`yes`/`no`) using QLoRA (4-bit quantisation + LoRA adapters). The fine-tuned LLM would be used for **re-ranking** retrieved candidates, not for embedding generation.

**What it fine-tunes:**
- `meta-llama/Meta-Llama-3-8B-Instruct` or `Meta-Llama-3-70B-Instruct`
- Task: given `(query, product_description)`, output `yes` (relevant) or `no` (not relevant)
- Training data: `sft_train.jsonl` produced by `prepare_finetune_dataset.py`

**GPU requirements:**

| Model | Minimum VRAM | Recommended instance |
|-------|-------------|---------------------|
| Llama 3 8B (4-bit QLoRA) | 16 GB | A10G / RTX 3090 |
| Llama 3 70B (4-bit QLoRA) | 48 GB | A100 80GB / H100 |

**Steps (when GPU instance is available):**

```bash
# 1. Prepare training data (runs on Mac)
cd fine-tuning
pip install -r requirements.txt
python prepare_finetune_dataset.py   # → train_triplets.jsonl, sft_train.jsonl

# 2. Copy data to cloud GPU instance
scp -r fine-tuning/ user@gpu-host:~/

# 3. Run on GPU instance
HF_API_TOKEN=hf_xxx \
MODEL_NAME=meta-llama/Meta-Llama-3-8B-Instruct \
python fine_tune_lora.py             # trains LoRA adapters, saves to ./lora-adapters/

# 4. Merge adapters and export
python fine_tune_lora.py --merge     # outputs merged model + GGUF conversion instructions

# 5. Load in Ollama for re-ranking
ollama create product-reranker -f Modelfile
```

**Evaluation metrics (TBD — pending GPU execution)**

## Project Structure

```
xm_project/
├── amazon-products.csv                  # source dataset (1,000 products)
├── docker-compose.yml
├── .env.example
├── data-pipeline/
│   ├── requirements.txt
│   ├── config.py                        # SentenceTransformer + Qdrant config
│   ├── load_dataset.py                  # parse amazon-products.csv → products.jsonl
│   ├── generate_embeddings.py           # all-MiniLM-L6-v2 → 384-dim vectors
│   ├── ingest_to_qdrant.py              # vectors + metadata → Qdrant REST API
│   └── pipeline.py                      # orchestrates all three steps
├── embedding-service/                   # Python Flask microservice
│   ├── app.py                           # POST /embed, GET /health, GET /docs
│   ├── requirements.txt
│   └── Dockerfile
├── search-engine/                       # Spring Boot 2.7 / Java 8
│   ├── Dockerfile
│   ├── pom.xml
│   └── src/main/
│       ├── java/com/xm/search/
│       │   ├── SearchApplication.java
│       │   ├── config/
│       │   │   ├── AppConfig.java       # RestTemplate beans (embedding, Ollama, Qdrant)
│       │   │   └── OpenApiConfig.java   # Swagger UI metadata
│       │   ├── controller/
│       │   │   ├── SearchController.java         # POST /api/search, /api/answer_from_query
│       │   │   └── GlobalExceptionHandler.java
│       │   ├── service/
│       │   │   ├── EmbeddingService.java          # calls embedding-service /embed
│       │   │   ├── SearchService.java             # calls Qdrant REST API
│       │   │   ├── OllamaService.java             # calls Ollama /api/generate
│       │   │   └── AnswerService.java             # orchestrates search → prompt → answer
│       │   └── model/
│       │       ├── SearchRequest.java
│       │       ├── SearchResult.java
│       │       ├── SearchResponse.java
│       │       ├── AnswerResponse.java
│       │       └── ErrorResponse.java
│       └── resources/application.yml
└── fine-tuning/
    ├── requirements.txt
    ├── prepare_finetune_dataset.py       # build (query, pos, neg) triplets → train_triplets.jsonl, sft_train.jsonl
    ├── finetune_embeddings.py            # [Approach A] contrastive fine-tune all-MiniLM-L6-v2 (MNR loss)
    ├── fine_tune_lora.py                 # [Approach B, TBD] cloud QLoRA SFT on Llama 3 + GGUF export
    └── evaluate_retrieval.py            # Hit@K, MRR@K, NDCG@K comparison (baseline vs fine-tuned)
```

### Output and Screenshots 
please refer to OutputLogsScreenShots.docx on running the product semantic search API service  
