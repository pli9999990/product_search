"""
Embedding microservice – wraps SentenceTransformer('all-MiniLM-L6-v2').

Endpoints:
  POST /embed   { "text": "..." }  →  { "embedding": [float, ...] }
  GET  /health                     →  "ok"
  GET  /docs                       →  Swagger UI

Used by the Java search-engine to embed search queries at runtime.
"""

import os
from flask import Flask, request, jsonify

from flask_swagger_ui import get_swaggerui_blueprint
from sentence_transformers import SentenceTransformer

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

app = Flask(__name__)
encoder = SentenceTransformer(MODEL_NAME)
print(f"Loaded model: {MODEL_NAME}")

# ---- Swagger UI --------------------------------------------------------------

SWAGGER_URL = "/docs"
API_URL = "/openapi.json"

swaggerui_blueprint = get_swaggerui_blueprint(
    SWAGGER_URL,
    API_URL,
    config={"app_name": "Embedding Service"},
)
app.register_blueprint(swaggerui_blueprint)


@app.route(API_URL)
def openapi_spec():
    return jsonify({
        "openapi": "3.0.3",
        "info": {
            "title": "Embedding Service",
            "description": (
                "Wraps `SentenceTransformer` to produce 384-dimensional "
                "L2-normalised dense vectors for semantic search."
            ),
            "version": "1.0.0",
        },
        "paths": {
            "/embed": {
                "post": {
                    "summary": "Embed text",
                    "description": (
                        "Encodes a plain-text string into a 384-dimensional "
                        "L2-normalised vector using `all-MiniLM-L6-v2`."
                    ),
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["text"],
                                    "properties": {
                                        "text": {
                                            "type": "string",
                                            "example": "running shoes for men",
                                        }
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Embedding vector",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "embedding": {
                                                "type": "array",
                                                "items": {"type": "number"},
                                                "description": "384-dim L2-normalised float vector",
                                            }
                                        },
                                    }
                                }
                            },
                        },
                        "400": {
                            "description": "Missing or empty 'text' field",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "error": {"type": "string"}
                                        },
                                    }
                                }
                            },
                        },
                    },
                }
            },
            "/health": {
                "get": {
                    "summary": "Health check",
                    "description": "Returns `ok` when the service is ready.",
                    "responses": {
                        "200": {
                            "description": "Service is healthy",
                            "content": {"text/plain": {"schema": {"type": "string", "example": "ok"}}},
                        }
                    },
                }
            },
        },
    })


# ---- Endpoints ---------------------------------------------------------------

@app.route("/embed", methods=["POST"])
def embed():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "missing 'text' field"}), 400
    vec = encoder.encode(text, normalize_embeddings=True)
    return jsonify({"embedding": vec.tolist()})


@app.route("/health")
def health():
    return "ok"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
