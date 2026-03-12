FROM python:3.11-slim-bookworm

WORKDIR /app

# Prevent OpenBLAS from spawning threads – not needed for CPU inference
# and avoids pthread_create failures in constrained Docker build sandboxes
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir --progress-bar off -r requirements.txt

# Pre-download model weights so they are baked into the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY app.py .

EXPOSE 5000
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "60", "app:app"]
