FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    OMP_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 \
    TF_NUM_INTEROP_THREADS=1 \
    PORT=8080

WORKDIR /app

# Install minimal runtime libraries required by OpenCV and TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy Flask backend (model, templates, static assets) and migrations
COPY backend/ ./backend/
COPY migrations/ ./migrations/

# Ensure runtime writable directories exist
RUN mkdir -p /app/backend/instance /app/backend/static/uploads

EXPOSE 8080

# Use 1 worker with threads so TensorFlow loads the model once in memory
CMD ["sh", "-c", "exec gunicorn backend.app:app --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 4 --timeout 120"]

