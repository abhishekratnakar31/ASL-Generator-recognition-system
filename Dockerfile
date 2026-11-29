FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

WORKDIR /app

# Minimal OS libs required by opencv-python-headless & onnxruntime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install production Python dependencies (CPU PyTorch + FastAPI + rtmlib)
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Pre-cache rtmlib lightweight Wholebody ONNX weights so Cloud Run cold starts are instant
RUN python -c "from rtmlib import Wholebody; Wholebody(to_openpose=False, mode='lightweight', backend='onnxruntime', device='cpu')"

# Copy application code, frontend assets, and production model bundle
COPY src/ ./src/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY models/final/production_model/ ./models/final/production_model/

# Optional: mount reports plots used in Documentation tab if present
COPY reports/plots/ ./reports/plots/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT}"]

