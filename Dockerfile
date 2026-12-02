
# ==========================================================
# RADIO MLOPS - FASTAPI CHAMPION/CHALLENGER
# ==========================================================

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV AWS_DEFAULT_REGION=us-east-1
ENV MODEL_BUCKET=

WORKDIR /app

# System dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir \
    --timeout 180 \
    --retries 5 \
    --progress-bar off \
    -r requirements.txt

# Application code
COPY src/ ./src/
COPY configs/ ./configs/

# Persistent SQLite storage
RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
