FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip curl \
    tesseract-ocr tesseract-ocr-vie \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock /tmp/requirements.lock
RUN pip3 install --no-cache-dir -r /tmp/requirements.lock && rm -f /tmp/requirements.lock

# Enforce strict offline runtime from this point onward
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    AI4I_MODELS_DIR=/app/models \
    AI4I_INDEX_DIR=/app/index

WORKDIR /app
COPY models/ /app/models/
COPY index/  /app/index/
COPY src/    /app/src/
COPY MODELS.md LICENSES.md README.md /app/

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=3 \
  CMD curl -fs http://localhost:8000/health || exit 1

CMD ["python3", "-m", "src.server"]
