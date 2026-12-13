FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev gcc g++ curl \
    tesseract-ocr tesseract-ocr-vie \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock /tmp/requirements.lock
RUN pip3 install --no-cache-dir --upgrade pip && pip3 install --no-cache-dir -r /tmp/requirements.lock && rm -f /tmp/requirements.lock

# Enforce strict offline runtime and competition defaults from this point onward
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    AI4I_MODELS_DIR=/app/models \
    AI4I_INDEX_DIR=/app/index \
    AI4I_BACKEND=auto \
    AI4I_DTYPE=auto \
    AI4I_GPU_MEM_UTIL=0.75 \
    AI4I_EMBED_BACKEND=auto \
    AI4I_RERANK_ENABLED=1 \
    AI4I_MAX_MODEL_LEN=8192 \
    AI4I_DEADLINE_S=80.0 \
    AI4I_SINGLE_LOW_CONF_MARGIN=0.30 \
    AI4I_THINK_VERIFY=1 \
    AI4I_FIGURE_MATCH_ENABLED=1

WORKDIR /app
COPY models/ /app/models/
COPY index/  /app/index/
COPY src/    /app/src/
COPY tools/__init__.py tools/audit_params.py /app/tools/
COPY MODELS.md LICENSES.md README.md /app/

RUN python3 -m tools.audit_params --models-dir /app/models --strict --reject-unmerged-lora

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=3 \
  CMD curl -fs http://localhost:8000/health || exit 1

CMD ["python3", "-m", "src.server"]
