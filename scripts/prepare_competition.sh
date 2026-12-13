#!/usr/bin/env bash
set -euo pipefail

# One-command preparation & offline verification script for BTC standard GPU server.
# Usage:
#   ./scripts/prepare_competition.sh            # Default profile: qwen3-4b (5.168B total)
#   ./scripts/prepare_competition.sh qwen3-vl-4b # Multimodal profile: Qwen3-VL-4B-Instruct (5.546B total)

PROFILE="${1:-qwen3-4b}"
IMAGE_TAG="${IMAGE_TAG:-ai4i:final}"

echo "=== [1/5] Downloading verified <= 7B profile: ${PROFILE} ==="
python3 -m tools.download_models --out-dir models --profile "${PROFILE}"

echo "=== [2/5] Strict Exact Parameter Audit (<= 7,000,000,000) ==="
python3 -m tools.audit_params --models-dir models --strict --reject-unmerged-lora --json-out models/param_audit.json

echo "=== [3/5] Building Hybrid Retrieval Index (BM25 + FAISS bge-m3 + Figure Index) ==="
python3 -m tools.clean_book_kb --chunks index/chunks.jsonl --glossary index/glossary.json
python3 -m tools.build_index --chunks index/chunks.jsonl --out-dir index --embed-model models/embed --glossary index/glossary.json
if [ -d "index/figures" ] && [ "$(ls -A index/figures/*.png index/figures/*.jpg 2>/dev/null | wc -l)" -gt 0 ]; then
  python3 -m tools.build_figure_index --figures-dir index/figures --chunks index/chunks.jsonl --out-dir index
fi

echo "=== [4/5] Building Offline Docker Image (${IMAGE_TAG}) ==="
LLM_NAME="Qwen/Qwen3-4B"
LLM_PARAMS_B="4.022"
LLM_IS_VLM="0"
if [ "${PROFILE}" = "qwen3-vl-4b" ]; then
  LLM_NAME="Qwen/Qwen3-VL-4B-Instruct"
  LLM_PARAMS_B="4.400"
  LLM_IS_VLM="1"
fi
docker build -t "${IMAGE_TAG}" .

echo "=== [5/5] Offline Container Smoke Check (--network none --read-only) ==="
CID="$(docker run -d --rm --gpus all --network none --read-only --tmpfs /tmp \
  -e AI4I_LLM_NAME="${LLM_NAME}" \
  -e AI4I_LLM_PARAMS_B="${LLM_PARAMS_B}" \
  -e AI4I_LLM_IS_VLM="${LLM_IS_VLM}" \
  -p 8000:8000 "${IMAGE_TAG}")"
trap 'docker stop "${CID}" >/dev/null 2>&1 || true' EXIT

echo "Waiting for /health ..."
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

curl -fsS http://127.0.0.1:8000/info | python3 -m json.tool
curl -fsS -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"question":"Chuẩn mạng nào sau đây sử dụng cấu trúc mạng hình sao và cáp xoắn cặp?","options":{"A":"10BASE-T","B":"10BASE2","C":"10BASE5","D":"Token Ring"}}' | python3 -m json.tool

echo "SUCCESS: Offline container verified and compliant (<= 7,000,000,000 parameters)."
