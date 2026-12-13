# Model Inventory & Parameter Budget (AI4Industry 2026)

Compliance requirement: Total parameters of **all** models active at inference time MUST be **$\le 7{,}000{,}000{,}000$** (counted at unquantized base parameter count even when running AWQ/FP8/GGUF quantization). Models colloquially called "7B" such as `Qwen2.5-7B` (**7.61B**) or `Mistral-7B` (**7.24B**) exceed the limit and are explicitly rejected by `tools/download_models.py` and `tools/audit_params.py`.

## Profile 1 (Default): `qwen3-4b` — High-Precision Text + Code + Zero-Param Figure Matcher

| Role | Model ID | Local Path | Exact Params | Params (B) | License |
|---|---|---|---:|---:|---|
| LLM | `Qwen/Qwen3-4B` | `/app/models/llm` | `4,022,468,096` | 4.022 | Apache-2.0 |
| Embedding | `BAAI/bge-m3` | `/app/models/embed` | `567,883,776` | 0.568 | MIT |
| Reranker | `BAAI/bge-reranker-v2-m3` | `/app/models/rerank` | `567,754,752` | 0.568 | MIT |
| Visual Figure Matcher | OpenCV ORB + 64-bit dHash | `/app/index/figure_index.npz` | `0` | 0.000 | Apache-2.0 |
| Input OCR | Tesseract 5 (`vie` LSTM) | system (`tesseract-ocr-vie`) | `~10,000,000` | 0.010 | Apache-2.0 |
| **Total** | | | **`~5,168,106,624`** | **5.168B** | |

> Safety margin below 7,000,000,000 limit: **~1,831,893,376 params (~1.832B)**.
> Optional VLM fallback (`--with-vlm`): `HuggingFaceTB/SmolVLM-500M-Instruct` (+0.500B) → total **~5.668B** (margin ~1.332B).

## Profile 2 (Multimodal): `qwen3-vl-4b` — Unified Vision-Language LLM

| Role | Model ID | Local Path | Params (B) | License |
|---|---|---|---:|---|
| Unified LLM + VLM | `Qwen/Qwen3-VL-4B-Instruct` | `/app/models/llm` | ~4.400 | Apache-2.0 |
| Embedding | `BAAI/bge-m3` | `/app/models/embed` | 0.568 | MIT |
| Reranker | `BAAI/bge-reranker-v2-m3` | `/app/models/rerank` | 0.568 | MIT |
| Input OCR + Figure Matcher | Tesseract 5 + OpenCV ORB/dHash | system + `/app/index/` | 0.010 | Apache-2.0 |
| **Total** | | | **~5.546B** | |

> Safety margin below 7,000,000,000 limit: **~1.454B**.

## Preparation-Only Tools (NOT in Docker Image, NOT Used During Competition)
- Offline OCR cleaning, structured table cards, 15-formula bank, `doc2query` enrichment, and synthetic QA generation (`tools/`).
- Zero external API keys or network calls exist in `src/` (enforced by `tests/test_compliance.py`).

## Verification
1. Build-time & pre-packaging exact tensor header audit:
   ```bash
   python -m tools.audit_params --models-dir models --strict --reject-unmerged-lora --json-out models/param_audit.json
   ```
2. Runtime live check: `GET /info` exposes both `total_params_b` and `total_params_exact` vs `limit_params_exact: 7000000000`.
