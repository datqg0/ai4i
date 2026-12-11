# Model Inventory & Parameter Budget (AI4Industry 2026)

Compliance requirement: Total parameters of all models active at inference time MUST be **< 7.0B** (counted at unquantized base parameter count even when running AWQ/FP8/GGUF quantization).

## Inference-Time Models (Packaged inside `/app/models/`)

| Role | Model ID | Local Path | Params (B) | Quantization (Optional) | License |
|---|---|---|---:|---|---|
| LLM | `Qwen/Qwen3-4B` | `/app/models/llm` | 4.02 | FP16 or AWQ 4-bit (still counted as 4.02B) | Apache-2.0 |
| Embedding | `BAAI/bge-m3` | `/app/models/embed` | 0.57 | FP16 | MIT |
| Reranker | `BAAI/bge-reranker-v2-m3` | `/app/models/rerank` | 0.57 | FP16 | MIT |
| Input OCR (Option A) | Tesseract 5 (`vie` LSTM) | system (`tesseract-ocr-vie`) | 0.01 | Classical LSTM | Apache-2.0 |
| **Total** | | | **5.17B** | | |

> Safety margin below 7.0B limit: **~1.83B**.

## Preparation-Only Tools (NOT in Docker Image, NOT Used During Competition)
- External Vision LLM (for offline OCR of the 271-page 2006 scanned textbook, figure captioning, `doc2query` enrichment, and synthetic `dev`/`holdout` QA generation).
- Zero external API keys or network calls exist in `src/`.

## Verification
Call `GET /info` on the running server to inspect live loaded models and verified total parameter count.
