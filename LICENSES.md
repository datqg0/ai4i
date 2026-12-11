# Licenses & Attributions

All models, runtime libraries, and preparation scripts adhere to permissive open-source licenses compatible with competition rules.

## Models
| Component | Source | License | Notes |
|---|---|---|---|
| `Qwen/Qwen3-4B` | Alibaba Qwen Team (HuggingFace) | Apache-2.0 | Base LLM (verify exact model card on download) |
| `BAAI/bge-m3` | Beijing Academy of AI (HuggingFace) | MIT | Multilingual dense retrieval |
| `BAAI/bge-reranker-v2-m3` | Beijing Academy of AI (HuggingFace) | MIT | Multilingual cross-encoder reranker |
| Tesseract OCR 5 + `vie` | Tesseract OCR Project | Apache-2.0 | Offline input image OCR |

## Key Python Runtime Libraries
- `torch`: BSD-3-Clause
- `vllm`: Apache-2.0
- `transformers`, `accelerate`: Apache-2.0
- `sentence-transformers`: Apache-2.0
- `FlagEmbedding`, `faiss-cpu`, `rank-bm25`, `fastapi`, `uvicorn`, `pydantic`, `rapidfuzz`, `Unidecode`: MIT
- `opencv-python-headless`, `pytesseract`: Apache-2.0
- `pillow`: HPND (MIT-CMU style)
- `numpy`, `scipy`: BSD-3-Clause

## Dataset / Textbook
- Textbook: *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, NXB KH&KT, 2006) — official dataset provided by AI4Industry Challenge 2026 organizers for competition use.
