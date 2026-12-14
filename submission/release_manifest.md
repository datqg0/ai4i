# Release Manifest — AI4Industry Challenge 2026

- **Project:** AI4I26 Offline RAG + SLM (`< 7.0B` parameters)
- **Git Remote:** `https://github.com/datqg0/ai4i.git`
- **Target Architecture:** `linux/amd64` GPU CUDA 12.4 (`nvidia/cuda:12.4.1-runtime-ubuntu22.04`) — `CHƯA XÁC MINH` runtime thực tế trong phiên này do daemon Docker Desktop đang tắt.
- **Image Tag (Planned):** `DOCKERHUB_USERNAME/ai4i26-rag:v1.0.0`
- **Remote Digest:** `BLOCKED` (chưa thực hiện `docker push`)
- **Parameter Budget (Verified via `/info` & `tests/test_compliance.py`):**
  - LLM: `Qwen/Qwen3-4B` (`4.02B`) + LoRA v2 (`models/adapters/ai4i_qwen3_lora.gguf`, trained on Kaggle `datqg0/ai4i-qwen3-qlora` v2, 274 SFT samples Ch 1/2/4)
  - Embedding: `BAAI/bge-m3` (`0.57B`)
  - OCR: `Tesseract-5-vie` (`0.01B`)
  - VLM (khi `AI4I_VLM_ENABLED=1` & `AI4I_RERANK_ENABLED=0`): `Qwen/Qwen3-VL-2B-Instruct` (`2.13B`)
  - **Tổng tham số gốc:** `6.73B < 7.0B` (đạt chuẩn quy định).
- **Index Snapshot:** `index/chunks.jsonl` (**720 chunks**: 569 text, 150 figure, 1 formula_table) + `index/bm25.pkl` + `index/glossary.json`.
- **Training Pipeline Note:** Bản SFT v3 (`3,149` mẫu sạch Ch 1/2/4 từ `qa_1000_train.jsonl`) đã tải sẵn lên Kaggle `datqg0/ai4i-qwen3-sft-input` và job `datqg0/ai4i-qwen3-qlora` v3 đang chờ GPU (`QUEUED`) để train tiếp sau khi phát hành bản nộp ổn định này.
