# AI4Industry Challenge 2026 — Offline RAG + SLM System

Offline RAG + Small Language Model (< 7B total parameters) question-answering system for *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, 2006).

## Architecture Overview
1. **Preparation Pipeline (`tools/`, offline/external AI allowed before match)**:
   - Render 271-page scanned PDF to 200 DPI images (`tools/render_pages.py`)
   - Vision OCR + optional Tesseract cross-check (`tools/ocr_book.py`)
   - Diagram extraction & detailed verbal descriptions (`tools/extract_figures.py`)
   - Cleaning, header-aware chunking, glossary/formula tables (`tools/clean_chunk.py`)
   - `doc2query` enrichment (`tools/enrich_index.py`)
   - Build FAISS + dual-BM25 (accented & accent-folded) index (`tools/build_index.py`)
   - Chapter-split QA generation (`tools/generate_qa.py`) & synthetic image QA (`tools/make_image_questions.py`)
2. **Competition Runtime (`src/`, strictly 100% offline inside Docker)**:
   - FastAPI server (`src.server`) exposing `POST /answer`, `GET /health`, `GET /info`
   - Batch CLI (`src.infer`) reading/writing JSONL
   - Rule-based router (`single`, `multi`, `tf`, `calc`)
   - Hybrid BM25 + dense retrieval + RRF + cross-encoder reranking (`src.retrieve`)
   - 1-pass constrained logits for `single`/`multi`/`tf`; AST-sandboxed Python code execution + unit normalization for `calc`
   - Offline Tesseract image OCR + glossary fuzzy correction for image-based questions

## Quick Start (Preparation)
```bash
# 1. Render PDF pages
python -m tools.render_pages --pdf Data-AI4I-Hackathon.pdf --out work/pages

# 2. OCR pages (requires API key in environment)
python -m tools.ocr_book --pages work/pages --out work/ocr --provider openai

# 3. Clean OCR typos, add Formula Bank + 10 Table Cards, expand glossary, and build index
python -m tools.clean_book_kb --chunks index/chunks.jsonl --glossary index/glossary.json
python -m tools.build_index --chunks index/chunks.jsonl --out-dir index --embed-model models/embed --glossary index/glossary.json

# 4. Download verified inference models (<= 7,000,000,000 exact total params) and audit
python -m tools.download_models --out-dir models --profile qwen3-4b
python -m tools.audit_params --models-dir models --strict --reject-unmerged-lora --json-out models/param_audit.json
```

## Quick Start (Offline Docker Runtime for BTC Server)
```bash
# One-command download + exact param audit + full index build + offline Docker verification:
bash scripts/prepare_competition.sh qwen3-4b
# Or manually:
docker build -t ai4i:final .
docker run --rm --gpus all --network none --read-only --tmpfs /tmp -p 8000:8000 ai4i:final
```

## Chạy RAG với Data.pdf trên máy này

Chạy các lệnh từ thư mục `ai4i` để dùng GTX 1650 qua Vulkan. RAG đã lập chỉ mục BM25 cho 570 đoạn giáo trình. Qwen3-4B GGUF 4-bit đọc các đoạn truy xuất và trả đáp án kèm số trang giáo trình trong trường `sources`.

```powershell
$env:PYTHONPATH = (Resolve-Path .\work\llama_vulkan).Path
$env:GGML_VK_VISIBLE_DEVICES = '1'
$env:AI4I_HOST = '127.0.0.1'
$env:AI4I_BACKEND = 'llamacpp'
$env:TESSDATA_PREFIX = (Resolve-Path .\work\tessdata).Path
$env:AI4I_MAX_MODEL_LEN = '2048'
$env:AI4I_EMBED_BACKEND = 'none'
$env:AI4I_RERANK_ENABLED = '0'
$env:AI4I_SINGLE_LOW_CONF_MARGIN = '0'
& .\work\.venv-rag\Scripts\python.exe -m src.server
```

Mở `http://127.0.0.1:8000/docs` để gửi câu hỏi vào `/answer`. Để chấm cả bộ câu hỏi trước khi fine-tune, dùng cấu hình PowerShell ở trên và chạy lệnh sau thay cho lệnh mở server.

```powershell
& .\work\.venv-rag\Scripts\python.exe -m eval.run_eval --dataset eval/ask_docx.jsonl --direct --bm25-only --predictions eval/ask_predictions.jsonl
```

Dữ liệu và lệnh huấn luyện QLoRA với quota GPU nằm trong [hướng dẫn Kaggle](work/cloud_finetune/KAGGLE.md). Để xây lại cả chỉ mục và tệp SFT từ dữ liệu đã làm sạch, chạy `python -m work.data_clean.prepare_book`.

### Chạy bản đã fine-tune trên Kaggle

Job huấn luyện một epoch trên 117 mẫu SFT. Adapter đã chuyển sang GGUF tại `models/adapters/ai4i_qwen3_lora.gguf`.

```powershell
.\run_finetuned.cmd
```

Khi terminal báo máy chủ sẵn sàng, mở `http://127.0.0.1:8000/` để trò chuyện với AI4I. Bạn có thể chọn **Thử đề có ảnh** ngay trong giao diện hoặc tải ảnh đề bài của mình. Lịch sử trò chuyện lưu trong trình duyệt đang dùng.

Tài liệu API mở tại `http://127.0.0.1:8000/docs`. Có thể đổi cổng bằng biến `AI4I_PORT` trước khi chạy nếu cổng 8000 đang có ứng dụng sử dụng. [Kết quả kiểm thử](eval/results.md)

### Chấm bộ câu hỏi có ảnh

Bộ [image_dev.jsonl](eval/image_dev.jsonl) gồm 10 câu từ sơ đồ giáo trình, 6 câu có đề trong ảnh và 4 câu có phương án trong ảnh. Mỗi câu có đáp án, giải thích và trang nguồn để đối chiếu.

Sau khi chạy `run_finetuned.cmd`, mở một cửa sổ PowerShell khác tại thư mục `ai4i` rồi chạy lệnh dưới đây. Kết quả tách độ chính xác theo nhóm ảnh và lưu dự đoán từng câu.

```powershell
& .\work\.venv-rag\Scripts\python.exe -m eval.run_eval --dataset eval/image_dev.jsonl --url http://127.0.0.1:8000 --predictions eval/image_predictions.jsonl
```

## Quick Smoke Test (Local / Mock Backend)
```bash
python -m pytest tests/
AI4I_BACKEND=mock python -m eval.run_eval --dataset eval/sample_dev.jsonl --direct
```
"# ai4i" 
