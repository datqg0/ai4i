# Audit Repository — AI4Industry Challenge 2026 (AI4I26)

## 1. Thông tin tổng quan & Git
- **Repository remote:** `https://github.com/datqg0/ai4i.git`
- **Nhánh gốc trước khi chuẩn bị hồ sơ:** `main` (commit nền `7c6db87`, trước đó `d049b6e`, `e221503`)
- **Bài toán giải quyết:** Hệ thống RAG + Mô hình ngôn ngữ nhỏ (`< 7.0B` tham số gốc chưa lượng tử hóa) chạy **100% offline** trả lời câu hỏi trắc nghiệm, Đúng/Sai, tính toán kỹ thuật (có sandbox Python), câu hỏi kèm ảnh/sơ đồ và hỏi đáp tự do theo giáo trình *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, `Data-AI4I-Hackathon.pdf`).

## 2. Kiến trúc & thành phần hiện có
- **Runtime chính (`src/`):**
  - `src/server.py`: FastAPI (`GET /health`, `GET /info`, `POST /answer`, `POST /chat`, UI tĩnh `src/web/` với tùy chọn `"Bỏ giải thích"`).
  - `src/infer.py`: Batch JSONL CLI (`python -m src.infer --input q.jsonl --output a.jsonl`).
  - `src/router.py`, `src/answer.py`, `src/sandbox.py`: Bộ định tuyến (`single`, `multi`, `tf`, `calc`), chấm logprob 1 lượt cho `single`/`multi`/`tf` và thực thi mã Python an toàn bằng AST sandbox cho `calc`.
  - `src/retrieve.py`: Truy xuất lai BM25 có dấu + không dấu + FAISS dense (`BAAI/bge-m3`), hợp nhất RRF, lọc ưu tiên chunk văn bản cho truy vấn chữ, chèn nhãn figure và mở rộng đoạn liền kề cho `/chat`.
  - `src/ocr.py` & `src/vision.py`: Tesseract tiếng Việt + `Qwen/Qwen3-VL-2B-Instruct` đọc trực tiếp ảnh đề/sơ đồ/phương án.
  - `src/llm_engine.py` & `src/config.py`: Hỗ trợ `vllm`, `transformers`, `llamacpp` (kèm GGUF LoRA `AI4I_LORA_PATH`) và `mock`; chặn khởi động nếu `total_params_b() >= 7.0`.
- **Chỉ mục (`index/`):**
  - `index/chunks.jsonl` (**720 chunks**: 569 text, 150 figure kèm mô tả/nhãn, 1 formula_table)
  - `index/bm25.pkl` (BM25 có dấu + không dấu) & `index/glossary.json`
- **Mô hình & tổng tham số (`< 7.0B`):**
  - LLM chính: `Qwen/Qwen3-4B` (**4.02B**) + LoRA v2 (`models/adapters/ai4i_qwen3_lora.gguf`, 66.1 MB)
  - Embedding: `BAAI/bge-m3` (**0.57B**)
  - OCR: `Tesseract-5-vie` (**0.01B**)
  - VLM nhẹ cho sơ đồ/ảnh khó: `Qwen/Qwen3-VL-2B-Instruct` (**2.13B**) khi `AI4I_RERANK_ENABLED=0` -> **Tổng: 6.73B < 7.0B**.
  - Lưu ý nhị phân trên Git: Thư mục `models/*/` và `work/` được `.gitignore` loại khỏi Git (vì file `.gguf` > 100 MB vượt giới hạn GitHub); Dockerfile mặc định dùng HuggingFace/vLLM (`requirements.lock`) khi tải model qua `python -m tools.download_models --with-vlm`, còn chạy cục bộ trên GTX 1650 dùng `run_finetuned.cmd` + `work/llama_vulkan` + GGUF.
- **Công cụ & dữ liệu (`tools/`, `work/`, `eval/`, `tests/`):**
  - Bộ test unit: `tests/` (**51 tests**).
  - Bộ đánh giá: `eval/dev.jsonl` (20), `eval/ask_docx.jsonl` (10), `eval/image_dev.jsonl` (20), `eval/qa_1000.jsonl` (1000 câu chuẩn hóa từ sách chia theo chương: `train=803` Ch 1/2/4, `dev=105` Ch 3, `holdout=92` Ch 5), `eval/solo_arena.jsonl` (30). `eval/holdout.jsonl` được giữ đóng băng không đưa vào huấn luyện hay tinh chỉnh.

## 3. Lệnh chạy thực tế đã xác minh
- **Unit test (offline mock):** `.\work\.venv-rag\Scripts\python.exe -m pytest tests\ -v`
- **Smoke test API/CLI (offline):** `.\work\.venv-rag\Scripts\python.exe scripts\smoke_test.py --direct`
- **Chạy server cục bộ GTX 1650 (Vulkan + LoRA + VLM):** `.\run_finetuned.cmd`
- **Docker Compose bản nộp:** `docker compose config` (PASS kiểm tra cú pháp; pull/up thực tế phụ thuộc daemon & Docker Hub tag thật).

## 4. Thiếu sót & điều kiện CHƯA XÁC MINH
- **Thông tin từ đường dẫn BTC (CHƯA XÁC MINH từ Google Docs/Form):** Thể lệ chi tiết về giới hạn dung lượng image Docker, giới hạn thời gian timeout từng truy vấn máy chấm, tên/SĐT/trường của thành viên đội thi và cố vấn — cần đại diện đội rà soát lại trước khi bấm gửi form.
- **Docker daemon & Docker Hub trên máy hiện tại (`BLOCKED` tại thời điểm audit):**
  - `docker --version` (`29.9.2`) và `docker compose` (`v5.6.1`) đã cài, nhưng Docker Desktop Linux Engine daemon chưa bật (`open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`) và chưa đăng nhập Docker Hub (`auths: []` trong `~/.docker/config.json`).
  - Trọng số HF đầy đủ (`models/llm` Safetensors cho vLLM) chưa tải sẵn trong `models/` (hiện máy đang chứa bản `.gguf` cho GTX 1650 Vulkan). Do đó bước `docker build` / `docker push` / `docker compose pull` chưa thể thực thi trực tiếp trong phiên này và đã giữ đúng trạng thái `BLOCKED` kèm hướng dẫn chi tiết.
- **LoRA v3 trên Kaggle (`QUEUED`):** Kernel `datqg0/ai4i-qwen3-qlora` v3 (3,149 mẫu SFT Chương 1/2/4) đã được đẩy lên Kaggle và đang nằm hàng đợi `QUEUED`; bản nộp hiện tại sử dụng adapter ổn định đã kiểm chứng là LoRA v2 (`models/adapters/ai4i_qwen3_lora.gguf`).
