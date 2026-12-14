# Validation & Smoke Test Report — AI4I26

## 1. Tổng hợp kiểm thử đã thực thi

| Hạng mục | Lệnh chạy | Kết quả | Ghi chú / Bằng chứng |
|---|---|---|---|
| Unit & Compliance Tests | `.\work\.venv-rag\Scripts\python.exe -m pytest tests\ -v` | **PASS (51/51)** | Kiểm tra API `/health`, `/info` (<7.0B), `/answer`, `/chat` (`explain=false/true`), CLI `src.infer`, sandbox toán, OCR, VLM & pipeline QA-1000 (`tests/`). |
| Direct Offline Smoke Test | `$env:AI4I_BACKEND='mock'; $env:AI4I_RERANK_ENABLED='0'; $env:AI4I_VLM_ENABLED='0'; .\work\.venv-rag\Scripts\python.exe scripts\smoke_test.py --direct` | **PASS** | `HTTP 200` trên `/health`, `/info` (`compliant: true`, `chunks: 720`), `/answer`, `/chat` (`text` + `sources`). |
| Docker Compose Config Check | `docker compose config` & `docker compose config --images` | **PASS** | File `docker-compose.yml` hợp lệ; image tham chiếu `DOCKERHUB_USERNAME/ai4i26-rag:v1.0.0`. |
| Local GPU Eval (`GTX 1650`) | `eval/run_eval.py` (`eval/solo_student_r6/summary.json`) | **PASS** | `dev` 20/20 (100%), `ask_docx` 10/10 (100%), `image_dev` 17/20 (85%), `solo_arena` 21/30 (70%), `qa_1000_dev` 86/105 (81.9%), `qa_1000_holdout` 73/92 (79.35%). |
| Docker Build Local | `docker build -t DOCKERHUB_USERNAME/ai4i26-rag:v1.0.0 .` | **BLOCKED** | Daemon Docker Desktop chưa chạy trên máy hiện tại (`npipe:////./pipe/dockerDesktopLinuxEngine` không khả dụng) và thư mục `models/` đang chứa GGUF thay vì HF safetensors cho vLLM. |
| Docker Hub Push & Pull Smoke | `docker push ...` / `docker compose pull && docker compose up -d --no-build` | **BLOCKED** | Chưa đăng nhập Docker Hub (`auths: []` trong `~/.docker/config.json`) và chưa xác nhận `DOCKERHUB_USERNAME`. |
| PDF Slide Render & Inspect | `msedge.exe --headless --print-to-pdf=submission/report.pdf ...` | **PASS** | Sinh trực tiếp từ `submission/report_source.html` (12 slide 16:9), kiểm tra dung lượng & trang thực tế. |

## 2. Lệnh hoàn tất triển khai Docker Hub khi có quyền & Docker Desktop
1. Bật Docker Desktop (Linux Containers / NVIDIA Container Toolkit nếu chạy GPU local).
2. Tải trọng số HuggingFace `< 7.0B` (nếu đóng gói runtime vLLM/transformers theo `Dockerfile`):
   ```powershell
   .\work\.venv-rag\Scripts\python.exe -m tools.download_models --with-vlm
   ```
3. Thay `DOCKERHUB_USERNAME` bằng username thật trong `docker-compose.yml`, đăng nhập và phát hành tag bất biến:
   ```powershell
   docker login
   docker build -t <USERNAME>/ai4i26-rag:v1.0.0 .
   docker push <USERNAME>/ai4i26-rag:v1.0.0
   docker buildx imagetools inspect <USERNAME>/ai4i26-rag:v1.0.0
   ```
4. Nghiệm thu bản phát hành độc lập:
   ```powershell
   docker compose pull
   docker compose up -d --no-build
   docker compose ps
   .\work\.venv-rag\Scripts\python.exe scripts\smoke_test.py --url http://127.0.0.1:8000
   docker compose down
   ```
