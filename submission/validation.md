# Validation & Smoke Test Report — AI4I26

## 1. Tổng hợp kiểm thử đã thực thi

| Hạng mục | Lệnh chạy | Kết quả | Ghi chú / Bằng chứng |
|---|---|---|---|
| Unit & Compliance Tests | `.\work\.venv-rag\Scripts\python.exe -m pytest tests\ -v` | **PASS (52/52)** | Kiểm tra API `/health`, `/info` (<7.0B), `/answer`, `/chat` (`explain=false/true`), `answer_multi` joint/fallback, CLI `src.infer`, sandbox toán, OCR, VLM & pipeline QA-1000 (`tests/`). |
| Direct Offline Smoke Test | `$env:AI4I_BACKEND='mock'; $env:AI4I_RERANK_ENABLED='0'; $env:AI4I_VLM_ENABLED='0'; .\work\.venv-rag\Scripts\python.exe scripts\smoke_test.py --direct` | **PASS** | `HTTP 200` trên `/health`, `/info` (`compliant: true`, `chunks: 720`), `/answer`, `/chat` (`text` + `sources`). |
| Docker Compose Config Check | `docker compose config` & `docker compose config --images` | **PASS** | File `docker-compose.yml` tham chiếu `datqg0/ai4i:v1.0.0`. |
| Local GPU Eval (`GTX 1650`, LoRA v6) | `eval/run_eval.py` (`eval/solo_student_r9/summary.json`, `eval/solo_round9_report.json`) | **PASS (`STUDENT_WINS`)** | `dev` 20/20 (100%), `ask_docx` 10/10 (100%), `image_dev` 18/20 (90%), `solo_arena` 22/30 (73.33%), Solo vs Teacher **87.50% vs 86.25%**; `qa_1000_dev` **88.57%** (93/105), `qa_1000_holdout` **77.17%** (71/92). |
| Docker Build & Docker Hub Push | `docker build -f Dockerfile.gguf -t datqg0/ai4i:v1.0.0 .` / `docker push datqg0/ai4i:v1.0.0` | **SKIPPED (theo yêu cầu người dùng)** | Đã dừng build cục bộ theo yêu cầu chuyển sang train Kaggle (`ko cần build docker nx`); `datqg0/ai4i:v1.0.0` chưa đẩy lên Docker Hub. |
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
