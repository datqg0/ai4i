# AI4Industry Challenge 2026 (AI4I26) — Offline RAG + SLM (< 7.0B)

Hệ thống Hỏi–Đáp kỹ thuật công nghiệp chạy **100% offline**, tuân thủ giới hạn **dưới 7.0B tham số gốc chưa lượng tử hóa** (`6.73B < 7.0B`), phục vụ tra cứu trắc nghiệm, Đúng/Sai, tính toán định lượng, câu hỏi ảnh/sơ đồ và hỏi–đáp tự do theo giáo trình *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, `Data-AI4I-Hackathon.pdf`).

## 1. Tính năng chính & Giới hạn
- **4 dạng bài thi + Chat tự do:** Hỗ trợ `single`, `multi`, `tf`, `calc` (chạy mã Python trong sandbox AST + quy đổi đơn vị) và hội thoại `/chat` trích dẫn trang `[Trang N]`.
- **Xử lý đa phương thức offline:** Kết hợp `Tesseract-5-vie` OCR (kèm sửa lỗi từ điển chuyên ngành) và `Qwen/Qwen3-VL-2B-Instruct` cho ảnh sơ đồ, đồ thị sóng, bảng tầng OSI và ảnh nghiêng/mờ.
- **Nút "Bỏ giải thích" (`explain: false`):** Trả kết quả trực tiếp ngắn gọn trong 1–2 câu khi cần tốc độ cao.
- **Giới hạn hiện tại:** Đạt hiệu năng cao trên `single`/`tf`/`calc` (`90–100%`), còn nhược điểm chọn dư ở một số câu `multi` tổng hợp (đang tiếp tục train LoRA v3 trên Kaggle để cải thiện sau nhánh nộp bài này).

## 2. Kiến trúc & Cấu trúc thư mục
```text
ai4i/
├── src/                   # Runtime FastAPI (/health, /info, /answer, /chat), CLI (src.infer), Web UI
├── index/                 # Chỉ mục 720 chunks (chunks.jsonl, bm25.pkl, glossary.json)
├── eval/                  # Bộ eval (dev, ask_docx, image_dev, qa_1000 splits, solo_arena)
├── tools/                 # Pipeline chuẩn bị dữ liệu, tải model (<7B), làm giàu chỉ mục & build FAISS
├── scripts/               # scripts/smoke_test.py kiểm tra HTTP/offline API
├── submission/            # Audit, báo cáo PDF (report.pdf), evaluation_summary, validation, links
├── tests/                 # 51 unit & compliance tests
├── Dockerfile             # Image GPU CUDA 12.4 chạy offline
├── docker-compose.yml     # Compose bản nộp kéo tag cố định từ Docker Hub
├── docker-compose.dev.yml # Compose phát triển build từ source local
└── .env.example           # Biến môi trường mẫu (không chứa secret)
```

## 3. Yêu cầu hệ thống & Ngân sách tham số (< 7.0B)
| Thành phần | Model | Tham số gốc | License |
|---|---|---:|---|
| LLM chính | `Qwen/Qwen3-4B` (+ LoRA v2) | 4.02B | Apache-2.0 |
| Embedding | `BAAI/bge-m3` | 0.57B | MIT |
| OCR | `Tesseract-5-vie` | 0.01B | Apache-2.0 |
| VLM sơ đồ | `Qwen/Qwen3-VL-2B-Instruct` (`AI4I_RERANK_ENABLED=0`) | 2.13B | Apache-2.0 |
| **Tổng cộng** | **Cấu hình chuẩn** | **6.73B (< 7.0B)** | — |

- **Môi trường Docker mục tiêu:** Linux `x86_64`, GPU NVIDIA >= 16GB VRAM (vLLM/Transformers CUDA 12.4) hoặc chạy local Windows GPU >= 4GB VRAM qua GGUF + `work/llama_vulkan` (`.\run_finetuned.cmd`).

## 4. Chạy bản phát hành bằng Docker Compose
> Lưu ý: Thay `DOCKERHUB_USERNAME` trong [docker-compose.yml](docker-compose.yml) bằng image đã đẩy lên Docker Hub trước khi chạy bản phát hành.

```bash
docker compose config
docker compose pull
docker compose up -d --no-build
docker compose ps
python scripts/smoke_test.py --url http://127.0.0.1:8000
docker compose down
```

## 5. Giao diện API & Ví dụ Input/Output
- **Kiểm tra hệ thống:** `GET /health` và `GET /info` (kiểm tra `"compliant": true`, `"total_params_b": 6.73`).
- **Trả lời câu hỏi (`POST /answer`):**
```json
{
  "question": "Một kênh băng thông 4 kHz cần đạt giới hạn lý thuyết 24 kbit/s. Theo Shannon, tỷ lệ S/N bằng bao nhiêu?",
  "options": {"A": "63", "B": "15", "C": "31", "D": "64"},
  "type": "calc"
}
```
Response:
```json
{"answer": ["A"], "type": "calc", "confidence": 0.95, "sources": [{"page": 69, "chunk_id": "p-084-01"}]}
```
- **Hỏi đáp (`POST /chat`):** Hỗ trợ `"explain": false` để bỏ giải thích dài.
- **Batch CLI:** `python -m src.infer --input eval/sample_dev.jsonl --output out.jsonl`.

## 6. Cài đặt local, Tải model & Kiểm thử
- **Chạy ngay trên máy Windows (GTX 1650 Vulkan + LoRA v2 + VLM CPU):**
```powershell
.\run_finetuned.cmd
```
- **Tải trọng số HuggingFace đầy đủ cho Docker/vLLM (< 7.0B):**
```bash
python -m tools.download_models --with-vlm --out-dir models
```
- **Chạy kiểm thử & smoke test:**
```powershell
.\work\.venv-rag\Scripts\python.exe -m pytest tests\ -v
$env:AI4I_BACKEND='mock'; $env:AI4I_RERANK_ENABLED='0'; $env:AI4I_VLM_ENABLED='0'
.\work\.venv-rag\Scripts\python.exe scripts\smoke_test.py --direct
```

## 7. Biến môi trường chính & Xử lý sự cố
Xem đầy đủ trong [.env.example](.env.example): `AI4I_HOST` (`0.0.0.0`), `AI4I_PORT` (`8000`), `AI4I_BACKEND` (`auto`/`vllm`/`transformers`/`llamacpp`/`mock`), `AI4I_RERANK_ENABLED` (`0` khi bật VLM), `AI4I_VLM_ENABLED` (`1`), `AI4I_MULTI_THRESHOLD` (`0.62`), `AI4I_LORA_PATH`.
- Nếu lỗi `total_params_b >= 7.0`: kiểm tra `AI4I_RERANK_ENABLED=0` khi `AI4I_VLM_ENABLED=1`.
- Nếu chạy 4GB VRAM bị OOM: đặt `AI4I_MAX_MODEL_LEN=2048`, `AI4I_VLM_N_GPU_LAYERS=0`, `AI4I_EMBED_DEVICE=cpu`.

## 8. Kết quả thực nghiệm & Tài liệu hồ sơ
- `dev.jsonl` (20): **100%** · `ask_docx.jsonl` (10): **100%** · `image_dev.jsonl` (20): **85.0%** (`diagram` 8/10) · `qa_1000_dev.jsonl` (105 Ch 3): **81.90%** · `qa_1000_holdout.jsonl` (92 Ch 5): **79.35%**.
- Báo cáo slide PDF: [submission/report.pdf](submission/report.pdf)
- Chi tiết thực nghiệm & kiểm thử: [submission/evaluation_summary.md](submission/evaluation_summary.md) · [submission/validation.md](submission/validation.md) · [submission/audit.md](submission/audit.md) · [submission/submission_links.md](submission/submission_links.md)
