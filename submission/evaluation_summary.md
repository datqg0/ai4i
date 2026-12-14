# Evaluation Summary — AI4Industry Challenge 2026

## 1. Tập dữ liệu, phân chia và kiểm soát Data Leakage
- **Nguồn tri thức:** Giáo trình *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, `Data-AI4I-Hackathon.pdf`, 271 trang). Chỉ mục hiện tại (`index/chunks.jsonl`) gồm **720 chunks** (569 text, 150 figure kèm nhãn, 1 formula_table).
- **Quy tắc chống rò rỉ nghiêm ngặt (`work/data_clean/prepare_book.py`):**
  - Huấn luyện (`train`): chỉ sử dụng **Chương 1, 2, 4**.
  - Đánh giá tinh chỉnh (`dev`): **Chương 3** (`eval/dev.jsonl`, `eval/qa_1000_dev.jsonl`).
  - Đánh giá tổng quát hóa (`holdout`): **Chương 5** (`eval/qa_1000_holdout.jsonl`).
  - Tập `eval/holdout.jsonl` gốc của BTC được đóng băng hoàn toàn, tuyệt đối không đưa vào huấn luyện hay chọn siêu tham số.
- **Bộ 1,000 câu hỏi chuẩn hóa (`eval/qa_1000.jsonl`):** 1,000 câu duy nhất (`501 single`, `202 multi`, `188 tf`, `109 calc` đã kiểm chứng đáp số qua AST Python sandbox), chia `train=803` (Ch 1,2,4), `dev=105` (Ch 3), `holdout=92` (Ch 5).

## 2. Mô hình & Cấu hình thực nghiệm
- **Mô hình nền (Pretrained):** `Qwen/Qwen3-4B` (`4.02B`), `BAAI/bge-m3` (`0.57B`), `Tesseract-5-vie` (`0.01B`), `Qwen/Qwen3-VL-2B-Instruct` (`2.13B`, bật cho câu hỏi ảnh khi `AI4I_RERANK_ENABLED=0` -> **Tổng 6.73B < 7.0B**).
- **Fine-tuning (LoRA v2 đang dùng cho bản nộp):** QLoRA 4-bit NF4 trên Kaggle (`datqg0/ai4i-qwen3-qlora` v2, 274 mẫu SFT Ch 1/2/4 gồm 117 quiz + 157 chat/abstain/diagram, `lora_rank=16`, `lora_alpha=32`, 2 epochs, 70 steps, avg `train_loss=1.179`), xuất GGUF `models/adapters/ai4i_qwen3_lora.gguf` (66.1 MB).
- **Phần cứng đo cục bộ:** NVIDIA GeForce GTX 1650 (4GB VRAM, Vulkan `llama_cpp_python 0.3.31`), VLM `Qwen3VL-2B-Instruct-Q4_K_M.gguf` chạy fallback CPU (`AI4I_VLM_N_GPU_LAYERS=0`), `AI4I_MAX_MODEL_LEN=2048`, `AI4I_MULTI_THRESHOLD=0.62`, `AI4I_EMBED_DEVICE=cpu`.

## 3. Kết quả thực nghiệm (dữ liệu đo trực tiếp)

| Cấu hình | Tập dữ liệu | Số câu | Accuracy | Hit@k | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| LoRA v1 + Tesseract (no VLM) | `image_dev.jsonl` | 20 | 60.0% (12/20) | 0.50 | 2,683.0 | 4,738.0 |
| **LoRA v2 + VLM + Enriched Index (Round 6)** | `dev.jsonl` | 20 | **100.0% (20/20)** | 0.95 | 2,397.5 | 4,091.0 |
| **LoRA v2 + VLM + Enriched Index (Round 6)** | `ask_docx.jsonl` | 10 | **100.0% (10/10)** | 0.90 | 2,308.5 | 6,018.0 |
| **LoRA v2 + VLM + Enriched Index (Round 6)** | `image_dev.jsonl` | 20 | **85.0% (17/20)** | 0.35 | 11,935.5 | 48,723.0 |
| **LoRA v2 + VLM + Enriched Index (Round 6)** | `solo_arena.jsonl` | 30 | **70.0% (21/30)** | 0.8333 | 2,694.0 | 4,333.0 |
| **LoRA v2 + Enriched Index (text eval)** | `qa_1000_dev.jsonl` (Ch 3) | 105 | **81.90% (86/105)** | 0.9619 | 2,270.0 | 4,072.0 |
| **LoRA v2 + Enriched Index (text eval)** | `qa_1000_holdout.jsonl` (Ch 5) | 92 | **79.35% (73/92)** | 0.7174 | 2,013.0 | 4,107.0 |

### Chi tiết theo từng dạng câu hỏi (`solo_student_r6/summary.json`)
- **`dev.jsonl` (20/20):** `single` 9/9, `multi` 4/4, `tf` 5/5, `calc` 2/2.
- **`ask_docx.jsonl` (10/10):** `single` 5/5, `multi` 2/2, `tf` 2/2, `calc` 1/1.
- **`image_dev.jsonl` (17/20):** `diagram` **8/10 (80%)**, `question_clean` **3/3 (100%)**, `question_noisy` **3/3 (100%)**, `options` **3/4 (75%)** (`mean_ocr_cer = 0.013`).
- **`qa_1000_dev.jsonl` (105):** `single` **95.92% (47/49)**, `tf` **96.67% (29/30)**, `calc` **87.50% (7/8)**, `multi` **16.67% (3/18)**.
- **`qa_1000_holdout.jsonl` (92):** `single` **90.16% (55/61)**, `tf` **92.31% (12/13)**, `calc` **100.0% (2/2)**, `multi` **25.00% (4/16)**.
- **Solo Match Teacher vs Student (80 câu Round 6):** Teacher **69/80 (86.25%)** vs Student **68/80 (85.00%)** (`dev` 20/20 vs 20/20, `ask_docx` 10/10 vs 10/10, `solo_arena` 21/30 vs 21/30, `image_dev` 18/20 vs 17/20).

## 4. Phân tích lỗi & Giới hạn
- **Điểm yếu chính hiện tại (`multi` trên tập `qa_1000`):** Dù `single`, `tf` và `calc` đạt độ chính xác rất cao (`90–100%`), nhánh `multi` trên tập `qa_1000` sinh bởi Qwen2.5-7B vẫn hay chọn dư 1 phương án nhiễu ở ngưỡng `0.62` (tăng lên `0.72` ở Vòng 7 giảm dư nhưng rơi 1 câu đúng trên `solo_arena` nên giữ `0.62`).
- **Benchmark trên GPU T4/vLLM & `eval/holdout.jsonl` gốc:** `CHƯA ĐO` trong bản nộp này do hàng đợi GPU Kaggle `datqg0/ai4i-qwen3-qlora` v3 còn `QUEUED` và quy tắc đóng băng `eval/holdout.jsonl` tới khi chốt cuối.
- **Kế hoạch cải thiện sau khi nộp nhánh:** Hoàn tất LoRA v3 trên Kaggle (`3,149` mẫu SFT bao gồm `qa_1000_train` + sửa lỗi `multi`) và benchmark so sánh trực tiếp LoRA v2 vs v3 trên T4.
