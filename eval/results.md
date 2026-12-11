# Evaluation Results Log

Ghi lại mỗi thay đổi trên tập `dev` (chỉ giữ thay đổi tăng điểm). Tập `holdout` chỉ chạy một lần lúc freeze (15/12).

| Date | Run / Config | Dataset | Acc | Single | Multi | TF | Calc | Hit@k | p50 (ms) | p95 (ms) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2026-12-10 | Initial scaffold | `sample_dev.jsonl` | - | - | - | - | - | - | - | - | Baseline framework ready |
| 2026-12-11 | Qwen3-4B Q4_K_M + BM25, GTX 1650 | [ask_docx.jsonl](ask_docx.jsonl) | 10/10 | 5/5 | 2/2 | 2/2 | 1/1 | 10/10 | 2298 | 6559 | [Trước fine-tune](baseline_qwen3_gtx1650/ask_docx.metrics.json) |
| 2026-12-11 | Qwen3-4B Q4_K_M + BM25, GTX 1650 | [dev.jsonl](dev.jsonl) | 20/20 | 9/9 | 4/4 | 5/5 | 2/2 | 20/20 | 2117 | 4858 | [Trước fine-tune](baseline_qwen3_gtx1650/dev.metrics.json) |
| 2026-12-11 | Qwen3-4B Q4_K_M + LoRA Kaggle v1 + BM25, GTX 1650 | [ask_docx.jsonl](ask_docx.jsonl) | 10/10 | 5/5 | 2/2 | 2/2 | 1/1 | 10/10 | 2616 | 7581 | [Sau fine-tune](finetuned_qwen3_gtx1650/ask_docx.metrics.json) |
| 2026-12-11 | Qwen3-4B Q4_K_M + LoRA Kaggle v1 + BM25, GTX 1650 | [dev.jsonl](dev.jsonl) | 19/20 | 9/9 | 4/4 | 5/5 | 1/2 | 20/20 | 2419.5 | 4154 | [Sau fine-tune](finetuned_qwen3_gtx1650/dev.metrics.json) |

Hit@k đếm câu mà ít nhất một đoạn nguồn đã xác minh xuất hiện trong các đoạn truy xuất. Pipeline lấy tối đa 4 đoạn cho câu chọn nhiều và 3 đoạn cho các dạng còn lại. Lần đo dùng ngữ cảnh 2048 token và tắt bước suy luận lại cho câu chọn một có độ tin cậy thấp.

Job Kaggle v1 chạy QLoRA 4-bit NF4, rank 8, một epoch trên 117 mẫu và hoàn tất 15 bước tối ưu. Thời gian huấn luyện là 149 giây, với train loss trung bình 5,4179. [Job Kaggle](https://www.kaggle.com/code/datqg0/ai4i-qwen3-qlora)

Ở câu `dev-020`, RAG truy xuất đúng đoạn công thức Shannon. Mã sinh ra dùng `exp((C / B) / log(2)) - 1`, khiến bước tính đáp số đi sai. Đáp số từ `2 ** (C / B) - 1` là 63. [Dự đoán từng câu ở tập dev](finetuned_qwen3_gtx1650/dev.predictions.jsonl)

## Bộ câu hỏi có ảnh

Qwen3-4B với adapter Kaggle v1, BM25 và Tesseract tiếng Việt chạy bộ [image_dev.jsonl](image_dev.jsonl) qua API trên GTX 1650. Mọi yêu cầu đều trả HTTP 200. Kết quả là 12/20 câu đúng, 10/20 câu truy xuất được đoạn nguồn đối chiếu và thời gian trung vị 2,68 giây mỗi câu. [Số liệu](finetuned_qwen3_gtx1650/image_dev.metrics.json) · [Dự đoán từng câu](finetuned_qwen3_gtx1650/image_dev.predictions.jsonl)

| Dạng ảnh | Đúng |
|---|---:|
| Sơ đồ gốc từ giáo trình | 4/10 |
| Ảnh đề rõ | 2/3 |
| Ảnh đề có nghiêng và làm mờ nhẹ | 3/3 |
| Ảnh phương án trả lời | 3/4 |

Lượt chạy dùng OCR để đọc chữ và nhãn trong ảnh. Mô hình xử lý ảnh chuyên biệt đang tắt. Ở câu `img-006`, OCR nhận được dãy bít trong hình FSK. Mô hình lại chọn sai quan hệ tần số vì bài hỏi cần đọc số dao động trong dạng sóng. Ở `img-019`, OCR đọc đủ tên các giao thức, còn mô hình chọn thêm SMTP vào lớp Internet.
