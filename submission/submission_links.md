# AI4I26 — Thông tin nộp bài

> Ghi chú theo hướng dẫn: không điền thông tin đội thi hoặc đường dẫn chưa xác minh; đại diện đội cần rà soát và thay các mục `[cần xác nhận]` / `BLOCKED` trước khi gửi form.

## Thông tin đội thi
- Tên đội: [cần xác nhận]
- Cố vấn: [cần xác nhận / nếu có]
- SĐT Zalo cố vấn: [điền trực tiếp vào form nếu có]
- Thành viên đại diện: [cần xác nhận]
- SĐT Zalo đại diện: [điền trực tiếp vào form]
- Email: [điền trực tiếp vào form]
- Trường/Đại học: [cần xác nhận]

## Link bắt buộc
- LINK FILE DOCKER COMPOSE: `BLOCKED` (chưa đẩy image Docker Hub; file mẫu cấu hình chuẩn nằm tại `https://github.com/datqg0/ai4i/blob/submission/ai4i26-v1/docker-compose.yml`, cần thay `DOCKERHUB_USERNAME`)
- LINK FILE BÁO CÁO SLIDE PDF: `https://github.com/datqg0/ai4i/blob/submission/ai4i26-v1/submission/report.pdf` (xuất bản nội bộ từ [report_source.html](report_source.html))
- LINK GITHUB/SOURCE CODE: `https://github.com/datqg0/ai4i/tree/submission/ai4i26-v1`

## Tài liệu kèm theo
- Docker Hub: `BLOCKED` (chưa đăng nhập Docker Hub / chưa chạy daemon trên máy build; xem hướng dẫn phát hành ở [validation.md](validation.md))
- Image/tag dự kiến: `DOCKERHUB_USERNAME/ai4i26-rag:v1.0.0`
- Digest: `PENDING` (chỉ điền digest remote sau `docker push` thành công)
- Source branch: `submission/ai4i26-v1`
- README: `https://github.com/datqg0/ai4i/blob/submission/ai4i26-v1/README.md`
- Evaluation/validation: [evaluation_summary.md](evaluation_summary.md) · [validation.md](validation.md)
- Audit repository: [audit.md](audit.md)

## Câu hỏi cho BTC
- Xác nhận từ thể lệ chính thức (Google Docs / Form — hiện `CHƯA XÁC MINH`): giới hạn dung lượng image Docker tối đa, timeout từng truy vấn trên máy chấm và có cho phép dùng GGUF + `llama-cpp-python` thay cho vLLM khi nộp hay không.

## Trạng thái
- Docker build: `BLOCKED` (Docker Desktop Linux Engine daemon chưa chạy trên máy hiện tại)
- Docker Hub push: `BLOCKED` (chưa đăng nhập Docker Hub / chưa xác nhận `DOCKERHUB_USERNAME`)
- Pull + Compose smoke test: `BLOCKED` (phụ thuộc bước build & push ở trên; `docker compose config` đã `PASS`)
- PDF render & review: `PASS` (đã xuất và kiểm tra 12 trang `submission/report.pdf` qua headless Chrome)
- GitHub push: `PENDING` (đang chuẩn bị push lên nhánh `submission/ai4i26-v1`)
- Kiểm tra quyền truy cập tất cả link: `PENDING`
- Form đã nộp: `PENDING` (đội thi tự kiểm tra và bấm gửi)
