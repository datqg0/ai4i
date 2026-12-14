"""Generate an editable 12-slide 16:9 PowerPoint deck (submission/report_source.pptx)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = ROOT / "submission" / "report_source.pptx"

NAVY = RGBColor(11, 31, 58)
BLUE = RGBColor(29, 78, 216)
SKY = RGBColor(239, 246, 255)
SKY_BORDER = RGBColor(191, 219, 254)
SLATE_BG = RGBColor(248, 250, 252)
BORDER = RGBColor(203, 213, 225)
TEXT = RGBColor(15, 23, 42)
MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(255, 255, 255)
GREEN_BG = RGBColor(240, 253, 244)
GREEN_BORDER = RGBColor(5, 150, 105)
AMBER_BG = RGBColor(255, 251, 235)
AMBER_BORDER = RGBColor(217, 119, 6)
FONT = "Segoe UI"


def _add_header_footer(slide, title: str, tag: str, page_no: int, total_pages: int = 12) -> None:
    # Top title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.32), Inches(9.8), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Tag pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.65), Inches(0.36), Inches(2.1), Inches(0.4))
    pill.fill.solid()
    pill.fill.fore_color.rgb = SKY
    pill.line.color.rgb = SKY_BORDER
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pp.text = tag
    pp.font.name = FONT
    pp.font.size = Pt(11)
    pp.font.bold = True
    pp.font.color.rgb = BLUE

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.95), Inches(12.23), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(8.0), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "AI4Industry Challenge 2026 (AI4I26) · Offline RAG + SLM (< 7.0B)"
    fp.font.name = FONT
    fp.font.size = Pt(10)
    fp.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(11.3), Inches(7.05), Inches(1.48), Inches(0.3))
    pgp = pg.text_frame.paragraphs[0]
    pgp.alignment = PP_ALIGN.RIGHT
    pgp.text = f"Slide {page_no} / {total_pages}"
    pgp.font.name = FONT
    pgp.font.size = Pt(10)
    pgp.font.color.rgb = MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    fill_rgb: RGBColor = SLATE_BG,
    border_rgb: RGBColor = BORDER,
    accent_rgb: RGBColor | None = BLUE,
    font_size: int = 13,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.03
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = border_rgb
    box.line.width = Pt(1.2)

    if accent_rgb is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.06), Inches(0.07), Inches(height - 0.12))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_rgb
        bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.36), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT
        p.space_after = Pt(5)


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: int = 11,
) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else SLATE_BG
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT
            p.font.size = Pt(font_size)
            p.font.color.rgb = TEXT


def _add_diagram_box(slide, left: float, top: float, w: float, h: float, title: str, lines: list[str], fill: RGBColor, border: RGBColor, title_rgb: RGBColor = NAVY, text_rgb: RGBColor = TEXT) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = border
    box.line.width = Pt(1.8)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = title_rgb
    for ln in lines:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.text = ln
        p.font.name = FONT
        p.font.size = Pt(11)
        p.font.color.rgb = text_rgb


def _render_eval_chart(out_png: Path) -> None:
    labels = ["image_dev\n(LoRA v1, no VLM)", "image_dev\n(LoRA v2+VLM)", "qa_1000_holdout\n(Ch 5, 92 câu)", "qa_1000_dev\n(Ch 3, 105 câu)", "dev / ask_docx\n(LoRA v2+VLM)"]
    vals = [60.0, 85.0, 79.35, 81.90, 100.0]
    colors = ["#94a3b8", "#2563eb", "#0ea5e9", "#0284c7", "#059669"]

    fig, ax = plt.subplots(figsize=(6.1, 3.6), dpi=220)
    bars = ax.bar(labels, vals, color=colors, width=0.56, edgecolor="#0f172a", linewidth=0.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Exact-match Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("Hiệu năng đo thực tế (GTX 1650 Vulkan, offline <7B)", fontsize=11, fontweight="bold", color="#0b1f3a")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", labelsize=8.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def build_pptx(out_path: Path = OUT_PPTX) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = NAVY

    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.1), Inches(6.2), Inches(0.45))
    pill.fill.solid()
    pill.fill.fore_color.rgb = RGBColor(22, 78, 128)
    pill.line.color.rgb = RGBColor(56, 189, 248)
    p = pill.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = "AI4Industry Challenge 2026 (AI4I26) · Offline RAG + SLM (< 7.0B)"
    p.font.name = FONT
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = WHITE

    tbox = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.6), Inches(1.6))
    tf = tbox.text_frame
    tf.word_wrap = True
    tp = tf.paragraphs[0]
    tp.text = "Hệ thống Hỏi–Đáp Kỹ thuật Công nghiệp\nĐa phương thức Offline"
    tp.font.name = FONT
    tp.font.size = Pt(38)
    tp.font.bold = True
    tp.font.color.rgb = WHITE

    sub = s1.shapes.add_textbox(Inches(0.8), Inches(3.5), Inches(11.2), Inches(0.9))
    sf = sub.text_frame
    sf.word_wrap = True
    sp = sf.paragraphs[0]
    sp.text = "Qwen3-4B (QLoRA) + BAAI/bge-m3 Hybrid Retrieval + Tesseract OCR + Qwen3-VL-2B + AST Python Sandbox cho giáo trình Mạng truyền thông công nghiệp"
    sp.font.name = FONT
    sp.font.size = Pt(17)
    sp.font.color.rgb = RGBColor(219, 234, 254)

    metas = [
        ("Đội thi / Đại diện:", "[CẦN XÁC NHẬN]"),
        ("Trường / Cố vấn:", "[CẦN XÁC NHẬN]"),
        ("Tổng tham số gốc:", "6.73B < 7.0B (tuân thủ quy định)"),
        ("GitHub Branch:", "github.com/datqg0/ai4i (submission/ai4i26-v1)"),
    ]
    for idx, (k, v) in enumerate(metas):
        col = idx % 2
        row = idx // 2
        mb = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8 + col * 5.6), Inches(4.75 + row * 0.95), Inches(5.3), Inches(0.75))
        mb.fill.solid()
        mb.fill.fore_color.rgb = RGBColor(23, 52, 92)
        mb.line.color.rgb = RGBColor(71, 108, 155)
        mtf = mb.text_frame
        mtf.vertical_anchor = MSO_ANCHOR.MIDDLE
        mp = mtf.paragraphs[0]
        mp.text = f"{k} {v}"
        mp.font.name = FONT
        mp.font.size = Pt(13)
        mp.font.color.rgb = WHITE

    # Slide 2: Problem & I/O
    s2 = prs.slides.add_slide(blank)
    _add_header_footer(s2, "2. Bài toán công nghiệp, Mục tiêu & Giao diện I/O", "Mục tiêu & Phạm vi", 2)
    kpis = [("100%", "Vận hành Offline"), ("6.73B < 7B", "Ngân sách tham số"), ("4 dạng + Chat", "Single/Multi/TF/Calc"), ("720", "Chunks giáo trình & hình")]
    for i, (kv, kl) in enumerate(kpis):
        kb = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55 + i * 3.12), Inches(1.2), Inches(2.9), Inches(1.1))
        kb.fill.solid()
        kb.fill.fore_color.rgb = SKY
        kb.line.color.rgb = SKY_BORDER
        ktf = kb.text_frame
        ktf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p1 = ktf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = kv
        p1.font.name = FONT
        p1.font.size = Pt(22)
        p1.font.bold = True
        p1.font.color.rgb = BLUE
        p2 = ktf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.text = kl
        p2.font.name = FONT
        p2.font.size = Pt(11)
        p2.font.color.rgb = TEXT

    _add_card(
        s2, 0.55, 2.55, 5.95, 4.2, "Thách thức của bài toán",
        [
            "Tri thức gốc từ bản scan PDF 271 trang (Hoàng Minh Sơn) chứa nhiều ký hiệu, công thức toán và sơ đồ cấu trúc mạng.",
            "Yêu cầu trả lời chính xác cả 4 dạng trắc nghiệm (1 đáp án, nhiều đáp án, Đúng/Sai, tính toán định lượng) và chat tự do.",
            "Ảnh đầu vào đa dạng: sơ đồ không chữ, ảnh đề chụp nghiêng/mờ và ảnh chứa phương án.",
        ],
    )
    _add_card(
        s2, 6.8, 2.55, 5.98, 4.2, "Giao diện HTTP & CLI chuẩn hóa",
        [
            "GET /health (200 ok / 503 starting) và GET /info công bố danh mục & total_params_b < 7.0.",
            "POST /answer nhận {question, options, type, images} trả {answer, type, confidence, sources, explanation}.",
            "POST /chat hỗ trợ hội thoại nhiều lượt, ảnh kèm theo và nút \"Bỏ giải thích\" (explain: false) tăng tốc độ trả lời.",
            "Batch CLI offline: python -m src.infer --input q.jsonl --output a.jsonl.",
        ],
    )

    # Slide 3: Data & Anti-Leakage
    s3 = prs.slides.add_slide(blank)
    _add_header_footer(s3, "3. Dữ liệu, Tiền xử lý & Kiểm soát Data Leakage", "Data Engineering", 3)
    _add_card(
        s3, 0.55, 1.25, 5.85, 5.45, "Làm sạch giáo trình & Làm giàu chỉ mục",
        [
            "Trích xuất 271 trang PDF giữ nguyên số trang sách thật (page_start) để trích dẫn chính xác [Trang N].",
            "Lập chỉ mục riêng 150 chunk hình/sơ đồ (bổ sung nhãn giao thức Hình 2.18, tầng OSI Repeater/Router) + 1 bảng công thức -> tổng 720 chunks.",
            "Sinh câu hỏi tổng hợp doc2query cho văn bản và từ điển sửa lỗi OCR tiếng Việt (index/glossary.json).",
            "Phân tách chương nghiêm ngặt: Chương 1, 2, 4 cho Train; Chương 3 cho Dev; Chương 5 cho Holdout.",
            "Loại bỏ trùng lặp câu hỏi và khóa cứng eval/holdout.jsonl gốc.",
        ],
    )
    _add_table(
        s3, 6.65, 1.25, 6.13, 4.4,
        ["Tập dữ liệu / Thành phần", "Số lượng", "Vai trò & Ràng buộc"],
        [
            ["index/chunks.jsonl", "720 chunks", "569 text + 150 figure + 1 formula"],
            ["qa_1000_train (Ch 1, 2, 4)", "803 câu", "Huấn luyện SFT (0% rò rỉ Ch 3 & 5)"],
            ["qa_1000_dev (Ch 3)", "105 câu", "Đánh giá & hiệu chỉnh ngưỡng"],
            ["qa_1000_holdout (Ch 5)", "92 câu", "Đánh giá tổng quát hóa cuối"],
            ["Cơ cấu 1,000 câu duy nhất", "501/202/188/109", "Single / Multi / TF / Calc (AST verified)"],
            ["eval/holdout.jsonl (gốc)", "Đóng băng", "Không dùng train hay tinh chỉnh"],
        ],
        col_widths=[2.25, 1.35, 2.53],
    )

    # Slide 4: Architecture Diagram (native PowerPoint shapes)
    s4 = prs.slides.add_slide(blank)
    _add_header_footer(s4, "4. Kiến trúc tổng thể hệ thống RAG + SLM + VLM", "Architecture", 4)
    _add_diagram_box(s4, 0.55, 2.85, 2.05, 1.7, "Input Request", ["POST /answer | /chat", "CLI src.infer", "Text + Options + Images"], SKY, BLUE)
    _add_diagram_box(s4, 3.15, 1.35, 2.7, 1.5, "OCR & VLM Fallback", ["Tesseract-vie + Glossary", "Qwen3-VL-2B (2.13B)", "Đếm chu kỳ sóng, đọc nhãn"], GREEN_BG, GREEN_BORDER, RGBColor(6, 95, 70))
    _add_diagram_box(s4, 3.15, 3.15, 2.7, 1.1, "Rule Router", ["single / multi / tf / calc"], AMBER_BG, AMBER_BORDER, RGBColor(146, 64, 14))
    _add_diagram_box(s4, 3.15, 4.55, 2.7, 1.75, "Hybrid Retriever", ["720 chunks (Text+Figure)", "Dual BM25 + FAISS (bge-m3)", "RRF + Figure Label Match"], SKY, BLUE)

    _add_diagram_box(s4, 6.45, 1.7, 3.5, 4.3, "Qwen3-4B + LoRA v2 (4.02B)", [
        "• Single & TF: 1-pass constrained logprobs",
        "  (low-conf thinking retry fallback)",
        "",
        "• Multi: Batch Y/N (threshold = 0.62)",
        "  lọc phương án gây nhiễu",
        "",
        "• Calc: Sinh mã Python + AST Sandbox",
        "  chuẩn hóa đơn vị đo",
    ], SLATE_BG, NAVY)
    _add_diagram_box(s4, 10.5, 2.85, 2.28, 1.7, "JSON / Web UI", ["answer + confidence", "sources [Trang N]", "explain: true / false"], NAVY, BLUE, WHITE, RGBColor(226, 232, 240))

    # Arrows as chevron/right-arrow small indicators
    for ax, ay in [(2.7, 3.55), (6.0, 2.1), (6.0, 3.55), (6.0, 5.2), (10.05, 3.55)]:
        arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(ay), Inches(0.32), Inches(0.24))
        arr.fill.solid()
        arr.fill.fore_color.rgb = BLUE
        arr.line.fill.background()

    # Slide 5: Model Budget <7B
    s5 = prs.slides.add_slide(blank)
    _add_header_footer(s5, "5. Lựa chọn mô hình & Tuân thủ giới hạn < 7.0B tham số", "Model Budget", 5)
    _add_table(
        s5, 0.55, 1.3, 6.45, 4.2,
        ["Thành phần", "Model thực tế", "Tham số", "Vai trò"],
        [
            ["LLM chính", "Qwen/Qwen3-4B + LoRA v2", "4.02B", "Suy luận & sinh code"],
            ["Embedding", "BAAI/bge-m3", "0.57B", "Truy xuất FAISS dense"],
            ["OCR", "Tesseract-5-vie", "0.01B", "Nhận dạng chữ tiếng Việt"],
            ["VLM", "Qwen/Qwen3-VL-2B-Instruct", "2.13B", "Đọc sơ đồ & đồ thị sóng"],
            ["Reranker", "Tắt khi bật VLM", "0.00B", "Giữ tổng an toàn < 7.0B"],
            ["Tổng cộng", "Cấu hình nộp chuẩn", "6.73B", "ĐẠT (< 7.0B)"],
        ],
        col_widths=[1.35, 2.4, 0.9, 1.8],
    )
    _add_card(
        s5, 7.25, 1.3, 5.53, 5.2, "Cơ chế đảm bảo tuân thủ",
        [
            "OfflineVLM.__init__ và endpoint /info kiểm tra trực tiếp tổng tham số gốc; từ chối khởi động nếu bật đồng thời Reranker + VLM >= 7.0B.",
            "Hỗ trợ đa backend: vllm / transformers trên GPU lớn CUDA 12.4 và llamacpp (GGUF Q4_K_M + LoRA) trên GPU 4GB VRAM.",
            "tests/test_compliance.py quét toàn bộ src/ xác nhận không có API ngoài và ngân sách < 7.0B.",
        ],
    )

    # Slide 6: Training & Fine-tuning
    s6 = prs.slides.add_slide(blank)
    _add_header_footer(s6, "6. Huấn luyện QLoRA & Chu trình Luyện tập Solo", "Fine-tuning", 6)
    _add_card(
        s6, 0.55, 1.3, 5.95, 5.3, "Bản LoRA v2 đang phát hành (Kaggle COMPLETE)",
        [
            "Kernel: datqg0/ai4i-qwen3-qlora (LlamaFactory 0.9.5, NF4 4-bit).",
            "Dữ liệu: 274 mẫu SFT thuần Chương 1, 2, 4 (117 quiz + 157 chat grounded, abstention & diagram).",
            "Siêu tham số: lora_rank=16, lora_alpha=32, lora_target=all, 2 epochs (70 steps), avg train_loss = 1.179.",
            "Xuất GGUF: models/adapters/ai4i_qwen3_lora.gguf (66.1 MB) phục vụ suy luận tốc độ cao.",
        ],
    )
    _add_card(
        s6, 6.8, 1.3, 5.98, 5.3, "Kế hoạch Train tiếp sau khi nộp nhánh (LoRA v3)",
        [
            "Tập SFT v3 (3,149 mẫu): Gộp SFT v2 + 803 câu qa_1000_train (Chương 1, 2, 4), lọc rò rỉ 0% qua prepare_sft_v3.py.",
            "Cấu hình đề xuất v3: lr=4e-5, 1.0 epoch nhằm nâng độ chính xác nhóm multi mà không quên chat/calc.",
            "Trạng thái: Dataset datqg0/ai4i-qwen3-sft-input đã ready; job training v3 đang ở hàng đợi QUEUED trên Kaggle.",
        ],
    )

    # Slide 7: Evaluation Methodology
    s7 = prs.slides.add_slide(blank)
    _add_header_footer(s7, "7. Phương pháp đánh giá, Baseline & Solo Arena", "Evaluation", 7)
    _add_card(
        s7, 0.55, 1.3, 5.95, 5.3, "Bộ dữ liệu đánh giá phân tầng",
        [
            "dev.jsonl (20 câu Ch 3) & ask_docx.jsonl (10 câu): đánh giá hiểu văn bản, logic & tính toán.",
            "image_dev.jsonl (20 câu): 10 sơ đồ giáo trình + 3 ảnh đề sạch + 3 ảnh nghiêng/mờ + 4 ảnh phương án.",
            "qa_1000_dev.jsonl (105 câu Ch 3) & qa_1000_holdout.jsonl (92 câu Ch 5): đánh giá diện rộng toàn sách.",
            "solo_arena.jsonl (30 câu khó Ch 3 & Ch 5): đối đầu ẩn đáp án giữa Teacher và Student.",
        ],
    )
    _add_card(
        s7, 6.8, 1.3, 5.98, 5.3, "Chỉ số đo lường thực tế",
        [
            "Accuracy tổng thể và tách riêng theo 4 dạng (single / multi / tf / calc) và từng nhóm ảnh.",
            "Retrieval Hit@k: tỷ lệ trang nguồn thật nằm trong top-k chunk truy xuất.",
            "OCR CER: Character Error Rate trên câu hỏi có văn bản ảnh.",
            "Latency p50 / p95 (ms) đo trực tiếp qua eval/run_eval.py trên GTX 1650 Vulkan.",
        ],
    )

    # Slide 8: Results + Matplotlib Chart
    s8 = prs.slides.add_slide(blank)
    _add_header_footer(s8, "8. Kết quả thực nghiệm & So sánh trực tiếp", "Benchmarks", 8)
    with tempfile.TemporaryDirectory() as tmpd:
        chart_png = Path(tmpd) / "eval_chart.png"
        _render_eval_chart(chart_png)
        s8.shapes.add_picture(str(chart_png), Inches(0.55), Inches(1.25), width=Inches(6.25))

    _add_table(
        s8, 6.95, 1.25, 5.83, 3.25,
        ["Tập đánh giá", "Acc", "Hit@k", "p50 (ms)"],
        [
            ["dev.jsonl (20)", "100.0%", "0.95", "2,398"],
            ["ask_docx.jsonl (10)", "100.0%", "0.90", "2,309"],
            ["image_dev (20, VLM)", "85.0%", "0.35", "11,936"],
            ["solo_arena (30)", "70.0%", "0.83", "2,694"],
            ["qa_1000_dev (105 Ch3)", "81.90%", "0.96", "2,270"],
            ["qa_1000_holdout (92 Ch5)", "79.35%", "0.72", "2,013"],
        ],
        col_widths=[2.33, 1.05, 1.05, 1.4],
        font_size=11,
    )
    _add_card(
        s8, 6.95, 4.7, 5.83, 2.05, "Nhận xét nổi bật (GTX 1650 Vulkan)",
        [
            "Độ chính xác sơ đồ tăng gấp đôi: 4/10 (không VLM) -> 8/10 (80%).",
            "Nhóm calc đạt 100% trên dev, ask_docx, image_dev & solo_arena (7/7).",
            "Đối đầu 80 câu Solo Round 6: Student 85.0% vs Teacher 86.25% (cách 1 câu).",
        ],
        fill_rgb=GREEN_BG, border_rgb=GREEN_BORDER, accent_rgb=GREEN_BORDER, font_size=11,
    )

    # Slide 9: Docker & Deployment
    s9 = prs.slides.add_slide(blank)
    _add_header_footer(s9, "9. Đóng gói Docker, Docker Compose & Phát hành", "Deployment", 9)
    _add_card(
        s9, 0.55, 1.3, 5.95, 5.3, "Kiến trúc Docker Offline (< 7.0B)",
        [
            "Dockerfile dựa trên nvidia/cuda:12.4.1-runtime-ubuntu22.04, cài Tesseract tiếng Việt và requirements.lock.",
            "Đặt sẵn biến offline (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1), bind 0.0.0.0:8000, bật VLM 2.13B & tắt reranker (6.73B < 7.0B).",
            "docker-compose.yml sử dụng tag bất biến DOCKERHUB_USERNAME/ai4i26-rag:v1.0.0 (không dùng build: .).",
            "Kiểm tra schema docker compose config: PASS.",
        ],
    )
    _add_card(
        s9, 6.8, 1.3, 5.98, 5.3, "Trạng thái hiện tại & Các bước phát hành",
        [
            "GitHub: Đã đẩy đầy đủ mã nguồn, Dockerfiles, scripts & báo cáo lên nhánh submission/ai4i26-v1 (b73a056).",
            "Docker Hub Push: Đang chờ bật Docker Desktop daemon & đăng nhập tài khoản Docker Hub (BLOCKED tại thời điểm tạo file).",
            "Quy trình hoàn tất cho đội: Bật Docker Desktop -> docker login -> build & docker push tag v1.0.0 -> chạy smoke_test.py --url -> điền tag/digest vào docker-compose.yml.",
        ],
        fill_rgb=AMBER_BG, border_rgb=AMBER_BORDER, accent_rgb=AMBER_BORDER,
    )

    # Slide 10: Demo
    s10 = prs.slides.add_slide(blank)
    _add_header_footer(s10, "10. Minh họa Input/Output thực tế & Kiểm thử API", "Demo", 10)
    _add_card(
        s10, 0.55, 1.3, 6.1, 2.55, "Request mẫu POST /answer (calc)",
        [
            'question: "Một kênh băng thông 4 kHz cần đạt giới hạn lý thuyết 24 kbit/s. Theo Shannon, tỷ lệ công suất S/N tuyến tính bằng bao nhiêu?"',
            'options: {"A": "63", "B": "15", "C": "31", "D": "64"}, type: "calc"',
        ],
        font_size=12,
    )
    _add_card(
        s10, 0.55, 4.05, 6.1, 2.55, "Response thực tế (sandbox Python xác minh)",
        [
            'answer: ["A"], type: "calc", confidence: 0.95',
            'sources: [{"page": 69, "chunk_id": "p-084-01"}]',
            "Mã Python tính 2**(24/4)-1 = 63 chạy an toàn trong AST sandbox.",
        ],
        fill_rgb=GREEN_BG, border_rgb=GREEN_BORDER, accent_rgb=GREEN_BORDER, font_size=12,
    )
    _add_card(
        s10, 6.9, 1.3, 5.88, 5.3, "Web UI & Kết quả Smoke Test",
        [
            "Khởi chạy nhanh bằng .\\run_finetuned.cmd hoặc Docker Compose tại http://127.0.0.1:8000/.",
            "Tích hợp nút \"Bỏ giải thích\" (explain: false) trên Web UI để trả lời nhanh 1–2 câu khi cần tốc độ.",
            "scripts/smoke_test.py --direct: PASS (/health, /info, /answer, /chat trả HTTP 200).",
            "tests/: 51/51 unit & compliance tests PASS.",
        ],
    )

    # Slide 11: Optimization & Roadmap
    s11 = prs.slides.add_slide(blank)
    _add_header_footer(s11, "11. Tối ưu kỹ thuật, Hạn chế & Hướng phát triển", "Roadmap", 11)
    _add_card(
        s11, 0.55, 1.3, 5.95, 5.3, "Các tối ưu đã chứng minh hiệu quả",
        [
            "Lọc figure khỏi truy vấn văn bản thuần & chỉ lấy nhãn kỹ thuật từ VLM -> loại bỏ nhiễu truy xuất ở img-003, img-008.",
            "Prompt VLM đếm số chu kỳ sóng bit 0/1 & đọc cặp vật liệu (Cu, PVC, PE) -> giải đúng dạng sóng FSK & cáp đồng trục.",
            "Làm sạch bộ 1,000 câu (loại 11 câu trùng từ phép lấy mẫu) đảm bảo 1,000/1,000 câu duy nhất.",
        ],
    )
    _add_card(
        s11, 6.8, 1.3, 5.98, 5.3, "Hạn chế & Bước tiếp theo",
        [
            "Trên GPU 4GB VRAM (GTX 1650), VLM chạy CPU fallback (~12s/ảnh); khi nộp trên GPU lớn (>=16GB VRAM) VLM & LLM chạy CUDA nhanh hơn đáng kể.",
            "Nhóm câu multi trên qa_1000 còn hay chọn dư 1 phương án gây nhiễu.",
            "Ngay sau khi hoàn tất đẩy Docker Hub bản nộp v1.0.0: tiếp tục train LoRA v3 trên Kaggle (3,149 mẫu) và đấu Solo để vượt hẳn Teacher.",
        ],
    )

    # Slide 12: Conclusion
    s12 = prs.slides.add_slide(blank)
    _add_header_footer(s12, "12. Kết luận, Tài liệu tham khảo & Liên kết", "Kết luận", 12)
    _add_card(
        s12, 0.55, 1.3, 5.95, 5.3, "Tổng kết hồ sơ nộp bài",
        [
            "Hệ thống hoàn chỉnh 100% offline, tổng tham số 6.73B < 7.0B được kiểm tra tự động.",
            "51/51 unit tests PASS, smoke test PASS, đạt 100% trên dev & ask_docx, 85% trên image_dev.",
            "Đầy đủ tài liệu tái lập, Dockerfiles và mã nguồn trên nhánh submission/ai4i26-v1.",
        ],
        fill_rgb=GREEN_BG, border_rgb=GREEN_BORDER, accent_rgb=GREEN_BORDER,
    )
    _add_card(
        s12, 6.8, 1.3, 5.98, 5.3, "Tài liệu tham khảo & Liên kết chính",
        [
            "Giáo trình: Hoàng Minh Sơn (2006), Mạng truyền thông công nghiệp.",
            "Models: Qwen/Qwen3-4B (Apache-2.0), Qwen/Qwen3-VL-2B-Instruct (Apache-2.0), BAAI/bge-m3 (MIT).",
            "GitHub: https://github.com/datqg0/ai4i/tree/submission/ai4i26-v1",
            "Tài liệu trong repo: submission/audit.md, evaluation_summary.md, validation.md, submission_links.md, report.pdf.",
        ],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_pptx()
    print(f"Generated {p} ({p.stat().st_size} bytes)")
