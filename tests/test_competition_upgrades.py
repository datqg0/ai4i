import io
import json
import struct
import time
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from src.answer import answer_calc, answer_multi, answer_tf, context_char_budget
from src.config import MAX_PARAMS_EXACT, Settings
from src.figure_matcher import FigureMatcher
from src.llm_engine import LLMEngine
from src.retrieve import HybridRetriever
from src.router import route
from src.sandbox import match_numeric_to_option
from tools.audit_params import audit_models_dir, count_safetensors_params
from tools.build_figure_index import build_figure_index
from tools.download_models import validate_model_id_under_7b


def _write_fake_safetensors(path: Path, shapes: dict[str, list[int]]) -> None:
    header = {
        name: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]}
        for name, shape in shapes.items()
    }
    raw_header = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)


def test_audit_params_exact_7b_boundary(tmp_path: Path):
    llm_st = tmp_path / "llm" / "model.safetensors"
    _write_fake_safetensors(llm_st, {"w": [6_990_000_000]})
    assert count_safetensors_params(llm_st) == 6_990_000_000

    # 6,990,000,000 + 10,000,000 (Tesseract) == exactly 7,000,000,000 -> compliant
    rep_ok = audit_models_dir(tmp_path, include_tesseract=True)
    assert rep_ok["total_params_exact"] == MAX_PARAMS_EXACT
    assert rep_ok["compliant"] is True

    # +1 parameter over 7,000,000,000 -> MUST fail
    _write_fake_safetensors(llm_st, {"w": [6_990_000_001]})
    rep_bad = audit_models_dir(tmp_path, include_tesseract=True)
    assert rep_bad["total_params_exact"] == MAX_PARAMS_EXACT + 1
    assert rep_bad["compliant"] is False


def test_disallowed_7b_plus_models_rejected():
    with pytest.raises(ValueError, match="NOT compliant"):
        validate_model_id_under_7b("Qwen/Qwen2.5-7B-Instruct")
    with pytest.raises(ValueError, match="NOT compliant"):
        validate_model_id_under_7b("mistralai/Mistral-7B-Instruct-v0.3")
    validate_model_id_under_7b("Qwen/Qwen3-4B")
    validate_model_id_under_7b("Qwen/Qwen3-VL-4B-Instruct")


def test_router_covers_all_sample_question_patterns():
    assert route(
        "Trong mô hình phân cấp chức năng của một công ty sản xuất công nghiệp, thứ tự các cấp mạng đi từ dưới lên trên là gì?",
        {"A": "Bus trường -> Bus hệ thống", "B": "Ngược lại"},
    ) == "single"
    assert route(
        "Những hệ thống nào sau đây thuộc nhóm bus trường hoặc bus cảm biến/chấp hành được sử dụng rộng rãi?",
        {"A": "PROFIBUS", "B": "ATM"},
    ) == "multi"
    assert route(
        "Thời gian bit (hay chu kỳ bit TB) được xác định như thế nào theo tốc độ bit v?",
        {"A": "TB = 1 / v", "B": "TB = v^2"},
    ) == "single"
    assert route(
        "Một tuyến cáp dùng Polyethylen (e=2,3) dài l = 600 m, v = 500 kbit/s. Tỷ số TS/TB bằng bao nhiêu?",
        {"A": "1,5", "B": "0,5"},
    ) == "calc"
    assert route(
        "Mạng truyền thông công nghiệp sử dụng kỹ thuật truyền thông số và truyền bit nối tiếp.",
        {"A": "Đúng", "B": "Sai"},
    ) == "tf"


def test_sandbox_prefers_primary_number_over_parenthetical_values():
    options = {
        "A": "1,5 (nghĩa là TS = 3 μs và TB = 2 μs)",
        "B": "0,5 (nghĩa là TS = 1 μs và TB = 2 μs)",
        "C": "3,0 (nghĩa là TS = 6 μs và TB = 2 μs)",
        "D": "0,15 (nghĩa là TS = 0,3 μs và TB = 2 μs)",
    }
    key, conf = match_numeric_to_option(1.5, options)
    assert key == "A"
    assert conf > 0.9

    # Even if computed is 3.0, it must pick C (primary 3.0), not A (which only has 3 inside parentheses)
    key2, _ = match_numeric_to_option(3.0, options)
    assert key2 == "C"


def test_answer_calc_retry_loop_recovers_on_second_attempt(monkeypatch):
    settings = Settings(backend="mock", calc_max_retries=2, max_model_len=8192)
    assert context_char_budget(settings) == 8500

    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    replies = iter([
        "```python\nresult = 999\n```",  # mismatched value -> triggers retry
        "```python\nC = 600; B = 100\nresult = 2 ** (C / B) - 1\n```",  # fixed formula
    ])
    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=384, temperature=0.0: next(replies))

    ans, conf = answer_calc(
        llm,
        settings,
        "Tính S/N khi C = 600 bps và B = 100 Hz?",
        {"A": "63", "B": "31", "C": "127"},
        [{"page_start": 103, "text": "Shannon: C = H log2(1 + S/N)"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["A"]
    assert conf > 0.9


def test_answer_tf_and_multi_thinking_verify(monkeypatch):
    settings = Settings(backend="mock", think_verify=True, multi_threshold=0.5)
    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    # Low-confidence TF triggers atomic thinking check and flips to N (Sai)
    monkeypatch.setattr(llm, "score_choices_batch", lambda prompts, choices: [{"Y": 0.55, "N": 0.45}])
    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=384, temperature=0.0: "Chủ thể bị đánh tráo.\nKết luận: N")
    ans_tf, _ = answer_tf(
        llm,
        "Đối tượng mạng công nghiệp là con người với tiếng nói hình ảnh",
        {"A": "Đúng", "B": "Sai"},
        [{"page_start": 1, "text": "Đối tượng của mạng công nghiệp thuần túy là các thiết bị."}],
        settings=settings,
        deadline=time.time() + 60.0,
    )
    assert ans_tf == ["B"]

    # Borderline Multi triggers sub-item verification and filters false positive
    monkeypatch.setattr(
        llm,
        "score_choices_batch",
        lambda prompts, choices: [{"Y": 0.92, "N": 0.08}, {"Y": 0.58, "N": 0.42}],
    )
    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=384, temperature=0.0: "ARP thuộc lớp Internet.\nKết luận: N")
    ans_m, _ = answer_multi(
        llm,
        settings,
        "Giao thức nào thuộc lớp ứng dụng?",
        {"A": "FTP và TELNET", "B": "ARP, RARP và ICMP"},
        [{"page_start": 49, "text": "Lớp ứng dụng: FTP, TELNET. Lớp Internet: ARP, RARP, ICMP."}],
        deadline=time.time() + 60.0,
    )
    assert ans_m == ["A"]


def test_figure_matcher_zero_param_roundtrip(tmp_path: Path):
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text(
        json.dumps(
            {
                "chunk_id": "fig-043-1",
                "type": "figure",
                "chapter": "Chương 2",
                "section": "Hình 2.8: Các cấu trúc dạng bus",
                "page_start": 28,
                "text": "Các cấu trúc dạng bus: daisy-chain, trunk-line/drop-line, mạch vòng không tích cực.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Create a distinct textured diagram image
    img = Image.new("RGB", (420, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 140, 100], outline=(0, 0, 0), width=3)
    draw.rectangle([260, 40, 390, 110], outline=(0, 0, 0), width=3)
    draw.line([140, 65, 260, 75], fill=(0, 0, 0), width=3)
    draw.ellipse([160, 150, 260, 250], outline=(0, 0, 0), width=3)
    draw.text((45, 55), "BUS-A", fill=(0, 0, 0))
    draw.text((280, 65), "SLAVE", fill=(0, 0, 0))
    fig_path = fig_dir / "fig-043-1.png"
    img.save(fig_path)

    n = build_figure_index(fig_dir, chunks_path, tmp_path)
    assert n == 1

    fm = FigureMatcher(tmp_path, enabled=True)
    assert fm.available

    buf = io.BytesIO()
    img.resize((360, 240)).save(buf, format="PNG")
    match = fm.match_image(buf.getvalue())
    assert match is not None
    assert match.chunk_id == "fig-043-1"
    assert match.page == 28


def test_upgraded_kb_retrieval_for_sample_questions():
    chunks_path = Path(__file__).resolve().parent.parent / "index" / "chunks.jsonl"
    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Verify Formula Bank & Table Cards exist and have clean formulas
    formula_chunks = [c for c in chunks if c.get("type") == "formula_table"]
    assert len(formula_chunks) == 1
    assert "2 ** (C_max / H)" in formula_chunks[0]["text"]
    assert sum(1 for c in chunks if c.get("type") == "table") == 18

    by_id = {c["chunk_id"]: c for c in chunks if c.get("chunk_id")}
    for tid in ("tbl-2-1-mms", "tbl-4-8-modbus-funcs", "tbl-4-5-4-6-4-7-devicenet-detail", "tbl-5-1-5-2-iec61131"):
        assert tid in by_id and by_id[tid]["type"] == "table"

    # Verify critical figure corrections
    assert "tần số CAO hơn" in by_id["fig-095-1"]["text"]
    assert "cổng 4" in by_id["fig-147-1"]["text"]
    assert "Vỏ bọc (PVC)" in by_id["fig-121-2"]["text"]

    # Verify mid-sentence starts dropped sharply and target OCR typos are 0
    texts = [c for c in chunks if c.get("type") == "text"]
    assert sum(1 for c in texts if c["text"] and c["text"][0].islower()) <= 20
    for bad_pat in ("uiễn thông", "ta can ", "van đề", "VAn đề", "nối mang", "quan tri mang", "tinh chất"):
        assert not any(bad_pat in c["text"] for c in texts), f"Residual OCR typo {bad_pat!r} found"

    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings)

    # Sample Q1: hierarchy bottom-up
    h1 = ret.retrieve(
        "Trong mô hình phân cấp chức năng của một công ty sản xuất công nghiệp, thứ tự các cấp mạng đi từ dưới lên trên là gì?",
        options={
            "A": "Bus trường -> Bus hệ thống -> Mạng xí nghiệp -> Mạng công ty",
            "B": "Mạng công ty -> Mạng xí nghiệp -> Bus hệ thống -> Bus trường",
        },
        qtype="single",
        k=3,
    )
    assert any(5 <= int(c.get("page_start", 0)) <= 8 for c in h1)

    # Sample Q4: Polyethylene propagation ratio -> formula_table guaranteed + page 19
    h4 = ret.retrieve(
        "Một tuyến cáp truyền thông công nghiệp dùng cáp cách điện Polyethylen (ε = 2,3) có chiều dài l = 600 m, tốc độ truyền bit v = 500 kbit/s. Tỷ số TS và TB bằng bao nhiêu?",
        options={"A": "1,5", "B": "0,5"},
        qtype="calc",
        k=3,
    )
    assert any(c.get("type") == "formula_table" for c in h4)
    assert any(int(c.get("page_start", 0)) == 19 for c in h4)

    # Detail table retrieval check (Modbus function 03 & DeviceNet Get_Attributes_Single)
    hm = ret.retrieve("Mã hàm 03 Read Holding Registers trong Modbus là gì?", qtype="single", k=3)
    assert any(c.get("chunk_id") == "tbl-4-8-modbus-funcs" for c in hm)
    hd = ret.retrieve("Dịch vụ Get_Attributes_Single thuộc hệ thống bus nào?", qtype="single", k=3)
    assert any(c.get("chunk_id") == "tbl-4-5-4-6-4-7-devicenet-detail" for c in hd)


def test_l40s_performance_optimizations(monkeypatch):
    import numpy as np

    assert Settings().dtype == "auto"

    # 1. Batched dense retrieval encodes all unique queries in a single encode() call
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    chunks = [
        {"chunk_id": "c1", "type": "text", "chapter": "1", "section": "s", "page_start": 1, "text": "PROFIBUS", "doc2query": []},
        {"chunk_id": "c2", "type": "text", "chapter": "1", "section": "s", "page_start": 2, "text": "Modbus", "doc2query": []},
    ]
    ret = HybridRetriever(settings, chunks=chunks)
    ret.embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    encode_calls = []

    def fake_encode(texts):
        encode_calls.append(list(texts))
        return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    ret.embedder.available = True
    monkeypatch.setattr(ret.embedder, "encode", fake_encode)
    hits = ret.retrieve(
        "Hệ thống nào đúng?",
        options={"A": "PROFIBUS", "B": "Modbus", "C": "CAN", "D": "AS-i"},
        qtype="multi",
        use_bm25=False,
        use_dense=True,
        k=2,
    )
    assert len(hits) == 2
    assert len(encode_calls) == 1
    assert len(encode_calls[0]) == 5  # deduplicated question + 4 per-option queries in one batch

    # 2. answer_multi batches borderline verifications in a single generate_text_batch call
    llm = LLMEngine(Settings(backend="mock", think_verify=True, multi_threshold=0.5))
    llm.mode = "vllm"
    monkeypatch.setattr(
        llm,
        "score_choices_batch",
        lambda prompts, choices: [{"Y": 0.45, "N": 0.55}, {"Y": 0.60, "N": 0.40}, {"Y": 0.95, "N": 0.05}],
    )
    batch_calls = []

    def fake_batch(prompts, max_tokens=512, temperature=0.0):
        batch_calls.append(len(prompts))
        return ["Kết luận: Y", "Kết luận: N"]

    monkeypatch.setattr(llm, "generate_text_batch", fake_batch)
    ans_m, _ = answer_multi(
        llm,
        Settings(backend="mock", think_verify=True, multi_threshold=0.5),
        "Chọn ý đúng?",
        {"A": "Ý A", "B": "Ý B", "C": "Ý C"},
        [{"page_start": 1, "text": "ctx"}],
        deadline=time.time() + 60.0,
    )
    assert batch_calls == [2]
    assert ans_m == ["A", "C"]
