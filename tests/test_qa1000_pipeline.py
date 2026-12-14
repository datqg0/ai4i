import json
from pathlib import Path

from work.cloud_finetune.finalize_qa1000 import _normalize_row, finalize_dataset
from work.cloud_finetune.kaggle_gen_1000_qa import _build_jobs
from work.cloud_finetune.prepare_sft_v3 import merge_sft_datasets
from work.cloud_finetune.solo_arena import compare_predictions, validate_solo_sft_batch


def test_build_jobs_and_normalize_calc_and_tf():
    chunks = [
        {
            "chunk_id": "p-034-01",
            "type": "text",
            "chapter": "Chương 2: Cơ sở kỹ thuật",
            "section": "2.1",
            "page_start": 19,
            "pdf_page_start": 34,
            "text": "Thời gian lan truyền tín hiệu TS = l / 200.000.000 giây với chiều dài dây 1800 m và tốc độ truyền 200 triệu m/s.",
        },
        {
            "chunk_id": "p-120-01",
            "type": "text",
            "chapter": "Chương 3: Các thành phần hệ thống mạng",
            "section": "3.1",
            "page_start": 105,
            "pdf_page_start": 120,
            "text": "Đôi dây xoắn STP có lớp che chắn giúp giảm nhiễu điện từ trong môi trường công nghiệp.",
        },
        {
            "chunk_id": "fig-043-1",
            "type": "figure",
            "chapter": "Chương 2: Cơ sở kỹ thuật",
            "section": "Hình 2.8",
            "page_start": 28,
            "pdf_page_start": 43,
            "text": "Hình 2.8 mô tả cấu trúc mạng bus gồm đường trục chung trunk-line và các nhánh rẽ drop-line nối vào trạm.",
        },
    ]
    jobs = _build_jobs(chunks)
    assert any(j["qtype"] == "calc" for j in jobs)
    assert any("fig-043-1" in j["source_chunk_ids"] for j in jobs)

    chunks_map = {c["chunk_id"]: c for c in chunks}

    # Valid calc passes sandbox check
    good_calc = _normalize_row({
        "type": "calc",
        "question": "Dây dài 1800 m, vận tốc 200 triệu m/s thì thời gian lan truyền bằng bao nhiêu µs?",
        "options": {"A": "9 us", "B": "18 us", "C": "90 us", "D": "0.9 us"},
        "answer": ["A"],
        "explanation": "TS = 1800 / 200e6 * 1e6 = 9 µs.",
        "calc_code": "result = 1800 / 200_000_000 * 1_000_000",
        "source_chunk_ids": ["p-034-01"],
    }, chunks_map)
    assert good_calc is not None and good_calc["split"] == "train"

    # Bad calc_code mismatching answer is rejected
    bad_calc = _normalize_row({
        "type": "calc",
        "question": "Dây dài 1800 m, vận tốc 200 triệu m/s thì thời gian lan truyền bằng bao nhiêu µs?",
        "options": {"A": "9 us", "B": "18 us", "C": "90 us", "D": "0.9 us"},
        "answer": ["B"],
        "explanation": "Sai đáp án.",
        "calc_code": "result = 1800 / 200_000_000 * 1_000_000",
        "source_chunk_ids": ["p-034-01"],
    }, chunks_map)
    assert bad_calc is None

    # Banned phrase rejected
    banned = _normalize_row({
        "type": "tf",
        "question": "Theo đoạn trên, STP có lớp che chắn.",
        "options": {"A": "Đúng", "B": "Sai"},
        "answer": ["A"],
        "explanation": "Có lớp che chắn.",
        "source_chunk_ids": ["p-120-01"],
    }, chunks_map)
    assert banned is None


def test_finalize_dataset_splits_and_exports_sft(tmp_path: Path):
    chunks_path = tmp_path / "chunks.jsonl"
    raw_path = tmp_path / "raw.jsonl"
    out_dir = tmp_path / "eval"
    sft_out = tmp_path / "sft.json"

    chunks = [
        {"chunk_id": "c-1", "type": "text", "chapter": "Chương 1: Mở đầu", "page_start": 1, "pdf_page_start": 16, "text": "Mạng công nghiệp truyền bit nối tiếp."},
        {"chunk_id": "c-3", "type": "text", "chapter": "Chương 3: Các thành phần hệ thống mạng", "page_start": 104, "pdf_page_start": 119, "text": "STP có lớp che chắn."},
        {"chunk_id": "c-5", "type": "text", "chapter": "Chương 5: Tích hợp", "page_start": 200, "pdf_page_start": 215, "text": "OPC dùng DCOM."},
    ]
    chunks_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")

    raw_rows = [
        {
            "type": "single",
            "question": "Mạng công nghiệp truyền dữ liệu theo phương thức nào?",
            "options": {"A": "Bit nối tiếp", "B": "Tương tự", "C": "Song song", "D": "Quang tự do"},
            "answer": ["A"],
            "explanation": "Truyền bit nối tiếp.",
            "source_chunk_ids": ["c-1"],
        },
        {
            "type": "tf",
            "question": "Cáp STP có lớp che chắn nhiễu điện từ.",
            "options": {"A": "Đúng", "B": "Sai"},
            "answer": ["A"],
            "explanation": "STP là đôi dây xoắn có che chắn.",
            "source_chunk_ids": ["c-3"],
        },
        {
            "type": "single",
            "question": "Chuẩn OPC cổ điển xây dựng trên nền tảng nào của Microsoft?",
            "options": {"A": "DCOM", "B": "CAN", "C": "Token", "D": "AS-i"},
            "answer": ["A"],
            "explanation": "OPC cổ điển dựa trên DCOM.",
            "source_chunk_ids": ["c-5"],
        },
    ]
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")

    summary = finalize_dataset(raw_path, chunks_path, out_dir, sft_out, target_total=1000)
    assert summary == {"all": 3, "train": 1, "dev": 1, "holdout": 1}
    sft_items = json.loads(sft_out.read_text(encoding="utf-8"))
    assert len(sft_items) >= 3
    assert any(s["output"] == "A" for s in sft_items)
    assert any("[Trang 1]" in s["output"] for s in sft_items)


def test_prepare_sft_v3_merge_and_leak_filter(tmp_path: Path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "dev.jsonl").write_text(
        json.dumps({"question": "Cáp STP có lớp che chắn nhiễu điện từ không?"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    v2 = tmp_path / "qa_train_sft.json"
    v2_backup = tmp_path / "qa_train_sft_v2_backup.json"
    v2.write_text(
        json.dumps([{"instruction": "q1", "input": "ctx1", "output": "A"}], ensure_ascii=False),
        encoding="utf-8",
    )

    extra = tmp_path / "qa_1000_sft.json"
    extra.write_text(
        json.dumps(
            [
                {"instruction": "q1", "input": "ctx1", "output": "A"},  # duplicate
                {"instruction": "Cáp STP có lớp che chắn nhiễu điện từ không?", "input": "ctx", "output": "A"},  # eval leak
                {"instruction": "q2 mới chương 1", "input": "ctx2", "output": "B"},  # valid
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    stats = merge_sft_datasets([v2, extra], v2, eval_dir=eval_dir, backup_source=v2, backup_target=v2_backup)
    assert stats == {"total": 2, "skipped_leak": 1, "skipped_dup": 1}
    assert v2_backup.is_file()
    assert len(json.loads(v2.read_text(encoding="utf-8"))) == 2


def test_solo_arena_compare_and_leak_guard(tmp_path: Path):
    t_dir = tmp_path / "teacher"
    s_dir = tmp_path / "student"
    t_dir.mkdir()
    s_dir.mkdir()

    (t_dir / "dev.predictions.jsonl").write_text(
        "\n".join([
            json.dumps({"id": "q1", "type": "single", "answer": ["A"], "expected": ["A"], "correct": True}),
            json.dumps({"id": "q2", "type": "multi", "answer": ["A"], "expected": ["A", "B"], "correct": False}),
        ]) + "\n",
        encoding="utf-8",
    )
    (s_dir / "dev.predictions.jsonl").write_text(
        "\n".join([
            json.dumps({"id": "q1", "type": "single", "answer": ["A"], "expected": ["A"], "correct": True, "source_hit": True}),
            json.dumps({"id": "q2", "type": "multi", "answer": ["A", "B"], "expected": ["A", "B"], "correct": True, "source_hit": True}),
        ]) + "\n",
        encoding="utf-8",
    )

    rep = compare_predictions(t_dir, s_dir, datasets=("dev",))
    assert rep["verdict"] == "STUDENT_WINS"
    assert rep["student_acc"] == 1.0
    assert rep["teacher_acc"] == 0.5
    assert rep["student_beat_teacher"] == 1

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "solo_arena.jsonl").write_text(
        json.dumps({"question": "Câu hỏi arena bí mật không được rò rỉ vào SFT"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    kept, rejected = validate_solo_sft_batch(
        [
            {"instruction": "Câu hỏi arena bí mật không được rò rỉ vào SFT", "input": "", "output": "A"},
            {"instruction": "Câu hỏi mới Chương 1 về RS-485", "input": "ctx", "output": "B"},
        ],
        eval_dir=eval_dir,
    )
    assert len(kept) == 1 and rejected == 1
