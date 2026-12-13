import json
import pickle
from pathlib import Path
from zipfile import ZipFile

import pytest

apply_enriched_zip = pytest.importorskip("work.cloud_finetune.apply_kaggle_index").apply_enriched_zip
make_chat_and_diagram_samples = pytest.importorskip("work.data_clean.format_sft").make_chat_and_diagram_samples


def test_make_chat_and_diagram_samples_zero_leakage_and_formats(tmp_path: Path):
    qa_path = tmp_path / "qa.jsonl"
    chunks_path = tmp_path / "train_chunks.jsonl"

    qa_row = {
        "id": "train-001",
        "type": "single",
        "chapter": "Chương 1: Mở đầu",
        "question": "Mạng công nghiệp ưu tiên yếu tố nào?",
        "options": {"A": "Giải trí", "B": "Thời gian thực"},
        "answer": ["B"],
        "explanation": "Mạng công nghiệp đòi hỏi cao về thời gian thực.",
        "page": 2,
        "source_chunk_ids": ["p-017-02"],
    }
    chunk_1 = {
        "chunk_id": "p-017-02",
        "type": "text",
        "chapter": "Chương 1: Mở đầu",
        "section": "1.1",
        "page_start": 2,
        "text": "Yêu cầu về tính năng thời gian thực rất cao.",
    }
    chunk_2 = {
        "chunk_id": "p-045-01",
        "type": "figure",
        "chapter": "Chương 2: Cơ sở kỹ thuật",
        "section": "2.3 Mạch vòng",
        "page_start": 30,
        "text": "Hình 2.9 minh họa cấu trúc mạch vòng khép kín.",
    }

    qa_path.write_text(json.dumps(qa_row, ensure_ascii=False) + "\n", encoding="utf-8")
    chunks_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in (chunk_1, chunk_2)) + "\n",
        encoding="utf-8",
    )

    samples = make_chat_and_diagram_samples(qa_path, chunks_path, chunks_path)
    assert len(samples) >= 3
    assert any("[Trang 2]" in s["output"] for s in samples)
    assert any("chưa nêu đủ thông tin" in s["output"] for s in samples)
    assert any("[Mô tả sơ đồ]" in s["instruction"] for s in samples)


def test_apply_kaggle_index_merges_figures_and_preserves_pages(tmp_path: Path):
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    base_chunks = [
        {
            "chunk_id": "p-016-01",
            "type": "text",
            "chapter": "Chương 1",
            "section": "1.1",
            "page_start": 1,
            "page_end": 1,
            "text": "Mạng công nghiệp truyen thong.",
            "doc2query": [],
        }
    ]
    (index_dir / "chunks.jsonl").write_text(
        json.dumps(base_chunks[0], ensure_ascii=False) + "\n", encoding="utf-8"
    )

    zip_path = tmp_path / "enriched.zip"
    enriched_chunk = dict(base_chunks[0], text="Mạng công nghiệp truyền thông.", doc2query=["Mạng công nghiệp là gì?"])
    extracted_fig = {
        "chunk_id": "fig-043-1",
        "type": "figure",
        "chapter": "Chương 2",
        "section": "Hình 2.8",
        "page_start": 28,
        "page_end": 28,
        "text": "Hình 2.8 cấu trúc bus trunk-line drop-line.",
        "labels": ["trunk-line", "drop-line"],
        "doc2query": ["Cấu trúc mạng bus nối dây ra sao?"],
    }
    with ZipFile(zip_path, "w") as zf:
        zf.writestr("chunks_enriched.jsonl", json.dumps(enriched_chunk, ensure_ascii=False) + "\n")
        zf.writestr("figures_extracted.jsonl", json.dumps(extracted_fig, ensure_ascii=False) + "\n")

    apply_enriched_zip(zip_path, index_dir, embed_dir=None)
    merged = [json.loads(l) for l in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = {c["chunk_id"] for c in merged}
    assert {"p-016-01", "fig-043-1", "special-formulas"} <= ids
    assert (index_dir / "bm25.pkl").is_file()
    with (index_dir / "bm25.pkl").open("rb") as f:
        bm25 = pickle.load(f)
    assert "exact" in bm25 and "folded" in bm25
