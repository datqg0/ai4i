import json
from pathlib import Path

from eval.run_eval import run_evaluation
from src.config import Settings
from src.server import RAGPipeline
from tools.build_index import build_index
from tools.clean_chunk import chunk_pages, load_ocr_dir
from tools.enrich_index import enrich_chunks
from tools.generate_qa import split_by_chapter


def test_prep_to_index_to_eval_pipeline(tmp_path: Path):
    ocr_dir = tmp_path / "ocr"
    ocr_dir.mkdir()
    (ocr_dir / "p-001.md").write_text(
        "Mạng truyền thông công nghiệp\n"
        "# Chương 2: Ethernet công nghiệp\n"
        "## 2.1 Chuẩn 10BASE-T\n"
        "Chuẩn 10BASE-T sử dụng cấu trúc mạng hình sao và cáp xoắn cặp UTP.\n\n"
        "| Chuẩn | Cáp | Tốc độ |\n"
        "|---|---|---|\n"
        "| 10BASE-T | Xoắn cặp | 10 Mbit/s |\n"
        "1\n",
        encoding="utf-8",
    )
    (ocr_dir / "p-002.md").write_text(
        "Mạng truyền thông công nghiệp\n"
        "# Chương 3: PROFIBUS\n"
        "## 3.1 PROFIBUS-DP\n"
        "PROFIBUS-DP sử dụng lớp vật lý RS-485, hỗ trợ cơ chế Master-Slave với tốc độ tối đa 12 Mbit/s.\n"
        "2\n",
        encoding="utf-8",
    )

    pages = load_ocr_dir(ocr_dir)
    chunks = chunk_pages(pages, target_tokens=150, overlap_tokens=30)
    assert len(chunks) >= 2
    # Markdown table must not be broken across chunks
    assert any("| 10BASE-T | Xoắn cặp | 10 Mbit/s |" in c["text"] for c in chunks)

    enriched = enrich_chunks(chunks, client=None, add_formula_chunk=True)
    enriched_path = tmp_path / "chunks_enriched.jsonl"
    with enriched_path.open("w", encoding="utf-8") as f:
        for c in enriched:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    idx_dir = tmp_path / "index"
    n = build_index(enriched_path, idx_dir)
    assert n == len(enriched)
    assert (idx_dir / "chunks.jsonl").exists()
    assert (idx_dir / "bm25.pkl").exists()
    assert (idx_dir / "glossary.json").exists()

    # Evaluate sample dataset against built index
    settings = Settings(
        backend="mock",
        embed_backend="none",
        rerank_enabled=False,
        index_dir=idx_dir,
    )
    pipe = RAGPipeline(settings)
    pipe.warm_up()
    sample_ds = Path(__file__).resolve().parent.parent / "eval" / "sample_dev.jsonl"
    report = run_evaluation(sample_ds, direct=True, pipeline=pipe)
    assert report["total"] == 4
    assert 0.0 <= report["accuracy"] <= 1.0


def test_chapter_split_prevents_leakage():
    items = [
        {"chapter": "Chương 2: Ethernet", "question": "q1"},
        {"chapter": "Chương 3: PROFIBUS", "question": "q2"},
        {"chapter": "Chương 5: Tích hợp", "question": "q3"},
    ]
    dev, holdout = split_by_chapter(items, ["Chương 5"])
    assert len(dev) == 2
    assert len(holdout) == 1
    assert holdout[0]["question"] == "q3"
