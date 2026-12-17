from src.config import Settings
from src.retrieve import HybridRetriever


def _sample_chunks():
    return [
        {
            "chunk_id": "c-0001",
            "type": "text",
            "chapter": "Chương 2",
            "section": "Ethernet công nghiệp",
            "page_start": 87,
            "page_end": 87,
            "text": "Chuẩn 10BASE-T sử dụng cấu trúc mạng hình sao (star) và cáp xoắn cặp UTP/STP.",
            "doc2query": ["Chuẩn nào dùng cáp xoắn cặp hình sao?"],
        },
        {
            "chunk_id": "c-0002",
            "type": "text",
            "chapter": "Chương 3",
            "section": "PROFIBUS-DP",
            "page_start": 142,
            "page_end": 143,
            "text": "PROFIBUS-DP sử dụng lớp vật lý RS-485, hỗ trợ Master-Slave, tốc độ tối đa 12 Mbit/s.",
            "doc2query": ["Tốc độ tối đa của PROFIBUS-DP là bao nhiêu?"],
        },
        {
            "chunk_id": "fig-145-1",
            "type": "figure",
            "chapter": "Chương 3",
            "section": "Hình 3.4 Sơ đồ kết nối PROFIBUS-DP",
            "page_start": 145,
            "page_end": 145,
            "text": "Sơ đồ nối trạm Master Class 1 với các Slave qua đường truyền RS-485 có điện trở đầu cuối 220 Ohm.",
            "labels": ["Master", "Slave", "RS-485", "220 Ohm"],
        },
        {
            "chunk_id": "special-formulas",
            "type": "formula_table",
            "chapter": "Tổng hợp",
            "section": "Bảng công thức",
            "page_start": 0,
            "page_end": 0,
            "text": "Thời gian bit T_bit = 1 / R.",
            "doc2query": [],
        },
    ]


def test_hybrid_retriever_accent_folded_and_exact():
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=_sample_chunks())
    hits = ret.retrieve("Chuan mang hinh sao cap xoan cap", qtype="single", k=2)
    assert hits
    assert hits[0]["chunk_id"] == "c-0001"


def test_diagram_label_matching_and_formula_injection():
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=_sample_chunks())

    fig_hits = ret.retrieve(
        "Xem sơ đồ nối trạm",
        qtype="single",
        k=2,
        diagram_labels=["Master", "220 Ohm", "RS-485"],
    )
    assert any(c["chunk_id"] == "fig-145-1" for c in fig_hits)

    calc_hits = ret.retrieve("Tính thời gian bit", qtype="calc", k=3)
    assert any(c["type"] == "formula_table" for c in calc_hits)


def test_adjacent_chunk_expansion_for_chat():
    chunks = [
        {
            "chunk_id": "p-151-01",
            "type": "text",
            "chapter": "Chương 4",
            "section": "PROFIBUS",
            "page_start": 136,
            "page_end": 136,
            "text": "PROFIBUS-DP truyền dữ liệu nhanh. Lớp ứng dụng của F",
            "doc2query": [],
        },
        {
            "chunk_id": "p-151-02",
            "type": "text",
            "chapter": "Chương 4",
            "section": "PROFIBUS",
            "page_start": 136,
            "page_end": 136,
            "text": "Lớp vật lý của PROFIBUS sử dụng RS-485 với tốc độ tối đa 12 Mbit/s.",
            "doc2query": [],
        },
    ]
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=chunks)
    hits = ret.retrieve("PROFIBUS-DP truyền dữ liệu", k=1, expand_adjacent=True)
    assert [c["chunk_id"] for c in hits] == ["p-151-01", "p-151-02"]


def test_text_queries_prefer_text_chunks_over_figures():
    chunks = [
        {
            "chunk_id": "fig-110-1",
            "type": "figure",
            "chapter": "Chương 2",
            "section": "Hình 2.34 RS-485",
            "page_start": 95,
            "page_end": 95,
            "text": "Hình 2.34 Sơ đồ cấu hình RS-485 bốn dây với điện trở kết thúc.",
            "labels": ["RS-485"],
            "doc2query": ["Cấu hình RS-485 bốn dây dùng mấy cặp dây?"],
        },
        {
            "chunk_id": "p-110-01",
            "type": "text",
            "chapter": "Chương 2",
            "section": "2.6 RS-485",
            "page_start": 95,
            "page_end": 95,
            "text": "Cấu hình RS-485 bốn dây dùng hai cặp dây riêng cho hai hướng và đặt điện trở kết thúc ở hai đầu.",
            "doc2query": [],
        },
    ]
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=chunks)
    hits = ret.retrieve("Cấu hình RS-485 bốn dây dùng hai cặp dây và điện trở kết thúc", qtype="tf", k=1)
    assert [c["chunk_id"] for c in hits] == ["p-110-01"]


def test_stale_bm25_and_faiss_mismatch_recovery(tmp_path):
    import json
    import pickle
    import numpy as np
    from src.retrieve import FastBM25

    chunks = _sample_chunks()[:2]
    idx_dir = tmp_path / "idx"
    idx_dir.mkdir()
    (idx_dir / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
        encoding="utf-8",
    )
    # Write a stale 10-doc BM25 pickle and a mismatched 5-row embeddings.npy
    stale_bm = FastBM25([["dummy"]] * 10)
    with (idx_dir / "bm25.pkl").open("wb") as f:
        pickle.dump({"version": 1, "exact": stale_bm, "folded": stale_bm}, f)
    np.save(str(idx_dir / "embeddings.npy"), np.zeros((5, 4), dtype=np.float32))

    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False, index_dir=idx_dir)
    ret = HybridRetriever(settings)
    assert ret.bm25_exact.corpus_size == 2
    assert ret.embeddings is None
    hits = ret.retrieve("Chuẩn 10BASE-T hình sao", qtype="single", k=2)
    assert hits and hits[0]["chunk_id"] == "c-0001"


def test_calc_formula_table_inside_top_k_and_top1_figure_preserved():
    chunks = [
        {"chunk_id": "t1", "type": "text", "chapter": "C2", "section": "S1", "page_start": 10, "text": "Tính tốc độ bit và băng thông kênh truyền cấu trúc mạng."},
        {"chunk_id": "t2", "type": "text", "chapter": "C2", "section": "S2", "page_start": 11, "text": "Tốc độ truyền bit R tính bằng bit/s theo cấu trúc bus."},
        {"chunk_id": "t3", "type": "text", "chapter": "C2", "section": "S3", "page_start": 12, "text": "Băng thông kênh truyền là đại lượng quan trọng."},
        {"chunk_id": "t4", "type": "text", "chapter": "C2", "section": "S4", "page_start": 13, "text": "Thời gian bit và tốc độ truyền liên quan mật thiết."},
        {"chunk_id": "special-formulas", "type": "formula_table", "chapter": "Tổng hợp", "section": "Bảng công thức", "page_start": 0, "text": "T_bit = 1 / R."},
        {"chunk_id": "fig-1", "type": "figure", "chapter": "C2", "section": "Hình cấu trúc đặc biệt XYZ", "page_start": 20, "text": "Hình cấu trúc đặc biệt XYZ với các nút nhánh.", "labels": ["XYZ"]},
    ]
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=chunks)

    calc_hits = ret.retrieve("Tính tốc độ truyền bit", qtype="calc", k=3)
    assert len(calc_hits) == 3
    assert any(c["chunk_id"] == "special-formulas" for c in calc_hits)

    # Top-1 figure query (without explicit visual keywords) keeps text at #1 and figure at #2 for k>=2
    fig_hits = ret.retrieve("cấu trúc đặc biệt XYZ", qtype="single", k=2)
    assert fig_hits[0]["type"] != "figure"
    assert fig_hits[1]["chunk_id"] == "fig-1"


def test_dense_search_batch_encodes_once():
    import numpy as np

    chunks = _sample_chunks()
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=chunks)

    encode_calls = []

    class FakeEmbedder:
        available = True

        def encode(self, texts):
            encode_calls.append(list(texts))
            return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))

    ret.embedder = FakeEmbedder()
    ret.embeddings = np.array(
        [
            [0.9, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Single combined query for multi cuts dense calls 5x; _dense_search_batch batches arbitrary query lists once
    hits = ret.retrieve("Câu hỏi", options={"A": "opt1", "B": "opt2"}, qtype="multi", k=2, use_bm25=False, use_dense=True)
    assert len(encode_calls) == 1
    assert len(encode_calls[0]) == 1
    assert hits[0]["chunk_id"] == "c-0001"

    encode_calls.clear()
    batched = ret._dense_search_batch(["q1", "q2", "q3"], top_k=2)
    assert len(encode_calls) == 1
    assert len(encode_calls[0]) == 3
    assert len(batched) == 3


def test_tfidf_fusion_and_same_page_figure_text_pairing():
    chunks = [
        {
            "chunk_id": "fig-045-1",
            "type": "figure",
            "chapter": "Chương 2",
            "section": "Hình 2.9 Sơ đồ mạch vòng",
            "page_start": 30,
            "text": "Hình 2.9 minh họa cấu trúc mạng mạch vòng với các trạm truyền theo chiều kim đồng hồ.",
            "labels": ["Ring", "Token"],
        },
        {
            "chunk_id": "p-045-01",
            "type": "text",
            "chapter": "Chương 2",
            "section": "2.3 Mạch vòng",
            "page_start": 30,
            "text": "Giải thích chi tiết ưu nhược điểm của phương pháp nối vòng khép kín trên trang 30.",
        },
        {
            "chunk_id": "p-010-01",
            "type": "text",
            "chapter": "Chương 1",
            "section": "1.1 Giới thiệu",
            "page_start": 5,
            "text": "Mạng mạch vòng đơn giản trong các hệ thống nhỏ.",
        },
        {
            "chunk_id": "p-011-01",
            "type": "text",
            "chapter": "Chương 1",
            "section": "1.2 Phân loại",
            "page_start": 6,
            "text": "Sơ đồ tổng quan về cấu trúc mạng công nghiệp.",
        },
    ]
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    ret = HybridRetriever(settings, chunks=chunks)
    assert ret.tfidf_exact is not None
    hits = ret.retrieve("Sơ đồ mạch vòng Hình 2.9 Ring Token", qtype="single", k=3)
    ids = [c["chunk_id"] for c in hits]
    assert "fig-045-1" in ids
    assert "p-045-01" in ids
