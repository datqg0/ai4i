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


def test_rerank_with_options_toggle(tmp_path):
    chunks = _sample_chunks()
    captured_pairs = []

    class StubReranker:
        available = True

        def score_pairs(self, pairs):
            captured_pairs.append(pairs)
            return [0.9 - 0.1 * i for i in range(len(pairs))]

    settings_on = Settings(
        backend="mock",
        models_dir=tmp_path,
        embed_backend="none",
        rerank_enabled=False,
        rerank_with_options=True,
    )
    ret_on = HybridRetriever(settings_on, chunks=chunks)
    ret_on.settings.rerank_enabled = True
    ret_on.reranker = StubReranker()
    ret_on.retrieve(
        "Phát biểu nào sau đây đúng?",
        options={"A": "10BASE-T dùng cáp xoắn cặp", "B": "PROFIBUS-DP dùng RS-485 tốc độ 12 Mbit/s"},
        qtype="single",
        k=2,
    )
    assert captured_pairs
    assert "10BASE-T dùng cáp xoắn cặp" in captured_pairs[0][0][0]

    captured_pairs.clear()
    settings_off = Settings(
        backend="mock",
        models_dir=tmp_path,
        embed_backend="none",
        rerank_enabled=False,
        rerank_with_options=False,
    )
    ret_off = HybridRetriever(settings_off, chunks=chunks)
    ret_off.settings.rerank_enabled = True
    ret_off.reranker = StubReranker()
    ret_off.retrieve(
        "Phát biểu nào sau đây đúng?",
        options={"A": "10BASE-T dùng cáp xoắn cặp", "B": "PROFIBUS-DP dùng RS-485 tốc độ 12 Mbit/s"},
        qtype="single",
        k=2,
    )
    assert captured_pairs
    assert captured_pairs[0][0][0] == "Phát biểu nào sau đây đúng?"
