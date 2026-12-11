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
