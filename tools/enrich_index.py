"""Index enrichment: doc2query (Appendix A.3), bilingual glossary, and reference formula/comparison chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .llm_client import PrepAIClient

DOC2QUERY_PROMPT_A3 = """Đoạn giáo trình dưới đây. Hãy viết 4 câu hỏi khác nhau (cách hỏi tự nhiên, như người học/người vận hành
sẽ hỏi) mà đoạn này trả lời được. Mỗi câu một dòng, không đánh số, không giải thích.

{text}"""

DEFAULT_GLOSSARY: Dict[str, Any] = {
    "terms": [
        "PROFIBUS", "PROFIBUS-DP", "PROFIBUS-PA", "PROFIBUS-FMS", "PROFINET",
        "MODBUS", "Modbus-RTU", "Modbus-TCP", "Modbus-ASCII",
        "CAN", "CANopen", "DeviceNet", "AS-i", "AS-Interface",
        "Foundation Fieldbus", "HART", "Ethernet", "10BASE-T", "10BASE2", "10BASE5",
        "100BASE-TX", "CSMA/CD", "CSMA/CA", "Token Passing", "Master-Slave",
        "RS-485", "RS-422", "RS-232", "Manchester", "NRZ", "CRC", "baud", "token",
    ],
    "synonyms": {
        "cáp xoắn cặp": ["twisted pair", "UTP", "STP", "10BASE-T", "RS-485"],
        "cáp đồng trục": ["coaxial", "10BASE2", "10BASE5"],
        "cáp quang": ["fiber optic", "optical fiber"],
        "chuẩn": ["standard", "giao thức"],
        "tốc độ truyền": ["bit rate", "baud rate", "tốc độ bit"],
        "truy nhập đường truyền": ["media access", "MAC", "CSMA/CD", "CSMA/CA", "Token Passing"],
        "hình sao": ["star topology", "star"],
        "hình tuyến": ["bus topology", "bus"],
        "hình vòng": ["ring topology", "ring"],
        "bộ lặp": ["repeater"],
        "cổng nối": ["gateway"],
        "cầu nối": ["bridge"],
        "profibus-dp": ["PROFIBUS", "RS-485", "Master-Slave"],
        "profibus": ["PROFIBUS-DP", "PROFIBUS-PA", "PROFIBUS-FMS", "RS-485"],
        "rs-485": ["RS485", "EIA-485", "hai dây", "bốn dây"],
        "modbus": ["Modbus-RTU", "Modbus-TCP", "Modbus-ASCII"],
    },
}

DEFAULT_FORMULA_CHUNK: Dict[str, Any] = {
    "chunk_id": "special-formulas",
    "type": "formula_table",
    "chapter": "Tổng hợp",
    "section": "Bảng công thức tính toán mạng truyền thông công nghiệp",
    "page_start": 0,
    "page_end": 0,
    "text": (
        "Bảng công thức chuẩn hóa:\n"
        "1. Thời gian bit (bit time): T_bit = 1 / R (với R là tốc độ truyền bit/s). "
        "Ví dụ: R = 10 Mbit/s = 10^7 bit/s => T_bit = 0.1 µs = 100 ns.\n"
        "2. Thời gian truyền khung (transmission time): T_tx = L_frame / R (L_frame tính bằng bit, R tính bằng bit/s).\n"
        "3. Thời gian lan truyền tín hiệu (propagation delay): T_prop = d / v (d: chiều dài cáp m, v: vận tốc truyền ~ 2e8 m/s trong cáp đồng).\n"
        "4. Tốc độ bit và tốc độ baud (Nyquist/điều chế M mức): R = B * log2(M) (bit/s), với B là tốc độ baud (ký hiệu/s).\n"
        "5. Độ dài khung tối thiểu CSMA/CD (Slot Time): L_min >= 2 * T_prop * R = 2 * (d / v) * R.\n"
        "6. Hiệu suất khung (Frame Efficiency): eta = L_data / (L_data + L_overhead).\n"
        "7. Chuẩn hóa đơn vị: 1 kbit/s = 1000 bit/s; 1 Mbit/s = 10^6 bit/s; 1 byte = 8 bit; 1 ms = 10^-3 s; 1 µs = 10^-6 s."
    ),
    "doc2query": [
        "Công thức tính thời gian bit T_bit từ tốc độ truyền?",
        "Công thức tính thời gian truyền khung và độ trễ lan truyền?",
        "Quan hệ giữa tốc độ bit và tốc độ baud?",
        "Công thức tính độ dài khung tối thiểu CSMA/CD?",
    ],
}


def enrich_chunks(
    chunks: List[Dict[str, Any]],
    client: Optional[PrepAIClient] = None,
    add_formula_chunk: bool = True,
) -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for c in chunks:
        c_copy = dict(c)
        if client is not None and not c_copy.get("doc2query") and c_copy.get("type") == "text":
            try:
                raw = client.complete_text(DOC2QUERY_PROMPT_A3.format(text=c_copy["text"]), temperature=0.3)
                qs = [ln.strip("-•0123456789. ").strip() for ln in raw.splitlines() if ln.strip()]
                c_copy["doc2query"] = qs[:4]
            except Exception as exc:
                print(f"[WARN] doc2query failed for {c_copy.get('chunk_id')}: {exc}")
        enriched.append(c_copy)

    if add_formula_chunk and not any(c.get("chunk_id") == "special-formulas" for c in enriched):
        enriched.append(DEFAULT_FORMULA_CHUNK)
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich chunks with doc2query, formulas, and glossary")
    parser.add_argument("--chunks", default="work/chunks_raw.jsonl")
    parser.add_argument("--out", default="work/chunks_enriched.jsonl")
    parser.add_argument("--glossary", default="index/glossary.json")
    parser.add_argument("--provider", default="none", choices=["none", "openai", "gemini", "anthropic"])
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    in_path = Path(args.chunks)
    chunks = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    client = None if args.provider == "none" else PrepAIClient(provider=args.provider, model=args.model)
    enriched = enrich_chunks(chunks, client=client, add_formula_chunk=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in enriched:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    glossary_path = Path(args.glossary)
    glossary_path.parent.mkdir(parents=True, exist_ok=True)
    if not glossary_path.exists():
        glossary_path.write_text(json.dumps(DEFAULT_GLOSSARY, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Enriched {len(enriched)} chunks -> {out_path}; glossary -> {glossary_path}")


if __name__ == "__main__":
    main()
