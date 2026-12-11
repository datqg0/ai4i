"""Generate synthetic Vietnamese QA dataset from textbook chunks (Appendix A.2) with chapter-based dev/holdout split."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .llm_client import PrepAIClient

QA_PROMPT_A2 = """Dưới đây là một đoạn giáo trình (kèm số trang). Hãy sinh {n} câu hỏi trắc nghiệm tiếng Việt
chỉ dựa trên đoạn này, theo đúng phong cách thi:
- Loại: {qtype}. Với single: 4 phương án A–D, đúng 1. Với multi: 4–5 phương án, có thể nhiều đáp án đúng.
  Với tf: một phát biểu, đáp án ["Đúng"] hoặc ["Sai"]. Với calc: câu cần tính, số liệu cụ thể, đáp án có đơn vị.
- Câu phải tự đứng được (không dùng "theo đoạn trên", "như hình trên").
- Phương án nhiễu phải hợp lý (cùng nhóm khái niệm, dễ nhầm), không quá hiển nhiên.
- Không hỏi số trang, số hiệu hình, tên tác giả.
- Xuất JSON dạng mảng, mỗi phần tử:
  {{"type": "{qtype}", "question": "...", "options": {{"A": "...", ...}},
   "answer": ["A"], "explanation": "...", "page": {page}, "difficulty": 2}}

Đoạn giáo trình (trang {page}):
{text}"""


def _parse_qa_array(raw: str) -> List[Dict[str, Any]]:
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
        return items if isinstance(items, list) else []
    except Exception:
        return []


def split_by_chapter(
    items: List[Dict[str, Any]], holdout_chapters: List[str]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split QA items strictly by chapter so holdout never leaks chunks from dev."""
    hold_set = {c.strip().lower() for c in holdout_chapters if c.strip()}
    dev, holdout = [], []
    for it in items:
        ch = str(it.get("chapter", "")).strip().lower()
        if any(h in ch for h in hold_set):
            holdout.append(it)
        else:
            dev.append(it)
    return dev, holdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QA dataset from enriched chunks")
    parser.add_argument("--chunks", default="work/chunks_enriched.jsonl")
    parser.add_argument("--dev-out", default="eval/dev.jsonl")
    parser.add_argument("--holdout-out", default="eval/holdout.jsonl")
    parser.add_argument("--holdout-chapters", default="Chương 5", help="Comma-separated chapter prefixes for holdout")
    parser.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--per-pair", type=int, default=4)
    args = parser.parse_args()

    chunks = [
        json.loads(line)
        for line in Path(args.chunks).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    text_chunks = [c for c in chunks if c.get("type") == "text"]
    client = PrepAIClient(provider=args.provider, model=args.model)

    type_cycle = ["single", "single", "multi", "tf", "calc"]
    generated: List[Dict[str, Any]] = []
    for idx in range(0, len(text_chunks), 2):
        pair = text_chunks[idx : idx + 2]
        merged = "\n\n".join(c["text"] for c in pair)
        page = pair[0].get("page_start", 0)
        chapter = pair[0].get("chapter", "Chung")
        qtype = type_cycle[(idx // 2) % len(type_cycle)]
        prompt = QA_PROMPT_A2.format(n=args.per_pair, qtype=qtype, page=page, text=merged[:4000])
        try:
            raw = client.complete_text(prompt, temperature=0.4)
            items = _parse_qa_array(raw)
            for it in items:
                it["chapter"] = chapter
                it["source_chunk_ids"] = [c["chunk_id"] for c in pair]
                generated.append(it)
        except Exception as exc:
            print(f"[WARN] QA generation failed at chunk index {idx}: {exc}")

    holdout_chs = [x.strip() for x in args.holdout_chapters.split(",") if x.strip()]
    dev, holdout = split_by_chapter(generated, holdout_chs)

    for out_p, data in [(Path(args.dev_out), dev), (Path(args.holdout_out), holdout)]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Generated {len(dev)} dev + {len(holdout)} holdout questions.")


if __name__ == "__main__":
    main()
