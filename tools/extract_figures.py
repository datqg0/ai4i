"""Extract textbook figures/diagrams, crop to index/figures/, and generate Appendix A.4 descriptions."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from .llm_client import PrepAIClient

FIGURE_PROMPT_A4 = """Đây là một hình/sơ đồ từ giáo trình "Mạng truyền thông công nghiệp" (trang {page}).
Hãy trả về JSON (có thể kèm danh sách nếu trang có nhiều hình):
[
  {{
    "caption": "<chú thích gốc nếu có>",
    "bbox": [ymin, xmin, ymax, xmax],
    "description": "<mô tả chi tiết bằng tiếng Việt: các thành phần, cách nối, hướng truyền, giá trị số, đơn vị; đủ để trả lời câu hỏi mà không cần nhìn hình>",
    "labels": ["<mọi nhãn/chữ/số xuất hiện trong hình, đúng chính tả>"],
    "topics": ["<khái niệm/chuẩn liên quan, ví dụ PROFIBUS-DP, CAN, 10BASE-T>"]
  }}
]
Trong đó bbox là tọa độ chuẩn hóa 0..1000. Nếu trang không có hình/sơ đồ, trả về [].
Không bịa chi tiết không nhìn thấy trong hình. Chỗ không đọc được ghi [?]."""


def _parse_json_array(raw: str) -> List[Dict[str, Any]]:
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def extract_figures_from_pages(
    pages_dir: Path,
    ocr_dir: Path,
    figures_dir: Path,
    out_jsonl: Path,
    client: PrepAIClient,
) -> int:
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for img_path in sorted(pages_dir.glob("p-*.jpg")):
            m_page = re.search(r"(\d+)", img_path.stem)
            page_num = int(m_page.group(1)) if m_page else 0
            md_path = ocr_dir / f"{img_path.stem}.md"
            if md_path.exists():
                md_txt = md_path.read_text(encoding="utf-8")
                if "[HÌNH:" not in md_txt and "Hình " not in md_txt:
                    continue

            raw = client.complete_vision(FIGURE_PROMPT_A4.format(page=page_num), img_path)
            items = _parse_json_array(raw)
            if not items:
                continue

            img = Image.open(img_path)
            w, h = img.size
            for idx, item in enumerate(items, start=1):
                fig_id = f"fig-{page_num:03d}-{idx}"
                bbox = item.get("bbox")
                if isinstance(bbox, list) and len(bbox) == 4:
                    y0, x0, y1, x1 = [max(0, min(1000, int(v))) for v in bbox]
                    crop = img.crop((int(x0 * w / 1000), int(y0 * h / 1000), int(x1 * w / 1000), int(y1 * h / 1000)))
                    crop.save(figures_dir / f"{fig_id}.png")

                rec = {
                    "chunk_id": fig_id,
                    "figure_id": fig_id,
                    "type": "figure",
                    "page_start": page_num,
                    "page_end": page_num,
                    "chapter": item.get("topics", [""])[0] if item.get("topics") else "",
                    "section": item.get("caption", ""),
                    "text": f"{item.get('caption', '')}\n{item.get('description', '')}".strip(),
                    "labels": item.get("labels", []),
                    "topics": item.get("topics", []),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and describe figures from textbook pages")
    parser.add_argument("--pages", default="work/pages")
    parser.add_argument("--ocr-dir", default="work/ocr")
    parser.add_argument("--figures-dir", default="index/figures")
    parser.add_argument("--out", default="work/figures.jsonl")
    parser.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"])
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    client = PrepAIClient(provider=args.provider, model=args.model)
    n = extract_figures_from_pages(
        Path(args.pages), Path(args.ocr_dir), Path(args.figures_dir), Path(args.out), client
    )
    print(f"Extracted {n} figures to {args.out}")


if __name__ == "__main__":
    main()
