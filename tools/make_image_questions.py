"""Generate clean and noisy image-based test questions from a JSONL dataset (Appendix B.6)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import textwrap
from pathlib import Path
from typing import Dict, Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _resolve_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        font_path,
        "NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            try:
                return ImageFont.truetype(str(cand), size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_question_image(
    question: str,
    options: Optional[Dict[str, str]] = None,
    font_path: Optional[str] = None,
    noisy: bool = False,
    size: int = 26,
    seed: Optional[int] = None,
) -> Image.Image:
    rng = random.Random(seed)
    font = _resolve_font(font_path, size)
    lines = textwrap.wrap(question, 58)
    for k, v in (options or {}).items():
        lines.extend(textwrap.wrap(f"{k}) {v}", 58))
    if not lines:
        lines = [""]

    bg = (235, 235, 230) if noisy else (255, 255, 255)
    img = Image.new("RGB", (920, 48 + len(lines) * (size + 12)), bg)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((24, 24 + i * (size + 12)), line, font=font, fill=(0, 0, 0))

    if noisy:
        img = img.rotate(rng.uniform(-3.0, 3.0), expand=True, fillcolor=bg)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    return img


def image_to_base64(img: Image.Image, noisy: bool = False, seed: Optional[int] = None) -> str:
    buf = io.BytesIO()
    if noisy:
        rng = random.Random(seed)
        img.save(buf, format="JPEG", quality=rng.randint(45, 70))
    else:
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic image QA dataset from text JSONL")
    parser.add_argument("--input", required=True, help="Input text QA JSONL")
    parser.add_argument("--output", required=True, help="Output image QA JSONL")
    parser.add_argument("--font", default=None)
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(args.input).open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            if count >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            img = render_question_image(
                item["question"],
                item.get("options"),
                font_path=args.font,
                noisy=args.noisy,
                seed=idx,
            )
            b64 = image_to_base64(img, noisy=args.noisy, seed=idx)
            rec = dict(item)
            rec["ground_truth_ocr_text"] = item["question"]
            rec["question"] = "Đọc ảnh đính kèm và trả lời câu hỏi."
            rec["images"] = [{"role": "question", "base64": b64}]
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} image questions to {out_path}")


if __name__ == "__main__":
    main()
