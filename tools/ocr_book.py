"""Parallel Vision-LLM OCR of rendered textbook pages (Appendix A.1) + optional Tesseract cross-check."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List

from .llm_client import PrepAIClient

OCR_PROMPT_A1 = """Đây là ảnh một trang giáo trình tiếng Việt "Mạng truyền thông công nghiệp".
Hãy chép lại TOÀN BỘ nội dung trang thành markdown, trung thực với bản gốc:
- Giữ đúng dấu tiếng Việt, thuật ngữ và từ viết tắt (PROFIBUS, CAN, Modbus, AS-i, 10BASE-T…).
- Tiêu đề dùng #, ##, ###. Bảng dùng bảng markdown. Công thức viết dạng văn bản/LaTeX đơn giản, giữ đơn vị.
- Với hình/sơ đồ: viết 1 đoạn "[HÌNH: ...]" mô tả bằng lời và liệt kê các nhãn, số liệu có trong hình.
- Bỏ số trang, header/footer lặp. Nối các từ bị ngắt dòng.
- Không tự thêm, không sửa nội dung. Chỗ nào không đọc được ghi [?]."""


def ocr_single_page(client: PrepAIClient, img_path: Path, out_path: Path, overwrite: bool = False) -> str:
    if out_path.exists() and not overwrite:
        return out_path.read_text(encoding="utf-8")
    md = client.complete_vision(OCR_PROMPT_A1, img_path, temperature=0.0)
    out_path.write_text(md, encoding="utf-8")
    return md


def cross_check_tesseract(pages_dir: Path, ocr_dir: Path, report_path: Path) -> List[Dict[str, object]]:
    """Run local Tesseract `vie` as a secondary sanity check and flag low-agreement pages."""
    import pytesseract  # type: ignore
    from PIL import Image

    flagged: List[Dict[str, object]] = []
    for md_file in sorted(ocr_dir.glob("p-*.md")):
        img_file = pages_dir / f"{md_file.stem}.jpg"
        if not img_file.exists():
            continue
        md_text = md_file.read_text(encoding="utf-8").strip()
        tess_text = pytesseract.image_to_string(Image.open(img_file), lang="vie").strip()
        sim = SequenceMatcher(None, md_text[:2000].lower(), tess_text[:2000].lower()).ratio()
        if sim < 0.55:
            flagged.append({"page": md_file.stem, "similarity": round(sim, 3)})
    report_path.write_text(json.dumps(flagged, indent=2, ensure_ascii=False), encoding="utf-8")
    return flagged


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Vision OCR for textbook pages")
    parser.add_argument("--pages", default="work/pages")
    parser.add_argument("--out", default="work/ocr")
    parser.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--crosscheck", action="store_true", help="Also cross-check with Tesseract vie")
    args = parser.parse_args()

    pages_dir = Path(args.pages)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = PrepAIClient(provider=args.provider, model=args.model)

    images = sorted(pages_dir.glob("p-*.jpg"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(ocr_single_page, client, img, out_dir / f"{img.stem}.md", args.overwrite): img.name
            for img in images
        }
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                fut.result()
            except Exception as exc:
                print(f"[WARN] Failed {futs[fut]}: {exc}")
            if done % 20 == 0 or done == len(images):
                print(f"OCR progress: {done}/{len(images)}")

    if args.crosscheck:
        flagged = cross_check_tesseract(pages_dir, out_dir, out_dir.parent / "ocr_diff_report.json")
        print(f"Tesseract cross-check flagged {len(flagged)} pages for manual inspection.")


if __name__ == "__main__":
    main()
