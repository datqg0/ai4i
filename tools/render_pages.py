"""Render scanned textbook PDF pages into 200 DPI JPEG images (p-001.jpg ...)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def render_pdf(pdf_path: Path, out_dir: Path, dpi: int = 200) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(out_dir / f"p-{idx:03d}.jpg"), jpg_quality=92)
        return len(doc)
    except ImportError:
        if shutil.which("pdftoppm") is None:
            raise RuntimeError("Neither PyMuPDF (fitz) nor pdftoppm is installed.")
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-jpeg", str(pdf_path), str(out_dir / "p")],
            check=True,
        )
        return len(list(out_dir.glob("p-*.jpg")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDF pages to JPEG")
    parser.add_argument("--pdf", required=True, help="Path to scanned PDF")
    parser.add_argument("--out", default="work/pages", help="Output directory")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    n = render_pdf(Path(args.pdf), Path(args.out), dpi=args.dpi)
    print(f"Rendered {n} pages to {args.out}")


if __name__ == "__main__":
    main()
