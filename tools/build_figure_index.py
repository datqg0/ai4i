"""Build precomputed 0-parameter ORB + dHash visual index from cropped textbook figure images."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.figure_matcher import _extract_orb


def build_figure_index(
    figures_dir: Path,
    chunks_path: Path,
    out_dir: Path,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_by_id: Dict[str, Dict[str, Any]] = {}
    chunks_by_page: Dict[int, List[Dict[str, Any]]] = {}

    if chunks_path.exists():
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            if c.get("type") == "figure":
                chunks_by_id[str(c.get("chunk_id", ""))] = c
                pg = int(c.get("page_start") or c.get("page") or 0)
                chunks_by_page.setdefault(pg, []).append(c)

    img_paths = sorted(
        p for p in figures_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ) if figures_dir.exists() else []

    entries: List[Dict[str, Any]] = []
    arrays: Dict[str, np.ndarray] = {}

    for path in img_paths:
        dhash, pts, desc = _extract_orb(path.read_bytes())
        if dhash is None:
            continue
        stem = path.stem
        chunk = chunks_by_id.get(stem)
        page = 0
        title = stem
        chunk_id = stem
        if chunk is not None:
            page = int(chunk.get("page_start") or 0)
            title = str(chunk.get("section") or stem)
        else:
            m = re.match(r"^p0*(\d+)", stem, re.I)
            if m:
                page = int(m.group(1))
                cands = chunks_by_page.get(page, [])
                if cands:
                    chunk_id = str(cands[0].get("chunk_id", stem))
                    title = str(cands[0].get("section") or stem)

        idx = len(entries)
        entries.append(
            {
                "figure_id": stem,
                "chunk_id": chunk_id,
                "page": page,
                "title": title,
                "dhash": dhash,
            }
        )
        if desc is not None:
            arrays[f"desc_{idx}"] = desc
        if pts is not None:
            arrays[f"pts_{idx}"] = pts

    (out_dir / "figure_index.json").write_text(
        json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(str(out_dir / "figure_index.npz"), **arrays)
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 0-param ORB + dHash visual index for textbook figures")
    parser.add_argument("--figures-dir", default="index/figures")
    parser.add_argument("--chunks", default="index/chunks.jsonl")
    parser.add_argument("--out-dir", default="index")
    args = parser.parse_args()

    n = build_figure_index(Path(args.figures_dir), Path(args.chunks), Path(args.out_dir))
    print(f"Indexed {n} textbook figures into {args.out_dir}/figure_index.{{json,npz}}")


if __name__ == "__main__":
    main()
