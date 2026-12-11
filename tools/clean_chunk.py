"""Clean OCR markdown pages, split by headings into 300-500 token chunks without breaking tables/formulas."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CHAPTER_RE = re.compile(r"^#{1,2}\s*(?:CHƯƠNG|Chương)\s+(\d+|[IVX]+)(?:[:.\s\-]+(.*))?$", re.I)
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
PAGE_NUM_ONLY_RE = re.compile(r"^\s*[-–—]?\s*\d{1,3}\s*[-–—]?\s*$")


def _estimate_tokens(text: str) -> int:
    # Approximate Vietnamese/technical subword token count (~1.35 * whitespace words)
    return max(1, int(len(text.split()) * 1.35))


def _strip_repeated_headers_footers(pages: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """Detect lines that repeat verbatim at top/bottom of >= 4 pages and remove them."""
    edge_counts: Counter[str] = Counter()
    for _, content in pages:
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if not lines:
            continue
        for ln in lines[:2] + lines[-2:]:
            if len(ln) <= 80 and not ln.startswith("#"):
                edge_counts[ln] += 1

    repeated = {ln for ln, cnt in edge_counts.items() if cnt >= max(4, len(pages) // 8)}
    cleaned: List[Tuple[int, str]] = []
    for pnum, content in pages:
        kept: List[str] = []
        for ln in content.splitlines():
            s = ln.strip()
            if s in repeated or PAGE_NUM_ONLY_RE.match(s):
                continue
            kept.append(ln)
        text = "\n".join(kept)
        # Rejoin words broken across lines with trailing hyphen (ignoring markdown list items / tables)
        text = re.sub(r"([A-Za-zÀ-ỹ])-\n([a-zà-ỹ])", r"\1\2", text)
        cleaned.append((pnum, text.strip()))
    return cleaned


def _split_atomic_blocks(text: str) -> List[str]:
    """Split markdown into paragraphs while keeping markdown tables and $$...$$ blocks intact."""
    lines = text.splitlines()
    blocks: List[str] = []
    buf: List[str] = []
    in_math = False
    in_table = False

    def flush() -> None:
        if buf:
            blk = "\n".join(buf).strip()
            if blk:
                blocks.append(blk)
            buf.clear()

    for ln in lines:
        s = ln.strip()
        if s.startswith("$$"):
            if not in_math:
                flush()
                in_math = True
                buf.append(ln)
                if s.endswith("$$") and len(s) > 4:
                    in_math = False
                    flush()
            else:
                buf.append(ln)
                in_math = False
                flush()
            continue

        if in_math:
            buf.append(ln)
            continue

        is_table_line = s.startswith("|") and "|" in s[1:]
        if is_table_line:
            if not in_table:
                flush()
                in_table = True
            buf.append(ln)
            continue
        elif in_table:
            in_table = False
            flush()

        if HEADING_RE.match(s) or CHAPTER_RE.match(s):
            flush()
            blocks.append(ln.strip())
            continue

        if not s:
            flush()
        else:
            buf.append(ln)

    flush()
    return blocks


def chunk_pages(
    pages: List[Tuple[int, str]],
    target_tokens: int = 420,
    overlap_tokens: int = 65,
    extra_figures: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Chunk cleaned OCR pages by chapter/section headings with overlap and metadata."""
    cleaned_pages = _strip_repeated_headers_footers(pages)
    current_chapter = "Chung"
    current_section = "Mở đầu"

    # Flatten into (page_num, chapter, section, block_text)
    entries: List[Tuple[int, str, str, str]] = []
    for pnum, content in cleaned_pages:
        for blk in _split_atomic_blocks(content):
            first_line = blk.splitlines()[0].strip()
            m_ch = CHAPTER_RE.match(first_line)
            if m_ch:
                ch_num = m_ch.group(1)
                ch_title = (m_ch.group(2) or "").strip()
                current_chapter = f"Chương {ch_num}" + (f": {ch_title}" if ch_title else "")
                current_section = current_chapter
                entries.append((pnum, current_chapter, current_section, blk))
                continue
            m_hd = HEADING_RE.match(first_line)
            if m_hd:
                current_section = m_hd.group(2).strip()
            entries.append((pnum, current_chapter, current_section, blk))

    chunks: List[Dict[str, Any]] = []
    buf_blocks: List[Tuple[int, str, str, str]] = []
    buf_tokens = 0
    chunk_idx = 0

    def emit_chunk(blocks: List[Tuple[int, str, str, str]]) -> None:
        nonlocal chunk_idx
        if not blocks:
            return
        chunk_idx += 1
        text = "\n\n".join(b[3] for b in blocks).strip()
        chunks.append(
            {
                "chunk_id": f"c-{chunk_idx:04d}",
                "type": "text",
                "chapter": blocks[0][1],
                "section": blocks[-1][2],
                "page_start": min(b[0] for b in blocks),
                "page_end": max(b[0] for b in blocks),
                "text": text,
                "doc2query": [],
            }
        )

    for entry in entries:
        _, ch, _, blk = entry
        blk_toks = _estimate_tokens(blk)
        # Flush on chapter boundary or when adding block exceeds target
        if buf_blocks and (buf_blocks[0][1] != ch or buf_tokens + blk_toks > target_tokens):
            emit_chunk(buf_blocks)
            if buf_blocks[0][1] == ch:
                # Retain tail blocks up to overlap_tokens
                overlap: List[Tuple[int, str, str, str]] = []
                ov_toks = 0
                for prev in reversed(buf_blocks):
                    t = _estimate_tokens(prev[3])
                    if ov_toks + t > overlap_tokens and overlap:
                        break
                    overlap.insert(0, prev)
                    ov_toks += t
                buf_blocks = overlap
                buf_tokens = ov_toks
            else:
                buf_blocks = []
                buf_tokens = 0

        buf_blocks.append(entry)
        buf_tokens += blk_toks

    emit_chunk(buf_blocks)

    if extra_figures:
        chunks.extend(extra_figures)

    return chunks


def load_ocr_dir(ocr_dir: Path) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
    for p in sorted(ocr_dir.glob("*.md")):
        m = re.search(r"(\d+)", p.stem)
        pnum = int(m.group(1)) if m else len(pages) + 1
        pages.append((pnum, p.read_text(encoding="utf-8")))
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean OCR markdown and build chunks")
    parser.add_argument("--ocr-dir", default="work/ocr")
    parser.add_argument("--figures", default="work/figures.jsonl")
    parser.add_argument("--out", default="work/chunks_raw.jsonl")
    parser.add_argument("--target-tokens", type=int, default=420)
    parser.add_argument("--overlap-tokens", type=int, default=65)
    args = parser.parse_args()

    pages = load_ocr_dir(Path(args.ocr_dir))
    extra_figs: List[Dict[str, Any]] = []
    fig_path = Path(args.figures)
    if fig_path.exists():
        for line in fig_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                extra_figs.append(json.loads(line))

    chunks = chunk_pages(
        pages,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
        extra_figures=extra_figs,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {out_path}")


if __name__ == "__main__":
    main()
