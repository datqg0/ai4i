"""Build runtime index artifacts: chunks.jsonl, faiss.index, bm25.pkl, glossary.json."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.retrieve import FastTFIDFCosine, _build_bm25, chunk_search_text, tokenize_bm25
from .enrich_index import DEFAULT_GLOSSARY


def build_index(
    chunks_path: Path,
    out_dir: Path,
    embed_model_dir: Optional[Path] = None,
    glossary_path: Optional[Path] = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[Dict[str, Any]] = [
        json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    # Write final chunks.jsonl
    final_chunks_path = out_dir / "chunks.jsonl"
    with final_chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Build dual BM25 + TF-IDF cosine (exact + accent-folded) matching runtime tokenization
    texts = [chunk_search_text(c, include_d2q=True) for c in chunks]
    docs_exact = [tokenize_bm25(t, fold_accents=False) for t in texts]
    docs_folded = [tokenize_bm25(t, fold_accents=True) for t in texts]
    bm25_exact = _build_bm25(docs_exact)
    bm25_folded = _build_bm25(docs_folded)
    tfidf_exact = FastTFIDFCosine(docs_exact)
    tfidf_folded = FastTFIDFCosine(docs_folded)
    with (out_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(
            {
                "version": 3,
                "corpus_size": len(chunks),
                "exact": bm25_exact,
                "folded": bm25_folded,
                "tfidf_exact": tfidf_exact,
                "tfidf_folded": tfidf_folded,
            },
            f,
        )

    # Ensure glossary exists
    dst_glossary = out_dir / "glossary.json"
    if glossary_path and glossary_path.exists() and glossary_path.resolve() != dst_glossary.resolve():
        dst_glossary.write_text(glossary_path.read_text(encoding="utf-8"), encoding="utf-8")
    elif not dst_glossary.exists():
        dst_glossary.write_text(json.dumps(DEFAULT_GLOSSARY, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build FAISS dense index if embed model is present
    if embed_model_dir and str(embed_model_dir) != "." and (embed_model_dir / "config.json").exists():
        import torch
        from sentence_transformers import SentenceTransformer  # type: ignore

        device = os.getenv("AI4I_EMBED_DEVICE", "").strip() or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model = SentenceTransformer(str(embed_model_dir), device=device, local_files_only=True)
        model.max_seq_length = 512
        embs = np.asarray(
            model.encode(
                texts,
                batch_size=32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            ),
            dtype=np.float32,
        )
        try:
            import faiss  # type: ignore

            index = faiss.IndexFlatIP(embs.shape[1])
            index.add(embs)
            faiss.write_index(index, str(out_dir / "faiss.index"))
        except ImportError:
            np.save(str(out_dir / "embeddings.npy"), embs)

    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hybrid retrieval index")
    parser.add_argument("--chunks", default="work/chunks_enriched.jsonl")
    parser.add_argument("--out-dir", default="index")
    parser.add_argument("--embed-model", default="models/embed")
    parser.add_argument("--glossary", default="index/glossary.json")
    args = parser.parse_args()

    n = build_index(
        Path(args.chunks),
        Path(args.out_dir),
        embed_model_dir=Path(args.embed_model) if args.embed_model.strip() else None,
        glossary_path=Path(args.glossary),
    )
    print(f"Built index with {n} chunks in {args.out_dir}")


if __name__ == "__main__":
    main()
