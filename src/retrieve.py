"""Hybrid retrieval (accented + unaccented BM25 + dense FAISS) with RRF and cross-encoder reranking."""

from __future__ import annotations

import json
import math
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Settings
from .text_utils import tokenize_vi

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except ImportError:  # pragma: no cover
    BM25Okapi = None


class SimpleBM25:
    """Pure-Python BM25Okapi fallback when rank_bm25 is unavailable."""

    def __init__(self, corpus: Sequence[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        df: Counter[str] = Counter()
        for doc in corpus:
            freqs = Counter(doc)
            self.doc_freqs.append(freqs)
            self.doc_lens.append(len(doc))
            for term in freqs:
                df[term] += 1
        self.avgdl = (sum(self.doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        self.idf = {
            term: math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            for term, freq in df.items()
        }
        # Clamp negative idf on tiny corpora
        for term, val in self.idf.items():
            if val < 0.0:
                self.idf[term] = 0.01

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if not self.corpus_size or not query_tokens:
            return scores
        for i, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[i] or 1
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            s = 0.0
            for q in query_tokens:
                tf = freqs.get(q, 0)
                if tf:
                    idf = self.idf.get(q, 0.0)
                    s += idf * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            scores[i] = s
        return scores


class DenseEmbedder:
    """Offline wrapper around local bge-m3 embedding model."""

    def __init__(self, model_dir: Path, backend: str = "auto") -> None:
        self.available = False
        self._st_model = None
        if backend == "none" or backend == "mock" or not model_dir.exists():
            return
        # Ensure directory actually holds model config/weights before loading
        if not (model_dir / "config.json").exists():
            return
        try:
            import torch
            from sentence_transformers import SentenceTransformer  # type: ignore

            device = os.getenv("AI4I_EMBED_DEVICE", "").strip() or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self._st_model = SentenceTransformer(
                str(model_dir), device=device, local_files_only=True
            )
            self.available = True
        except Exception:
            self.available = False

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        if not self.available or self._st_model is None or not texts:
            return None
        emb = self._st_model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(emb, dtype=np.float32)


class CrossReranker:
    """Offline wrapper around local bge-reranker-v2-m3 cross-encoder."""

    def __init__(self, model_dir: Path, enabled: bool = True) -> None:
        self.available = False
        self._model = None
        self._tokenizer = None
        self._flag_reranker = None
        self._device = "cpu"
        if not enabled or not model_dir.exists() or not (model_dir / "config.json").exists():
            return
        try:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                from FlagEmbedding import FlagReranker  # type: ignore

                self._flag_reranker = FlagReranker(
                    str(model_dir), use_fp16=(self._device == "cuda")
                )
                self.available = True
                return
            except Exception:
                pass
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

            self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir), local_files_only=True
            ).to(self._device)
            self._model.eval()
            self.available = True
        except Exception:
            self.available = False

    def score_pairs(self, pairs: List[Tuple[str, str]]) -> Optional[List[float]]:
        if not self.available or not pairs:
            return None
        if self._flag_reranker is not None:
            scores = self._flag_reranker.compute_score(pairs, normalize=True)
            if isinstance(scores, (int, float)):
                return [float(scores)]
            return [float(s) for s in scores]
        if self._model is not None and self._tokenizer is not None:
            import torch

            with torch.no_grad():
                inputs = self._tokenizer(
                    pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self._device)
                logits = self._model(**inputs, return_dict=True).logits.view(-1).float()
                probs = torch.sigmoid(logits).cpu().tolist()
                return [float(p) for p in probs]
        return None


def _build_bm25(tokenized_docs: Sequence[List[str]]) -> Any:
    if not tokenized_docs:
        return SimpleBM25([])
    if BM25Okapi is not None:
        return BM25Okapi(list(tokenized_docs))
    return SimpleBM25(tokenized_docs)


class HybridRetriever:
    """Combines accented + unaccented BM25, FAISS dense search, RRF, and cross-encoder reranking."""

    def __init__(self, settings: Settings, chunks: Optional[List[Dict[str, Any]]] = None) -> None:
        self.settings = settings
        self.chunks: List[Dict[str, Any]] = []
        self._chunk_pos: Dict[str, int] = {}
        self.glossary: Dict[str, Any] = {}
        self.glossary_terms: List[str] = []

        self.bm25_exact: Any = None
        self.bm25_folded: Any = None
        self.bm25_no_d2q_exact: Any = None
        self.bm25_no_d2q_folded: Any = None
        self.faiss_index: Any = None
        self.embeddings: Optional[np.ndarray] = None

        self.embedder = DenseEmbedder(settings.embed_dir, backend=settings.embed_backend)
        self.reranker = CrossReranker(settings.rerank_dir, enabled=settings.rerank_enabled)

        if chunks is not None:
            self.load_from_chunks(chunks)
        else:
            self.load_from_disk(settings.index_dir)

    def load_from_disk(self, index_dir: Path) -> None:
        chunks_path = index_dir / "chunks.jsonl"
        glossary_path = index_dir / "glossary.json"
        if glossary_path.exists():
            try:
                self.glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
                self.glossary_terms = self._extract_glossary_terms(self.glossary)
            except Exception:
                self.glossary = {}

        if chunks_path.exists():
            loaded: List[Dict[str, Any]] = []
            with chunks_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        loaded.append(json.loads(line))
            self.chunks = loaded
        else:
            self.chunks = []

        bm25_path = index_dir / "bm25.pkl"
        if bm25_path.exists() and self.chunks:
            try:
                with bm25_path.open("rb") as f:
                    payload = pickle.load(f)
                self.bm25_exact = payload.get("exact")
                self.bm25_folded = payload.get("folded")
            except Exception:
                self.bm25_exact = None
                self.bm25_folded = None

        if self.chunks and (self.bm25_exact is None or self.bm25_folded is None):
            self._init_bm25_from_chunks()
        self._chunk_pos = {
            str(c.get("chunk_id") or c.get("id") or i): i for i, c in enumerate(self.chunks)
        }

        faiss_path = index_dir / "faiss.index"
        if faiss is not None and faiss_path.exists():
            try:
                self.faiss_index = faiss.read_index(str(faiss_path))
            except Exception:
                self.faiss_index = None

        emb_path = index_dir / "embeddings.npy"
        if self.faiss_index is None and emb_path.exists():
            try:
                self.embeddings = np.load(str(emb_path))
            except Exception:
                self.embeddings = None

    def load_from_chunks(self, chunks: List[Dict[str, Any]], glossary: Optional[Dict[str, Any]] = None) -> None:
        self.chunks = chunks
        self._chunk_pos = {
            str(c.get("chunk_id") or c.get("id") or i): i for i, c in enumerate(self.chunks)
        }
        if glossary:
            self.glossary = glossary
            self.glossary_terms = self._extract_glossary_terms(glossary)
        self._init_bm25_from_chunks()

    @staticmethod
    def _extract_glossary_terms(glossary: Dict[str, Any]) -> List[str]:
        terms: List[str] = []
        if isinstance(glossary.get("terms"), list):
            terms.extend(str(t) for t in glossary["terms"])
        if isinstance(glossary.get("synonyms"), dict):
            for k, v in glossary["synonyms"].items():
                terms.append(str(k))
                if isinstance(v, list):
                    terms.extend(str(x) for x in v)
                else:
                    terms.append(str(v))
        return list(dict.fromkeys(t.strip() for t in terms if len(t.strip()) >= 3))

    @staticmethod
    def _chunk_search_text(chunk: Dict[str, Any], include_d2q: bool = True) -> str:
        parts = [
            str(chunk.get("chapter", "")),
            str(chunk.get("section", "")),
            str(chunk.get("text", "")),
        ]
        if chunk.get("labels"):
            parts.append(" ".join(str(x) for x in chunk["labels"]))
        if include_d2q and chunk.get("doc2query"):
            parts.append(" ".join(str(x) for x in chunk["doc2query"]))
        return "\n".join(p for p in parts if p)

    def _init_bm25_from_chunks(self) -> None:
        docs_exact = [tokenize_vi(self._chunk_search_text(c, True), fold_accents=False) for c in self.chunks]
        docs_folded = [tokenize_vi(self._chunk_search_text(c, True), fold_accents=True) for c in self.chunks]
        self.bm25_exact = _build_bm25(docs_exact)
        self.bm25_folded = _build_bm25(docs_folded)

    def _ensure_no_d2q_bm25(self) -> None:
        if self.bm25_no_d2q_exact is None:
            docs_exact = [tokenize_vi(self._chunk_search_text(c, False), fold_accents=False) for c in self.chunks]
            docs_folded = [tokenize_vi(self._chunk_search_text(c, False), fold_accents=True) for c in self.chunks]
            self.bm25_no_d2q_exact = _build_bm25(docs_exact)
            self.bm25_no_d2q_folded = _build_bm25(docs_folded)

    def _expand_query_with_glossary(self, query: str) -> str:
        syns = self.glossary.get("synonyms")
        if not isinstance(syns, dict) or not query:
            return query
        q_low = query.lower()
        additions: List[str] = []
        for k, v in syns.items():
            if str(k).lower() in q_low:
                if isinstance(v, list):
                    additions.extend(str(x) for x in v)
                else:
                    additions.append(str(v))
        if not additions:
            return query
        deduped = list(dict.fromkeys(additions))
        return f"{query} {' '.join(deduped[:10])}"

    def _bm25_search(self, query: str, top_k: int, use_doc2query: bool = True) -> List[Tuple[int, float]]:
        if not self.chunks:
            return []
        q_expanded = self._expand_query_with_glossary(query)
        toks_exact = tokenize_vi(q_expanded, fold_accents=False)
        toks_folded = tokenize_vi(q_expanded, fold_accents=True)

        if use_doc2query:
            m_exact, m_folded = self.bm25_exact, self.bm25_folded
        else:
            self._ensure_no_d2q_bm25()
            m_exact, m_folded = self.bm25_no_d2q_exact, self.bm25_no_d2q_folded

        s_exact = np.asarray(m_exact.get_scores(toks_exact), dtype=np.float32) if m_exact else np.zeros(len(self.chunks))
        s_folded = np.asarray(m_folded.get_scores(toks_folded), dtype=np.float32) if m_folded else np.zeros(len(self.chunks))
        scores = 0.7 * s_exact + 0.3 * s_folded
        order = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in order if scores[idx] > 0]

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        if not self.chunks or not self.embedder.available:
            return []
        q_vec = self.embedder.encode([query])
        if q_vec is None:
            return []
        if self.faiss_index is not None:
            k = min(top_k, len(self.chunks))
            sims, idxs = self.faiss_index.search(q_vec, k)
            return [(int(i), float(s)) for i, s in zip(idxs[0], sims[0]) if i >= 0]
        if self.embeddings is not None and len(self.embeddings) == len(self.chunks):
            sims = (self.embeddings @ q_vec[0]).astype(np.float32)
            order = np.argsort(-sims)[:top_k]
            return [(int(idx), float(sims[idx])) for idx in order]
        return []

    def _rrf_fuse(
        self, ranked_lists: Sequence[List[Tuple[int, float]]], top_n: int
    ) -> List[Tuple[int, float]]:
        rrf_scores: Dict[int, float] = {}
        k_const = float(self.settings.rrf_k)
        for lst in ranked_lists:
            for rank, (doc_idx, _) in enumerate(lst, start=1):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k_const + rank)
        ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ordered[:top_n]

    def match_figures_by_labels(self, labels: Sequence[str], top_k: int = 2) -> List[Dict[str, Any]]:
        """Match diagram OCR labels against figure chunks (Section 5.6 / 6.8)."""
        if not labels or not self.chunks:
            return []
        fig_indices = [i for i, c in enumerate(self.chunks) if c.get("type") == "figure"]
        if not fig_indices:
            return []
        q = " ".join(labels)
        hits = self._bm25_search(q, top_k=len(self.chunks))
        fig_set = set(fig_indices)
        matched = [dict(self.chunks[idx], score=score) for idx, score in hits if idx in fig_set]
        return matched[:top_k]

    def _expand_with_neighbors(
        self, selected: List[Dict[str, Any]], max_extra: int = 2
    ) -> List[Dict[str, Any]]:
        """Append immediate next/prev same-chapter chunks when a retrieved passage ends or starts mid-sentence."""
        if not selected or not self._chunk_pos:
            return selected
        seen_ids = {str(c.get("chunk_id") or c.get("id") or "") for c in selected}
        expanded = list(selected)
        added = 0
        for chunk in selected[:2]:
            if added >= max_extra:
                break
            if chunk.get("type", "text") != "text":
                continue
            cid = str(chunk.get("chunk_id") or chunk.get("id") or "")
            pos = self._chunk_pos.get(cid)
            if pos is None:
                continue
            cur_chap = chunk.get("chapter", "")
            cur_page = int(chunk.get("page_start") or chunk.get("page") or 0)
            text = str(chunk.get("text", "")).strip()
            offsets: List[int] = []
            if text and text[0].islower():
                offsets.append(-1)
            offsets.append(1)
            for off in offsets:
                if added >= max_extra:
                    break
                npos = pos + off
                if not (0 <= npos < len(self.chunks)):
                    continue
                nb = self.chunks[npos]
                ncid = str(nb.get("chunk_id") or nb.get("id") or npos)
                if ncid in seen_ids or nb.get("type", "text") != "text":
                    continue
                nb_page = int(nb.get("page_start") or nb.get("page") or 0)
                if nb.get("chapter", "") == cur_chap and abs(nb_page - cur_page) <= 1:
                    expanded.append(dict(nb))
                    seen_ids.add(ncid)
                    added += 1
        return expanded

    def retrieve(
        self,
        question: str,
        options: Optional[Dict[str, str]] = None,
        qtype: str = "single",
        k: Optional[int] = None,
        diagram_labels: Optional[Sequence[str]] = None,
        use_rerank: Optional[bool] = None,
        use_bm25: bool = True,
        use_dense: bool = True,
        use_doc2query: bool = True,
        expand_adjacent: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k context chunks using hybrid search, RRF, and optional reranking."""
        if not self.chunks:
            return []
        target_k = k or (
            self.settings.context_top_k_multi if qtype == "multi" else self.settings.context_top_k
        )
        queries: List[str] = []
        if options and qtype == "multi":
            queries.append(question)
            for opt_val in options.values():
                if opt_val:
                    queries.append(f"{question} {opt_val}")
        elif options and qtype in {"single", "calc"}:
            opt_str = " ".join(str(v) for v in options.values() if v)
            queries.append(f"{question} {opt_str}".strip())
        else:
            queries.append(question)

        ranked_lists: List[List[Tuple[int, float]]] = []
        for q in queries:
            if use_bm25:
                ranked_lists.append(self._bm25_search(q, self.settings.bm25_top_k, use_doc2query=use_doc2query))
            if use_dense:
                dense_hits = self._dense_search(q, self.settings.dense_top_k)
                if dense_hits:
                    ranked_lists.append(dense_hits)

        # Fallback if BM25 produced zero hits (e.g. very short or unindexed query)
        fused = self._rrf_fuse(ranked_lists, top_n=self.settings.rerank_top_n)
        if not fused:
            return [dict(c) for c in self.chunks[:target_k]]

        candidates = [dict(self.chunks[idx], rrf_score=score) for idx, score in fused]

        wants_figure = bool(diagram_labels) or any(
            kw in question.lower() for kw in ("sơ đồ", "hình vẽ", "biểu đồ", "trên hình", "trong hình", "của hình")
        )
        if not wants_figure:
            non_figs = [c for c in candidates if c.get("type") != "figure"]
            figs = [c for c in candidates if c.get("type") == "figure"]
            if len(non_figs) >= target_k:
                candidates = non_figs + figs

        # Inject matched figure chunk for diagram queries without displacing #1 RRF result
        if diagram_labels:
            fig_hits = self.match_figures_by_labels(diagram_labels, top_k=1)
            seen_ids = {c.get("chunk_id") for c in candidates}
            insert_pos = min(1, len(candidates))
            for fh in fig_hits:
                if fh.get("chunk_id") not in seen_ids:
                    candidates.insert(insert_pos, fh)
                    seen_ids.add(fh.get("chunk_id"))

        # Boost formula table chunks for calc questions
        if qtype == "calc":
            formula_chunks = [c for c in self.chunks if c.get("type") == "formula_table"]
            seen_ids = {c.get("chunk_id") for c in candidates}
            for fc in formula_chunks[:1]:
                if fc.get("chunk_id") not in seen_ids:
                    candidates.append(dict(fc))

        do_rerank = self.settings.rerank_enabled if use_rerank is None else use_rerank
        if do_rerank and self.reranker.available and len(candidates) > 1:
            pairs = [(question, str(c.get("text", ""))) for c in candidates[: self.settings.rerank_top_n]]
            scores = self.reranker.score_pairs(pairs)
            if scores is not None:
                for c, sc in zip(candidates, scores):
                    c["rerank_score"] = sc
                candidates.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)

        final_hits = candidates[:target_k]
        if expand_adjacent:
            return self._expand_with_neighbors(final_hits, max_extra=2)
        return final_hits
