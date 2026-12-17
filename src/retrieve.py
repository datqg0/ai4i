"""Hybrid retrieval (accented + unaccented BM25 + dense FAISS) with RRF and cross-encoder reranking."""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import re
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Settings
from .text_utils import tokenize_vi

logger = logging.getLogger(__name__)

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except ImportError:  # pragma: no cover
    BM25Okapi = None


def tokenize_bm25(text: str, fold_accents: bool = False) -> List[str]:
    """Tokenize Vietnamese technical text and append adjacent word bigrams for compound terms."""
    toks = tokenize_vi(text, fold_accents=fold_accents)
    if len(toks) < 2:
        return toks
    return toks + [f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)]


def chunk_search_text(chunk: Dict[str, Any], include_d2q: bool = True) -> str:
    """Build searchable text for a chunk with section and diagram label weighting."""
    sec = str(chunk.get("section", ""))
    parts = [str(chunk.get("chapter", ""))]
    if sec:
        parts.extend([sec, sec])
    parts.append(str(chunk.get("text", "")))
    if chunk.get("labels"):
        lbl = " ".join(str(x) for x in chunk["labels"])
        parts.extend([lbl, lbl])
    if include_d2q and chunk.get("doc2query"):
        parts.append(" ".join(str(x) for x in chunk["doc2query"]))
    return "\n".join(p for p in parts if p)


class FastBM25:
    """Vectorized inverted-index BM25Okapi using NumPy posting arrays."""

    def __init__(self, corpus: Sequence[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(doc_lens) / self.corpus_size) if self.corpus_size else 1.0
        postings: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for i, doc in enumerate(corpus):
            dl = doc_lens[i] or 1
            denom_base = k1 * (1.0 - b + b * dl / self.avgdl)
            for term, tf in Counter(doc).items():
                postings[term].append((i, (tf * (k1 + 1.0)) / (tf + denom_base)))
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for term, entries in postings.items():
            df = len(entries)
            idf = max(0.01, math.log(self.corpus_size - df + 0.5) - math.log(df + 0.5))
            self.postings[term] = (
                np.array([e[0] for e in entries], dtype=np.int32),
                np.array([idf * e[1] for e in entries], dtype=np.float32),
            )

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if not self.corpus_size or not query_tokens:
            return scores
        for q in query_tokens:
            p = self.postings.get(q)
            if p is not None:
                scores[p[0]] += p[1]
        return scores


class SimpleBM25(FastBM25):
    """Backward-compatible alias for FastBM25."""


class FastTFIDFCosine:
    """Vectorized sublinear TF-IDF cosine scorer over an inverted index."""

    def __init__(self, corpus: Sequence[List[str]]) -> None:
        self.corpus_size = len(corpus)
        df: Counter[str] = Counter()
        doc_cnts: List[Counter[str]] = []
        for doc in corpus:
            cnt = Counter(doc)
            doc_cnts.append(cnt)
            for term in cnt:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log((self.corpus_size + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }
        postings: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for i, cnt in enumerate(doc_cnts):
            weights = [(term, (1.0 + math.log(tf)) * self.idf[term]) for term, tf in cnt.items()]
            norm = math.sqrt(sum(w * w for _, w in weights)) or 1.0
            for term, w in weights:
                postings[term].append((i, w / norm))
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            term: (
                np.array([e[0] for e in entries], dtype=np.int32),
                np.array([e[1] for e in entries], dtype=np.float32),
            )
            for term, entries in postings.items()
        }

    def get_scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if not self.corpus_size or not query_tokens:
            return scores
        for term, tf in Counter(query_tokens).items():
            p = self.postings.get(term)
            if p is not None:
                q_w = (1.0 + math.log(tf)) * self.idf[term]
                scores[p[0]] += q_w * p[1]
        return scores


class DenseEmbedder:
    """Offline wrapper around local bge-m3 embedding model with LRU query cache."""

    def __init__(self, model_dir: Path, backend: str = "auto", cache_max: int = 256) -> None:
        self.available = False
        self._st_model = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_max = cache_max
        self._lock = Lock()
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
            self._st_model.max_seq_length = 512
            self.available = True
        except Exception:
            self.available = False

    def encode(self, texts: List[str]) -> Optional[np.ndarray]:
        if not self.available or self._st_model is None or not texts:
            return None
        with self._lock:
            cached_vecs: Dict[int, np.ndarray] = {}
            missing_indices: List[int] = []
            missing_texts: List[str] = []
            for idx, txt in enumerate(texts):
                vec = self._cache.get(txt)
                if vec is not None:
                    self._cache.move_to_end(txt)
                    cached_vecs[idx] = vec
                else:
                    missing_indices.append(idx)
                    missing_texts.append(txt)

        if missing_texts:
            new_embs = np.asarray(
                self._st_model.encode(
                    missing_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
                ),
                dtype=np.float32,
            )
            with self._lock:
                for pos, idx in enumerate(missing_indices):
                    vec = new_embs[pos]
                    txt = missing_texts[pos]
                    cached_vecs[idx] = vec
                    if self._cache_max > 0:
                        self._cache[txt] = vec
                        self._cache.move_to_end(txt)
                        if len(self._cache) > self._cache_max:
                            self._cache.popitem(last=False)

        ordered = [cached_vecs[i] for i in range(len(texts))]
        return np.vstack(ordered).astype(np.float32, copy=False)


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


def _build_bm25(tokenized_docs: Sequence[List[str]]) -> FastBM25:
    if not tokenized_docs:
        return FastBM25([])
    return FastBM25(tokenized_docs)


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
        self.tfidf_exact: Any = None
        self.tfidf_folded: Any = None
        self.bm25_no_d2q_exact: Any = None
        self.bm25_no_d2q_folded: Any = None
        self._page_text_indices: Dict[int, List[int]] = {}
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

        n_chunks = len(self.chunks)
        bm25_path = index_dir / "bm25.pkl"
        if bm25_path.exists() and self.chunks:
            try:
                with bm25_path.open("rb") as f:
                    payload = pickle.load(f)
                bm_ex = payload.get("exact")
                bm_fo = payload.get("folded")
                tf_ex = payload.get("tfidf_exact")
                tf_fo = payload.get("tfidf_folded")
                if (
                    payload.get("version") == 3
                    and getattr(bm_ex, "corpus_size", -1) == n_chunks
                    and getattr(bm_fo, "corpus_size", -1) == n_chunks
                    and getattr(tf_ex, "corpus_size", -1) == n_chunks
                    and getattr(tf_fo, "corpus_size", -1) == n_chunks
                ):
                    self.bm25_exact = bm_ex
                    self.bm25_folded = bm_fo
                    self.tfidf_exact = tf_ex
                    self.tfidf_folded = tf_fo
                else:
                    logger.warning(
                        "Ignoring stale/incompatible bm25.pkl (version=%s, exact_size=%s, chunks=%d); rebuilding in memory.",
                        payload.get("version"),
                        getattr(bm_ex, "corpus_size", None),
                        n_chunks,
                    )
            except Exception:
                self.bm25_exact = None
                self.bm25_folded = None
                self.tfidf_exact = None
                self.tfidf_folded = None

        if self.chunks and (self.bm25_exact is None or self.bm25_folded is None or self.tfidf_exact is None):
            self._init_bm25_from_chunks()
        self._build_page_text_map()
        self._chunk_pos = {
            str(c.get("chunk_id") or c.get("id") or i): i for i, c in enumerate(self.chunks)
        }

        faiss_path = index_dir / "faiss.index"
        if faiss is not None and faiss_path.exists():
            try:
                idx = faiss.read_index(str(faiss_path))
                if idx.ntotal == n_chunks:
                    self.faiss_index = idx
                else:
                    logger.warning(
                        "Ignoring misaligned faiss.index (ntotal=%d != chunks=%d).",
                        idx.ntotal,
                        n_chunks,
                    )
                    self.faiss_index = None
            except Exception:
                self.faiss_index = None

        emb_path = index_dir / "embeddings.npy"
        if self.faiss_index is None and emb_path.exists():
            try:
                arr = np.load(str(emb_path))
                if len(arr) == n_chunks:
                    self.embeddings = arr
                else:
                    logger.warning(
                        "Ignoring misaligned embeddings.npy (rows=%d != chunks=%d).",
                        len(arr),
                        n_chunks,
                    )
            except Exception:
                self.embeddings = None

    def _build_page_text_map(self) -> None:
        page_map: Dict[int, List[int]] = defaultdict(list)
        for i, c in enumerate(self.chunks):
            if c.get("type", "text") == "text":
                page = int(c.get("page_start") or c.get("page") or 0)
                if page > 0:
                    page_map[page].append(i)
        self._page_text_indices = dict(page_map)

    def load_from_chunks(self, chunks: List[Dict[str, Any]], glossary: Optional[Dict[str, Any]] = None) -> None:
        self.chunks = chunks
        self._chunk_pos = {
            str(c.get("chunk_id") or c.get("id") or i): i for i, c in enumerate(self.chunks)
        }
        if glossary:
            self.glossary = glossary
            self.glossary_terms = self._extract_glossary_terms(glossary)
        self._init_bm25_from_chunks()
        self._build_page_text_map()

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
        return chunk_search_text(chunk, include_d2q=include_d2q)

    def _init_bm25_from_chunks(self) -> None:
        docs_exact = [tokenize_bm25(self._chunk_search_text(c, True), fold_accents=False) for c in self.chunks]
        docs_folded = [tokenize_bm25(self._chunk_search_text(c, True), fold_accents=True) for c in self.chunks]
        self.bm25_exact = _build_bm25(docs_exact)
        self.bm25_folded = _build_bm25(docs_folded)
        self.tfidf_exact = FastTFIDFCosine(docs_exact)
        self.tfidf_folded = FastTFIDFCosine(docs_folded)

    def _ensure_no_d2q_bm25(self) -> None:
        if self.bm25_no_d2q_exact is None:
            docs_exact = [tokenize_bm25(self._chunk_search_text(c, False), fold_accents=False) for c in self.chunks]
            docs_folded = [tokenize_bm25(self._chunk_search_text(c, False), fold_accents=True) for c in self.chunks]
            self.bm25_no_d2q_exact = _build_bm25(docs_exact)
            self.bm25_no_d2q_folded = _build_bm25(docs_folded)

    def _expand_query_with_glossary(self, query: str) -> str:
        syns = self.glossary.get("synonyms")
        if not isinstance(syns, dict) or not query:
            return query
        q_low = query.lower()
        additions: List[str] = []
        for k, v in syns.items():
            k_low = str(k).strip().lower()
            if not k_low:
                continue
            if re.search(rf"(?<!\w){re.escape(k_low)}(?!\w)", q_low, re.UNICODE):
                if isinstance(v, list):
                    additions.extend(str(x) for x in v)
                else:
                    additions.append(str(v))
        if not additions:
            return query
        deduped = list(dict.fromkeys(additions))
        return f"{query} {' '.join(deduped[:10])}"

    def _bm25_scores_raw(self, query: str, use_doc2query: bool = True) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)
        q_expanded = self._expand_query_with_glossary(query)
        toks_exact = tokenize_bm25(q_expanded, fold_accents=False)
        toks_folded = tokenize_bm25(q_expanded, fold_accents=True)

        if use_doc2query:
            m_exact, m_folded = self.bm25_exact, self.bm25_folded
        else:
            self._ensure_no_d2q_bm25()
            m_exact, m_folded = self.bm25_no_d2q_exact, self.bm25_no_d2q_folded

        s_exact = np.asarray(m_exact.get_scores(toks_exact), dtype=np.float32) if m_exact else np.zeros(len(self.chunks))
        s_folded = np.asarray(m_folded.get_scores(toks_folded), dtype=np.float32) if m_folded else np.zeros(len(self.chunks))
        return 0.7 * s_exact + 0.3 * s_folded

    def _bm25_search(self, query: str, top_k: int, use_doc2query: bool = True) -> List[Tuple[int, float]]:
        if not self.chunks:
            return []
        scores = self._bm25_scores_raw(query, use_doc2query=use_doc2query)
        order = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in order if scores[idx] > 0]

    def _tfidf_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        if not self.chunks or self.tfidf_exact is None or self.tfidf_folded is None:
            return []
        q_expanded = self._expand_query_with_glossary(query)
        toks_exact = tokenize_bm25(q_expanded, fold_accents=False)
        toks_folded = tokenize_bm25(q_expanded, fold_accents=True)
        s_exact = np.asarray(self.tfidf_exact.get_scores(toks_exact), dtype=np.float32)
        s_folded = np.asarray(self.tfidf_folded.get_scores(toks_folded), dtype=np.float32)
        scores = 0.7 * s_exact + 0.3 * s_folded
        order = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in order if scores[idx] > 0]

    def _dense_search_batch(self, queries: List[str], top_k: int) -> List[List[Tuple[int, float]]]:
        if not self.chunks or not self.embedder.available or not queries:
            return []
        n_chunks = len(self.chunks)
        expanded = [self._expand_query_with_glossary(q) for q in queries]
        q_vecs = self.embedder.encode(expanded)
        if q_vecs is None:
            return []
        if self.faiss_index is not None and self.faiss_index.ntotal == n_chunks:
            k = min(top_k, n_chunks)
            sims, idxs = self.faiss_index.search(q_vecs, k)
            return [
                [(int(i), float(s)) for i, s in zip(row_i, row_s) if 0 <= int(i) < n_chunks]
                for row_i, row_s in zip(idxs, sims)
            ]
        if self.embeddings is not None and len(self.embeddings) == n_chunks:
            sim_mat = (q_vecs @ self.embeddings.T).astype(np.float32)
            out: List[List[Tuple[int, float]]] = []
            for row in sim_mat:
                order = np.argsort(-row)[:top_k]
                out.append([(int(idx), float(row[idx])) for idx in order if 0 <= int(idx) < n_chunks])
            return out
        return []

    def _dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        batch = self._dense_search_batch([query], top_k)
        return batch[0] if batch else []

    def _rrf_fuse(
        self,
        ranked_lists: Sequence[List[Tuple[int, float]]],
        top_n: int,
        weights: Optional[Sequence[float]] = None,
    ) -> List[Tuple[int, float]]:
        rrf_scores: Dict[int, float] = {}
        k_const = float(self.settings.rrf_k)
        list_weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
        for lst, w in zip(ranked_lists, list_weights):
            for rank, (doc_idx, _) in enumerate(lst, start=1):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + float(w) / (k_const + rank)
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
        if options and qtype in {"single", "multi", "calc"}:
            opt_str = " ".join(str(v) for v in options.values() if v)
            queries.append(f"{question} {opt_str}".strip())
        else:
            queries.append(question)

        ranked_lists: List[List[Tuple[int, float]]] = []
        list_weights: List[float] = []
        if use_bm25:
            for q in queries:
                ranked_lists.append(self._bm25_search(q, self.settings.bm25_top_k, use_doc2query=use_doc2query))
                list_weights.append(1.0)
                if use_doc2query and self.tfidf_exact is not None:
                    tf_hits = self._tfidf_search(q, self.settings.bm25_top_k)
                    if tf_hits:
                        ranked_lists.append(tf_hits)
                        list_weights.append(0.6)
        if use_dense:
            for dense_hits in self._dense_search_batch(queries, self.settings.dense_top_k):
                if dense_hits:
                    ranked_lists.append(dense_hits)
                    list_weights.append(1.0)

        # Fallback if BM25 produced zero hits (e.g. very short or unindexed query)
        fused = self._rrf_fuse(ranked_lists, top_n=self.settings.rerank_top_n, weights=list_weights)
        if not fused:
            return [dict(c) for c in self.chunks[:target_k]]

        n_chunks = len(self.chunks)
        candidates = [
            dict(self.chunks[idx], rrf_score=score)
            for idx, score in fused
            if 0 <= idx < n_chunks
        ]
        if not candidates:
            return [dict(c) for c in self.chunks[:target_k]]

        wants_figure = bool(diagram_labels) or any(
            kw in question.lower() for kw in ("sơ đồ", "hình vẽ", "biểu đồ", "trên hình", "trong hình", "của hình")
        )
        if not wants_figure and candidates:
            top_is_fig = candidates[0].get("type") == "figure"
            non_figs = [c for c in candidates if c.get("type") != "figure"]
            figs = [c for c in candidates if c.get("type") == "figure"]
            if len(non_figs) >= target_k:
                # Keep text at slot #1, but preserve a #1 figure at slot #2 when target_k >= 2
                if top_is_fig and target_k >= 2 and figs:
                    candidates = [non_figs[0], figs[0]] + non_figs[1:] + figs[1:]
                else:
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

        # Pair a top figure chunk with explanatory text from the same page when missing
        if target_k >= 3 and self._page_text_indices:
            top_slice_ids = {c.get("chunk_id") for c in candidates[:target_k]}
            for fc in candidates[:2]:
                if fc.get("type") != "figure":
                    continue
                fpage = int(fc.get("page_start") or fc.get("page") or 0)
                same_page_idxs = self._page_text_indices.get(fpage)
                if not same_page_idxs:
                    continue
                if any(self.chunks[idx].get("chunk_id") in top_slice_ids for idx in same_page_idxs):
                    break
                raw_scores = self._bm25_scores_raw(queries[0], use_doc2query=use_doc2query) if len(same_page_idxs) > 1 else None
                best_idx = (
                    max(same_page_idxs, key=lambda idx: float(raw_scores[idx]))
                    if raw_scores is not None and len(raw_scores) == len(self.chunks)
                    else same_page_idxs[0]
                )
                paired = dict(self.chunks[best_idx])
                paired_id = paired.get("chunk_id")
                candidates = [c for c in candidates if c.get("chunk_id") != paired_id]
                insert_pos = min(2, max(0, target_k - 1), len(candidates))
                candidates.insert(insert_pos, paired)
                break

        do_rerank = self.settings.rerank_enabled if use_rerank is None else use_rerank
        if do_rerank and self.reranker.available and len(candidates) > 1:
            rerank_q = question
            if options and qtype in {"single", "multi", "calc"}:
                opt_str = " ".join(str(v) for v in options.values() if v)
                rerank_q = f"{question} {opt_str}"[:400]
            pairs = []
            for c in candidates[: self.settings.rerank_top_n]:
                sec = str(c.get("section", "")).strip()
                txt = str(c.get("text", "")).strip()
                doc_txt = f"{sec}\n{txt}" if sec and sec not in txt else txt
                pairs.append((rerank_q, doc_txt))
            scores = self.reranker.score_pairs(pairs)
            if scores is not None:
                for c, sc in zip(candidates, scores):
                    c["rerank_score"] = sc
                candidates.sort(key=lambda c: c.get("rerank_score", 0.0), reverse=True)

        # Ensure formula_table chunk actually enters top target_k for calc questions
        if qtype == "calc":
            formula_chunks = [c for c in self.chunks if c.get("type") == "formula_table"]
            if formula_chunks:
                fc = formula_chunks[0]
                fc_id = fc.get("chunk_id")
                if not any(c.get("chunk_id") == fc_id for c in candidates[:target_k]):
                    candidates = [c for c in candidates if c.get("chunk_id") != fc_id]
                    insert_pos = min(max(0, target_k - 1), len(candidates))
                    candidates.insert(insert_pos, dict(fc))

        final_hits = candidates[:target_k]
        if expand_adjacent:
            return self._expand_with_neighbors(final_hits, max_extra=2)
        return final_hits
