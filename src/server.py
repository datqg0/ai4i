"""FastAPI inference server exposing /answer, /health, and /info for offline competition runtime."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answer import answer_calc, answer_multi, answer_single, answer_tf, context_char_budget, format_contexts
from .cache_store import TieredCacheStore
from .config import MAX_PARAMS_EXACT, RUNTIME_SETTINGS_SCHEMA, SETTINGS_PRESETS, Settings
from .figure_matcher import FigureMatcher
from .llm_engine import LLMEngine
from .ocr import OfflineOCR
from .retrieve import HybridRetriever
from .router import VALID_TYPES, route
from .vision import OfflineVLM

# Log strictly to stdout so --read-only containers work cleanly
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("ai4i.server")
WEB_DIR = Path(__file__).with_name("web")
EXPLANATION_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?Giải thích(?:[ \t]+ngắn)?[ \t]*"
    r"(?:\*\*)?[ \t]*(?::[ \t]*(?:\*\*)?[ \t]*|$)",
    re.IGNORECASE | re.MULTILINE,
)
VISUAL_QUESTION_RE = re.compile(
    r"\b(sơ đồ|hình|biểu đồ|dạng sóng|cổng|khối|mũi tên|trên hình|trong hình|bên trái|bên phải|ở giữa|cấu trúc mạng)\b",
    re.IGNORECASE | re.UNICODE,
)


class ImageItem(BaseModel):
    role: str = "question"  # "question" | "option"
    label: Optional[str] = None
    base64: Optional[str] = None
    path: Optional[str] = None


class AnswerRequest(BaseModel):
    question: str
    options: Optional[Dict[str, str]] = None
    type: Optional[str] = None
    images: Optional[List[ImageItem]] = None


class SourceItem(BaseModel):
    page: Any
    chunk_id: str


class AnswerResponse(BaseModel):
    answer: List[str]
    type: str
    confidence: float
    sources: List[SourceItem] = Field(default_factory=list)
    latency_ms: int
    low_conf: Optional[bool] = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ChatRequest(AnswerRequest):
    history: List[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    text: str
    sources: List[SourceItem]
    latency_ms: int
    low_conf: bool = False
    explanation: Optional[str] = None


class SettingsUpdatePayload(BaseModel):
    preset: Optional[str] = None
    values: Dict[str, Any] = Field(default_factory=dict)


class CacheClearPayload(BaseModel):
    scope: Literal["current", "all", "answer", "retrieval", "embed"] = "current"


class PrewarmPayload(BaseModel):
    dataset: Optional[str] = None
    max_items: Optional[int] = None
    blocking: bool = False


CHAT_FOLLOWUP_RE = re.compile(
    r"\b(này|đó|nó|kia|trên|vừa rồi|như vậy|thế còn|còn loại|khác gì|tại sao lại|ví dụ thêm)\b",
    re.IGNORECASE | re.UNICODE,
)


def _should_use_chat_history(question: str, mode: str) -> bool:
    m = (mode or "auto").strip().lower()
    if m == "never":
        return False
    if m == "always":
        return True
    q = (question or "").strip()
    if not q:
        return False
    return len(q.split()) <= 7 or bool(CHAT_FOLLOWUP_RE.search(q))


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _source_items(contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[tuple[Any, str]] = set()
    items: List[Dict[str, Any]] = []
    for chunk in contexts:
        item = {
            "page": chunk.get("page_start") or chunk.get("page") or 0,
            "chunk_id": str(chunk.get("chunk_id") or chunk.get("id") or ""),
        }
        key = (item["page"], item["chunk_id"])
        if key not in seen:
            seen.add(key)
            items.append(item)
    return items


class RAGPipeline:
    """Holds loaded models, retriever, OCR, VLM, runtime settings, and 3-layer cache."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.ready = False
        self._settings_lock = threading.RLock()
        self._default_runtime_settings = self.settings.to_runtime_dict()

        state_dir = self.settings.resolve_state_dir()
        self.cache = TieredCacheStore(
            state_dir=state_dir,
            max_ram_items=max(32, self.settings.cache_size),
            persist=self.settings.cache_persist,
        )
        if self.cache.persist_enabled:
            saved = self.cache.load_runtime_settings()
            if saved:
                filtered = {k: v for k, v in saved.items() if k in RUNTIME_SETTINGS_SCHEMA}
                if filtered:
                    try:
                        self.settings.apply_runtime_updates(filtered)
                        self.cache.set_max_ram_items(self.settings.cache_size)
                    except ValueError as exc:
                        logger.warning("Ignoring invalid saved runtime settings: %s", exc)

        # On Windows, initialize llama.cpp before loading Tesseract's pandas dependency.
        self.llm = LLMEngine(self.settings)
        self.retriever = HybridRetriever(self.settings, cache_store=self.cache)
        self.figure_matcher = FigureMatcher(
            self.settings.index_dir, enabled=self.settings.figure_match_enabled
        )
        self.ocr = OfflineOCR(self.settings, glossary_terms=self.retriever.glossary_terms)
        self.vlm = OfflineVLM(self.settings)

        self._prewarm_lock = threading.Lock()
        self._prewarm_thread: Optional[threading.Thread] = None
        self._prewarm_state: Dict[str, Any] = {
            "running": False,
            "completed": 0,
            "total": 0,
            "cached_skipped": 0,
            "last_run_at": None,
            "settings_fp": "",
            "error": None,
        }

    def warm_up(self) -> None:
        """Load persisted caches, warm up OCR/retriever/LLM, and optionally prewarm dataset."""
        t0 = time.time()
        loaded_counts = self.cache.load_from_disk(max_per_layer=self.settings.cache_size)
        self.ocr.warm_up()
        dummy_qs = [
            ("Chuẩn mạng nào dùng cáp xoắn cặp?", {"A": "10BASE-T", "B": "10BASE2", "C": "10BASE5", "D": "Token Ring"}),
            ("PROFIBUS-DP truyền ở tốc độ tối đa bao nhiêu?", {"A": "12 Mbps", "B": "1 Mbps", "C": "500 kbps", "D": "100 Mbps"}),
            ("CAN sử dụng cơ chế truy nhập đường truyền nào?", {"A": "CSMA/CA", "B": "Token Passing", "C": "TDMA", "D": "Polling"}),
        ]
        for q, opts in dummy_qs:
            ctx = self.retriever.retrieve(q, opts, qtype="single")
            answer_single(self.llm, self.settings, q, opts, ctx)
        self.ready = True
        logger.info(
            "Pipeline ready in %.2fs | llm_mode=%s | chunks=%d | preloaded_cache=%s | total_params_b=%.2f",
            time.time() - t0,
            self.llm.mode,
            len(self.retriever.chunks),
            loaded_counts,
            self.settings.total_params_b(),
        )
        if self.settings.prewarm_on_startup and self.llm.mode != "mock":
            self.trigger_prewarm(blocking=False)

    def _effective_retrieval_flags(
        self,
        use_rerank: Optional[bool],
        use_bm25: Optional[bool],
        use_dense: Optional[bool],
        use_doc2query: Optional[bool],
    ) -> tuple[bool, bool, bool, bool]:
        return (
            self.settings.rerank_enabled if use_rerank is None else bool(use_rerank),
            self.settings.use_bm25 if use_bm25 is None else bool(use_bm25),
            self.settings.use_dense if use_dense is None else bool(use_dense),
            self.settings.use_doc2query if use_doc2query is None else bool(use_doc2query),
        )

    def _answer_cache_key(
        self,
        req: AnswerRequest,
        *,
        explain: bool,
        eff_flags: tuple[bool, bool, bool, bool],
    ) -> str:
        payload = {
            "req": req.model_dump(),
            "explain": bool(explain),
            "flags": eff_flags,
            "corpus": self.retriever.corpus_signature,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _retrieve_cached(
        self,
        question: str,
        options: Optional[Dict[str, str]] = None,
        qtype: str = "single",
        k: Optional[int] = None,
        diagram_labels: Optional[List[str]] = None,
        pinned_chunk_ids: Optional[List[str]] = None,
        use_rerank: Optional[bool] = None,
        use_bm25: Optional[bool] = None,
        use_dense: Optional[bool] = None,
        use_doc2query: Optional[bool] = None,
        expand_adjacent: bool = False,
        use_cache: bool = True,
    ) -> List[Dict[str, Any]]:
        eff_rerank, eff_bm25, eff_dense, eff_doc2query = self._effective_retrieval_flags(
            use_rerank, use_bm25, use_dense, use_doc2query
        )
        retrieval_fp = self.settings.retrieval_fingerprint()
        req_payload = {
            "q": question,
            "opts": options or {},
            "qtype": qtype,
            "k": k,
            "labels": list(diagram_labels or []),
            "pinned": list(pinned_chunk_ids or []),
            "flags": [eff_rerank, eff_bm25, eff_dense, eff_doc2query],
            "expand": bool(expand_adjacent),
            "corpus": self.retriever.corpus_signature,
        }
        req_key = hashlib.sha256(
            json.dumps(req_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        if use_cache and self.settings.cache_size > 0:
            cached = self.cache.get_retrieval(retrieval_fp, req_key)
            if cached is not None:
                return cached

        contexts = self.retriever.retrieve(
            question,
            options=options,
            qtype=qtype,
            k=k,
            diagram_labels=diagram_labels,
            pinned_chunk_ids=pinned_chunk_ids,
            use_rerank=eff_rerank,
            use_bm25=eff_bm25,
            use_dense=eff_dense,
            use_doc2query=eff_doc2query,
            expand_adjacent=expand_adjacent,
        )
        if use_cache and self.settings.cache_size > 0:
            self.cache.put_retrieval(retrieval_fp, req_key, contexts)
        return contexts

    def _process_images(
        self, req: AnswerRequest
    ) -> tuple[str, Dict[str, str], List[str], bool]:
        question = req.question
        options = dict(req.options or {})
        diagram_labels: List[str] = []
        any_low_conf = False

        if not req.images:
            return question, options, diagram_labels, False

        for item in req.images:
            img_bytes = self.ocr.decode_image_payload(item.model_dump())
            if not img_bytes:
                any_low_conf = True
                continue
            ocr_res = self.ocr.ocr_bytes(img_bytes)
            if ocr_res.low_conf:
                any_low_conf = True

            extracted = ocr_res.text
            vlm_desc = ""
            if item.role == "option":
                needs_vlm = not ocr_res.text.strip()
            else:
                needs_vlm = (
                    ocr_res.low_conf
                    or ocr_res.kind == "diagram"
                    or bool(VISUAL_QUESTION_RE.search(req.question))
                )
            if needs_vlm and (self.vlm.enabled or self.llm.supports_vision):
                if self.vlm.enabled:
                    vlm_desc = self.vlm.describe_diagram(img_bytes, question=req.question)
                else:
                    vlm_desc = self.llm.describe_image(img_bytes, question=req.question)
                if vlm_desc:
                    extracted = f"{extracted}\n[Mô tả sơ đồ]: {vlm_desc}".strip()

            if item.role != "option" and self.settings.figure_match_enabled and self.figure_matcher.available:
                fig_match = self.figure_matcher.match_image(img_bytes)
                if fig_match is not None and fig_match.title:
                    diagram_labels.append(fig_match.title)
                    if fig_match.title not in extracted:
                        extracted = f"{extracted}\n[Nhận diện hình giáo trình - Trang {fig_match.page}]: {fig_match.title}".strip()

            if ocr_res.kind == "diagram" or vlm_desc or (item.role != "option" and VISUAL_QUESTION_RE.search(req.question)):
                diagram_labels.extend(ocr_res.labels)
                if vlm_desc:
                    diagram_labels.extend(
                        w.strip(",.;:()") for w in vlm_desc.split() if len(w.strip(",.;:()")) >= 3
                    )

            if item.role == "option" and item.label:
                lbl = item.label.strip().upper()
                existing = options.get(lbl, "").strip()
                options[lbl] = f"{existing} {extracted}".strip() if existing else extracted
            else:
                if extracted:
                    question = f"{question}\n[Nội dung ảnh]: {extracted}".strip()

        return question, options, diagram_labels, any_low_conf

    def _match_figure_chunks(self, req: AnswerRequest) -> List[str]:
        if not (self.settings.figure_match_enabled and self.figure_matcher.available) or not req.images:
            return []
        pinned: List[str] = []
        for item in req.images:
            if item.role == "option":
                continue
            img_bytes = self.ocr.decode_image_payload(item.model_dump())
            if not img_bytes:
                continue
            fig_match = self.figure_matcher.match_image(img_bytes)
            if fig_match is not None and fig_match.chunk_id and fig_match.chunk_id not in pinned:
                pinned.append(fig_match.chunk_id)
        return pinned

    def answer(
        self,
        req: AnswerRequest,
        use_rerank: Optional[bool] = None,
        use_bm25: Optional[bool] = None,
        use_dense: Optional[bool] = None,
        use_doc2query: Optional[bool] = None,
        use_cache: bool = True,
        *,
        explain: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        with self._settings_lock:
            eff_flags = self._effective_retrieval_flags(use_rerank, use_bm25, use_dense, use_doc2query)
            answer_fp = self.settings.answer_fingerprint()
            deadline_s = self.settings.deadline_s
            expand_adj = self.settings.should_expand_adjacent(is_chat=False)
            cache_cap = self.settings.cache_size

        deadline = t0 + deadline_s
        ckey = self._answer_cache_key(req, explain=explain, eff_flags=eff_flags) if use_cache else ""
        if use_cache and cache_cap > 0:
            cached = self.cache.get_answer(answer_fp, "answer", ckey)
            if cached is not None:
                cached["latency_ms"] = int((time.time() - t0) * 1000)
                return cached

        pinned_chunks = self._match_figure_chunks(req)
        question, options, diagram_labels, img_low_conf = self._process_images(req)
        qtype = route(question, options, req.type)
        contexts = self._retrieve_cached(
            question,
            options=options,
            qtype=qtype,
            diagram_labels=diagram_labels,
            pinned_chunk_ids=pinned_chunks or None,
            use_rerank=eff_flags[0],
            use_bm25=eff_flags[1],
            use_dense=eff_flags[2],
            use_doc2query=eff_flags[3],
            expand_adjacent=expand_adj,
            use_cache=use_cache,
        )

        try:
            if qtype == "single":
                ans, conf = answer_single(
                    self.llm,
                    self.settings,
                    question,
                    options,
                    contexts,
                    expand_ctx_fn=lambda: self._retrieve_cached(
                        question,
                        options=options,
                        qtype="single",
                        k=5,
                        diagram_labels=diagram_labels,
                        pinned_chunk_ids=pinned_chunks or None,
                        use_rerank=eff_flags[0],
                        use_bm25=eff_flags[1],
                        use_dense=eff_flags[2],
                        use_doc2query=eff_flags[3],
                        expand_adjacent=True,
                        use_cache=use_cache,
                    ),
                    deadline=deadline,
                )
            elif qtype == "multi":
                ans, conf = answer_multi(
                    self.llm, self.settings, question, options, contexts, deadline=deadline
                )
            elif qtype == "tf":
                ans, conf = answer_tf(
                    self.llm, question, options, contexts, settings=self.settings, deadline=deadline
                )
            else:
                ans, conf = answer_calc(
                    self.llm, self.settings, question, options, contexts, deadline=deadline
                )
        except Exception as exc:
            logger.exception("Error answering (%s), falling back to fast single: %s", qtype, exc)
            if options:
                ans, conf = answer_single(self.llm, self.settings, question, options, contexts)
            else:
                ans, conf = ["Đúng"], 0.5

        explanation = None
        if explain and ans:
            chosen = ", ".join(f"{key}. {options[key]}" if options.get(key) else key for key in ans)
            explanation = self._explain_answer(question, chosen, contexts, deadline)

        resp: Dict[str, Any] = {
            "answer": ans,
            "type": qtype,
            "confidence": round(float(conf), 4),
            "sources": _source_items(contexts),
            "latency_ms": int((time.time() - t0) * 1000),
        }
        if img_low_conf:
            resp["low_conf"] = True
        if explanation:
            resp["explanation"] = explanation

        if use_cache and cache_cap > 0:
            self.cache.put_answer(answer_fp, "answer", ckey, resp)
        return resp

    def _explain_answer(
        self,
        question: str,
        chosen: str,
        contexts: List[Dict[str, Any]],
        deadline: float,
    ) -> Optional[str]:
        if not contexts or self.llm.mode == "mock" or deadline - time.time() < 8:
            return None
        context = format_contexts(contexts, max_chars=2400)
        prompt = self.llm.format_chat(
            "Giải thích đáp án đã chọn bằng một hoặc hai câu tiếng Việt, dựa trên giáo trình bên dưới. "
            "Nêu căn cứ cụ thể giúp suy ra đáp án. Với bài tính, nêu công thức và phép thay số chính. "
            "Nếu giáo trình chưa đủ căn cứ, nói rõ. Chỉ viết lời giải thích.\n\n"
            f"Giáo trình\n{context}\n\nCâu hỏi\n{question}\n\nĐáp án đã chọn\n{chosen}",
            enable_thinking=False,
        )
        try:
            explain_toks = int(getattr(self.settings, "explain_max_tokens", 112) or 112)
            text = _strip_thinking(self.llm.generate_text(prompt, max_tokens=explain_toks))
        except Exception:
            logger.warning("Could not generate an answer explanation", exc_info=True)
            return None
        heading = EXPLANATION_HEADING.search(text)
        return (text[heading.end():].strip() if heading else text) or None

    def chat(self, req: ChatRequest) -> Dict[str, Any]:
        question = req.question.strip()
        if not question and not req.images:
            raise HTTPException(422, "Hãy nhập câu hỏi hoặc đính kèm ảnh đề bài.")

        qa = AnswerRequest(
            question=question or "Đọc ảnh và trả lời câu hỏi.",
            options=req.options,
            type=req.type,
            images=req.images,
        )
        if qa.options or qa.type in VALID_TYPES or any(image.role == "option" for image in qa.images or []):
            result = self.answer(qa, explain=self.settings.chat_explain)
            options = qa.options or {}
            choices = [f"{key}. {options[key]}" if options.get(key) else key for key in result["answer"]]
            text = "**Đáp án gợi ý**\n\n" + "\n".join(choices) if choices else "Mình chưa xác định được đáp án."
            return {
                "text": text,
                "sources": result["sources"],
                "latency_ms": result["latency_ms"],
                "low_conf": result.get("low_conf", False),
                "explanation": result.get("explanation"),
            }

        start = time.monotonic()
        with self._settings_lock:
            answer_fp = self.settings.answer_fingerprint()
            deadline_s = self.settings.deadline_s
            expand_adj = self.settings.should_expand_adjacent(is_chat=True)
            hist_mode = self.settings.chat_history_in_retrieval
            chat_max_tokens = int(self.settings.chat_max_tokens)
            cache_cap = self.settings.cache_size
            ctx_budget_override = int(self.settings.context_char_budget_override or 0)

        history = req.history[-4:]
        chat_cache_payload = {
            "q": question,
            "history": [t.model_dump() for t in history],
            "images": [img.model_dump() for img in (qa.images or [])],
            "corpus": self.retriever.corpus_signature,
        }
        chat_ckey = hashlib.sha256(
            json.dumps(chat_cache_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if cache_cap > 0:
            cached = self.cache.get_answer(answer_fp, "chat", chat_ckey)
            if cached is not None:
                cached["latency_ms"] = int((time.monotonic() - start) * 1000)
                return cached

        deadline = time.time() + deadline_s
        pinned_chunks = self._match_figure_chunks(qa)
        raw_question = question
        question, _, labels, low_conf = self._process_images(qa)
        previous = next((turn.text for turn in reversed(history) if turn.role == "user"), "")
        use_hist = bool(previous) and _should_use_chat_history(raw_question, hist_mode)
        query = f"{question}\n{previous[:240]}".strip() if use_hist else question
        contexts = self._retrieve_cached(
            query,
            diagram_labels=labels,
            pinned_chunk_ids=pinned_chunks or None,
            k=max(self.settings.context_top_k, 4),
            expand_adjacent=expand_adj,
        )
        if ctx_budget_override > 0:
            max_ctx_chars = ctx_budget_override
        else:
            max_ctx_chars = 2600 if self.settings.max_model_len <= 2048 else 4400
        context = format_contexts(contexts, max_chars=max_ctx_chars)
        earlier = "\n".join(
            f"{'Người dùng' if turn.role == 'user' else 'Trợ lý'}: {turn.text[:220]}"
            for turn in history
        )
        image_instructions = (
            "Viết đáp án trước. Sau đó viết một dòng có tiêu đề Giải thích "
            "rồi nêu căn cứ cụ thể trong một hoặc hai câu. "
            "Chỉ ra chi tiết trong hình hoặc giáo trình giúp suy ra đáp án.\n\n"
            if qa.images else ""
        )
        missing_diagram_note = (
            "Lưu ý: Nếu câu hỏi phụ thuộc chi tiết hình vẽ không có trong [Nội dung ảnh] hoặc Giáo trình, "
            "hãy nói rõ phần nào chưa đủ căn cứ để kết luận thay vì suy đoán.\n\n"
            if (qa.images and low_conf and not self.vlm.enabled) else ""
        )
        prompt = self.llm.format_chat(
            "Bạn là trợ lý học môn mạng truyền thông công nghiệp. Trả lời ngắn gọn bằng tiếng Việt "
            "CHỈ dựa vào các đoạn giáo trình bên dưới và ghi dẫn trang dạng [Trang N]. "
            "Tuyệt đối không suy đoán hay tự thêm tên chuẩn, thông số không có trong đoạn giáo trình; "
            "nếu tài liệu chưa nêu đủ thông tin cho ý nào, hãy nói rõ là tài liệu truy xuất chưa nêu. "
            "Phần trao đổi trước chỉ dùng để hiểu câu hỏi tiếp theo.\n\n"
            f"{image_instructions}{missing_diagram_note}"
            f"Giáo trình\n{context}\n\nTrao đổi trước\n{earlier}\n\nCâu hỏi\n{question}",
            enable_thinking=False,
        )
        try:
            text = _strip_thinking(self.llm.generate_text(prompt, max_tokens=chat_max_tokens)) if context else ""
        except ValueError as exc:
            if "exceed context window" not in str(exc):
                raise
            logger.warning("Chat prompt could not be processed: %s", exc)
            raise HTTPException(422, "Câu hỏi và nội dung ảnh vượt dung lượng ngữ cảnh. Hãy rút gọn nội dung.") from exc

        explanation = None
        if qa.images and text:
            heading = EXPLANATION_HEADING.search(text)
            if heading and text[:heading.start()].strip():
                explanation = text[heading.end():].strip() or None
                text = text[:heading.start()].strip()
            if not explanation:
                explanation = self._explain_answer(question, text, contexts, deadline)

        resp = {
            "text": text or "Mình chưa có đủ thông tin từ giáo trình để trả lời câu hỏi này.",
            "sources": _source_items(contexts),
            "latency_ms": int((time.monotonic() - start) * 1000),
            "low_conf": low_conf,
            "explanation": explanation,
        }
        if cache_cap > 0:
            self.cache.put_answer(answer_fp, "chat", chat_ckey, resp)
        return resp

    # --- Runtime settings, presets, cache & prewarm controls ---

    def _active_preset_name(self) -> Optional[str]:
        current = self.settings.to_runtime_dict()
        for name, spec in SETTINGS_PRESETS.items():
            vals = spec.get("values", {})
            if all(current.get(k) == v for k, v in vals.items()):
                return name
        return None

    def get_settings_payload(self) -> Dict[str, Any]:
        with self._settings_lock:
            ret_fp = self.settings.retrieval_fingerprint()
            ans_fp = self.settings.answer_fingerprint()
            return {
                "runtime": self.settings.to_runtime_dict(),
                "readonly": self.settings.to_readonly_dict(),
                "schema": RUNTIME_SETTINGS_SCHEMA,
                "presets": SETTINGS_PRESETS,
                "active_preset": self._active_preset_name(),
                "fingerprints": {
                    "retrieval": ret_fp,
                    "answer": ans_fp,
                },
                "capabilities": {
                    "embedder_available": self.retriever.embedder.available,
                    "embed_weights_present": (self.settings.embed_dir / "config.json").exists(),
                    "reranker_available": self.retriever.reranker.available,
                    "rerank_weights_present": (self.settings.rerank_dir / "config.json").exists(),
                    "faiss_loaded": self.retriever.faiss_index is not None,
                    "vlm_enabled": self.vlm.enabled,
                    "llm_supports_vision": self.llm.supports_vision,
                    "figure_matcher_available": self.figure_matcher.available,
                },
                "cache": self.cache.stats(retrieval_fp=ret_fp, answer_fp=ans_fp),
                "prewarm": self.prewarm_status(),
            }

    def update_settings(self, updates: Dict[str, Any], preset: Optional[str] = None) -> Dict[str, Any]:
        if self.settings.settings_readonly:
            raise HTTPException(403, "Cấu hình đang ở chế độ chỉ đọc (AI4I_SETTINGS_READONLY=1).")

        merged: Dict[str, Any] = {}
        if preset:
            p_key = preset.strip().lower()
            if p_key not in SETTINGS_PRESETS:
                raise HTTPException(422, f"Preset không tồn tại: {preset}")
            merged.update(SETTINGS_PRESETS[p_key]["values"])
        if updates:
            merged.update(updates)

        with self._settings_lock:
            prev_ret_fp = self.settings.retrieval_fingerprint()
            prev_ans_fp = self.settings.answer_fingerprint()
            snapshot = self.settings.to_runtime_dict()
            try:
                changed = self.settings.apply_runtime_updates(merged)
                if self.settings.vlm_enabled and not self.vlm.enabled:
                    if self.settings.total_params_b() >= 7.0:
                        raise ValueError("Bật VLM đẩy tổng tham số vượt giới hạn 7.0B.")
                    self.vlm = OfflineVLM(self.settings)
                elif not self.settings.vlm_enabled and self.vlm.enabled:
                    self.vlm.enabled = False
            except ValueError as exc:
                self.settings.apply_runtime_updates(snapshot)
                raise HTTPException(422, str(exc)) from exc

            if "use_dense" in changed and self.settings.use_dense:
                self.retriever.ensure_embedder()
            if "rerank_enabled" in changed and self.settings.rerank_enabled:
                self.retriever.ensure_reranker()
            if "figure_match_enabled" in changed and self.settings.figure_match_enabled and not self.figure_matcher.available:
                self.figure_matcher = FigureMatcher(self.settings.index_dir, enabled=True)
            if "cache_size" in changed:
                self.cache.set_max_ram_items(self.settings.cache_size)
            if "cache_persist" in changed:
                self.cache.persist_enabled = bool(self.settings.cache_persist and self.cache.db_path is not None)

            if self.cache.persist_enabled:
                self.cache.save_runtime_settings(self.settings.to_runtime_dict())

            new_ret_fp = self.settings.retrieval_fingerprint()
            new_ans_fp = self.settings.answer_fingerprint()

        if self.settings.prewarm_on_settings_change and new_ans_fp != prev_ans_fp and self.llm.mode != "mock":
            self.trigger_prewarm(blocking=False)

        payload = self.get_settings_payload()
        payload["changed"] = changed
        payload["cache_transition"] = {
            "retrieval_reused": (prev_ret_fp == new_ret_fp),
            "answer_switched": (prev_ans_fp != new_ans_fp),
        }
        return payload

    def reset_settings(self) -> Dict[str, Any]:
        if self.settings.settings_readonly:
            raise HTTPException(403, "Cấu hình đang ở chế độ chỉ đọc (AI4I_SETTINGS_READONLY=1).")
        return self.update_settings(dict(self._default_runtime_settings), preset=None)

    def clear_cache(self, scope: str = "current") -> Dict[str, Any]:
        ret_fp = self.settings.retrieval_fingerprint()
        ans_fp = self.settings.answer_fingerprint()
        try:
            removed = self.cache.clear(scope=scope, retrieval_fp=ret_fp, answer_fp=ans_fp)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {
            "scope": scope,
            "removed": removed,
            "cache": self.cache.stats(retrieval_fp=ret_fp, answer_fp=ans_fp),
        }

    def prewarm_status(self) -> Dict[str, Any]:
        with self._prewarm_lock:
            return dict(self._prewarm_state)

    def _load_prewarm_items(self, dataset: Optional[str], max_items: Optional[int]) -> List[AnswerRequest]:
        limit = max(0, int(max_items if max_items is not None else self.settings.prewarm_max_items))
        if limit == 0:
            return []
        ds_raw = (dataset or self.settings.prewarm_dataset or "").strip()
        items: List[AnswerRequest] = []
        if ds_raw:
            ds_path = Path(ds_raw)
            if not ds_path.is_absolute():
                ds_path = self.settings.base_dir / ds_path
            if ds_path.exists() and ds_path.is_file():
                for line in ds_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("images"):
                        continue
                    q = str(row.get("question", "")).strip()
                    if not q:
                        continue
                    items.append(
                        AnswerRequest(
                            question=q,
                            options=row.get("options"),
                            type=row.get("type"),
                        )
                    )
                    if len(items) >= limit:
                        break
        if not items:
            fallback = [
                ("Chuẩn mạng nào dùng cáp xoắn cặp?", {"A": "10BASE-T", "B": "10BASE2", "C": "10BASE5", "D": "Token Ring"}),
                ("PROFIBUS-DP truyền ở tốc độ tối đa bao nhiêu?", {"A": "12 Mbps", "B": "1 Mbps", "C": "500 kbps", "D": "100 Mbps"}),
                ("CAN sử dụng cơ chế truy nhập đường truyền nào?", {"A": "CSMA/CA", "B": "Token Passing", "C": "TDMA", "D": "Polling"}),
            ]
            items = [AnswerRequest(question=q, options=opts) for q, opts in fallback[:limit]]
        return items

    def _run_prewarm(self, items: List[AnswerRequest], start_fp: str) -> None:
        try:
            for item in items:
                with self._settings_lock:
                    cur_fp = self.settings.answer_fingerprint()
                    eff_flags = self._effective_retrieval_flags(None, None, None, None)
                if cur_fp != start_fp:
                    break
                ckey = self._answer_cache_key(item, explain=False, eff_flags=eff_flags)
                if self.cache.has_answer(cur_fp, "answer", ckey):
                    with self._prewarm_lock:
                        self._prewarm_state["cached_skipped"] += 1
                        self._prewarm_state["completed"] += 1
                    continue
                self.answer(item)
                with self._prewarm_lock:
                    self._prewarm_state["completed"] += 1
        except Exception as exc:
            logger.warning("Prewarm failed: %s", exc)
            with self._prewarm_lock:
                self._prewarm_state["error"] = str(exc)
        finally:
            with self._prewarm_lock:
                self._prewarm_state["running"] = False
                self._prewarm_state["last_run_at"] = time.time()

    def trigger_prewarm(
        self,
        dataset: Optional[str] = None,
        max_items: Optional[int] = None,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        with self._prewarm_lock:
            if self._prewarm_state["running"]:
                return {"started": False, "already_running": True, "prewarm": dict(self._prewarm_state)}
            items = self._load_prewarm_items(dataset, max_items)
            start_fp = self.settings.answer_fingerprint()
            self._prewarm_state = {
                "running": True,
                "completed": 0,
                "total": len(items),
                "cached_skipped": 0,
                "last_run_at": self._prewarm_state.get("last_run_at"),
                "settings_fp": start_fp,
                "error": None,
            }

        if blocking:
            self._run_prewarm(items, start_fp)
            return {"started": True, "already_running": False, "prewarm": self.prewarm_status()}

        th = threading.Thread(
            target=self._run_prewarm,
            args=(items, start_fp),
            daemon=True,
            name="ai4i-prewarm",
        )
        self._prewarm_thread = th
        th.start()
        return {"started": True, "already_running": False, "prewarm": self.prewarm_status()}


def create_app(pipeline: Optional[RAGPipeline] = None) -> FastAPI:
    pipe = pipeline or RAGPipeline()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not pipe.ready:
            pipe.warm_up()
        yield

    application = FastAPI(title="AI4Industry 2026 Offline RAG", version="1.0.0", lifespan=lifespan)
    application.state.pipeline = pipe
    application.mount("/ui", StaticFiles(directory=WEB_DIR), name="ui")

    @application.get("/", include_in_schema=False)
    def web_home() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @application.get("/settings", include_in_schema=False)
    def web_settings() -> FileResponse:
        return FileResponse(WEB_DIR / "settings.html", headers={"Cache-Control": "no-cache"})

    @application.get("/health")
    def health() -> Dict[str, str]:
        if not pipe.ready:
            raise HTTPException(status_code=503, detail="starting")
        return {"status": "ok"}

    @application.get("/info")
    def info() -> Dict[str, Any]:
        total_b = pipe.settings.total_params_b()
        total_exact = pipe.settings.total_params_exact()
        ret_fp = pipe.settings.retrieval_fingerprint()
        ans_fp = pipe.settings.answer_fingerprint()
        return {
            "models": pipe.settings.model_inventory(),
            "total_params_b": total_b,
            "total_params_exact": total_exact,
            "limit_params_b": 7.0,
            "limit_params_exact": MAX_PARAMS_EXACT,
            "compliant": (total_b < 7.0 and total_exact <= MAX_PARAMS_EXACT),
            "backend_mode": pipe.llm.mode,
            "adapter_loaded": pipe.settings.lora_path is not None,
            "chunks_indexed": len(pipe.retriever.chunks),
            "figures_indexed": len(pipe.figure_matcher.entries),
            "settings_fingerprints": {"retrieval": ret_fp, "answer": ans_fp},
            "cache": pipe.cache.stats(retrieval_fp=ret_fp, answer_fp=ans_fp),
        }

    @application.get("/api/settings")
    def get_settings() -> Dict[str, Any]:
        return pipe.get_settings_payload()

    @application.put("/api/settings")
    def update_settings(payload: SettingsUpdatePayload) -> Dict[str, Any]:
        return pipe.update_settings(payload.values, preset=payload.preset)

    @application.post("/api/settings/reset")
    def reset_settings() -> Dict[str, Any]:
        return pipe.reset_settings()

    @application.get("/api/cache/stats")
    def cache_stats() -> Dict[str, Any]:
        ret_fp = pipe.settings.retrieval_fingerprint()
        ans_fp = pipe.settings.answer_fingerprint()
        return {
            "fingerprints": {"retrieval": ret_fp, "answer": ans_fp},
            "cache": pipe.cache.stats(retrieval_fp=ret_fp, answer_fp=ans_fp),
            "prewarm": pipe.prewarm_status(),
        }

    @application.post("/api/cache/clear")
    def clear_cache(payload: CacheClearPayload) -> Dict[str, Any]:
        return pipe.clear_cache(payload.scope)

    @application.post("/api/cache/prewarm")
    def prewarm_cache(payload: PrewarmPayload) -> Dict[str, Any]:
        return pipe.trigger_prewarm(
            dataset=payload.dataset,
            max_items=payload.max_items,
            blocking=payload.blocking,
        )

    @application.post("/answer", response_model=AnswerResponse)
    def answer(req: AnswerRequest) -> Dict[str, Any]:
        return pipe.answer(req)

    @application.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> Dict[str, Any]:
        return pipe.chat(req)

    return application


app = create_app()

if __name__ == "__main__":
    import os

    import uvicorn

    host = os.getenv("AI4I_HOST", "0.0.0.0")
    port = int(os.getenv("AI4I_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")
