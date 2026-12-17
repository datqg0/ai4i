"""FastAPI inference server exposing /answer, /health, and /info for offline competition runtime."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answer import answer_calc, answer_multi, answer_single, answer_tf, context_char_budget, format_contexts
from .config import Settings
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
    explain: bool = True


class ChatResponse(BaseModel):
    text: str
    sources: List[SourceItem]
    latency_ms: int
    low_conf: bool = False
    explanation: Optional[str] = None


def _strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in cleaned:
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.S)
    return cleaned.strip()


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
    """Holds loaded models, retriever, OCR, VLM, and response cache."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.ready = False
        # On Windows, initialize llama.cpp before loading Tesseract's pandas dependency.
        self.llm = LLMEngine(self.settings)
        self.retriever = HybridRetriever(self.settings)
        self.ocr = OfflineOCR(self.settings, glossary_terms=self.retriever.glossary_terms)
        self.vlm = OfflineVLM(self.settings)
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cache_lock = Lock()

    def warm_up(self) -> None:
        """Warm up OCR, retriever, and LLM with dummy queries before serving /health=ok."""
        t0 = time.time()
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
            "Pipeline ready in %.2fs | llm_mode=%s | chunks=%d | total_params_b=%.2f",
            time.time() - t0,
            self.llm.mode,
            len(self.retriever.chunks),
            self.settings.total_params_b(),
        )

    def _cache_key(self, req: AnswerRequest) -> str:
        payload = req.model_dump()
        if payload.get("question"):
            payload["question"] = re.sub(r"\s+", " ", str(payload["question"])).strip()
        if isinstance(payload.get("options"), dict):
            payload["options"] = {
                str(k).strip().upper(): re.sub(r"\s+", " ", str(v)).strip()
                for k, v in payload["options"].items()
            }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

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
            if needs_vlm and self.vlm.enabled:
                vlm_desc = self.vlm.describe_diagram(img_bytes, question=req.question)
                if vlm_desc:
                    extracted = f"{extracted}\n[Mô tả sơ đồ]: {vlm_desc}".strip()

            if ocr_res.kind == "diagram" or vlm_desc or (item.role != "option" and VISUAL_QUESTION_RE.search(req.question)):
                diagram_labels.extend(ocr_res.labels)
                if vlm_desc:
                    diagram_labels.extend(
                        re.findall(r"(?:Hình\s+\d+(?:\.\d+)?|\b[A-Z0-9][A-Za-z0-9_./-]{1,}\b)", vlm_desc)
                    )

            if item.role == "option" and item.label:
                lbl = item.label.strip().upper()
                existing = options.get(lbl, "").strip()
                options[lbl] = f"{existing} {extracted}".strip() if existing else extracted
            else:
                if extracted:
                    question = f"{question}\n[Nội dung ảnh]: {extracted}".strip()

        return question, options, diagram_labels, any_low_conf

    def answer(
        self,
        req: AnswerRequest,
        use_rerank: Optional[bool] = None,
        use_bm25: bool = True,
        use_dense: bool = True,
        use_doc2query: bool = True,
        use_cache: bool = True,
        *,
        explain: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        deadline = t0 + self.settings.deadline_s
        ckey = self._cache_key(req) if use_cache else ""
        if explain and ckey:
            ckey = f"explain:{ckey}"
        if use_cache and ckey:
            with self._cache_lock:
                if ckey in self._cache:
                    cached = dict(self._cache[ckey])
                    cached["latency_ms"] = int((time.time() - t0) * 1000)
                    self._cache.move_to_end(ckey)
                    return cached

        question, options, diagram_labels, img_low_conf = self._process_images(req)
        qtype = route(question, options, req.type)
        contexts = self.retriever.retrieve(
            question,
            options=options,
            qtype=qtype,
            diagram_labels=diagram_labels,
            use_rerank=use_rerank,
            use_bm25=use_bm25,
            use_dense=use_dense,
            use_doc2query=use_doc2query,
        )

        try:
            if qtype == "single":
                ans, conf = answer_single(
                    self.llm,
                    self.settings,
                    question,
                    options,
                    contexts,
                    expand_ctx_fn=lambda: self.retriever.retrieve(
                        question,
                        options=options,
                        qtype="single",
                        k=6,
                        diagram_labels=diagram_labels,
                        use_rerank=use_rerank,
                        use_bm25=use_bm25,
                        use_dense=use_dense,
                        use_doc2query=use_doc2query,
                        expand_adjacent=True,
                    ),
                    deadline=deadline,
                )
            elif qtype == "multi":
                ans, conf = answer_multi(
                    self.llm,
                    self.settings,
                    question,
                    options,
                    contexts,
                    deadline=deadline,
                    expand_ctx_fn=lambda: self.retriever.retrieve(
                        question,
                        options=options,
                        qtype="multi",
                        k=7,
                        diagram_labels=diagram_labels,
                        use_rerank=use_rerank,
                        use_bm25=use_bm25,
                        use_dense=use_dense,
                        use_doc2query=use_doc2query,
                        expand_adjacent=True,
                    ),
                )
            elif qtype == "tf":
                ans, conf = answer_tf(
                    self.llm,
                    question,
                    options,
                    contexts,
                    deadline=deadline,
                    max_chars=context_char_budget(self.settings),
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

        if use_cache and self.settings.cache_size > 0:
            with self._cache_lock:
                self._cache[ckey] = resp
                self._cache.move_to_end(ckey)
                if len(self._cache) > self.settings.cache_size:
                    self._cache.popitem(last=False)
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
            "Giải thích đáp án đã chọn bằng một đến ba câu tiếng Việt súc tích, dựa trên giáo trình bên dưới. "
            "Nêu căn cứ cụ thể hoặc chuỗi suy luận logic từ các dữ kiện trong giáo trình giúp suy ra đáp án. "
            "Với bài tính, nêu công thức và phép thay số chính. "
            "Nếu giáo trình chưa đủ căn cứ, nói rõ. Chỉ viết lời giải thích.\n\n"
            f"Giáo trình\n{context}\n\nCâu hỏi\n{question}\n\nĐáp án đã chọn\n{chosen}",
            enable_thinking=False,
        )
        try:
            text = _strip_thinking(self.llm.generate_text(prompt, max_tokens=160))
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
            result = self.answer(qa, explain=req.explain)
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
        deadline = time.time() + self.settings.deadline_s
        question, _, labels, low_conf = self._process_images(qa)
        history = req.history[-4:]
        previous = next((turn.text for turn in reversed(history) if turn.role == "user"), "")
        query = f"{question}\n{previous[:240]}".strip()
        contexts = self.retriever.retrieve(
            query,
            diagram_labels=labels,
            k=max(self.settings.context_top_k, 5 if req.explain else 4),
            expand_adjacent=True,
        )
        max_ctx_chars = (2300 if req.explain else 2600) if self.settings.max_model_len <= 2048 else 4600
        context = format_contexts(contexts, max_chars=max_ctx_chars)
        earlier = "\n".join(
            f"{'Người dùng' if turn.role == 'user' else 'Trợ lý'}: {turn.text[:220]}"
            for turn in history
        )
        image_instructions = (
            "Viết đáp án trước. Sau đó viết một dòng có tiêu đề Giải thích "
            "rồi nêu căn cứ cụ thể trong một hoặc hai câu. "
            "Chỉ ra chi tiết trong hình hoặc giáo trình giúp suy ra đáp án.\n\n"
            if (qa.images and req.explain) else ""
        )
        concise_rule = (
            "Trả lời rõ ràng, có chiều sâu bằng tiếng Việt "
            if req.explain
            else "Trả lời cực ngắn gọn bằng tiếng Việt (1–2 câu, đi thẳng vào đáp án/kết luận chính, không giải thích dài) "
        )
        reasoning_rule = (
            "Dựa vào các đoạn giáo trình bên dưới và ghi dẫn trang dạng [Trang N]. "
            "Nếu câu hỏi đòi hỏi tổng hợp, giải thích tại sao/như thế nào, so sánh hoặc suy luận logic "
            "từ những ý không viết nguyên văn trong sách, hãy phân tích từng dữ kiện/nguyên lý liên quan "
            "rồi suy ra kết luận chặt chẽ (suy nghĩ súc tích trong phần nháp). "
            "Tuyệt đối không bịa đặt tên chuẩn hay số liệu ngoài tài liệu; chỉ nói chưa đủ căn cứ "
            "nếu các đoạn tài liệu thực sự không có dữ kiện liên quan. "
            if req.explain
            else "CHỈ dựa vào các đoạn giáo trình bên dưới và ghi dẫn trang dạng [Trang N]. "
            "Không tự bịa đặt tên chuẩn hay số liệu ngoài tài liệu; nếu thiếu thông tin, hãy nói rõ. "
        )
        missing_diagram_note = (
            "Lưu ý: Nếu câu hỏi phụ thuộc chi tiết hình vẽ không có trong [Nội dung ảnh] hoặc Giáo trình, "
            "hãy nói rõ phần nào chưa đủ căn cứ để kết luận thay vì suy đoán.\n\n"
            if (qa.images and low_conf and not self.vlm.enabled) else ""
        )
        use_thinking = req.explain and self.llm.mode != "mock" and (deadline - time.time()) > 8.0
        prompt = self.llm.format_chat(
            f"Bạn là trợ lý học môn mạng truyền thông công nghiệp. {concise_rule}"
            f"{reasoning_rule}"
            "Phần trao đổi trước chỉ dùng để hiểu câu hỏi tiếp theo.\n\n"
            f"{image_instructions}{missing_diagram_note}"
            f"Giáo trình\n{context}\n\nTrao đổi trước\n{earlier}\n\nCâu hỏi\n{question}",
            enable_thinking=use_thinking,
        )
        max_reply_tokens = 420 if req.explain else 140
        try:
            text = _strip_thinking(self.llm.generate_text(prompt, max_tokens=max_reply_tokens)) if context else ""
        except ValueError as exc:
            if "exceed context window" not in str(exc):
                raise
            logger.warning("Chat prompt could not be processed: %s", exc)
            raise HTTPException(422, "Câu hỏi và nội dung ảnh vượt dung lượng ngữ cảnh. Hãy rút gọn nội dung.") from exc

        explanation = None
        if qa.images and req.explain and text:
            heading = EXPLANATION_HEADING.search(text)
            if heading and text[:heading.start()].strip():
                explanation = text[heading.end():].strip() or None
                text = text[:heading.start()].strip()
            if not explanation:
                explanation = self._explain_answer(question, text, contexts, deadline)

        return {
            "text": text or "Mình chưa có đủ thông tin từ giáo trình để trả lời câu hỏi này.",
            "sources": _source_items(contexts),
            "latency_ms": int((time.monotonic() - start) * 1000),
            "low_conf": low_conf,
            "explanation": explanation,
        }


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

    @application.get("/health")
    def health() -> Dict[str, str]:
        if not pipe.ready:
            raise HTTPException(status_code=503, detail="starting")
        return {"status": "ok"}

    @application.get("/info")
    def info() -> Dict[str, Any]:
        return {
            "models": pipe.settings.model_inventory(),
            "total_params_b": pipe.settings.total_params_b(),
            "limit_params_b": 7.0,
            "compliant": pipe.settings.total_params_b() < 7.0,
            "backend_mode": pipe.llm.mode,
            "adapter_loaded": pipe.settings.lora_path is not None,
            "chunks_indexed": len(pipe.retriever.chunks),
        }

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
