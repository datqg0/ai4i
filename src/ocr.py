"""Offline input image preprocessing, OCR, diagram detection, and glossary correction."""

from __future__ import annotations

import base64
import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from .config import Settings
from .text_utils import fix_terms_with_glossary


@dataclass
class OCRResult:
    text: str
    avg_conf: float
    low_conf: bool
    kind: str  # "text" | "diagram" | "empty"
    labels: List[str] = field(default_factory=list)


class OfflineOCR:
    """Offline OCR wrapper supporting Tesseract (primary) and optional local PaddleOCR."""

    def __init__(self, settings: Settings, glossary_terms: Optional[Iterable[str]] = None) -> None:
        self.settings = settings
        self.glossary_terms = list(glossary_terms or [])
        self._paddle = None
        self._cache: OrderedDict[str, OCRResult] = OrderedDict()
        self._cache_max = 128
        self._lock = Lock()
        self._tesseract = self._load_tesseract()
        if self.settings.ocr_engine == "paddle":
            self._init_local_paddle()

    @staticmethod
    def _load_tesseract():
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
            return pytesseract
        except Exception:
            return None

    def _init_local_paddle(self) -> None:
        try:
            from paddleocr import PaddleOCR  # type: ignore

            det_dir = self.settings.ocr_dir / "det"
            rec_dir = self.settings.ocr_dir / "rec"
            cls_dir = self.settings.ocr_dir / "cls"
            if det_dir.exists() and rec_dir.exists():
                self._paddle = PaddleOCR(
                    use_angle_cls=cls_dir.exists(),
                    det_model_dir=str(det_dir),
                    rec_model_dir=str(rec_dir),
                    cls_model_dir=str(cls_dir) if cls_dir.exists() else None,
                    lang="vi",
                    show_log=False,
                )
        except Exception:
            self._paddle = None

    def warm_up(self) -> None:
        """Run a tiny dummy image through OCR to prime Tesseract/Paddle at startup."""
        if self._tesseract is None and self._paddle is None:
            return
        img = np.full((64, 240, 3), 255, dtype=np.uint8)
        cv2.putText(img, "PROFIBUS 10BASE-T", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            self.ocr_bytes(buf.tobytes())

    @staticmethod
    def decode_image_payload(item: dict) -> Optional[bytes]:
        """Decode image bytes from either {'base64': ...} or {'path': ...}."""
        if "base64" in item and item["base64"]:
            b64 = str(item["base64"]).strip()
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                return base64.b64decode(b64, validate=False)
            except Exception:
                return None
        if "path" in item and item["path"]:
            p = Path(str(item["path"]))
            if p.is_file():
                try:
                    return p.read_bytes()
                except Exception:
                    return None
        return None

    @staticmethod
    def preprocess(img_bgr: np.ndarray, max_side: int = 1600) -> np.ndarray:
        """Resize/upscale small strips, pad borders, convert to grayscale, and enhance contrast."""
        h, w = img_bgr.shape[:2]
        if h == 0 or w == 0:
            return img_bgr
        if min(h, w) < 80:
            img_bgr = cv2.resize(img_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            img_bgr = cv2.copyMakeBorder(
                img_bgr, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            h, w = img_bgr.shape[:2]
        scale = max_side / float(max(h, w))
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    @staticmethod
    def _estimate_diagram_vs_text(
        gray: np.ndarray, words: List[str], confs: List[float], box_count: int
    ) -> str:
        """Heuristic: sparse short labels or many geometric edges with few words -> diagram."""
        if not words:
            edges = cv2.Canny(gray, 50, 150)
            edge_ratio = float(np.count_nonzero(edges)) / float(gray.size or 1)
            return "diagram" if edge_ratio > 0.02 else "empty"
        avg_words_per_box = len(" ".join(words)) / float(max(box_count, 1))
        if len(words) <= 12 and avg_words_per_box < 12.0:
            return "diagram"
        if confs and (sum(confs) / len(confs)) < 45.0 and len(words) < 20:
            return "diagram"
        return "text"

    def _run_tesseract(self, gray: np.ndarray, psm: int = 6) -> Tuple[str, float, List[str], List[float]]:
        if self._tesseract is None:
            return "", 0.0, [], []
        try:
            data = self._tesseract.image_to_data(
                gray,
                lang="vie",
                config=f"--oem 1 --psm {psm}",
                output_type=self._tesseract.Output.DICT,
                timeout=self.settings.ocr_timeout_s,
            )
        except Exception:
            return "", 0.0, [], []

        lines: dict[tuple[int, int, int], List[str]] = {}
        words: List[str] = []
        confs: List[float] = []
        min_conf = self.settings.ocr_min_conf
        for i, w in enumerate(data.get("text", [])):
            w_clean = (w or "").strip()
            try:
                c = float(data["conf"][i])
            except Exception:
                c = -1.0
            if w_clean and c > min_conf:
                key = (
                    int(data["block_num"][i]),
                    int(data["par_num"][i]),
                    int(data["line_num"][i]),
                )
                lines.setdefault(key, []).append(w_clean)
                words.append(w_clean)
                confs.append(c)
        text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return text, avg_conf, words, confs

    def _run_paddle(self, img_bgr: np.ndarray) -> Tuple[str, float, List[str], List[float]]:
        if self._paddle is None:
            return "", 0.0, [], []
        try:
            res = self._paddle.ocr(img_bgr, cls=True)
            lines: List[str] = []
            words: List[str] = []
            confs: List[float] = []
            for page in res or []:
                for det in page or []:
                    txt, score = det[1][0], float(det[1][1]) * 100.0
                    if txt.strip() and score > self.settings.ocr_min_conf:
                        lines.append(txt.strip())
                        words.extend(txt.strip().split())
                        confs.append(score)
            avg_conf = (sum(confs) / len(confs)) if confs else 0.0
            return "\n".join(lines), avg_conf, words, confs
        except Exception:
            return "", 0.0, [], []

    def ocr_bytes(self, img_bytes: bytes) -> OCRResult:
        """Run safe offline OCR on raw image bytes. Never raises."""
        if not img_bytes:
            return OCRResult(text="", avg_conf=0.0, low_conf=True, kind="empty")
        cache_key = hashlib.sha256(img_bytes).hexdigest()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached
        try:
            arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return OCRResult(text="", avg_conf=0.0, low_conf=True, kind="empty")
            gray = self.preprocess(img, max_side=self.settings.ocr_max_side)

            if self._paddle is not None:
                text, avg_conf, words, confs = self._run_paddle(img)
                if not text and self._tesseract is not None:
                    text, avg_conf, words, confs = self._run_tesseract(gray)
            else:
                text, avg_conf, words, confs = self._run_tesseract(gray, psm=6)
                if self._tesseract is not None and (
                    not text.strip() or avg_conf < self.settings.ocr_low_conf_avg
                ):
                    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    t2, c2, w2, cf2 = self._run_tesseract(otsu, psm=11)
                    if t2.strip() and (not text.strip() or c2 > avg_conf):
                        text, avg_conf, words, confs = t2, c2, w2, cf2

            fixed = fix_terms_with_glossary(
                text, self.glossary_terms, thr=self.settings.glossary_fuzzy_thr
            )
            kind = self._estimate_diagram_vs_text(gray, words, confs, len(words))
            low_conf = (not fixed.strip()) or (avg_conf < self.settings.ocr_low_conf_avg)
            labels = list(dict.fromkeys(w.strip(",.;:()") for w in fixed.split() if len(w.strip(",.;:()")) >= 2))
            res = OCRResult(
                text=fixed,
                avg_conf=round(avg_conf, 2),
                low_conf=low_conf,
                kind=kind,
                labels=labels,
            )
            with self._lock:
                self._cache[cache_key] = res
                self._cache.move_to_end(cache_key)
                if len(self._cache) > self._cache_max:
                    self._cache.popitem(last=False)
            return res
        except Exception:
            return OCRResult(text="", avg_conf=0.0, low_conf=True, kind="empty")
