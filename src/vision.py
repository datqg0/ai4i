"""Optional local VLM fallback for complex diagrams (disabled by default to keep < 7B safety margin)."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
from collections import OrderedDict
from threading import Lock
from typing import Dict, Optional, Tuple

from PIL import Image

from .config import Settings

logger = logging.getLogger(__name__)


class OfflineVLM:
    """Loads a small local VLM (transformers or llama.cpp GGUF+mmproj) when enabled and < 7.0B."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = False
        self.mode = "none"
        self._model = None
        self._processor = None
        self._llama = None
        self._chat_handler = None
        self._lock = Lock()
        self._cache: OrderedDict[Tuple[str, str], str] = OrderedDict()
        self._cache_max = 128

        if not settings.vlm_enabled:
            return
        if settings.total_params_b() >= 7.0:
            raise ValueError(
                f"Enabling VLM pushes total parameters to {settings.total_params_b()}B >= 7.0B limit."
            )
        if not settings.vlm_dir.exists():
            return

        req = settings.vlm_backend
        has_hf = (settings.vlm_dir / "config.json").exists()
        has_gguf = any(settings.vlm_dir.glob("*.gguf"))

        if req in ("auto", "transformers") and has_hf and self._load_local_vlm():
            return
        if req in ("auto", "llamacpp") and has_gguf:
            self._load_llamacpp_vlm()

    def _load_local_vlm(self) -> bool:
        try:
            import torch
            import transformers  # type: ignore

            model_cls = getattr(
                transformers,
                "AutoModelForImageTextToText",
                getattr(transformers, "AutoModelForVision2Seq", None),
            )
            if model_cls is None:
                return False

            self._processor = transformers.AutoProcessor.from_pretrained(
                str(self.settings.vlm_dir), local_files_only=True
            )
            self._model = model_cls.from_pretrained(
                str(self.settings.vlm_dir),
                local_files_only=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self._model.eval()
            self.enabled = True
            self.mode = "transformers"
            return True
        except Exception as exc:
            logger.warning("Failed to load transformers VLM from %s: %s", self.settings.vlm_dir, exc)
            self._model = None
            self._processor = None
            return False

    def _load_llamacpp_vlm(self) -> bool:
        try:
            from llama_cpp import Llama, llama_supports_gpu_offload  # type: ignore
            from llama_cpp.llama_chat_format import MTMDChatHandler  # type: ignore
        except Exception as exc:
            logger.warning("llama.cpp MTMD VLM backend unavailable: %s", exc)
            return False

        ggufs = sorted(self.settings.vlm_dir.glob("*.gguf"))
        mmprojs = [p for p in ggufs if "mmproj" in p.name.lower()]
        models = [p for p in ggufs if "mmproj" not in p.name.lower()]
        if not models or not mmprojs:
            logger.warning("Expected both model *.gguf and *mmproj*.gguf in %s", self.settings.vlm_dir)
            return False

        model_path, mmproj_path = str(models[0]), str(mmprojs[0])
        req_layers = self.settings.vlm_gpu_layers
        if req_layers != 0 and not llama_supports_gpu_offload():
            req_layers = 0
        attempts = [req_layers] if req_layers == 0 else [req_layers, 0]

        for gpu_layers in attempts:
            try:
                handler = MTMDChatHandler(
                    clip_model_path=mmproj_path,
                    verbose=False,
                    use_gpu=(gpu_layers != 0),
                )
                self._llama = Llama(
                    model_path=model_path,
                    chat_handler=handler,
                    n_ctx=self.settings.vlm_ctx_len,
                    n_gpu_layers=gpu_layers,
                    verbose=False,
                )
                self._chat_handler = handler
                self.enabled = True
                self.mode = "llamacpp"
                logger.info("Loaded GGUF VLM %s (gpu_layers=%d)", models[0].name, gpu_layers)
                return True
            except Exception as exc:
                logger.warning("VLM load failed (gpu_layers=%d): %s", gpu_layers, exc)
                self._llama = None
                self._chat_handler = None
        return False

    @staticmethod
    def _prepare_image(img_bytes: bytes, max_side: int = 1024, min_side: int = 280) -> Optional[Image.Image]:
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            w, h = image.size
            longest, shortest = max(w, h), min(w, h)
            if longest > max_side:
                scale = max_side / float(longest)
                image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            elif shortest > 0 and shortest < min_side and longest * 2 <= max_side:
                scale = min(2.0, min_side / float(shortest))
                image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)
            return image
        except Exception:
            return None

    def describe_diagram(
        self,
        img_bytes: bytes,
        question: str = "",
        options: Optional[Dict[str, str]] = None,
    ) -> str:
        """Generate a concise Vietnamese diagram description from raw image bytes."""
        if not self.enabled:
            return ""
        cache_key = (hashlib.sha256(img_bytes).hexdigest(), question.strip())
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached

        image = self._prepare_image(img_bytes, max_side=self.settings.vlm_max_side)
        if image is None:
            return ""

        prompt = (
            "Quan sát trực tiếp ảnh/sơ đồ và mô tả thật súc tích bằng tiếng Việt trong tối đa 3 câu ngắn, "
            "chỉ nêu chi tiết nhìn thấy (không tự chọn phương án A/B/C/D): "
            "liệt kê chính xác từng nhãn chữ, vật liệu đi kèm (như Cu, PVC, PE — đúng cặp tên và ký hiệu), số cổng hoặc số tầng; "
            "nêu hình học nối dây (nối thẳng vào một đường trục chung, nối tỏa ra trực tiếp từ 1 nút trung tâm, "
            "nối khép kín thành vòng tròn, hay chia nhiều tầng nhánh nối tiếp) và hướng mũi tên; "
            "nếu là đồ thị sóng các ô bit 0 và bit 1 thì đếm rõ số chu kỳ trong một ô bit 0 và một ô bit 1 rồi kết luận ô nào tần số cao hơn, ô nào tần số thấp hơn."
        )
        if question:
            prompt += f"\nNgữ cảnh câu hỏi: {question}"

        result = ""
        if self.mode == "llamacpp" and self._llama is not None:
            try:
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=90)
                data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                with self._lock:
                    out = self._llama.create_chat_completion(
                        messages=messages,
                        max_tokens=self.settings.vlm_max_tokens,
                        temperature=0.0,
                        repeat_penalty=1.15,
                    )
                content = out["choices"][0]["message"].get("content") or ""
                result = str(content).strip()
            except Exception as exc:
                logger.warning("GGUF VLM describe_diagram failed: %s", exc)
                return ""

        elif self.mode == "transformers" and self._model is not None and self._processor is not None:
            try:
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                text_prompt = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self._processor(text=[text_prompt], images=[image], return_tensors="pt")
                if hasattr(self._model, "device"):
                    inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
                with self._lock:
                    out_ids = self._model.generate(
                        **inputs,
                        max_new_tokens=self.settings.vlm_max_tokens,
                        do_sample=False,
                        repetition_penalty=1.15,
                    )
                in_len = inputs["input_ids"].shape[1]
                result = self._processor.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)[0].strip()
            except Exception as exc:
                logger.warning("Transformers VLM describe_diagram failed: %s", exc)
                return ""

        if result:
            with self._lock:
                self._cache[cache_key] = result
                self._cache.move_to_end(cache_key)
                if len(self._cache) > self._cache_max:
                    self._cache.popitem(last=False)
        return result
