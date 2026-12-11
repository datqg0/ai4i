"""Optional local VLM fallback for complex diagrams (disabled by default to keep < 7B safety margin)."""

from __future__ import annotations

import io

from PIL import Image

from .config import Settings


class OfflineVLM:
    """Loads a small local VLM only when explicitly enabled and present in models/vlm."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.enabled = False
        self._model = None
        self._processor = None

        if not settings.vlm_enabled:
            return
        if settings.total_params_b() >= 7.0:
            raise ValueError(
                f"Enabling VLM pushes total parameters to {settings.total_params_b()}B >= 7.0B limit."
            )
        if not settings.vlm_dir.exists():
            return
        self._load_local_vlm()

    def _load_local_vlm(self) -> None:
        try:
            import torch
            from transformers import AutoModelForVision2Seq, AutoProcessor  # type: ignore

            self._processor = AutoProcessor.from_pretrained(
                str(self.settings.vlm_dir), local_files_only=True
            )
            self._model = AutoModelForVision2Seq.from_pretrained(
                str(self.settings.vlm_dir),
                local_files_only=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self.enabled = True
        except Exception:
            self.enabled = False

    def describe_diagram(self, img_bytes: bytes, question: str = "") -> str:
        """Generate a concise Vietnamese diagram description from raw image bytes."""
        if not self.enabled or self._model is None or self._processor is None:
            return ""
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            prompt = (
                "Mô tả chi tiết sơ đồ/hình ảnh kỹ thuật này bằng tiếng Việt, "
                "nêu rõ thành phần, nhãn và giá trị số liên quan."
            )
            if question:
                prompt += f"\nNgữ cảnh câu hỏi: {question}"
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text_prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self._processor(text=text_prompt, images=[image], return_tensors="pt")
            if hasattr(self._model, "device"):
                inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            out_ids = self._model.generate(**inputs, max_new_tokens=220, do_sample=False)
            in_len = inputs["input_ids"].shape[1]
            return self._processor.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)[0].strip()
        except Exception:
            return ""
