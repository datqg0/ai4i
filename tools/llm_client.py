"""Shared external AI client for preparation scripts ONLY (OpenAI / Gemini / Anthropic)."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Optional


class PrepAIClient:
    """Thin unified wrapper for Vision and Text generation during data preparation."""

    def __init__(self, provider: str = "openai", model: Optional[str] = None) -> None:
        self.provider = provider.lower()
        self.model = model
        if self.provider == "openai":
            from openai import OpenAI  # type: ignore

            self.model = self.model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            self._client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL") or None,
            )
        elif self.provider == "gemini":
            from google import genai  # type: ignore

            self.model = self.model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            self._client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        elif self.provider == "anthropic":
            from anthropic import Anthropic  # type: ignore

            self.model = self.model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
            self._client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def complete_text(self, prompt: str, temperature: float = 0.2) -> str:
        if self.provider == "openai":
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return (resp.choices[0].message.content or "").strip()
        if self.provider == "gemini":
            resp = self._client.models.generate_content(model=self.model, contents=prompt)
            return (resp.text or "").strip()
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(getattr(b, "text", "") for b in resp.content).strip()

    def complete_vision(self, prompt: str, image_path: Path, temperature: float = 0.0) -> str:
        img_bytes = image_path.read_bytes()
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(img_bytes).decode("ascii")

        if self.provider == "openai":
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ],
                    }
                ],
            )
            return (resp.choices[0].message.content or "").strip()

        if self.provider == "gemini":
            from google.genai import types  # type: ignore

            part = types.Part.from_bytes(data=img_bytes, mime_type=mime)
            resp = self._client.models.generate_content(model=self.model, contents=[prompt, part])
            return (resp.text or "").strip()

        resp = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return "".join(getattr(b, "text", "") for b in resp.content).strip()
