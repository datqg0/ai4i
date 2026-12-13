"""Offline LLM engine abstraction supporting vLLM, Transformers, llama.cpp, and deterministic mock mode."""

from __future__ import annotations

import io
import logging
import math
import re
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from .config import Settings
from .text_utils import tokenize_vi

logger = logging.getLogger(__name__)


class LLMEngine:
    """Unified offline interface for constrained 1-token logprobs and free-form generation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mode = "mock"
        self._vllm = None
        self._tokenizer = None
        self._processor = None
        self._hf_model = None
        self._llama = None
        self._llama_lock = Lock()
        self._lora_path = self.settings.lora_path
        self.supports_vision = False

        self._init_backend()

    def _init_backend(self) -> None:
        req = self.settings.backend
        if req == "mock":
            self.mode = "mock"
            return

        if self._lora_path is not None:
            if req not in ("auto", "llamacpp"):
                raise ValueError("AI4I_LORA_PATH requires the llama.cpp backend")
            if not self._lora_path.is_file() or self._lora_path.suffix.lower() != ".gguf":
                raise ValueError(f"Expected a LoRA GGUF file at {self._lora_path}")
            req = "llamacpp"
        has_llm_files = (self.settings.llm_dir / "config.json").exists()
        has_gguf = any(self.settings.llm_dir.glob("*.gguf")) if self.settings.llm_dir.exists() else False

        if req in ("auto", "vllm") and has_llm_files:
            if self._try_init_vllm():
                return
            if req == "vllm":
                raise RuntimeError(f"Requested vLLM backend failed to initialize from {self.settings.llm_dir}")

        if req in ("auto", "transformers") and has_llm_files:
            if self._try_init_transformers():
                return
            if req == "transformers":
                raise RuntimeError(f"Requested transformers backend failed from {self.settings.llm_dir}")

        if req in ("auto", "llamacpp") and has_gguf:
            if self._try_init_llamacpp():
                return
            if req == "llamacpp":
                raise RuntimeError(f"Requested llamacpp backend failed from {self.settings.llm_dir}")

        if req != "auto":
            raise RuntimeError(f"Requested backend {req!r} has no compatible model in {self.settings.llm_dir}")
        self.mode = "mock"

    def _try_init_vllm(self) -> bool:
        try:
            from vllm import LLM  # type: ignore

            self._vllm = LLM(
                model=str(self.settings.llm_dir),
                dtype=self.settings.dtype,
                max_model_len=self.settings.max_model_len,
                gpu_memory_utilization=self.settings.gpu_memory_utilization,
                enable_prefix_caching=self.settings.enable_prefix_caching,
                trust_remote_code=False,
            )
            self._tokenizer = self._vllm.get_tokenizer()
            self.mode = "vllm"
            return True
        except Exception:
            self._vllm = None
            return False

    @staticmethod
    def _resolve_torch_dtype(torch_mod: Any, req_dtype: str) -> Any:
        if not torch_mod.cuda.is_available():
            return torch_mod.float32
        d = (req_dtype or "auto").strip().lower()
        if d == "bfloat16":
            return torch_mod.bfloat16
        if d == "float16":
            return torch_mod.float16
        if d == "float32":
            return torch_mod.float32
        # "auto": prefer native bfloat16 on Ada/Ampere/Hopper (L40S), fallback to float16 on T4
        is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)
        return torch_mod.bfloat16 if is_bf16() else torch_mod.float16

    def _try_init_transformers(self) -> bool:
        try:
            import torch
            import transformers  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            dtype = self._resolve_torch_dtype(torch, self.settings.dtype)
            if self.settings.llm_is_vlm:
                vlm_cls = getattr(
                    transformers,
                    "AutoModelForImageTextToText",
                    getattr(transformers, "AutoModelForVision2Seq", None),
                )
                if vlm_cls is not None:
                    try:
                        self._processor = transformers.AutoProcessor.from_pretrained(
                            str(self.settings.llm_dir), local_files_only=True
                        )
                        self._tokenizer = getattr(self._processor, "tokenizer", None) or AutoTokenizer.from_pretrained(
                            str(self.settings.llm_dir), local_files_only=True
                        )
                        self._hf_model = vlm_cls.from_pretrained(
                            str(self.settings.llm_dir),
                            local_files_only=True,
                            torch_dtype=dtype,
                            device_map="auto" if torch.cuda.is_available() else None,
                        )
                        self._hf_model.eval()
                        self.supports_vision = True
                        self.mode = "transformers"
                        return True
                    except Exception:
                        self._processor = None
                        self._hf_model = None

            self._tokenizer = AutoTokenizer.from_pretrained(
                str(self.settings.llm_dir), local_files_only=True
            )
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                str(self.settings.llm_dir),
                local_files_only=True,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self._hf_model.eval()
            self.mode = "transformers"
            return True
        except Exception:
            self._hf_model = None
            return False

    def _try_init_llamacpp(self) -> bool:
        try:
            from llama_cpp import Llama, llama_supports_gpu_offload  # type: ignore

            ggufs = sorted(
                path for path in self.settings.llm_dir.glob("*.gguf")
                if path.resolve() != self._lora_path
            )
            if not ggufs:
                return False
            self._llama = Llama(
                model_path=str(ggufs[0]),
                n_ctx=self.settings.max_model_len,
                n_gpu_layers=-1 if llama_supports_gpu_offload() else 0,
                lora_path=str(self._lora_path) if self._lora_path is not None else None,
                verbose=False,
            )
            if self._lora_path is not None:
                logger.info("Loaded LoRA adapter %s", self._lora_path.name)
            self.mode = "llamacpp"
            return True
        except Exception as exc:
            logger.warning("Unable to initialize llama.cpp from %s: %s", self.settings.llm_dir, exc)
            self._llama = None
            return False

    def format_chat(self, user_prompt: str, enable_thinking: Optional[bool] = None) -> str:
        """Apply chat template (with Qwen3 thinking toggle when supported)."""
        think = self.settings.qwen_thinking_default if enable_thinking is None else enable_thinking
        msgs = [{"role": "user", "content": user_prompt}]
        if self._tokenizer is not None and hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return self._tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think
                )
            except TypeError:
                return self._tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
        if self.mode == "llamacpp" and self._llama is not None and self._llama.metadata.get("general.architecture") == "qwen3":
            thinking_prefix = "" if think else "<think>\n\n</think>\n\n"
            return (
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n{thinking_prefix}"
            )
        return f"User: {user_prompt}\nAssistant:"

    def score_choices_batch(
        self, prompts: Sequence[str], choice_tokens: Sequence[str]
    ) -> List[Dict[str, float]]:
        """Return probability distribution over choice_tokens for each prompt in one forward pass."""
        if self.mode == "vllm" and self._vllm is not None and self._tokenizer is not None:
            return self._score_vllm(prompts, choice_tokens)
        if self.mode == "transformers" and self._hf_model is not None and self._tokenizer is not None:
            return self._score_transformers(prompts, choice_tokens)
        if self.mode == "llamacpp" and self._llama is not None:
            return self._score_llamacpp(prompts, choice_tokens)
        return [self._score_mock(p, choice_tokens) for p in prompts]

    def _score_vllm(
        self, prompts: Sequence[str], choice_tokens: Sequence[str]
    ) -> List[Dict[str, float]]:
        from vllm import SamplingParams  # type: ignore

        token_ids: List[int] = []
        for c in choice_tokens:
            ids = self._tokenizer.encode(c, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Choice {c!r} could not be encoded")
            token_ids.append(ids[0])
        sp = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=min(20, max(5, len(token_ids))),
            allowed_token_ids=token_ids,
        )
        outs = self._vllm.generate(list(prompts), sp, use_tqdm=False)
        results: List[Dict[str, float]] = []
        for out in outs:
            lp = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
            raw = {c: (lp[tid].logprob if tid in lp else -30.0) for c, tid in zip(choice_tokens, token_ids)}
            results.append(_softmax_dict(raw))
        return results

    def describe_image(self, img_bytes: bytes, question: str = "") -> str:
        """Describe a diagram using the primary LLM when it is a unified multimodal VLM."""
        if not self.supports_vision or self._hf_model is None or self._processor is None:
            return ""
        try:
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            prompt = (
                "Quan sát trực tiếp hình/sơ đồ và mô tả khách quan, ngắn gọn bằng tiếng Việt (3–5 câu). "
                "Nêu rõ mọi nhãn chữ, các tầng/khối, kiểu nối mạng, mũi tên, hoặc so sánh tần số/dạng sóng bit 0 và bit 1."
            )
            if question:
                prompt += f"\nNgữ cảnh câu hỏi: {question}"
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text_prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self._processor(text=text_prompt, images=[image], return_tensors="pt")
            if hasattr(self._hf_model, "device"):
                inputs = {k: v.to(self._hf_model.device) for k, v in inputs.items()}
            import torch

            with torch.no_grad():
                out_ids = self._hf_model.generate(**inputs, max_new_tokens=260, do_sample=False)
            in_len = inputs["input_ids"].shape[1]
            return self._processor.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)[0].strip()
        except Exception as exc:
            logger.warning("Primary VLM describe_image failed: %s", exc)
            return ""

    def _score_transformers(
        self, prompts: Sequence[str], choice_tokens: Sequence[str]
    ) -> List[Dict[str, float]]:
        import torch

        token_ids = [self._tokenizer.encode(c, add_special_tokens=False)[0] for c in choice_tokens]
        results: List[Dict[str, float]] = []
        device = next(self._hf_model.parameters()).device
        if len(prompts) > 1 and (
            getattr(self._tokenizer, "pad_token_id", None) is not None
            or getattr(self._tokenizer, "eos_token_id", None) is not None
        ):
            orig_side = getattr(self._tokenizer, "padding_side", "right")
            orig_pad_id = getattr(self._tokenizer, "pad_token_id", None)
            try:
                self._tokenizer.padding_side = "left"
                if orig_pad_id is None:
                    self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
                with torch.no_grad():
                    enc = self._tokenizer(list(prompts), padding=True, return_tensors="pt").to(device)
                    logits_batch = self._hf_model(**enc).logits[:, -1, :]
                    for i in range(len(prompts)):
                        raw = {c: float(logits_batch[i, tid].item()) for c, tid in zip(choice_tokens, token_ids)}
                        results.append(_softmax_dict(raw))
                return results
            except RuntimeError:
                results.clear()
            finally:
                self._tokenizer.padding_side = orig_side
                if orig_pad_id is None:
                    try:
                        self._tokenizer.pad_token_id = None
                    except Exception:
                        pass
        with torch.no_grad():
            for p in prompts:
                enc = self._tokenizer(p, return_tensors="pt").to(device)
                logits = self._hf_model(**enc).logits[0, -1, :]
                raw = {c: float(logits[tid].item()) for c, tid in zip(choice_tokens, token_ids)}
                results.append(_softmax_dict(raw))
        return results

    def _score_llamacpp(
        self, prompts: Sequence[str], choice_tokens: Sequence[str]
    ) -> List[Dict[str, float]]:
        from llama_cpp import llama_get_logits

        results: List[Dict[str, float]] = []
        with self._llama_lock:
            llama = self._llama
            token_ids = {}
            for choice in choice_tokens:
                ids = llama.tokenize(choice.encode("utf-8"), add_bos=False)
                if len(ids) != 1:
                    raise ValueError(f"Choice {choice!r} does not encode as one token")
                token_ids[choice] = ids[0]
            for prompt in prompts:
                ids = llama.tokenize(
                    prompt.encode("utf-8"), add_bos=not prompt.startswith("<|im_start|>"), special=True,
                )
                max_prompt_tokens = max(64, llama.n_ctx() - 2)
                if len(ids) > max_prompt_tokens:
                    # Preserve opening role header + tail (question, options, answer cue) to avoid C++ ctx overflow
                    head = min(32, max_prompt_tokens // 4)
                    ids = ids[:head] + ids[-(max_prompt_tokens - head) :]
                prefix = llama.longest_token_prefix(llama.input_ids[:llama.n_tokens], ids[:-1])
                llama.n_tokens = prefix
                llama.eval(ids[prefix:])
                logits = llama_get_logits(llama.ctx)
                results.append(_softmax_dict({choice: float(logits[tid]) for choice, tid in token_ids.items()}))
        return results

    @staticmethod
    def _score_mock(prompt: str, choice_tokens: Sequence[str]) -> Dict[str, float]:
        """Deterministic context-overlap heuristic used only when running without weights ('mock' mode)."""
        ctx_match = re.search(r"Tài liệu:\n(.*?)\n\nCâu hỏi:", prompt, re.S)
        ctx_text = ctx_match.group(1) if ctx_match else prompt
        ctx_toks = set(tokenize_vi(ctx_text, fold_accents=True))

        # Y/N prompt for multi / tf
        if set(choice_tokens) == {"Y", "N"}:
            stmt_match = re.search(r"Nhận định:\s*(.*?)\n", prompt, re.S)
            stmt = stmt_match.group(1) if stmt_match else prompt
            stmt_toks = [t for t in tokenize_vi(stmt, fold_accents=True) if len(t) >= 2]
            if not stmt_toks:
                return {"Y": 0.5, "N": 0.5}
            # Explicit negation check against context
            overlap = sum(1 for t in stmt_toks if t in ctx_toks) / float(len(stmt_toks))
            has_neg = any(neg in stmt.lower() for neg in ("không ", "sai ", "không phải"))
            p_yes = max(0.05, min(0.95, 0.25 + 0.70 * overlap - (0.35 if has_neg else 0.0)))
            return {"Y": round(p_yes, 4), "N": round(1.0 - p_yes, 4)}

        # Single choice A/B/C/D option overlap
        raw_scores: Dict[str, float] = {}
        for c in choice_tokens:
            opt_m = re.search(rf"(?m)^{re.escape(c)}\)\s*(.+)$", prompt)
            opt_text = opt_m.group(1) if opt_m else ""
            opt_toks = [t for t in tokenize_vi(opt_text, fold_accents=True) if len(t) >= 2]
            if not opt_toks:
                raw_scores[c] = 0.0
                continue
            hits = sum(1 for t in opt_toks if t in ctx_toks)
            # Bonus if full option phrase appears verbatim in context
            phrase_bonus = 2.0 if opt_text.strip().lower() in ctx_text.lower() else 0.0
            raw_scores[c] = (hits / float(len(opt_toks))) * 4.0 + phrase_bonus
        return _softmax_dict(raw_scores)

    def generate_text(
        self, prompt: str, max_tokens: int = 512, temperature: float = 0.0
    ) -> str:
        """Generate free-form text (used for calc code generation or thinking fallback)."""
        if self.mode == "vllm" and self._vllm is not None:
            from vllm import SamplingParams  # type: ignore

            sp = SamplingParams(max_tokens=max_tokens, temperature=temperature)
            out = self._vllm.generate([prompt], sp, use_tqdm=False)[0]
            return out.outputs[0].text.strip()

        if self.mode == "transformers" and self._hf_model is not None and self._tokenizer is not None:
            import torch

            device = next(self._hf_model.parameters()).device
            with torch.no_grad():
                enc = self._tokenizer(prompt, return_tensors="pt").to(device)
                out = self._hf_model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=(temperature > 0),
                    temperature=max(temperature, 1e-5) if temperature > 0 else None,
                )
                return self._tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()

        if self.mode == "llamacpp" and self._llama is not None:
            with self._llama_lock:
                tokens = self._llama.tokenize(
                    prompt.encode("utf-8"), add_bos=not prompt.startswith("<|im_start|>"), special=True,
                )
                out = self._llama.create_completion(tokens, max_tokens=max_tokens, temperature=temperature)
            return out["choices"][0]["text"].strip()

        return ""

    def generate_text_batch(
        self, prompts: Sequence[str], max_tokens: int = 512, temperature: float = 0.0
    ) -> List[str]:
        """Generate free-form text for a batch of prompts (parallel in vLLM with shared Prefix Cache)."""
        if not prompts:
            return []
        if self.mode == "vllm" and self._vllm is not None:
            from vllm import SamplingParams  # type: ignore

            sp = SamplingParams(max_tokens=max_tokens, temperature=temperature)
            outs = self._vllm.generate(list(prompts), sp, use_tqdm=False)
            return [out.outputs[0].text.strip() for out in outs]
        return [self.generate_text(p, max_tokens=max_tokens, temperature=temperature) for p in prompts]


def _softmax_dict(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 6) for k, v in exps.items()}
