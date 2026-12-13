"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any

MAX_PARAMS_EXACT = 7_000_000_000


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    return float(val) if val is not None else default


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    return int(val) if val is not None else default


def _env_path(key: str) -> Path | None:
    val = os.getenv(key)
    return Path(val).expanduser().resolve() if val else None


@dataclass(frozen=True)
class ModelSpec:
    name: str
    role: str
    params_b: float
    license: str
    path: str


@dataclass
class Settings:
    # Paths
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("AI4I_MODELS_DIR", Path(__file__).resolve().parent.parent / "models")))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("AI4I_INDEX_DIR", Path(__file__).resolve().parent.parent / "index")))

    # Backend: "auto" | "vllm" | "transformers" | "llamacpp" | "mock"
    backend: str = field(default_factory=lambda: os.getenv("AI4I_BACKEND", os.getenv("ENGINE", "auto")).lower())
    embed_backend: str = field(default_factory=lambda: os.getenv("AI4I_EMBED_BACKEND", "auto").lower())
    rerank_enabled: bool = field(default_factory=lambda: _env_bool("AI4I_RERANK_ENABLED", True))

    # LLM inference parameters
    dtype: str = field(default_factory=lambda: os.getenv("AI4I_DTYPE", "auto"))
    max_model_len: int = field(default_factory=lambda: _env_int("AI4I_MAX_MODEL_LEN", 4096))
    gpu_memory_utilization: float = field(default_factory=lambda: _env_float("AI4I_GPU_MEM_UTIL", 0.80))
    enable_prefix_caching: bool = field(default_factory=lambda: _env_bool("AI4I_PREFIX_CACHING", True))
    qwen_thinking_default: bool = field(default_factory=lambda: _env_bool("AI4I_ENABLE_THINKING", False))
    lora_path: Path | None = field(default_factory=lambda: _env_path("AI4I_LORA_PATH"))

    # Retrieval parameters
    bm25_top_k: int = field(default_factory=lambda: _env_int("AI4I_BM25_TOP_K", 20))
    dense_top_k: int = field(default_factory=lambda: _env_int("AI4I_DENSE_TOP_K", 20))
    rerank_top_n: int = field(default_factory=lambda: _env_int("AI4I_RERANK_TOP_N", 20))
    context_top_k: int = field(default_factory=lambda: _env_int("AI4I_CONTEXT_TOP_K", 3))
    context_top_k_multi: int = field(default_factory=lambda: _env_int("AI4I_CONTEXT_TOP_K_MULTI", 4))
    rrf_k: int = field(default_factory=lambda: _env_int("AI4I_RRF_K", 60))

    # Answering parameters
    deadline_s: float = field(default_factory=lambda: _env_float("AI4I_DEADLINE_S", 75.0))
    calc_timeout_s: float = field(default_factory=lambda: _env_float("AI4I_CALC_TIMEOUT_S", 5.0))
    calc_max_retries: int = field(default_factory=lambda: _env_int("AI4I_CALC_MAX_RETRIES", 2))
    single_low_conf_margin: float = field(default_factory=lambda: _env_float("AI4I_SINGLE_LOW_CONF_MARGIN", 0.15))
    single_permutation_check: bool = field(default_factory=lambda: _env_bool("AI4I_SINGLE_PERM_CHECK", True))
    think_verify: bool = field(default_factory=lambda: _env_bool("AI4I_THINK_VERIFY", True))
    figure_match_enabled: bool = field(default_factory=lambda: _env_bool("AI4I_FIGURE_MATCH_ENABLED", True))
    multi_threshold: float = field(default_factory=lambda: _env_float("AI4I_MULTI_THRESHOLD", 0.50))
    cache_size: int = field(default_factory=lambda: _env_int("AI4I_CACHE_SIZE", 512))

    # OCR parameters
    ocr_engine: str = field(default_factory=lambda: os.getenv("AI4I_OCR_ENGINE", "tesseract").lower())
    ocr_timeout_s: float = field(default_factory=lambda: _env_float("AI4I_OCR_TIMEOUT_S", 8.0))
    ocr_min_conf: float = field(default_factory=lambda: _env_float("AI4I_OCR_MIN_CONF", 30.0))
    ocr_low_conf_avg: float = field(default_factory=lambda: _env_float("AI4I_OCR_LOW_CONF_AVG", 50.0))
    ocr_max_side: int = field(default_factory=lambda: _env_int("AI4I_OCR_MAX_SIDE", 1600))
    glossary_fuzzy_thr: int = field(default_factory=lambda: _env_int("AI4I_GLOSSARY_THR", 88))

    # Optional VLM fallback (must keep total < 7.0B)
    vlm_enabled: bool = field(default_factory=lambda: _env_bool("AI4I_VLM_ENABLED", False))
    vlm_backend: str = field(default_factory=lambda: os.getenv("AI4I_VLM_BACKEND", "auto").lower())
    vlm_gpu_layers: int = field(default_factory=lambda: _env_int("AI4I_VLM_N_GPU_LAYERS", -1))
    vlm_ctx_len: int = field(default_factory=lambda: _env_int("AI4I_VLM_MAX_LEN", 2048))

    # Declared parameter budget (checked by /info)
    llm_name: str = field(default_factory=lambda: os.getenv("AI4I_LLM_NAME", "Qwen/Qwen3-4B"))
    llm_params_b: float = field(default_factory=lambda: _env_float("AI4I_LLM_PARAMS_B", 4.02))
    llm_is_vlm: bool = field(
        default_factory=lambda: _env_bool(
            "AI4I_LLM_IS_VLM",
            any(tok in os.getenv("AI4I_LLM_NAME", "Qwen/Qwen3-4B").lower() for tok in ("-vl-", "qwen3.5")),
        )
    )
    embed_name: str = field(default_factory=lambda: os.getenv("AI4I_EMBED_NAME", "BAAI/bge-m3"))
    embed_params_b: float = field(default_factory=lambda: _env_float("AI4I_EMBED_PARAMS_B", 0.57))
    rerank_name: str = field(default_factory=lambda: os.getenv("AI4I_RERANK_NAME", "BAAI/bge-reranker-v2-m3"))
    rerank_params_b: float = field(default_factory=lambda: _env_float("AI4I_RERANK_PARAMS_B", 0.57))
    ocr_params_b: float = field(default_factory=lambda: _env_float("AI4I_OCR_PARAMS_B", 0.01))
    vlm_name: str = field(default_factory=lambda: os.getenv("AI4I_VLM_NAME", "HuggingFaceTB/SmolVLM-500M-Instruct"))
    vlm_params_b: float = field(default_factory=lambda: _env_float("AI4I_VLM_PARAMS_B", 0.50))

    @property
    def llm_dir(self) -> Path:
        return self.models_dir / "llm"

    @property
    def embed_dir(self) -> Path:
        return self.models_dir / "embed"

    @property
    def rerank_dir(self) -> Path:
        return self.models_dir / "rerank"

    @property
    def ocr_dir(self) -> Path:
        return self.models_dir / "ocr"

    @property
    def vlm_dir(self) -> Path:
        return self.models_dir / "vlm"

    def model_inventory(self) -> List[Dict[str, Any]]:
        models: List[Dict[str, Any]] = [
            {
                "name": self.llm_name,
                "role": "llm",
                "params_b": round(self.llm_params_b, 3),
                "license": "Apache-2.0",
                "path": str(self.llm_dir),
            },
            {
                "name": self.embed_name,
                "role": "embedding",
                "params_b": round(self.embed_params_b, 3),
                "license": "MIT",
                "path": str(self.embed_dir),
            },
        ]
        if self.rerank_enabled:
            models.append(
                {
                    "name": self.rerank_name,
                    "role": "reranker",
                    "params_b": round(self.rerank_params_b, 3),
                    "license": "MIT",
                    "path": str(self.rerank_dir),
                }
            )
        models.append(
            {
                "name": "Tesseract-5-vie" if self.ocr_engine == "tesseract" else self.ocr_engine,
                "role": "ocr",
                "params_b": round(self.ocr_params_b, 3),
                "license": "Apache-2.0",
                "path": str(self.ocr_dir),
            }
        )
        if self.vlm_enabled:
            models.append(
                {
                    "name": self.vlm_name,
                    "role": "vlm",
                    "params_b": round(self.vlm_params_b, 3),
                    "license": "Apache-2.0",
                    "path": str(self.vlm_dir),
                }
            )
        return models

    def total_params_b(self) -> float:
        return round(sum(float(m["params_b"]) for m in self.model_inventory()), 3)

    def total_params_exact(self) -> int:
        audit_path = self.models_dir / "param_audit.json"
        if audit_path.exists():
            try:
                data = json.loads(audit_path.read_text(encoding="utf-8"))
                if data.get("has_weights") and isinstance(data.get("total_params_exact"), int):
                    return int(data["total_params_exact"])
            except Exception:
                pass
        return int(round(sum(float(m["params_b"]) * 1_000_000_000 for m in self.model_inventory())))
