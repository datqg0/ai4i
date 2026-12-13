"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    use_bm25: bool = field(default_factory=lambda: _env_bool("AI4I_USE_BM25", True))
    use_dense: bool = field(default_factory=lambda: _env_bool("AI4I_USE_DENSE", True))
    use_doc2query: bool = field(default_factory=lambda: _env_bool("AI4I_USE_DOC2QUERY", True))
    expand_adjacent_mode: str = field(default_factory=lambda: os.getenv("AI4I_EXPAND_ADJACENT", "auto").strip().lower())
    rerank_with_options: bool = field(default_factory=lambda: _env_bool("AI4I_RERANK_WITH_OPTIONS", True))
    max_single_option_queries: int = field(default_factory=lambda: _env_int("AI4I_MAX_SINGLE_OPTION_QUERIES", 2))
    bm25_top_k: int = field(default_factory=lambda: _env_int("AI4I_BM25_TOP_K", 20))
    dense_top_k: int = field(default_factory=lambda: _env_int("AI4I_DENSE_TOP_K", 20))
    rerank_top_n: int = field(default_factory=lambda: _env_int("AI4I_RERANK_TOP_N", 20))
    context_top_k: int = field(default_factory=lambda: _env_int("AI4I_CONTEXT_TOP_K", 3))
    context_top_k_multi: int = field(default_factory=lambda: _env_int("AI4I_CONTEXT_TOP_K_MULTI", 4))
    rrf_k: int = field(default_factory=lambda: _env_int("AI4I_RRF_K", 60))

    # Answering & chat parameters
    deadline_s: float = field(default_factory=lambda: _env_float("AI4I_DEADLINE_S", 75.0))
    calc_timeout_s: float = field(default_factory=lambda: _env_float("AI4I_CALC_TIMEOUT_S", 5.0))
    calc_max_retries: int = field(default_factory=lambda: _env_int("AI4I_CALC_MAX_RETRIES", 2))
    single_low_conf_margin: float = field(default_factory=lambda: _env_float("AI4I_SINGLE_LOW_CONF_MARGIN", 0.15))
    single_permutation_check: bool = field(default_factory=lambda: _env_bool("AI4I_SINGLE_PERM_CHECK", True))
    think_verify: bool = field(default_factory=lambda: _env_bool("AI4I_THINK_VERIFY", True))
    figure_match_enabled: bool = field(default_factory=lambda: _env_bool("AI4I_FIGURE_MATCH_ENABLED", True))
    multi_threshold: float = field(default_factory=lambda: _env_float("AI4I_MULTI_THRESHOLD", 0.50))
    cache_size: int = field(default_factory=lambda: _env_int("AI4I_CACHE_SIZE", 512))
    chat_explain: bool = field(default_factory=lambda: _env_bool("AI4I_CHAT_EXPLAIN", True))
    chat_history_in_retrieval: str = field(default_factory=lambda: os.getenv("AI4I_CHAT_HISTORY_RETRIEVAL", "auto").strip().lower())
    chat_max_tokens: int = field(default_factory=lambda: _env_int("AI4I_CHAT_MAX_TOKENS", 320))
    explain_max_tokens: int = field(default_factory=lambda: _env_int("AI4I_EXPLAIN_MAX_TOKENS", 112))
    think_max_tokens: int = field(default_factory=lambda: _env_int("AI4I_THINK_MAX_TOKENS", 384))
    context_char_budget_override: int = field(default_factory=lambda: _env_int("AI4I_CONTEXT_CHAR_BUDGET", 0))

    # Cache, persistence & runtime settings control
    state_dir: Path | None = field(default_factory=lambda: _env_path("AI4I_STATE_DIR"))
    cache_persist: bool = field(default_factory=lambda: _env_bool("AI4I_CACHE_PERSIST", True))
    prewarm_on_startup: bool = field(default_factory=lambda: _env_bool("AI4I_PREWARM_ON_STARTUP", True))
    prewarm_on_settings_change: bool = field(default_factory=lambda: _env_bool("AI4I_PREWARM_ON_SETTINGS_CHANGE", False))
    prewarm_dataset: str = field(default_factory=lambda: os.getenv("AI4I_PREWARM_DATASET", "eval/ask_docx.jsonl"))
    prewarm_max_items: int = field(default_factory=lambda: _env_int("AI4I_PREWARM_MAX_ITEMS", 12))
    settings_readonly: bool = field(default_factory=lambda: _env_bool("AI4I_SETTINGS_READONLY", False))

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

    def resolve_state_dir(self) -> Path | None:
        """Return writable state directory for cache/settings, or None when persistence is off."""
        if not self.cache_persist:
            return None
        if self.backend == "mock" and self.state_dir is None:
            return None

        candidates: List[Path] = []
        if self.state_dir is not None:
            candidates.append(self.state_dir)
        else:
            candidates.append(self.base_dir / "work" / "runtime_cache")
            candidates.append(Path(tempfile.gettempdir()) / "ai4i_runtime")

        for cand in candidates:
            try:
                cand.mkdir(parents=True, exist_ok=True)
                probe = cand / ".write_probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink(missing_ok=True)
                return cand
            except Exception:
                continue
        return None

    def should_expand_adjacent(self, is_chat: bool = False) -> bool:
        mode = (self.expand_adjacent_mode or "auto").strip().lower()
        if mode == "always":
            return True
        if mode == "never":
            return False
        return True if is_chat else (self.max_model_len >= 4096)

    def retrieval_fingerprint(self) -> str:
        payload = {field_name: getattr(self, field_name) for field_name in RETRIEVAL_FP_FIELDS}
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def answer_fingerprint(self) -> str:
        payload = {
            "retrieval_fp": self.retrieval_fingerprint(),
            **{field_name: getattr(self, field_name) for field_name in ANSWER_FP_FIELDS},
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_runtime_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in RUNTIME_SETTINGS_SCHEMA}

    def to_readonly_dict(self) -> Dict[str, Any]:
        resolved_state = self.resolve_state_dir()
        return {
            "backend": self.backend,
            "embed_backend": self.embed_backend,
            "dtype": self.dtype,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "llm_name": self.llm_name,
            "embed_name": self.embed_name,
            "rerank_name": self.rerank_name,
            "vlm_name": self.vlm_name,
            "state_dir": str(resolved_state) if resolved_state is not None else "RAM-only",
            "settings_readonly": self.settings_readonly,
        }

    def apply_runtime_updates(self, updates: Dict[str, Any]) -> List[str]:
        """Validate and apply hot-reloadable runtime settings; returns changed field names."""
        if not isinstance(updates, dict):
            raise ValueError("Payload cập nhật phải là một object JSON.")
        validated: Dict[str, Any] = {}
        for key, raw_val in updates.items():
            if key not in RUNTIME_SETTINGS_SCHEMA:
                raise ValueError(f"Tham số không hợp lệ hoặc không thể đổi nóng: {key}")
            spec = RUNTIME_SETTINGS_SCHEMA[key]
            typ = spec["type"]
            val: Any
            if typ == "bool":
                if isinstance(raw_val, bool):
                    val = raw_val
                elif isinstance(raw_val, (int, float)) and raw_val in (0, 1):
                    val = bool(raw_val)
                elif isinstance(raw_val, str) and raw_val.strip().lower() in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                    val = raw_val.strip().lower() in {"true", "1", "yes", "on"}
                else:
                    raise ValueError(f"{key} phải là kiểu boolean.")
            elif typ == "int":
                if isinstance(raw_val, bool):
                    raise ValueError(f"{key} phải là số nguyên.")
                try:
                    val = int(raw_val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} phải là số nguyên.") from exc
                if "min" in spec and val < spec["min"]:
                    raise ValueError(f"{key} tối thiểu là {spec['min']}.")
                if "max" in spec and val > spec["max"]:
                    raise ValueError(f"{key} tối đa là {spec['max']}.")
            elif typ == "float":
                if isinstance(raw_val, bool):
                    raise ValueError(f"{key} phải là số thực.")
                try:
                    val = float(raw_val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} phải là số thực.") from exc
                if "min" in spec and val < spec["min"]:
                    raise ValueError(f"{key} tối thiểu là {spec['min']}.")
                if "max" in spec and val > spec["max"]:
                    raise ValueError(f"{key} tối đa là {spec['max']}.")
            elif typ == "enum":
                val = str(raw_val).strip().lower()
                if val not in spec["choices"]:
                    raise ValueError(f"{key} chỉ nhận một trong các giá trị: {spec['choices']}.")
            elif typ == "str":
                val = str(raw_val).strip()
                if not val and not spec.get("allow_empty", False):
                    raise ValueError(f"{key} không được để trống.")
            else:
                val = raw_val
            validated[key] = val

        changed: List[str] = []
        for key, val in validated.items():
            if getattr(self, key) != val:
                setattr(self, key, val)
                changed.append(key)
        return changed


RETRIEVAL_FP_FIELDS: Tuple[str, ...] = (
    "use_bm25",
    "use_dense",
    "rerank_enabled",
    "use_doc2query",
    "expand_adjacent_mode",
    "rerank_with_options",
    "max_single_option_queries",
    "bm25_top_k",
    "dense_top_k",
    "rerank_top_n",
    "context_top_k",
    "context_top_k_multi",
    "rrf_k",
    "figure_match_enabled",
    "vlm_enabled",
    "ocr_min_conf",
    "ocr_low_conf_avg",
    "glossary_fuzzy_thr",
    "chat_history_in_retrieval",
    "max_model_len",
)

ANSWER_FP_FIELDS: Tuple[str, ...] = (
    "deadline_s",
    "calc_timeout_s",
    "calc_max_retries",
    "single_low_conf_margin",
    "single_permutation_check",
    "think_verify",
    "multi_threshold",
    "chat_explain",
    "chat_max_tokens",
    "explain_max_tokens",
    "think_max_tokens",
    "context_char_budget_override",
)

RUNTIME_SETTINGS_SCHEMA: Dict[str, Dict[str, Any]] = {
    # Retrieval
    "use_bm25": {
        "type": "bool",
        "group": "retrieval",
        "label": "Bật BM25 (từ khóa có dấu + không dấu)",
        "description": "Tìm kiếm khớp chính xác thuật ngữ, ký hiệu chuẩn và số trang.",
        "cache_impact": "retrieval",
    },
    "use_dense": {
        "type": "bool",
        "group": "retrieval",
        "label": "Bật Dense FAISS (bge-m3)",
        "description": "Tìm kiếm ngữ nghĩa khi câu hỏi diễn đạt khác sách (cần model embed).",
        "cache_impact": "retrieval",
    },
    "rerank_enabled": {
        "type": "bool",
        "group": "retrieval",
        "label": "Bật Cross-Encoder Rerank",
        "description": "Chấm lại độ liên quan từng đoạn bằng bge-reranker-v2-m3.",
        "cache_impact": "retrieval",
    },
    "use_doc2query": {
        "type": "bool",
        "group": "retrieval",
        "label": "Dùng câu hỏi gợi ý (doc2query)",
        "description": "Tăng khả năng khớp câu hỏi tự nhiên với đoạn giáo trình.",
        "cache_impact": "retrieval",
    },
    "rerank_with_options": {
        "type": "bool",
        "group": "retrieval",
        "label": "Ghép phương án A/B/C/D khi Rerank",
        "description": "Giúp reranker không bỏ sót đáp án với câu dạng 'Phát biểu nào đúng?'.",
        "cache_impact": "retrieval",
    },
    "expand_adjacent_mode": {
        "type": "enum",
        "group": "retrieval",
        "choices": ["auto", "always", "never"],
        "label": "Mở rộng đoạn kề cùng trang/chương",
        "description": "auto = tự bật cho chat hoặc max_model_len >= 4096.",
        "cache_impact": "retrieval",
    },
    "bm25_top_k": {
        "type": "int",
        "group": "retrieval",
        "min": 3,
        "max": 60,
        "step": 1,
        "label": "BM25 Top-K",
        "description": "Số ứng viên lấy từ BM25 cho mỗi truy vấn.",
        "cache_impact": "retrieval",
    },
    "dense_top_k": {
        "type": "int",
        "group": "retrieval",
        "min": 3,
        "max": 60,
        "step": 1,
        "label": "Dense FAISS Top-K",
        "description": "Số ứng viên lấy từ FAISS cho mỗi truy vấn.",
        "cache_impact": "retrieval",
    },
    "rerank_top_n": {
        "type": "int",
        "group": "retrieval",
        "min": 3,
        "max": 40,
        "step": 1,
        "label": "Số đoạn đưa vào Rerank (Top-N)",
        "description": "Giảm xuống 10–12 để tăng tốc; tăng lên 20 để tăng độ phủ.",
        "cache_impact": "retrieval",
    },
    "context_top_k": {
        "type": "int",
        "group": "retrieval",
        "min": 1,
        "max": 10,
        "step": 1,
        "label": "Số đoạn ngữ cảnh (Single/TF/Calc)",
        "description": "Số đoạn đưa vào prompt cho câu chọn 1, đúng/sai và tính toán.",
        "cache_impact": "retrieval",
    },
    "context_top_k_multi": {
        "type": "int",
        "group": "retrieval",
        "min": 1,
        "max": 12,
        "step": 1,
        "label": "Số đoạn ngữ cảnh (Chọn nhiều)",
        "description": "Câu chọn nhiều cần nhiều đoạn hơn vì 4 phương án có thể ở các trang khác nhau.",
        "cache_impact": "retrieval",
    },
    "max_single_option_queries": {
        "type": "int",
        "group": "retrieval",
        "min": 0,
        "max": 4,
        "step": 1,
        "label": "Số truy vấn phụ từ phương án (Single)",
        "description": "0 = nhanh nhất; 2–4 = tăng hit với câu ngắn/nhiều phương án.",
        "cache_impact": "retrieval",
    },
    "rrf_k": {
        "type": "int",
        "group": "retrieval",
        "min": 10,
        "max": 120,
        "step": 5,
        "label": "Hằng số RRF (k)",
        "description": "Trọng số làm mượt khi trộn xếp hạng BM25 và FAISS.",
        "cache_impact": "retrieval",
    },
    # Answering & Chat
    "think_verify": {
        "type": "bool",
        "group": "answering",
        "label": "Bật suy luận kiểm tra lại (Think Verify)",
        "description": "Phân tích sâu khi model phân vân ở câu single, multi, đúng/sai.",
        "cache_impact": "answer",
    },
    "single_permutation_check": {
        "type": "bool",
        "group": "answering",
        "label": "Kiểm tra đảo thứ tự A/B/C/D",
        "description": "Chấm lại khi đảo đáp án để khử thiên lệch vị trí ở câu sát nút.",
        "cache_impact": "answer",
    },
    "single_low_conf_margin": {
        "type": "float",
        "group": "answering",
        "min": 0.0,
        "max": 0.8,
        "step": 0.05,
        "label": "Ngưỡng phân vân (Single Margin)",
        "description": "0 = tắt vòng kiểm tra lại để chạy nhanh; 0.2–0.35 = kiểm tra kỹ hơn.",
        "cache_impact": "answer",
    },
    "multi_threshold": {
        "type": "float",
        "group": "answering",
        "min": 0.2,
        "max": 0.85,
        "step": 0.05,
        "label": "Ngưỡng chọn đáp án (Multi)",
        "description": "Xác suất Y tối thiểu để một phương án được chọn ở câu nhiều đáp án.",
        "cache_impact": "answer",
    },
    "calc_max_retries": {
        "type": "int",
        "group": "answering",
        "min": 1,
        "max": 4,
        "step": 1,
        "label": "Số lần thử viết code (Calc)",
        "description": "Nếu lần đầu tính không khớp đáp án sẽ thử suy luận lại.",
        "cache_impact": "answer",
    },
    "deadline_s": {
        "type": "float",
        "group": "answering",
        "min": 10.0,
        "max": 180.0,
        "step": 5.0,
        "label": "Giới hạn thời gian mỗi câu (giây)",
        "description": "Quá ngưỡng còn lại ít thời gian hệ thống sẽ bỏ qua vòng verify phụ.",
        "cache_impact": "answer",
    },
    "think_max_tokens": {
        "type": "int",
        "group": "answering",
        "min": 128,
        "max": 1024,
        "step": 32,
        "label": "Token tối đa cho Think Verify",
        "description": "Giảm xuống 256 giúp kiểm tra nhanh hơn trên GPU yếu.",
        "cache_impact": "answer",
    },
    "context_char_budget_override": {
        "type": "int",
        "group": "answering",
        "min": 0,
        "max": 16000,
        "step": 200,
        "label": "Giới hạn ký tự ngữ cảnh (0 = tự động)",
        "description": "Tự co theo max_model_len khi để 0.",
        "cache_impact": "answer",
    },
    "chat_explain": {
        "type": "bool",
        "group": "answering",
        "label": "Sinh giải thích trong Web Chat",
        "description": "Tắt để câu trắc nghiệm trong chat trả về nhanh gấp ~2 lần.",
        "cache_impact": "answer",
    },
    "chat_history_in_retrieval": {
        "type": "enum",
        "group": "answering",
        "choices": ["auto", "always", "never"],
        "label": "Dùng lịch sử chat khi tìm tài liệu",
        "description": "auto = chỉ ghép câu trước khi là câu hỏi nối tiếp ('này', 'đó', 'câu ngắn').",
        "cache_impact": "retrieval",
    },
    "chat_max_tokens": {
        "type": "int",
        "group": "answering",
        "min": 64,
        "max": 1024,
        "step": 32,
        "label": "Token tối đa trả lời Chat tự do",
        "description": "Độ dài tối đa của câu trả lời văn bản trong Web Chat.",
        "cache_impact": "answer",
    },
    "explain_max_tokens": {
        "type": "int",
        "group": "answering",
        "min": 32,
        "max": 384,
        "step": 16,
        "label": "Token tối đa phần Giải thích",
        "description": "Độ dài tối đa của mục Giải thích ngắn dưới đáp án.",
        "cache_impact": "answer",
    },
    # Vision / OCR
    "figure_match_enabled": {
        "type": "bool",
        "group": "vision",
        "label": "So khớp sơ đồ gốc giáo trình",
        "description": "Ghim chunk mô tả hình tương ứng nếu có index/figures.",
        "cache_impact": "retrieval",
    },
    "vlm_enabled": {
        "type": "bool",
        "group": "vision",
        "label": "Bật VLM đọc sơ đồ/dạng sóng",
        "description": "Dùng model thị giác cho ảnh khó đọc hoặc có yếu tố hình học.",
        "cache_impact": "retrieval",
    },
    "ocr_min_conf": {
        "type": "float",
        "group": "vision",
        "min": 0.0,
        "max": 90.0,
        "step": 5.0,
        "label": "Ngưỡng tin cậy OCR từ (%)",
        "description": "Lọc bớt nhiễu ký tự OCR có độ tin cậy thấp.",
        "cache_impact": "retrieval",
    },
    "glossary_fuzzy_thr": {
        "type": "int",
        "group": "vision",
        "min": 60,
        "max": 100,
        "step": 2,
        "label": "Ngưỡng sửa chính tả thuật ngữ OCR",
        "description": "Mức giống tối thiểu để sửa từ OCR theo từ điển giáo trình.",
        "cache_impact": "retrieval",
    },
    # Cache & Prewarm
    "cache_size": {
        "type": "int",
        "group": "cache",
        "min": 32,
        "max": 4096,
        "step": 32,
        "label": "Số mục tối đa mỗi tầng RAM Cache",
        "description": "Áp dụng cho tầng Embed, Retrieval và Answer trong bộ nhớ.",
        "cache_impact": "none",
    },
    "cache_persist": {
        "type": "bool",
        "group": "cache",
        "label": "Lưu cache bền vững ra đĩa (SQLite)",
        "description": "Khởi động lại server vẫn giữ nguyên cache đã tính trước đó.",
        "cache_impact": "none",
    },
    "prewarm_on_startup": {
        "type": "bool",
        "group": "cache",
        "label": "Tự làm ấm cache lúc khởi động",
        "description": "Chạy nền tập câu hỏi mồi ngay sau khi server sẵn sàng.",
        "cache_impact": "none",
    },
    "prewarm_on_settings_change": {
        "type": "bool",
        "group": "cache",
        "label": "Tự làm ấm cache khi đổi cấu hình",
        "description": "Khi đổi setting, tự pre-warm nền sang ngăn cache mới.",
        "cache_impact": "none",
    },
    "prewarm_dataset": {
        "type": "str",
        "group": "cache",
        "allow_empty": True,
        "label": "Tập câu hỏi mồi Pre-warm",
        "description": "Đường dẫn file JSONL dùng để làm ấm cache (vd: eval/ask_docx.jsonl).",
        "cache_impact": "none",
    },
    "prewarm_max_items": {
        "type": "int",
        "group": "cache",
        "min": 0,
        "max": 50,
        "step": 1,
        "label": "Số câu tối đa mỗi lần Pre-warm",
        "description": "Giới hạn số câu hỏi chạy nền để không chiếm GPU lâu.",
        "cache_impact": "none",
    },
}

SETTINGS_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "label": "Nhanh (Speed)",
        "description": "Ưu tiên phản hồi nhanh (~1s/câu), tắt rerank, think_verify và sinh giải thích phụ.",
        "values": {
            "use_bm25": True,
            "use_dense": True,
            "rerank_enabled": False,
            "use_doc2query": True,
            "rerank_with_options": True,
            "expand_adjacent_mode": "never",
            "rerank_top_n": 10,
            "context_top_k": 3,
            "context_top_k_multi": 4,
            "max_single_option_queries": 0,
            "single_low_conf_margin": 0.0,
            "single_permutation_check": False,
            "think_verify": False,
            "calc_max_retries": 1,
            "think_max_tokens": 256,
            "chat_explain": False,
            "chat_history_in_retrieval": "auto",
            "chat_max_tokens": 220,
            "explain_max_tokens": 96,
        },
    },
    "balanced": {
        "label": "Cân bằng (Balanced)",
        "description": "Kết hợp Hybrid + Rerank gọn (Top-12) + kiểm tra phân vân vừa phải.",
        "values": {
            "use_bm25": True,
            "use_dense": True,
            "rerank_enabled": True,
            "use_doc2query": True,
            "rerank_with_options": True,
            "expand_adjacent_mode": "auto",
            "rerank_top_n": 12,
            "context_top_k": 4,
            "context_top_k_multi": 5,
            "max_single_option_queries": 2,
            "single_low_conf_margin": 0.20,
            "single_permutation_check": False,
            "think_verify": True,
            "calc_max_retries": 2,
            "think_max_tokens": 320,
            "chat_explain": True,
            "chat_history_in_retrieval": "auto",
            "chat_max_tokens": 280,
            "explain_max_tokens": 112,
        },
    },
    "accurate": {
        "label": "Chính xác tối đa (Competition)",
        "description": "Full Hybrid + Rerank Top-20 + mở rộng đoạn kề + đảo đáp án + Think Verify.",
        "values": {
            "use_bm25": True,
            "use_dense": True,
            "rerank_enabled": True,
            "use_doc2query": True,
            "rerank_with_options": True,
            "expand_adjacent_mode": "always",
            "rerank_top_n": 20,
            "context_top_k": 5,
            "context_top_k_multi": 6,
            "max_single_option_queries": 4,
            "single_low_conf_margin": 0.35,
            "single_permutation_check": True,
            "think_verify": True,
            "calc_max_retries": 2,
            "think_max_tokens": 512,
            "chat_explain": True,
            "chat_history_in_retrieval": "auto",
            "chat_max_tokens": 384,
            "explain_max_tokens": 140,
        },
    },
}
