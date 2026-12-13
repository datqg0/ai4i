"""Download inference-time model weights locally into models/ and verify <= 7,000,000,000 exact params."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

from src.config import Settings
from tools.audit_params import MAX_PARAMS_EXACT, audit_models_dir

PROFILES: Dict[str, Dict[str, object]] = {
    "qwen3-4b": {
        "llm": "Qwen/Qwen3-4B",
        "llm_params_b": 4.022,
        "embed": "BAAI/bge-m3",
        "embed_params_b": 0.568,
        "rerank": "BAAI/bge-reranker-v2-m3",
        "rerank_params_b": 0.568,
        "vlm": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "vlm_params_b": 0.500,
    },
    "qwen3-vl-4b": {
        "llm": "Qwen/Qwen3-VL-4B-Instruct",
        "llm_params_b": 4.400,
        "embed": "BAAI/bge-m3",
        "embed_params_b": 0.568,
        "rerank": "BAAI/bge-reranker-v2-m3",
        "rerank_params_b": 0.568,
        "vlm": None,
        "vlm_params_b": 0.0,
    },
}

DEFAULT_MODELS = {
    "llm": "Qwen/Qwen3-4B",
    "embed": "BAAI/bge-m3",
    "rerank": "BAAI/bge-reranker-v2-m3",
    "vlm": "HuggingFaceTB/SmolVLM-500M-Instruct",
}

KNOWN_VLM_PARAMS_B = {
    "Qwen/Qwen3-VL-2B-Instruct": 2.13,
    "Qwen/Qwen2-VL-2B-Instruct": 2.21,
    "HuggingFaceTB/SmolVLM-500M-Instruct": 0.50,
}

# Models whose actual parameter count exceeds 7,000,000,000 even when colloquially named "7B"
DISALLOWED_OVER_7B = {
    "qwen2.5-7b": "7.61B actual parameters (> 7.00B limit)",
    "deepseek-r1-distill-qwen-7b": "7.61B actual parameters (> 7.00B limit)",
    "mistral-7b": "7.24B actual parameters (> 7.00B limit)",
    "vistral-7b": "7.24B actual parameters (> 7.00B limit)",
    "qwen3-8b": "8.19B actual parameters (> 7.00B limit)",
    "llama-3.1-8b": "8.03B actual parameters (> 7.00B limit)",
}


def validate_model_id_under_7b(repo_id: str) -> None:
    low = (repo_id or "").strip().lower()
    for bad_key, reason in DISALLOWED_OVER_7B.items():
        if bad_key in low:
            raise ValueError(f"Model {repo_id!r} is NOT compliant: {reason}")


def download_all(
    out_dir: Path,
    llm_id: str,
    embed_id: str,
    rerank_id: Optional[str],
    vlm_id: Optional[str] = None,
) -> Dict[str, object]:
    validate_model_id_under_7b(llm_id)
    if vlm_id:
        validate_model_id_under_7b(vlm_id)

    from huggingface_hub import snapshot_download  # type: ignore

    mapping: Dict[str, str] = {"llm": llm_id, "embed": embed_id}
    if rerank_id:
        mapping["rerank"] = rerank_id
    if vlm_id:
        mapping["vlm"] = vlm_id
    for sub, repo_id in mapping.items():
        target = out_dir / sub
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo_id} -> {target} ...")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            ignore_patterns=[
                "onnx/*",
                "*.onnx",
                "*.onnx_data",
                "imgs/*",
                "flax_model*",
                "tf_model*",
                "rust_model*",
                "openvino/*",
                "colbert_linear.pt",
                "sparse_linear.pt",
                "*.h5",
                "*.msgpack",
            ],
        )

    report = audit_models_dir(out_dir, include_tesseract=True)
    if report["total_params_exact"] > MAX_PARAMS_EXACT:
        raise ValueError(
            f"Downloaded weights total {report['total_params_exact']:,} params > {MAX_PARAMS_EXACT:,} limit!"
        )
    (out_dir / "param_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Verified exact total params: {report['total_params_exact']:,} "
        f"({report['total_params_b']:.4f}B <= 7.0000B). Audit saved to {out_dir / 'param_audit.json'}."
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Download model weights for offline container build")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--profile", choices=sorted(PROFILES.keys()), default="qwen3-4b")
    parser.add_argument("--llm", default="")
    parser.add_argument("--embed", default="")
    parser.add_argument("--rerank", default="")
    parser.add_argument("--with-vlm", action="store_true", help="Also download lightweight VLM (< 7B total)")
    parser.add_argument("--vlm", default="")
    args = parser.parse_args()

    prof = PROFILES[args.profile]
    llm_id = args.llm or str(prof["llm"])
    embed_id = args.embed or str(prof["embed"])
    rerank_id = args.rerank or str(prof["rerank"])
    vlm_id = (args.vlm or (str(prof["vlm"]) if prof["vlm"] else "")) if args.with_vlm else ""

    validate_model_id_under_7b(llm_id)
    if vlm_id:
        validate_model_id_under_7b(vlm_id)

    vlm_params_b = KNOWN_VLM_PARAMS_B.get(vlm_id, float(prof["vlm_params_b"] or 0.50)) if vlm_id else 0.0
    rerank_enabled = (not args.with_vlm) or (vlm_params_b <= 1.0)
    settings = Settings(
        llm_name=llm_id,
        llm_params_b=float(prof["llm_params_b"]) if not args.llm else 4.5,
        embed_name=embed_id,
        embed_params_b=float(prof["embed_params_b"]) if not args.embed else 0.6,
        rerank_name=rerank_id,
        rerank_params_b=float(prof["rerank_params_b"]) if not args.rerank else 0.6,
        vlm_enabled=bool(vlm_id),
        vlm_name=vlm_id or DEFAULT_MODELS["vlm"],
        vlm_params_b=vlm_params_b,
        rerank_enabled=rerank_enabled,
    )
    if settings.total_params_b() >= 7.0:
        raise ValueError(f"Configured model total {settings.total_params_b()}B >= 7.0B limit.")

    download_all(
        Path(args.out_dir),
        llm_id,
        embed_id,
        rerank_id if rerank_enabled else None,
        vlm_id=vlm_id or None,
    )


if __name__ == "__main__":
    main()
