"""Download inference-time model weights locally into models/ and verify < 7B parameter budget."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from src.config import Settings


DEFAULT_MODELS = {
    "llm": "Qwen/Qwen3-4B",
    "embed": "BAAI/bge-m3",
    "rerank": "BAAI/bge-reranker-v2-m3",
    "vlm": "Qwen/Qwen3-VL-2B-Instruct",
}

KNOWN_VLM_PARAMS_B = {
    "Qwen/Qwen3-VL-2B-Instruct": 2.13,
    "Qwen/Qwen2-VL-2B-Instruct": 2.21,
    "HuggingFaceTB/SmolVLM-500M-Instruct": 0.50,
}


def download_all(
    out_dir: Path,
    llm_id: str,
    embed_id: str,
    rerank_id: str | None,
    vlm_id: str | None = None,
) -> None:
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
        snapshot_download(repo_id=repo_id, local_dir=str(target))
    print("All model snapshots downloaded for offline packaging.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download model weights for offline container build")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--llm", default=DEFAULT_MODELS["llm"])
    parser.add_argument("--embed", default=DEFAULT_MODELS["embed"])
    parser.add_argument("--rerank", default=DEFAULT_MODELS["rerank"])
    parser.add_argument("--with-vlm", action="store_true", help="Also download lightweight VLM (< 7B total)")
    parser.add_argument("--vlm", default=DEFAULT_MODELS["vlm"])
    args = parser.parse_args()

    vlm_params_b = KNOWN_VLM_PARAMS_B.get(args.vlm, 0.50)
    rerank_enabled = (not args.with_vlm) or (vlm_params_b <= 1.0)
    settings = Settings(
        vlm_enabled=args.with_vlm,
        vlm_name=args.vlm,
        vlm_params_b=vlm_params_b,
        rerank_enabled=rerank_enabled,
    )
    if settings.total_params_b() >= 7.0:
        raise ValueError(f"Configured model total {settings.total_params_b()}B >= 7.0B limit.")

    download_all(
        Path(args.out_dir),
        args.llm,
        args.embed,
        args.rerank if rerank_enabled else None,
        vlm_id=args.vlm if args.with_vlm else None,
    )


if __name__ == "__main__":
    main()
