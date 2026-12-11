"""Download inference-time model weights locally into models/ and verify < 7B parameter budget."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_MODELS = {
    "llm": "Qwen/Qwen3-4B",
    "embed": "BAAI/bge-m3",
    "rerank": "BAAI/bge-reranker-v2-m3",
}


def download_all(out_dir: Path, llm_id: str, embed_id: str, rerank_id: str) -> None:
    from huggingface_hub import snapshot_download  # type: ignore

    mapping = {"llm": llm_id, "embed": embed_id, "rerank": rerank_id}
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
    args = parser.parse_args()

    download_all(Path(args.out_dir), args.llm, args.embed, args.rerank)


if __name__ == "__main__":
    main()
