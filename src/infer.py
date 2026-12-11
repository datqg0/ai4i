"""Batch offline CLI inference: python -m src.infer --input q.jsonl --output a.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .server import AnswerRequest, app


def main() -> None:
    parser = argparse.ArgumentParser(description="AI4Industry batch JSONL inference")
    parser.add_argument("--input", required=True, help="Input questions JSONL path")
    parser.add_argument("--output", required=True, help="Output predictions JSONL path")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pipeline = app.state.pipeline
    if not pipeline.ready:
        pipeline.warm_up()

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            req = AnswerRequest(
                question=item["question"],
                options=item.get("options"),
                type=item.get("type"),
                images=item.get("images"),
            )
            res = pipeline.answer(req, use_cache=False)
            if "id" in item:
                res["id"] = item["id"]
            else:
                res["id"] = idx
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
