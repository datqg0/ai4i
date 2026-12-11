"""Evaluation harness for accuracy (overall, by type, by chapter), retrieval hit@k, p50/p95 latency, CER, and ablations."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(ref: str, hyp: str) -> float:
    ref_n = " ".join((ref or "").split())
    hyp_n = " ".join((hyp or "").split())
    if not ref_n:
        return 0.0 if not hyp_n else 1.0
    return _levenshtein(ref_n, hyp_n) / float(len(ref_n))


def _normalize_ans(ans: Any) -> List[str]:
    if isinstance(ans, list):
        return sorted(str(x).strip().upper() for x in ans if str(x).strip())
    if ans is None:
        return []
    return [str(ans).strip().upper()]


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def _call_http(url: str, payload: Dict[str, Any], timeout_s: float = 95.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/answer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_evaluation(
    dataset_path: Path,
    direct: bool = True,
    url: str = "http://localhost:8000",
    use_rerank: Optional[bool] = None,
    use_bm25: bool = True,
    use_dense: bool = True,
    use_doc2query: bool = True,
    pipeline: Any = None,
    predictions_path: Path | None = None,
) -> Dict[str, Any]:
    items = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if direct:
        from src.server import AnswerRequest, app

        if pipeline is None:
            pipeline = app.state.pipeline
            if not pipeline.ready:
                pipeline.warm_up()

    correct_total = 0
    hit_count = 0
    hit_eligible = 0
    latencies: List[float] = []
    by_type: Dict[str, List[bool]] = defaultdict(list)
    by_type_lat: Dict[str, List[float]] = defaultdict(list)
    by_chapter: Dict[str, List[bool]] = defaultdict(list)
    by_image_case: Dict[str, List[bool]] = defaultdict(list)
    cers: List[float] = []
    predictions: list[dict[str, Any]] = []

    for item in items:
        images = item.get("images")
        req_payload = {
            "question": item["question"],
            "options": item.get("options"),
            "type": item.get("type"),
            "images": images,
        }
        if direct:
            resp = pipeline.answer(
                AnswerRequest(**req_payload),
                use_rerank=use_rerank,
                use_bm25=use_bm25,
                use_dense=use_dense,
                use_doc2query=use_doc2query,
                use_cache=False,
            )
        else:
            resp = _call_http(url, req_payload)

        pred = _normalize_ans(resp.get("answer"))
        gold = _normalize_ans(item.get("answer"))
        is_ok = pred == gold
        correct_total += int(is_ok)

        qtype = str(item.get("type") or resp.get("type") or "single")
        chapter = str(item.get("chapter") or "Unknown")
        lat = float(resp.get("latency_ms", 0))
        latencies.append(lat)
        by_type[qtype].append(is_ok)
        by_type_lat[qtype].append(lat)
        by_chapter[chapter].append(is_ok)
        image_case = item.get("image_case")
        if images and image_case:
            by_image_case[image_case].append(is_ok)

        sources = resp.get("sources", [])
        gold_chunks = set(item.get("source_chunk_ids") or [])
        source_hit = None
        if gold_chunks:
            source_hit = any(source.get("chunk_id") in gold_chunks for source in sources)
        elif item.get("page") is not None:
            source_hit = any(source.get("page") == item["page"] for source in sources)
        if source_hit is not None:
            hit_eligible += 1
            hit_count += int(source_hit)

        ocr_cer = None
        if item.get("ground_truth_ocr_text") and images and direct:
            ocr_texts = []
            for im in images:
                b = pipeline.ocr.decode_image_payload(im)
                if b:
                    ocr_texts.append(pipeline.ocr.ocr_bytes(b).text)
            ocr_cer = compute_cer(item["ground_truth_ocr_text"], " ".join(ocr_texts))
            cers.append(ocr_cer)

        if predictions_path is not None:
            prediction = {
                "id": item.get("id"), "type": qtype, "answer": resp.get("answer"),
                "expected": item.get("answer"), "correct": is_ok, "source_hit": source_hit,
                "sources": sources, "latency_ms": lat,
            }
            if images:
                prediction["ocr_low_conf"] = bool(resp.get("low_conf"))
                if image_case:
                    prediction["image_case"] = image_case
                if ocr_cer is not None:
                    prediction["ocr_cer"] = round(ocr_cer, 4)
            predictions.append(prediction)

    n = len(items) or 1
    summary: Dict[str, Any] = {
        "total": len(items),
        "accuracy": round(correct_total / n, 4),
        "hit_at_k": round(hit_count / hit_eligible, 4) if hit_eligible else None,
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 95), 1) if latencies else 0.0,
        "by_type": {
            t: {
                "count": len(res),
                "accuracy": round(sum(res) / len(res), 4),
                "p95_ms": round(_percentile(by_type_lat[t], 95), 1),
            }
            for t, res in sorted(by_type.items())
        },
        "by_chapter": {
            ch: {"count": len(res), "accuracy": round(sum(res) / len(res), 4)}
            for ch, res in sorted(by_chapter.items())
        },
    }
    if cers:
        summary["mean_ocr_cer"] = round(sum(cers) / len(cers), 4)
    if by_image_case:
        summary["by_image_case"] = {
            case: {"count": len(results), "accuracy": round(sum(results) / len(results), 4)}
            for case, results in sorted(by_image_case.items())
        }
    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
            for prediction in predictions:
                stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI4Industry evaluation")
    parser.add_argument("--dataset", default="eval/sample_dev.jsonl")
    parser.add_argument("--direct", action="store_true", help="Run in-process instead of HTTP")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-doc2query", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--dense-only", action="store_true")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()

    res = run_evaluation(
        Path(args.dataset),
        direct=args.direct,
        url=args.url,
        use_rerank=False if args.no_rerank else None,
        use_bm25=not args.dense_only,
        use_dense=not args.bm25_only,
        use_doc2query=not args.no_doc2query,
        predictions_path=args.predictions,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
