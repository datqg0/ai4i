import json
from pathlib import Path

from PIL import Image

from eval.run_eval import run_evaluation

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "eval" / "image_dev.jsonl"


def test_image_eval_dataset(monkeypatch, tmp_path):
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]
    assert len({case["id"] for case in cases}) == len(cases)
    assert {case["type"] for case in cases} == {"single", "multi", "tf", "calc"}
    assert {case["image_case"] for case in cases} == {
        "diagram", "question_clean", "question_noisy", "options",
    }

    for case in cases:
        images = case["images"]
        assert images and case["source_chunk_ids"] and case["explanation"]
        choices = set(case.get("options", {}))
        for item in images:
            with Image.open(ROOT / item["path"]) as image:
                image.verify()
            if item["role"] == "option":
                choices.add(item["label"])
        assert set(case["answer"]) <= (choices or {"Đúng", "Sai"})

    pending = iter(cases)

    def answer_request(_url, request):
        case = next(pending)
        assert request["images"] == case["images"]
        assert request["question"] == case["question"]
        assert "answer" not in request and "ground_truth_ocr_text" not in request
        return {"answer": case["answer"], "type": request["type"], "low_conf": False}

    monkeypatch.setattr("eval.run_eval._call_http", answer_request)
    output = tmp_path / "predictions.jsonl"
    result = run_evaluation(DATASET, direct=False, predictions_path=output)
    assert result["total"] == len(cases)
    assert sum(group["count"] for group in result["by_image_case"].values()) == len(cases)
    predictions = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["image_case"] for row in predictions] == [case["image_case"] for case in cases]
