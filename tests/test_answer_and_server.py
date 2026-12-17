import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.config import Settings
from src.server import RAGPipeline, create_app


def _build_test_pipeline() -> RAGPipeline:
    settings = Settings(backend="mock", embed_backend="none", rerank_enabled=False)
    pipe = RAGPipeline(settings)
    pipe.retriever.load_from_chunks(
        [
            {
                "chunk_id": "c-0312",
                "type": "text",
                "chapter": "Chương 2",
                "section": "Ethernet",
                "page_start": 87,
                "page_end": 87,
                "text": "Chuẩn 10BASE-T sử dụng cấu trúc mạng hình sao và cáp xoắn cặp.",
                "doc2query": [],
            },
            {
                "chunk_id": "c-0410",
                "type": "text",
                "chapter": "Chương 3",
                "section": "PROFIBUS-DP",
                "page_start": 142,
                "page_end": 142,
                "text": "PROFIBUS-DP sử dụng lớp vật lý RS-485, tốc độ tối đa 12 Mbit/s, cơ chế Master-Slave.",
                "doc2query": [],
            },
            {
                "chunk_id": "c-0500",
                "type": "text",
                "chapter": "Chương 3",
                "section": "CAN",
                "page_start": 160,
                "page_end": 160,
                "text": "Mạng CAN sử dụng phương pháp truy nhập đường truyền CSMA/CA phân xử theo mức ưu tiên.",
                "doc2query": [],
            },
        ]
    )
    return pipe


def test_health_info_and_answer_endpoints():
    pipe = _build_test_pipeline()
    app = create_app(pipe)

    # Before warm_up -> 503
    client_raw = TestClient(app)
    r_not_ready = client_raw.get("/health")
    assert r_not_ready.status_code == 503

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        info = client.get("/info").json()
        assert info["compliant"] is True
        assert info["total_params_b"] < 7.0
        assert info["chunks_indexed"] == 3

        # Single choice
        r1 = client.post(
            "/answer",
            json={
                "question": "Chuẩn mạng nào sau đây sử dụng cấu trúc mạng hình sao và cáp xoắn cặp?",
                "options": {"A": "10BASE-T", "B": "10BASE2", "C": "10BASE5", "D": "Token Ring"},
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["answer"] == ["A"]
        assert d1["type"] == "single"
        assert d1["sources"][0]["page"] == 87

        # Multi choice
        r2 = client.post(
            "/answer",
            json={
                "question": "Chọn tất cả các phát biểu đúng về PROFIBUS-DP:",
                "options": {
                    "A": "Sử dụng lớp vật lý RS-485",
                    "B": "Tốc độ tối đa 12 Mbit/s",
                    "C": "Không hỗ trợ Master-Slave",
                },
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["type"] == "multi"
        assert "A" in d2["answer"] and "B" in d2["answer"]
        assert "C" not in d2["answer"]

        # True/False
        r3 = client.post(
            "/answer",
            json={"question": "Đánh giá đúng hay sai: Mạng CAN sử dụng phương pháp truy nhập CSMA/CA."},
        )
        assert r3.status_code == 200
        assert r3.json()["type"] == "tf"
        assert r3.json()["answer"] == ["Đúng"]

        # Bad image payload should not crash server
        r4 = client.post(
            "/answer",
            json={
                "question": "Chuẩn nào dùng cáp xoắn cặp?",
                "options": {"A": "10BASE-T", "B": "10BASE2"},
                "images": [{"role": "question", "base64": "invalid-b64-!@#"}],
            },
        )
        assert r4.status_code == 200
        assert r4.json()["low_conf"] is True


def test_web_chat_uses_quiz_solver_and_retrieved_text(monkeypatch):
    pipe = _build_test_pipeline()
    monkeypatch.setattr(
        pipe, "_explain_answer",
        lambda question, chosen, contexts, deadline: "10BASE-T dùng cáp xoắn cặp [Trang 87].",
    )

    def grounded_reply(prompt, max_tokens):
        assert "Cáp" in prompt or "cáp" in prompt
        assert "[Trang 87]" in prompt
        assert "Tìm hiểu về chuẩn 10BASE-T" in prompt
        return "Dùng cáp xoắn cặp [Trang 87]."

    monkeypatch.setattr(pipe.llm, "generate_text", grounded_reply)
    with TestClient(create_app(pipe)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/ui/de-mau.png").headers["content-type"] == "image/png"

        quiz = client.post("/chat", json={
            "question": "Chuẩn nào dùng cáp xoắn cặp?",
            "options": {"A": "10BASE-T", "B": "10BASE2"},
        })
        assert quiz.json()["text"] == "**Đáp án gợi ý**\n\nA. 10BASE-T"
        assert quiz.json()["explanation"] == "10BASE-T dùng cáp xoắn cặp [Trang 87]."

        follow_up = client.post("/chat", json={
            "question": "Chuẩn này sử dụng loại cáp nào?",
            "history": [{"role": "user", "text": "Tìm hiểu về chuẩn 10BASE-T"}],
        })
        assert follow_up.status_code == 200
        assert follow_up.json()["text"] == "Dùng cáp xoắn cặp [Trang 87]."
        assert follow_up.json()["sources"][0]["page"] == 87


def test_web_chat_separates_explanation_from_image_answer(monkeypatch):
    pipe = _build_test_pipeline()
    monkeypatch.setattr(
        pipe, "_process_images",
        lambda req: ("Chuẩn 10BASE-T dùng cáp xoắn cặp hay cáp đồng trục?", {}, [], False),
    )

    def image_reply(prompt, max_tokens):
        assert "Viết đáp án trước" in prompt
        return "A. Cáp xoắn cặp\n\n**Giải thích:** 10BASE-T dùng cáp xoắn cặp [Trang 87]."

    monkeypatch.setattr(pipe.llm, "generate_text", image_reply)
    with TestClient(create_app(pipe)) as client:
        response = client.post("/chat", json={
            "question": "Trả lời",
            "images": [{"base64": "YXNk"}],
        })
        assert response.status_code == 200
        assert response.json()["text"] == "A. Cáp xoắn cặp"
        assert response.json()["explanation"] == "10BASE-T dùng cáp xoắn cặp [Trang 87]."


def test_process_images_uses_vlm_description_for_diagram_retrieval(monkeypatch):
    pipe = _build_test_pipeline()
    pipe.vlm.enabled = True
    monkeypatch.setattr(pipe.ocr, "decode_image_payload", lambda item: b"fake-img-bytes")
    from src.ocr import OCRResult

    monkeypatch.setattr(
        pipe.ocr,
        "ocr_bytes",
        lambda b: OCRResult(text="", avg_conf=0.0, low_conf=True, kind="diagram", labels=[]),
    )
    monkeypatch.setattr(
        pipe.vlm,
        "describe_diagram",
        lambda b, question="": "Sơ đồ hình sao 10BASE-T dùng cáp xoắn cặp nối vào hub trung tâm",
    )
    req = type("Req", (), {"question": "Sơ đồ gì?", "options": None, "images": [type("Img", (), {"model_dump": lambda self: {"base64": "YQ=="}, "role": "question", "label": None})()]})()
    q, _, labels, low_conf = pipe._process_images(req)
    assert "[Mô tả sơ đồ]:" in q
    assert "10BASE-T" in labels
    assert low_conf is True


def test_process_images_skips_vlm_for_readable_options_and_triggers_for_visual_text(monkeypatch):
    pipe = _build_test_pipeline()
    pipe.vlm.enabled = True
    vlm_calls = []
    monkeypatch.setattr(pipe.ocr, "decode_image_payload", lambda item: b"fake-img")
    from src.ocr import OCRResult

    def fake_vlm(b, question=""):
        vlm_calls.append(question)
        return "Mô tả hình bus"

    monkeypatch.setattr(pipe.vlm, "describe_diagram", fake_vlm)

    # Option with OCR text should NOT call VLM
    monkeypatch.setattr(pipe.ocr, "ocr_bytes", lambda b: OCRResult(text="10BASE-T", avg_conf=40.0, low_conf=True, kind="text", labels=[]))
    opt_img = type("Img", (), {"model_dump": lambda self: {"base64": "YQ=="}, "role": "option", "label": "A"})()
    _, opts, _, _ = pipe._process_images(type("Req", (), {"question": "Chuẩn nào?", "options": {}, "images": [opt_img]})())
    assert opts["A"] == "10BASE-T"
    assert vlm_calls == []

    # Question diagram classified as text by OCR should still trigger VLM when visual keyword matches
    monkeypatch.setattr(pipe.ocr, "ocr_bytes", lambda b: OCRResult(text="Repeater Tầng 1", avg_conf=85.0, low_conf=False, kind="text", labels=["Repeater"]))
    q_img = type("Img", (), {"model_dump": lambda self: {"base64": "YQ=="}, "role": "question", "label": None})()
    q_out, _, labels, _ = pipe._process_images(type("Req", (), {"question": "Đọc khối trong hình vẽ trên", "options": None, "images": [q_img]})())
    assert "[Mô tả sơ đồ]: Mô tả hình bus" in q_out
    assert "Repeater" in labels
    assert len(vlm_calls) == 1


def test_chat_strips_think_tags_dedupes_sources_and_rejects_empty(monkeypatch):
    pipe = _build_test_pipeline()
    dup_chunk = dict(pipe.retriever.chunks[0])
    monkeypatch.setattr(pipe.retriever, "retrieve", lambda *args, **kwargs: [dup_chunk, dict(dup_chunk)])
    monkeypatch.setattr(pipe.llm, "generate_text", lambda prompt, max_tokens=320: "<think>nháp</think>10BASE-T dùng cáp xoắn cặp [Trang 87].")

    with TestClient(create_app(pipe)) as client:
        r_empty = client.post("/chat", json={"question": "   "})
        assert r_empty.status_code == 422

        r_ok = client.post("/chat", json={"question": "10BASE-T dùng cáp gì?"})
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["text"] == "10BASE-T dùng cáp xoắn cặp [Trang 87]."
        assert len(body["sources"]) == 1


def test_web_chat_skip_explanation_avoids_explain_call(monkeypatch):
    pipe = _build_test_pipeline()
    called = []
    monkeypatch.setattr(pipe, "_explain_answer", lambda *args, **kwargs: called.append(True) or "Giải thích")
    with TestClient(create_app(pipe)) as client:
        html = client.get("/").text
        assert 'id="skip-explain"' in html
        res = client.post("/chat", json={
            "question": "Chuẩn nào dùng cáp xoắn cặp?",
            "options": {"A": "10BASE-T", "B": "10BASE2"},
            "explain": False,
        })
        assert res.status_code == 200
        assert res.json()["text"] == "**Đáp án gợi ý**\n\nA. 10BASE-T"
        assert res.json()["explanation"] is None
        assert called == []


def test_web_chat_thinking_toggles_with_explain_flag(monkeypatch):
    pipe = _build_test_pipeline()
    pipe.llm.mode = "llamacpp"
    seen_thinking = []

    def fake_format_chat(user_prompt, enable_thinking=None):
        seen_thinking.append(enable_thinking)
        return user_prompt

    monkeypatch.setattr(pipe.llm, "format_chat", fake_format_chat)
    monkeypatch.setattr(pipe.llm, "score_choices_batch", lambda prompts, choices: [{"A": 0.9, "B": 0.1}])
    monkeypatch.setattr(pipe.llm, "generate_text", lambda prompt, max_tokens=560: "<think>Suy luận.</think>Kết luận từ [Trang 87].")

    with TestClient(create_app(pipe)) as client:
        seen_thinking.clear()
        r_deep = client.post("/chat", json={"question": "Tại sao cần cáp xoắn cặp?", "explain": True})
        assert r_deep.status_code == 200
        assert r_deep.json()["text"] == "Kết luận từ [Trang 87]."

        r_fast = client.post("/chat", json={"question": "Tại sao cần cáp xoắn cặp?", "explain": False})
        assert r_fast.status_code == 200
        assert seen_thinking == [True, False]


def test_cli_infer_smoke(tmp_path: Path):
    q_file = tmp_path / "q.jsonl"
    a_file = tmp_path / "a.jsonl"
    q_file.write_text(
        json.dumps(
            {
                "id": "t1",
                "question": "Chuẩn mạng nào dùng cáp xoắn cặp?",
                "options": {"A": "10BASE-T", "B": "10BASE2"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update({"AI4I_BACKEND": "mock", "AI4I_EMBED_BACKEND": "none", "AI4I_RERANK_ENABLED": "0"})
    proc = subprocess.run(
        [sys.executable, "-m", "src.infer", "--input", str(q_file), "--output", str(a_file)],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = a_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    out = json.loads(lines[0])
    assert out["id"] == "t1"
    assert out["answer"] in (["A"], ["B"])


def test_answer_cache_normalizes_whitespace():
    pipe = _build_test_pipeline()
    with TestClient(create_app(pipe)) as client:
        r1 = client.post(
            "/answer",
            json={
                "question": "Chuẩn mạng nào dùng cáp xoắn cặp?",
                "options": {"A": "10BASE-T", "B": "10BASE2"},
            },
        )
        r2 = client.post(
            "/answer",
            json={
                "question": "  Chuẩn mạng nào   dùng cáp xoắn cặp? \n",
                "options": {"a": " 10BASE-T ", "b": "10BASE2"},
            },
        )
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["answer"] == r2.json()["answer"]
        assert len(pipe._cache) == 1
