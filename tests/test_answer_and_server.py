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
