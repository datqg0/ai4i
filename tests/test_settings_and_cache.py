from pathlib import Path

from fastapi.testclient import TestClient

from src.config import Settings
from src.server import AnswerRequest, RAGPipeline, _should_use_chat_history, create_app


def _sample_chunks():
    return [
        {
            "chunk_id": "c-10base-t",
            "type": "text",
            "chapter": "Chương 3",
            "section": "Ethernet",
            "page_start": 87,
            "page_end": 87,
            "text": "Chuẩn 10BASE-T sử dụng cấu trúc mạng hình sao và cáp xoắn cặp UTP.",
            "doc2query": [],
        },
        {
            "chunk_id": "c-profibus",
            "type": "text",
            "chapter": "Chương 4",
            "section": "PROFIBUS-DP",
            "page_start": 142,
            "page_end": 142,
            "text": "PROFIBUS-DP sử dụng lớp vật lý RS-485, tốc độ tối đa 12 Mbit/s.",
            "doc2query": [],
        },
        {
            "chunk_id": "c-can",
            "type": "text",
            "chapter": "Chương 4",
            "section": "CAN",
            "page_start": 161,
            "page_end": 161,
            "text": "CAN dùng cơ chế CSMA/CA phân xử theo mức ưu tiên.",
            "doc2query": [],
        },
    ]


def _make_pipe(state_dir: Path | None = None, **kwargs) -> RAGPipeline:
    settings = Settings(
        backend="mock",
        embed_backend="none",
        rerank_enabled=False,
        state_dir=state_dir,
        **kwargs,
    )
    pipe = RAGPipeline(settings)
    pipe.retriever.load_from_chunks(_sample_chunks())
    return pipe


def test_tiered_cache_reuses_retrieval_and_switches_answer_namespace():
    pipe = _make_pipe()
    ret_calls = 0
    orig_retrieve = pipe.retriever.retrieve

    def counted_retrieve(*args, **kwargs):
        nonlocal ret_calls
        ret_calls += 1
        return orig_retrieve(*args, **kwargs)

    pipe.retriever.retrieve = counted_retrieve
    req = AnswerRequest(
        question="Chuẩn nào dùng cáp xoắn cặp?",
        options={"A": "10BASE-T", "B": "10BASE2"},
    )

    try:
        r1 = pipe.answer(req)
        assert r1["answer"] == ["A"]
        assert ret_calls == 1

        # Same settings -> full answer cache HIT (0 retrieval calls)
        r2 = pipe.answer(req)
        assert r2["answer"] == ["A"]
        assert ret_calls == 1

        # Change answering-only setting -> retrieval cache REUSED, answer cache switched
        upd1 = pipe.update_settings({"think_verify": False, "chat_explain": False})
        assert upd1["cache_transition"]["retrieval_reused"] is True
        assert upd1["cache_transition"]["answer_switched"] is True
        r3 = pipe.answer(req)
        assert r3["answer"] == ["A"]
        assert ret_calls == 1

        # Change retrieval setting -> retrieval cache misses once under new fingerprint
        upd2 = pipe.update_settings({"context_top_k": 2})
        assert upd2["cache_transition"]["retrieval_reused"] is False
        pipe.answer(req)
        assert ret_calls == 2

        # Switch back to previous setting -> cached answer still preserved (0 new calls)
        pipe.update_settings({"context_top_k": 3})
        pipe.answer(req)
        assert ret_calls == 2
    finally:
        pipe.cache.close()


def test_sqlite_persistence_survives_restart(tmp_path: Path):
    state_dir = tmp_path / "state"
    pipe1 = _make_pipe(state_dir=state_dir)
    try:
        pipe1.update_settings({"context_top_k": 2, "chat_explain": False})
        req = AnswerRequest(
            question="PROFIBUS-DP tốc độ tối đa bao nhiêu?",
            options={"A": "12 Mbit/s", "B": "1 Mbit/s"},
        )
        res1 = pipe1.answer(req)
        assert res1["answer"] == ["A"]
    finally:
        pipe1.cache.close()

    # Restart a fresh pipeline pointing to the same state_dir
    pipe2 = _make_pipe(state_dir=state_dir)
    try:
        pipe2.warm_up()
        assert pipe2.settings.context_top_k == 2
        assert pipe2.settings.chat_explain is False

        ret_calls = 0
        pipe2.retriever.retrieve = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should hit persisted cache"))
        res2 = pipe2.answer(
            AnswerRequest(
                question="PROFIBUS-DP tốc độ tối đa bao nhiêu?",
                options={"A": "12 Mbit/s", "B": "1 Mbit/s"},
            )
        )
        assert res2["answer"] == ["A"]
        assert ret_calls == 0
    finally:
        pipe2.cache.close()


def test_settings_and_cache_endpoints(tmp_path: Path):
    pipe = _make_pipe(state_dir=tmp_path / "api_state")
    app = create_app(pipe)
    try:
        with TestClient(app) as client:
            r_page = client.get("/settings")
            assert r_page.status_code == 200
            assert "Cài đặt hệ thống" in r_page.text

            r_get = client.get("/api/settings")
            assert r_get.status_code == 200
            body = r_get.json()
            assert "presets" in body and "fast" in body["presets"]
            assert "schema" in body and "runtime" in body

            # Apply preset + override
            r_put = client.put("/api/settings", json={"preset": "fast", "values": {"context_top_k": 2}})
            assert r_put.status_code == 200
            assert r_put.json()["runtime"]["rerank_enabled"] is False
            assert r_put.json()["runtime"]["context_top_k"] == 2

            # Validation error
            r_bad = client.put("/api/settings", json={"values": {"context_top_k": 999}})
            assert r_bad.status_code == 422

            # Blocking prewarm populates answer cache
            r_pre = client.post("/api/cache/prewarm", json={"max_items": 3, "blocking": True})
            assert r_pre.status_code == 200
            pre_data = r_pre.json()
            assert pre_data["prewarm"]["total"] == 3
            assert pre_data["prewarm"]["completed"] == 3

            r_stats = client.get("/api/cache/stats").json()
            assert r_stats["cache"]["layers"]["answer"]["ram_active"] >= 1

            # Clear current vs all
            r_clr = client.post("/api/cache/clear", json={"scope": "current"})
            assert r_clr.status_code == 200
            assert r_clr.json()["cache"]["layers"]["answer"]["ram_active"] == 0

            # Reset to defaults
            r_rst = client.post("/api/settings/reset")
            assert r_rst.status_code == 200
            assert r_rst.json()["runtime"]["context_top_k"] == 3

            # Readonly enforcement
            pipe.settings.settings_readonly = True
            assert client.put("/api/settings", json={"values": {"context_top_k": 2}}).status_code == 403
            assert client.post("/api/settings/reset").status_code == 403
    finally:
        pipe.cache.close()


def test_smart_chat_history_retrieval():
    assert _should_use_chat_history("Chuẩn này sử dụng loại cáp nào?", "auto") is True
    assert _should_use_chat_history("RS-485 có tốc độ truyền tối đa là bao nhiêu và dùng cáp gì?", "auto") is False
    assert _should_use_chat_history("RS-485 có tốc độ truyền tối đa là bao nhiêu và dùng cáp gì?", "always") is True
    assert _should_use_chat_history("Chuẩn này sử dụng loại cáp nào?", "never") is False
