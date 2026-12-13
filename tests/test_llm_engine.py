from pathlib import Path
import pytest

from src.config import Settings
from src.llm_engine import LLMEngine, _softmax_dict


def test_mock_backend_ignores_lora_path_env(tmp_path: Path):
    fake_lora = tmp_path / "dummy.gguf"
    fake_lora.write_bytes(b"GGUF")
    engine = LLMEngine(Settings(backend="mock", lora_path=fake_lora))
    assert engine.mode == "mock"


def test_lora_path_validation_errors(tmp_path: Path):
    bad_ext = tmp_path / "adapter.bin"
    bad_ext.write_bytes(b"123")
    with pytest.raises(ValueError, match="llama.cpp"):
        LLMEngine(Settings(backend="vllm", lora_path=bad_ext))
    with pytest.raises(ValueError, match="LoRA GGUF"):
        LLMEngine(Settings(backend="llamacpp", lora_path=bad_ext))


def test_format_chat_qwen3_thinking_toggle():
    engine = LLMEngine(Settings(backend="mock"))
    engine.mode = "llamacpp"
    engine._llama = type("StubLlama", (), {"metadata": {"general.architecture": "qwen3"}})()

    no_think = engine.format_chat("Xin chào", enable_thinking=False)
    assert no_think.startswith("<|im_start|>user\nXin chào<|im_end|>\n")
    assert "<think>\n\n</think>\n\n" in no_think

    with_think = engine.format_chat("Xin chào", enable_thinking=True)
    assert with_think.endswith("<|im_start|>assistant\n")
    assert "<think>" not in with_think


def test_score_mock_single_and_yn_heuristics():
    single_prompt = (
        "Tài liệu:\n[Trang 10] Chuẩn 10BASE-T sử dụng cáp xoắn cặp và cấu trúc hình sao.\n\n"
        "Câu hỏi: Chuẩn nào dùng cáp xoắn cặp?\n"
        "A) 10BASE-T\n"
        "B) 10BASE5\n"
        "Đáp án:"
    )
    probs = LLMEngine._score_mock(single_prompt, ["A", "B"])
    assert probs["A"] > probs["B"]
    assert pytest.approx(sum(probs.values()), abs=1e-4) == 1.0

    yn_pos = (
        "Tài liệu:\n[Trang 20] PROFIBUS-DP dùng lớp vật lý RS-485.\n\n"
        "Câu hỏi: Kiểm tra\nNhận định: PROFIBUS-DP dùng RS-485\nTrả lời:"
    )
    yn_neg = (
        "Tài liệu:\n[Trang 20] PROFIBUS-DP dùng lớp vật lý RS-485.\n\n"
        "Câu hỏi: Kiểm tra\nNhận định: PROFIBUS-DP không dùng RS-485\nTrả lời:"
    )
    assert LLMEngine._score_mock(yn_pos, ["Y", "N"])["Y"] > 0.5
    assert LLMEngine._score_mock(yn_neg, ["Y", "N"])["Y"] < LLMEngine._score_mock(yn_pos, ["Y", "N"])["Y"]


def test_softmax_dict_stability():
    assert _softmax_dict({}) == {}
    res = _softmax_dict({"A": 1000.0, "B": 999.0, "C": -500.0})
    assert pytest.approx(sum(res.values()), abs=1e-4) == 1.0
    assert res["A"] > res["B"] > res["C"]
