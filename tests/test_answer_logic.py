import time
from src.answer import (
    _extract_code_block,
    _extract_letter,
    _extract_letters,
    answer_calc,
    answer_multi,
    answer_single,
    answer_tf,
    context_char_budget,
    format_contexts,
)
from src.config import Settings
from src.llm_engine import LLMEngine


def test_context_budget_and_formatting():
    assert context_char_budget(Settings(max_model_len=2048)) == 3400
    assert context_char_budget(Settings(max_model_len=4096)) == 5500

    ctxs = [
        {"page_start": 10, "text": "Đoạn một " * 20},
        {"page_start": 11, "text": "Đoạn hai " * 20},
    ]
    out = format_contexts(ctxs, max_chars=220)
    assert "[Trang 10]" in out
    assert "[Trang 11]" not in out


def test_answer_single_low_confidence_retry(monkeypatch):
    settings = Settings(backend="mock", single_low_conf_margin=0.4)
    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    calls = iter([
        {"A": 0.51, "B": 0.49},
        {"A": 0.15, "B": 0.85},
    ])
    monkeypatch.setattr(llm, "score_choices_batch", lambda prompts, choices: [next(calls)])

    ans, conf = answer_single(
        llm,
        settings,
        "Câu hỏi?",
        {"A": "Lựa chọn A", "B": "Lựa chọn B"},
        [{"page_start": 1, "text": "Ngữ cảnh hẹp"}],
        expand_ctx_fn=lambda: [{"page_start": 2, "text": "Ngữ cảnh rộng hơn có Lựa chọn B"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["B"]
    assert conf == 0.85


def test_answer_multi_threshold_and_fallback(monkeypatch):
    settings = Settings(backend="mock", multi_threshold=0.6)
    llm = LLMEngine(settings)

    monkeypatch.setattr(
        llm,
        "score_choices_batch",
        lambda prompts, choices: [{"Y": 0.2, "N": 0.8}, {"Y": 0.45, "N": 0.55}, {"Y": 0.1, "N": 0.9}],
    )
    ans, conf = answer_multi(
        llm,
        settings,
        "Chọn các ý đúng:",
        {"A": "Ý A", "B": "Ý B", "C": "Ý C"},
        [{"page_start": 5, "text": "Nội dung"}],
    )
    assert ans == ["B"]
    assert conf == 0.45


def test_answer_multi_joint_verification_and_fallback(monkeypatch):
    settings = Settings(backend="mock", multi_threshold=0.6)
    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    monkeypatch.setattr(
        llm,
        "generate_text",
        lambda prompt, max_tokens=220, temperature=0.0: (
            "A đúng theo đoạn 1.\nB sai vì đoạn 1 không nêu.\nC đúng.\nĐáp án: C, A"
        ),
    )
    ans, conf = answer_multi(
        llm,
        settings,
        "Chọn các ý đúng:",
        {"A": "Ý A", "B": "Ý B", "C": "Ý C", "D": "Ý D"},
        [{"page_start": 5, "text": "Nội dung"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["A", "C"]
    assert conf == 0.86

    # Unparseable joint reply falls back to Y/N scoring
    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=220, temperature=0.0: "Không rõ")
    monkeypatch.setattr(
        llm,
        "score_choices_batch",
        lambda prompts, choices: [{"Y": 0.9, "N": 0.1}, {"Y": 0.2, "N": 0.8}, {"Y": 0.7, "N": 0.3}, {"Y": 0.1, "N": 0.9}],
    )
    ans_fb, _ = answer_multi(
        llm,
        settings,
        "Chọn các ý đúng:",
        {"A": "Ý A", "B": "Ý B", "C": "Ý C", "D": "Ý D"},
        [{"page_start": 5, "text": "Nội dung"}],
        deadline=time.time() + 60.0,
    )
    assert ans_fb == ["A", "C"]


def test_answer_tf_option_mapping(monkeypatch):
    llm = LLMEngine(Settings(backend="mock"))
    monkeypatch.setattr(llm, "score_choices_batch", lambda prompts, choices: [{"Y": 0.12, "N": 0.88}])

    ans_vi, conf = answer_tf(llm, "Nhận định sai", {"A": "Đúng", "B": "Sai"}, [{"page_start": 1, "text": "txt"}])
    assert ans_vi == ["B"]
    assert conf == 0.88

    ans_plain, _ = answer_tf(llm, "Nhận định sai", None, [{"page_start": 1, "text": "txt"}])
    assert ans_plain == ["Sai"]


def test_answer_calc_sandbox_and_extractors(monkeypatch):
    settings = Settings(backend="mock")
    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=384, temperature=0.0: "```python\nresult = 1800 / 200_000_000 * 1_000_000\n```")
    ans, conf = answer_calc(
        llm,
        settings,
        "Tính thời gian lan truyền?",
        {"A": "0.9 us", "B": "9 us", "C": "90 us"},
        [{"page_start": 19, "text": "TS = l / 200e6"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["B"]
    assert conf > 0.8

    assert _extract_code_block("```python\nx = 1 + 2\n```") == "x = 1 + 2"
    assert _extract_letter("<think>Đáp án: A</think>\nPhân tích xong.\nĐáp án: **C**", ["A", "B", "C", "D"]) == "C"


def test_answer_tf_uncertain_uses_thinking(monkeypatch):
    llm = LLMEngine(Settings(backend="mock"))
    llm.mode = "llamacpp"
    monkeypatch.setattr(llm, "score_choices_batch", lambda prompts, choices: [{"Y": 0.56, "N": 0.44}])
    monkeypatch.setattr(
        llm,
        "generate_text",
        lambda prompt, max_tokens=360, temperature=0.0: "<think>Suy luận logic từ nguyên lý.</think>\nKết luận: N",
    )

    ans, conf = answer_tf(
        llm,
        "Nhận định suy luận gián tiếp",
        {"A": "Đúng", "B": "Sai"},
        [{"page_start": 10, "text": "Dữ kiện nền"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["B"]
    assert conf >= 0.72


def test_extract_letters_strips_think_and_exclusions():
    raw = "<think>Cân nhắc B và D nhưng sai.</think>\nA đúng.\nC đúng.\nĐáp án: A, C (không chọn B, D)"
    assert _extract_letters(raw, ["A", "B", "C", "D"]) == ["A", "C"]


def test_answer_multi_anti_over_selection_crosscheck(monkeypatch):
    settings = Settings(backend="mock", multi_threshold=0.62)
    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=320, temperature=0.0: "Đáp án: A, B, C, D")
    monkeypatch.setattr(
        llm,
        "score_choices_batch",
        lambda prompts, choices: [{"Y": 0.9, "N": 0.1}, {"Y": 0.85, "N": 0.15}, {"Y": 0.15, "N": 0.85}, {"Y": 0.20, "N": 0.80}],
    )
    ans, conf = answer_multi(
        llm,
        settings,
        "Chọn các ý đúng:",
        {"A": "Ý A", "B": "Ý B", "C": "Ý C", "D": "Ý D"},
        [{"page_start": 5, "text": "Nội dung"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["A", "B"]
    assert conf == 0.86


def test_answer_tf_respects_max_chars(monkeypatch):
    llm = LLMEngine(Settings(backend="mock"))
    seen_prompts = []

    def fake_score(prompts, choices):
        seen_prompts.extend(prompts)
        return [{"Y": 0.9, "N": 0.1}]

    monkeypatch.setattr(llm, "score_choices_batch", fake_score)
    ctxs = [
        {"page_start": 1, "text": "A" * 500},
        {"page_start": 2, "text": "B" * 500},
    ]
    answer_tf(llm, "Nhận định", None, ctxs, max_chars=550)
    assert "[Trang 1]" in seen_prompts[0]
    assert "[Trang 2]" not in seen_prompts[0]


def test_format_contexts_smart_packing_and_truncation():
    # Small chunk after an oversized chunk should still fit; remaining >= 450 cleanly truncates
    ctxs = [
        {"page_start": 1, "text": "A" * 300},
        {"page_start": 2, "text": "B" * 300},
        {"page_start": 3, "text": "C" * 100},
    ]
    packed = format_contexts(ctxs, max_chars=460)
    assert "[Trang 1]" in packed
    assert "[Trang 2]" not in packed
    assert "[Trang 3]" in packed

    long_ctxs = [
        {"page_start": 1, "text": "Đoạn mở đầu " * 20},
        {"page_start": 2, "text": "Thông tin bổ sung quan trọng " * 40},
    ]
    truncated = format_contexts(long_ctxs, max_chars=800)
    assert "[Trang 1]" in truncated
    assert "[Trang 2]" in truncated
    assert len(truncated) <= 800
    assert truncated.endswith("...")


def test_answer_calc_self_repair(monkeypatch):
    settings = Settings(backend="mock")
    llm = LLMEngine(settings)
    llm.mode = "llamacpp"

    replies = iter([
        "```python\nresult = unknown_var / 2\n```",
        "```python\nresult = 1800 / 200_000_000 * 1_000_000\n```",
    ])
    monkeypatch.setattr(llm, "generate_text", lambda prompt, max_tokens=384, temperature=0.0: next(replies))
    ans, conf = answer_calc(
        llm,
        settings,
        "Tính thời gian lan truyền?",
        {"A": "0.9 us", "B": "9 us", "C": "90 us"},
        [{"page_start": 19, "text": "TS = l / 200e6"}],
        deadline=time.time() + 60.0,
    )
    assert ans == ["B"]
    assert conf > 0.8
