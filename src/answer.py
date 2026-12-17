"""Answering logic for single, multi, true/false, and calculation questions."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import Settings
from .llm_engine import LLMEngine
from .sandbox import match_numeric_to_option, run_python_sandbox


def context_char_budget(settings: Settings) -> int:
    """Scale character budget safely for small-context (2048) vs large-context (4096+) models."""
    return 3400 if settings.max_model_len <= 2048 else 5500


def format_contexts(contexts: Sequence[Dict[str, Any]], max_chars: int = 5500) -> str:
    """Format retrieved chunks with page numbers while packing within token/char budget."""
    parts: List[str] = []
    total = 0
    for c in contexts:
        page = c.get("page_start") or c.get("page") or "?"
        text = str(c.get("text", "")).strip()
        if not text:
            continue
        block = f"[Trang {page}] {text}"
        sep = 2 if parts else 0
        if total + sep + len(block) <= max_chars:
            parts.append(block)
            total += sep + len(block)
            continue
        if not parts:
            parts.append(block[: max(0, max_chars - 3)].rstrip() + "...")
            break
        remaining = max_chars - total - sep
        if remaining >= 450:
            trimmed = block[: remaining - 3].rsplit(" ", 1)[0].rstrip()
            if trimmed:
                parts.append(trimmed + "...")
            break
    return "\n\n".join(parts)


def format_options(options: Optional[Dict[str, str]]) -> str:
    return "\n".join(f"{key}) {text}" for key, text in (options or {}).items())


def single_prompt(question: str, options: Dict[str, str], context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Câu hỏi: {question}\n{format_options(options)}\n"
        "Chỉ trả lời bằng một chữ cái của đáp án đúng.\nĐáp án:"
    )


def multi_prompt(question: str, statement: str, context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Câu hỏi: {question}\n"
        f"Nhận định: {statement}\n"
        "Dựa vào tài liệu, nhận định trên có đúng với câu hỏi không? "
        "Chỉ trả lời Y (đúng) hoặc N (sai).\nTrả lời:"
    )


def multi_joint_prompt(question: str, options: Dict[str, str], context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Câu hỏi (chọn tất cả đáp án đúng): {question}\n"
        f"{format_options(options)}\n\n"
        "Đối chiếu từng phương án A, B, C, D... trực tiếp với Tài liệu (mỗi ý đúng 1 cụm ngắn: Đúng hay Sai). "
        "Chỉ chọn các phương án có căn cứ rõ ràng (đặc biệt khi đề hỏi 'theo tài liệu' thì KHÔNG suy đoán hoặc chọn thêm ý không được nêu), "
        "rồi ghi dòng cuối:\n"
        "Đáp án: <các chữ cái đúng, cách nhau bởi dấu phẩy>"
    )


def tf_prompt(statement: str, context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        "Câu hỏi: Đánh giá tính đúng/sai của nhận định sau.\n"
        f"Nhận định: {statement}\n"
        "Dựa vào tài liệu, nhận định trên đúng hay sai? "
        "Chỉ trả lời Y (Đúng) hoặc N (Sai).\nTrả lời:"
    )


def calc_prompt(question: str, options: Optional[Dict[str, str]], context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Bài toán: {question}\n{format_options(options)}\n\n"
        "Hãy viết đoạn code Python ngắn (chỉ dùng thư viện chuẩn math): "
        "khai báo các dữ kiện đề bài đúng đơn vị chuẩn (Hz, bit/s, s, m; với dB: S/N = 10**(dB/10); "
        "phân biệt tốc độ bit R với vận tốc sóng v_sig = c/sqrt(eps)), "
        "rồi tính đáp số vào biến `result` (quy đổi `result` về cùng đơn vị với các phương án nếu có; với mã nhị phân gán chuỗi bit vào `result`). "
        "Chỉ xuất code trong khối ```python ... ```."
    )


def _extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    lines = [
        ln
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "Giải", "Đáp án", "Bước"))
    ]
    return "\n".join(lines).strip()


def _strip_think(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in cleaned:
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.S)
    return cleaned.strip()


def _extract_letter(text: str, valid_keys: Sequence[str]) -> Optional[str]:
    clean = _strip_think(text)
    keys_pat = "|".join(re.escape(k) for k in valid_keys)
    patterns = [
        rf"(?:Đáp án|Kết quả|Chọn|Kết luận)\s*[:\-]?\s*\**({keys_pat})\b",
        rf"\b({keys_pat})\b\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, clean, re.I | re.M)
        if matches:
            cand = str(matches[-1]).upper()
            for k in valid_keys:
                if k.upper() == cand:
                    return k
    return None


def _extract_tf(text: str) -> Optional[bool]:
    clean = _strip_think(text)
    matches = re.findall(
        r"(?:Kết luận|Đáp án|Trả lời|Kết quả)\s*[:\-]?\s*\**(Y|N|Đúng|Sai|True|False)\b",
        clean,
        re.I | re.M,
    )
    if not matches:
        return None
    val = str(matches[-1]).strip().lower()
    if val in {"y", "đúng", "true"}:
        return True
    if val in {"n", "sai", "false"}:
        return False
    return None


def _extract_letters(text: str, valid_keys: Sequence[str]) -> List[str]:
    """Extract sorted unique valid option letters from a multi-select answer line."""
    clean = _strip_think(text)
    keys_pat = "|".join(re.escape(k) for k in valid_keys)
    matches = re.findall(
        r"(?:Đáp án|Kết quả|Chọn)\s*[:\-]?\s*([^\n]+)",
        clean,
        re.I,
    )
    tail = matches[-1] if matches else ""
    if not tail:
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if lines and re.fullmatch(rf"[\s,*•\-]*(?:{keys_pat})(?:[\s,;và&\-]+(?:{keys_pat}))*[\s.]*", lines[-1], re.I):
            tail = lines[-1]
    if not tail:
        return []
    tail = re.split(r"(?:\(|không\s+chọn|loại\b|ngoại\s+trừ|\btrừ\b|\bsai\b)", tail, maxsplit=1, flags=re.I)[0]
    found = {m.upper() for m in re.findall(rf"\b({keys_pat})\b", tail, re.I)}
    return [k for k in valid_keys if k.upper() in found]


def answer_single(
    llm: LLMEngine,
    settings: Settings,
    question: str,
    options: Dict[str, str],
    contexts: Sequence[Dict[str, Any]],
    expand_ctx_fn: Optional[Callable[[], Sequence[Dict[str, Any]]]] = None,
    deadline: Optional[float] = None,
) -> Tuple[List[str], float]:
    """One-pass constrained logprob scoring for single-choice questions, with low-margin retry."""
    keys = list(options.keys()) if options else ["A", "B", "C", "D"]
    ctx_budget = context_char_budget(settings)
    ctx_str = format_contexts(contexts, max_chars=ctx_budget)
    prompt = llm.format_chat(single_prompt(question, options, ctx_str), enable_thinking=False)
    probs = llm.score_choices_batch([prompt], keys)[0]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    best_k, best_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0

    # Low-confidence tie-breaker / inferential reasoning when time budget allows
    if (
        (best_p - second_p) < settings.single_low_conf_margin
        and deadline is not None
        and (deadline - time.time()) > 10.0
        and llm.mode != "mock"
    ):
        think_ctx_str = ctx_str
        if expand_ctx_fn is not None:
            wider_ctx = expand_ctx_fn()
            ctx_str2 = format_contexts(wider_ctx, max_chars=max(ctx_budget, 4400))
            think_ctx_str = ctx_str2
            user2 = single_prompt(question, options, ctx_str2)
            probs2 = llm.score_choices_batch([llm.format_chat(user2, enable_thinking=False)], keys)[0]
            ranked2 = sorted(probs2.items(), key=lambda kv: kv[1], reverse=True)
            second2_p = ranked2[1][1] if len(ranked2) > 1 else 0.0
            if ranked2[0][1] > best_p and (ranked2[0][1] - second2_p) >= settings.single_low_conf_margin:
                return [ranked2[0][0]], round(float(ranked2[0][1]), 4)

        think_prompt = llm.format_chat(
            f"Tài liệu:\n{think_ctx_str}\n\nCâu hỏi: {question}\n{format_options(options)}\n"
            "Suy nghĩ thật súc tích (tối đa 3-4 câu trong <think>) bằng dữ kiện và suy luận logic từ tài liệu "
            "(ngay cả khi tài liệu không nêu nguyên văn, hãy suy ra từ nguyên lý liên quan), "
            "rồi kết luận ngay ở dòng cuối cùng:\nĐáp án: <chữ cái>",
            enable_thinking=True,
        )
        gen = llm.generate_text(think_prompt, max_tokens=360, temperature=0.0)
        picked = _extract_letter(gen, keys)
        if picked:
            return [picked], round(float(max(probs.get(picked, best_p), 0.72)), 4)

    return [best_k], round(float(best_p), 4)


def answer_multi(
    llm: LLMEngine,
    settings: Settings,
    question: str,
    options: Dict[str, str],
    contexts: Sequence[Dict[str, Any]],
    deadline: Optional[float] = None,
    expand_ctx_fn: Optional[Callable[[], Sequence[Dict[str, Any]]]] = None,
) -> Tuple[List[str], float]:
    """Verify multi-select options jointly in real mode, with Y/N logprob scoring fallback."""
    if not options:
        return [], 0.0
    ctx_budget = context_char_budget(settings)
    ctx_str = format_contexts(contexts, max_chars=ctx_budget)
    keys = list(options.keys())

    if llm.mode != "mock" and (deadline is None or (deadline - time.time()) > 8.0):
        joint_prompt = llm.format_chat(
            multi_joint_prompt(question, options, ctx_str),
            enable_thinking=False,
        )
        gen = llm.generate_text(joint_prompt, max_tokens=320, temperature=0.0)
        picked = _extract_letters(gen, keys)
        if picked:
            # Anti-over-selection cross-check when joint pass ticks every option
            if len(keys) >= 4 and len(picked) == len(keys) and (deadline is None or (deadline - time.time()) > 5.0):
                prompts = [llm.format_chat(multi_prompt(question, options[k], ctx_str), enable_thinking=False) for k in keys]
                dists = llm.score_choices_batch(prompts, ["Y", "N"])
                filtered = [k for k, dist in zip(keys, dists) if float(dist.get("Y", 0.5)) >= 0.35]
                if filtered:
                    picked = filtered
            return picked, 0.86
        if expand_ctx_fn is not None:
            wider = expand_ctx_fn()
            ctx_str = format_contexts(wider, max_chars=max(ctx_budget, 4400))

    prompts = [llm.format_chat(multi_prompt(question, options[k], ctx_str), enable_thinking=False) for k in keys]

    dists = llm.score_choices_batch(prompts, ["Y", "N"])
    selected: List[str] = []
    p_yes_map: Dict[str, float] = {}
    for k, dist in zip(keys, dists):
        p_y = float(dist.get("Y", 0.5))
        p_yes_map[k] = p_y
        if p_y >= settings.multi_threshold:
            selected.append(k)

    if not selected:
        best_k = max(p_yes_map, key=lambda k: p_yes_map[k])
        selected = [best_k]

    confs = [p_yes_map[k] for k in selected]
    avg_conf = sum(confs) / float(len(confs)) if confs else 0.5
    return selected, round(avg_conf, 4)


def answer_tf(
    llm: LLMEngine,
    question: str,
    options: Optional[Dict[str, str]],
    contexts: Sequence[Dict[str, Any]],
    deadline: Optional[float] = None,
    max_chars: int = 5500,
) -> Tuple[List[str], float]:
    """Single-pass Y/N logprob evaluation for True/False statements, with thinking on low margin."""
    ctx_str = format_contexts(contexts, max_chars=max_chars)
    prompt = llm.format_chat(tf_prompt(question, ctx_str), enable_thinking=False)
    dist = llm.score_choices_batch([prompt], ["Y", "N"])[0]
    p_y = float(dist.get("Y", 0.5))
    is_true = p_y >= 0.5
    conf = p_y if is_true else float(dist.get("N", 1.0 - p_y))

    if (
        abs(p_y - 0.5) < 0.35
        and llm.mode != "mock"
        and (deadline is None or (deadline - time.time()) > 10.0)
    ):
        think_prompt = llm.format_chat(
            f"Tài liệu:\n{ctx_str}\n\nNhận định: {question}\n"
            "Suy nghĩ thật súc tích (tối đa 3-4 câu trong <think>) để đánh giá nhận định trên là đúng hay sai "
            "dựa trên tài liệu và kiến thức chuẩn môn Mạng truyền thông công nghiệp "
            "(cẩn thận câu phủ định hoặc câu bẫy gán nhầm đặc tính giao thức khác). "
            "Ghi ngay dòng cuối cùng:\nKết luận: Y (nếu đúng) hoặc N (nếu sai)",
            enable_thinking=True,
        )
        gen = llm.generate_text(think_prompt, max_tokens=360, temperature=0.0)
        parsed = _extract_tf(gen)
        if parsed is not None:
            is_true = parsed
            conf = max(conf, 0.72)

    if options:
        for k, v in options.items():
            low = str(v).strip().lower()
            if is_true and low in {"đúng", "true", "yes"}:
                return [k], round(conf, 4)
            if not is_true and low in {"sai", "false", "no"}:
                return [k], round(conf, 4)
    return ["Đúng" if is_true else "Sai"], round(conf, 4)


def answer_calc(
    llm: LLMEngine,
    settings: Settings,
    question: str,
    options: Optional[Dict[str, str]],
    contexts: Sequence[Dict[str, Any]],
    deadline: float,
) -> Tuple[List[str], float]:
    """Solve calculation questions by generating sandboxed Python code, then matching options."""
    ctx_str = format_contexts(contexts, max_chars=context_char_budget(settings))
    code_prompt = llm.format_chat(calc_prompt(question, options, ctx_str), enable_thinking=False)

    remaining = deadline - time.time()
    if remaining > 5.0 and llm.mode != "mock":
        raw_code_reply = llm.generate_text(code_prompt, max_tokens=384, temperature=0.0)
        code = _extract_code_block(raw_code_reply)
        if code:
            sb_timeout = min(settings.calc_timeout_s, max(1.0, deadline - time.time() - 2.0))
            sb_res = run_python_sandbox(code, timeout_s=sb_timeout)
            if not sb_res.ok and (deadline - time.time()) > 10.0:
                repair_prompt = llm.format_chat(
                    f"Đoạn code Python sau bị lỗi ({sb_res.error or 'không gán result'}):\n"
                    f"```python\n{code}\n```\n"
                    f"Hãy sửa lại ngắn gọn để giải đúng bài toán: {question}\n"
                    f"{format_options(options)}\n"
                    "Gán đáp số cuối vào biến `result` trong khối ```python ... ```.",
                    enable_thinking=False,
                )
                repaired_reply = llm.generate_text(repair_prompt, max_tokens=220, temperature=0.0)
                repaired_code = _extract_code_block(repaired_reply)
                if repaired_code:
                    sb_res = run_python_sandbox(
                        repaired_code,
                        timeout_s=min(settings.calc_timeout_s, max(1.0, deadline - time.time() - 2.0)),
                    )
            if sb_res.ok and (sb_res.value is not None or sb_res.raw_str is not None):
                if options:
                    matched_k, conf = match_numeric_to_option(
                        sb_res.value if sb_res.value is not None else 0.0,
                        options,
                        raw_str=sb_res.raw_str,
                    )
                    if matched_k is not None:
                        return [matched_k], conf
                elif sb_res.value is not None:
                    return [str(round(sb_res.value, 6))], 0.85

        # Thinking fallback within remaining budget
        if (deadline - time.time()) > 12.0 and options:
            think_prompt = llm.format_chat(
                f"Tài liệu:\n{ctx_str}\n\nCâu hỏi tính toán: {question}\n{format_options(options)}\n"
                "Tính từng bước (chú ý đơn vị), cuối cùng ghi rõ: Đáp án: <chữ cái>",
                enable_thinking=True,
            )
            gen = llm.generate_text(think_prompt, max_tokens=360, temperature=0.0)
            picked = _extract_letter(gen, list(options.keys()))
            if picked:
                return [picked], 0.72

    if options:
        return answer_single(llm, settings, question, options, contexts)
    return ["0"], 0.1
