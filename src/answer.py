"""Answering logic for single, multi, true/false, and calculation questions."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import Settings
from .llm_engine import LLMEngine
from .sandbox import match_numeric_to_option, run_python_sandbox


def context_char_budget(settings: Settings) -> int:
    """Scale character budget safely for small (2048), medium (4096), and large (8192+) contexts."""
    override = int(getattr(settings, "context_char_budget_override", 0) or 0)
    if override > 0:
        return override
    if settings.max_model_len <= 2048:
        return 3400
    if settings.max_model_len <= 4096:
        return 5500
    return 8500


def format_contexts(contexts: Sequence[Dict[str, Any]], max_chars: int = 5500) -> str:
    """Format retrieved chunks with page numbers while staying within token/char budget."""
    parts: List[str] = []
    total = 0
    for c in contexts:
        page = c.get("page_start") or c.get("page") or "?"
        text = str(c.get("text", "")).strip()
        if not text:
            continue
        section = str(c.get("section", "")).strip()
        header = f"[Trang {page} | {section}]" if section and c.get("type") in {"table", "figure", "formula_table"} else f"[Trang {page}]"
        block = f"{header} {text}"
        if total + len(block) > max_chars and parts:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def format_options(options: Optional[Dict[str, str]]) -> str:
    return "\n".join(f"{key}) {text}" for key, text in (options or {}).items())


def single_prompt(question: str, options: Dict[str, str], context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Câu hỏi: {question}\n{format_options(options)}\n"
        "Đối chiếu cẩn thận với tài liệu và chỉ trả lời bằng một chữ cái của đáp án đúng.\nĐáp án:"
    )


def multi_prompt(question: str, statement: str, context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Câu hỏi: {question}\n"
        f"Nhận định: {statement}\n"
        "Dựa vào tài liệu, nhận định trên có đúng với câu hỏi không? "
        "(Nếu nhận định liệt kê nhiều mục/giao thức, chỉ đúng khi TẤT CẢ các mục đều đúng theo câu hỏi; chỉ cần 1 mục sai là N). "
        "Chỉ trả lời Y (đúng) hoặc N (sai).\nTrả lời:"
    )


def tf_prompt(statement: str, context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        "Câu hỏi: Đánh giá tính đúng/sai của nhận định sau.\n"
        f"Nhận định: {statement}\n"
        "Kiểm tra đúng chủ thể (ví dụ mạng công nghiệp vs mạng viễn thông, RS-485 vs RS-232) và mọi chi tiết với tài liệu. "
        "Nếu có bất kỳ chi tiết hoặc chủ thể nào sai/đánh tráo, trả lời N. "
        "Chỉ trả lời Y (Đúng) hoặc N (Sai).\nTrả lời:"
    )


def calc_prompt(question: str, options: Optional[Dict[str, str]], context: str) -> str:
    return (
        f"Tài liệu:\n{context}\n\n"
        f"Bài toán: {question}\n{format_options(options)}\n\n"
        "Hãy viết đoạn code Python ngắn (chỉ dùng thư viện chuẩn math) tính đáp số và gán vào biến `result` "
        "(quy đổi chuẩn SI: 1 kbit/s = 1e3 bit/s, 1 Mbit/s = 1e6 bit/s, 1 us = 1e-6 s, 1 ms = 1e-3 s; "
        "Shannon đảo dùng `2**(C/H) - 1`, KHÔNG dùng `exp`). "
        "Đảm bảo `result` cùng đơn vị với giá trị chính của các phương án. Chỉ xuất code trong khối ```python ... ```."
    )


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _extract_code_block(text: str) -> str:
    cleaned = _strip_think_tags(text)
    m = re.search(r"```(?:python)?\s*(.*?)```", cleaned, re.S | re.I)
    if m:
        return m.group(1).strip()
    lines = [
        ln
        for ln in cleaned.splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "Giải", "Đáp án", "Bước"))
    ]
    return "\n".join(lines).strip()


def _extract_letter(text: str, valid_keys: Sequence[str]) -> Optional[str]:
    cleaned = _strip_think_tags(text)
    keys_pat = "|".join(re.escape(k) for k in valid_keys)
    patterns = [
        rf"(?:Đáp án|Kết quả|Chọn|Kết luận)\s*[:\-]?\s*\**({keys_pat})\b",
        rf"\b({keys_pat})\b\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned.strip(), re.I | re.M)
        if m:
            cand = m.group(1).upper()
            for k in valid_keys:
                if k.upper() == cand:
                    return k
    return None


def _extract_yn(text: str) -> Optional[str]:
    cleaned = _strip_think_tags(text)
    patterns = [
        r"(?:Kết luận|Đáp án|Trả lời|Kết quả)\s*[:\-]?\s*\**(Y|N|Đúng|Sai)\b",
        r"\b(Y|N)\b\s*$",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, cleaned.strip(), re.I | re.M))
        if matches:
            val = matches[-1].group(1).upper()
            if val in {"Y", "ĐÚNG"}:
                return "Y"
            if val in {"N", "SAI"}:
                return "N"
    return None


def answer_single(
    llm: LLMEngine,
    settings: Settings,
    question: str,
    options: Dict[str, str],
    contexts: Sequence[Dict[str, Any]],
    expand_ctx_fn: Optional[Callable[[], Sequence[Dict[str, Any]]]] = None,
    deadline: Optional[float] = None,
) -> Tuple[List[str], float]:
    """One-pass constrained logprob scoring for single-choice questions, with permutation & thinking verify."""
    keys = list(options.keys()) if options else ["A", "B", "C", "D"]
    ctx_budget = context_char_budget(settings)
    ctx_str = format_contexts(contexts, max_chars=ctx_budget)
    prompt = llm.format_chat(single_prompt(question, options, ctx_str), enable_thinking=False)
    probs = llm.score_choices_batch([prompt], keys)[0]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    best_k, best_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0

    # Low-confidence tie-breaker when time budget allows
    if (
        (best_p - second_p) < settings.single_low_conf_margin
        and deadline is not None
        and (deadline - time.time()) > 15.0
        and llm.mode != "mock"
    ):
        if expand_ctx_fn is not None:
            wider_ctx = expand_ctx_fn()
            ctx_str2 = format_contexts(wider_ctx, max_chars=min(10500, ctx_budget + 2500))
            user2 = single_prompt(question, options, ctx_str2)
            probs2 = llm.score_choices_batch([llm.format_chat(user2, enable_thinking=False)], keys)[0]
            ranked2 = sorted(probs2.items(), key=lambda kv: kv[1], reverse=True)
            second2 = ranked2[1][1] if len(ranked2) > 1 else 0.0
            if ranked2[0][1] > best_p and (ranked2[0][1] - second2) >= settings.single_low_conf_margin:
                return [ranked2[0][0]], round(float(ranked2[0][1]), 4)
            if ranked2[0][1] > best_p:
                probs, best_k, best_p, ctx_str = probs2, ranked2[0][0], ranked2[0][1], ctx_str2

        # Reversed option order check to cancel position bias on borderline cases
        if settings.single_permutation_check and len(keys) >= 2 and (deadline - time.time()) > 14.0:
            rev_keys = list(reversed(keys))
            rev_options = {k: options[rev_k] for k, rev_k in zip(keys, rev_keys)}
            rev_to_orig = {k: rev_k for k, rev_k in zip(keys, rev_keys)}
            rev_prompt = llm.format_chat(single_prompt(question, rev_options, ctx_str), enable_thinking=False)
            rev_probs = llm.score_choices_batch([rev_prompt], keys)[0]
            blended = {
                orig_k: 0.5 * float(probs.get(orig_k, 0.0)) + 0.5 * float(rev_probs.get(slot_k, 0.0))
                for slot_k, orig_k in rev_to_orig.items()
            }
            ranked_b = sorted(blended.items(), key=lambda kv: kv[1], reverse=True)
            best_k, best_p = ranked_b[0]
            second_p = ranked_b[1][1] if len(ranked_b) > 1 else 0.0
            if (best_p - second_p) >= settings.single_low_conf_margin:
                return [best_k], round(float(best_p), 4)

        if settings.think_verify and (deadline - time.time()) > 10.0:
            think_prompt = llm.format_chat(
                f"Tài liệu:\n{ctx_str}\n\nCâu hỏi: {question}\n{format_options(options)}\n"
                "Đối chiếu từng phương án với tài liệu, phân tích ngắn gọn rồi kết luận đúng 1 dòng cuối: Đáp án: <chữ cái>",
                enable_thinking=True,
            )
            think_toks = int(getattr(settings, "think_max_tokens", 384) or 384)
            gen = llm.generate_text(think_prompt, max_tokens=max(256, think_toks), temperature=0.0)
            picked = _extract_letter(gen, keys)
            if picked:
                return [picked], round(float(max(probs.get(picked, best_p), best_p)), 4)

    return [best_k], round(float(best_p), 4)


def answer_multi(
    llm: LLMEngine,
    settings: Settings,
    question: str,
    options: Dict[str, str],
    contexts: Sequence[Dict[str, Any]],
    deadline: Optional[float] = None,
) -> Tuple[List[str], float]:
    """Batch independent Y/N logprob verification + thinking verification for borderline options."""
    if not options:
        return [], 0.0
    ctx_str = format_contexts(contexts, max_chars=context_char_budget(settings))
    keys = list(options.keys())
    prompts = [llm.format_chat(multi_prompt(question, options[k], ctx_str), enable_thinking=False) for k in keys]

    dists = llm.score_choices_batch(prompts, ["Y", "N"])
    p_yes_map: Dict[str, float] = {k: float(dist.get("Y", 0.5)) for k, dist in zip(keys, dists)}

    # Batched borderline verification using explicit sub-item check when time allows
    if (
        settings.think_verify
        and llm.mode != "mock"
        and deadline is not None
        and (deadline - time.time()) > 16.0
    ):
        borderline_keys = [k for k in keys if 0.15 <= p_yes_map[k] <= 0.85]
        if borderline_keys:
            v_prompts = [
                llm.format_chat(
                    f"Tài liệu:\n{ctx_str}\n\nCâu hỏi: {question}\n"
                    f"Phương án {k}: {options[k]}\n"
                    "Kiểm tra TỪNG thực thể/ý nhỏ trong phương án với tài liệu. "
                    "Chỉ đúng khi tất cả đều đúng với câu hỏi. Kết thúc bằng: Kết luận: Y hoặc Kết luận: N",
                    enable_thinking=True,
                )
                for k in borderline_keys
            ]
            think_toks = int(getattr(settings, "think_max_tokens", 384) or 384)
            gens = llm.generate_text_batch(v_prompts, max_tokens=think_toks, temperature=0.0)
            for k, gen in zip(borderline_keys, gens):
                p_y = p_yes_map[k]
                verdict = _extract_yn(gen)
                if verdict == "Y":
                    p_yes_map[k] = max(p_y, 0.78)
                elif verdict == "N":
                    p_yes_map[k] = min(p_y, 0.22)

    selected: List[str] = [k for k in keys if p_yes_map[k] >= settings.multi_threshold]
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
    settings: Optional[Settings] = None,
    deadline: Optional[float] = None,
) -> Tuple[List[str], float]:
    """Single-pass Y/N logprob evaluation for True/False statements with atomic thinking check."""
    max_chars = context_char_budget(settings) if settings is not None else 5500
    ctx_str = format_contexts(contexts, max_chars=max_chars)
    prompt = llm.format_chat(tf_prompt(question, ctx_str), enable_thinking=False)
    dist = llm.score_choices_batch([prompt], ["Y", "N"])[0]
    p_y = float(dist.get("Y", 0.5))
    is_true = p_y >= 0.5
    conf = p_y if is_true else float(dist.get("N", 1.0 - p_y))

    if (
        settings is not None
        and settings.think_verify
        and llm.mode != "mock"
        and conf < 0.90
        and deadline is not None
        and (deadline - time.time()) > 14.0
    ):
        atomic_prompt = llm.format_chat(
            f"Tài liệu:\n{ctx_str}\n\nNhận định: {question}\n"
            "Hãy tách nhận định thành chủ thể và từng mệnh đề con, kiểm tra xem có bị đánh tráo chủ thể/thông số so với tài liệu không. "
            "Nếu có dù chỉ 1 ý sai thì kết luận N. Dòng cuối ghi rõ: Kết luận: Y hoặc Kết luận: N",
            enable_thinking=True,
        )
        think_toks = int(getattr(settings, "think_max_tokens", 384) or 384)
        gen = llm.generate_text(atomic_prompt, max_tokens=think_toks, temperature=0.0)
        verdict = _extract_yn(gen)
        if verdict == "Y":
            is_true = True
            conf = max(conf, 0.80)
        elif verdict == "N":
            is_true = False
            conf = max(conf, 0.80)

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
    """Solve calculation questions with AST-sandboxed Python code and self-verifying retry loop."""
    ctx_str = format_contexts(contexts, max_chars=context_char_budget(settings))
    base_user_prompt = calc_prompt(question, options, ctx_str)
    max_attempts = max(1, settings.calc_max_retries)

    if (deadline - time.time()) > 5.0 and llm.mode != "mock":
        last_feedback = ""
        for attempt in range(max_attempts):
            if attempt > 0 and (deadline - time.time()) <= 12.0:
                break
            if attempt == 0:
                prompt = llm.format_chat(base_user_prompt, enable_thinking=False)
                max_toks = 384
            else:
                retry_user = (
                    f"{base_user_prompt}\n\n"
                    f"Lần thử trước chưa khớp đáp án ({last_feedback}). "
                    "Hãy kiểm tra lại công thức trong [Trang ...] / Bảng công thức, chú ý quy đổi đơn vị "
                    "(kbit/s = 1000 bit/s, Mbit/s = 1e6 bit/s, us = 1e-6 s, Shannon đảo = 2**(C/H) - 1), "
                    "và viết lại đoạn code Python hoàn chỉnh gán biến `result` trong khối ```python ... ```."
                )
                prompt = llm.format_chat(retry_user, enable_thinking=True)
                max_toks = max(384, min(768, int(getattr(settings, "think_max_tokens", 384) or 384) * 2))

            raw_code_reply = llm.generate_text(prompt, max_tokens=max_toks, temperature=0.0)
            code = _extract_code_block(raw_code_reply)
            if not code:
                last_feedback = "không xuất ra code Python hợp lệ"
                continue

            sb_timeout = min(settings.calc_timeout_s, max(1.0, deadline - time.time() - 2.0))
            sb_res = run_python_sandbox(code, timeout_s=sb_timeout)
            if sb_res.ok and sb_res.value is not None:
                if options:
                    matched_k, conf = match_numeric_to_option(sb_res.value, options)
                    if matched_k is not None:
                        return [matched_k], conf
                    last_feedback = f"kết quả tính được là {sb_res.value:g} nhưng không khớp phương án nào"
                else:
                    return [str(round(sb_res.value, 6))], 0.85
            else:
                last_feedback = f"lỗi chạy code: {sb_res.error or 'không có biến result'}"

        # Thinking fallback within remaining budget
        if (deadline - time.time()) > 10.0 and options:
            think_prompt = llm.format_chat(
                f"Tài liệu:\n{ctx_str}\n\nCâu hỏi tính toán: {question}\n{format_options(options)}\n"
                "Tính từng bước (chú ý đơn vị), cuối cùng ghi rõ: Đáp án: <chữ cái>",
                enable_thinking=True,
            )
            gen = llm.generate_text(think_prompt, max_tokens=512, temperature=0.0)
            picked = _extract_letter(gen, list(options.keys()))
            if picked:
                return [picked], 0.72

    if options:
        return answer_single(llm, settings, question, options, contexts)
    return ["0"], 0.1
