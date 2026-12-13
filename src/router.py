"""Fast rule-based question router (single / multi / tf / calc)."""

from __future__ import annotations

import re
from typing import Dict, Optional

VALID_TYPES = {"single", "multi", "tf", "calc"}

CALC_RE = re.compile(
    r"(tính|bao nhiêu|xác định|tốc độ|độ dài|thời gian|thông lượng|hiệu suất|độ trễ|"
    r"chu kỳ|tần số|số bit|số byte|kbit|mbit|bit/s|baud|tỷ số|tỉ số|"
    r"\d+\s*(m|km|ms|µs|us|ns|s|kbps|mbps|gbps|bps|hz|khz|mhz|byte|bytes|bit|bits|node|trạm)\b)",
    re.IGNORECASE | re.UNICODE,
)

SYMBOLIC_FORMULA_RE = re.compile(
    r"(được\s+xác\s+định\s+như\s+thế\s+nào|công\s+thức\s+nào|biểu\s+thức\s+nào|"
    r"được\s+tính\s+như\s+thế\s+nào|theo\s+công\s+thức\s+nào)",
    re.IGNORECASE | re.UNICODE,
)

MULTI_RE = re.compile(
    r"(chọn\s+(tất cả|các|nhiều)|những\s+(phát biểu|đáp án|nhận định|khẳng định|"
    r"hệ thống|giao thức|thiết bị|phương pháp|công nghệ|chuẩn|đặc điểm|loại|yếu tố|dịch vụ|khối|lớp)\s+nào|"
    r"các\s+(phát biểu|đáp án|nhận định|giao thức|hệ thống)\s+(nào\s+)?đúng|nhiều đáp án)",
    re.IGNORECASE | re.UNICODE,
)

TF_RE = re.compile(
    r"(đúng hay sai|đúng/sai|nhận định sau\s+(đúng|là đúng)|phát biểu sau\s+(đúng|sai))",
    re.IGNORECASE | re.UNICODE,
)


def _is_tf_options(options: Optional[Dict[str, str]]) -> bool:
    if not options:
        return True
    vals = {v.strip().lower() for v in options.values() if v}
    return len(vals) == 2 and vals.issubset({"đúng", "sai", "true", "false", "yes", "no"})


def route(
    question: str,
    options: Optional[Dict[str, str]] = None,
    given_type: Optional[str] = None,
) -> str:
    """Classify a question into 'single', 'multi', 'tf', or 'calc'."""
    if given_type:
        gt = given_type.strip().lower()
        if gt in VALID_TYPES:
            return gt

    q = (question or "").strip()
    if MULTI_RE.search(q):
        return "multi"
    if (TF_RE.search(q) and _is_tf_options(options)) or (options and _is_tf_options(options)):
        return "tf"

    # Guard pure symbolic formula questions (no numeric inputs in the question itself)
    q_has_digit = bool(re.search(r"\d", q))
    if SYMBOLIC_FORMULA_RE.search(q) and not q_has_digit:
        return "single"

    # Calc questions either mention explicit calculation intent with numbers, or combine calc keywords + options with numeric units
    has_digit = q_has_digit
    if not has_digit and options:
        opt_text = " ".join(str(v) for v in options.values())
        has_digit = bool(re.search(r"\d+\s*(m|km|ms|µs|us|s|kbps|mbps|bps|bit/s|baud|%|hz|khz|mhz)", opt_text, re.I))
    if CALC_RE.search(q) and has_digit:
        return "calc"
    return "single"
