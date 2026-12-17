"""Fast rule-based question router (single / multi / tf / calc)."""

from __future__ import annotations

import re
from typing import Dict, Optional

VALID_TYPES = {"single", "multi", "tf", "calc"}

CALC_RE = re.compile(
    r"(tính|bao nhiêu|xác định|tốc độ|độ dài|thời gian|thông lượng|hiệu suất|độ trễ|"
    r"chu kỳ|tần số|số bit|số byte|kbit|mbit|bit/s|baud|"
    r"\d+\s*(m|km|ms|µs|us|ns|s|kbps|mbps|gbps|bps|hz|khz|mhz|byte|bytes|bit|bits|node|trạm)\b)",
    re.IGNORECASE | re.UNICODE,
)

MULTI_RE = re.compile(
    r"(chọn\s+(tất cả|các|nhiều|những)|tất\s+cả\s+các\s+đáp\s+án|những\s+(phát biểu|đáp án|nhận định|khẳng định)|"
    r"những\s+[^?.]{1,45}\bnào\b(?:\s+sau\s+đây|\s+thuộc\b)|"
    r"các\s+(phát biểu|đáp án|nhận định|ý)\s+(nào\s+)?(?:sau\s+đây\s+)?đúng|nhiều đáp án)",
    re.IGNORECASE | re.UNICODE,
)

TF_RE = re.compile(
    r"(đúng hay sai|đúng/sai|nhận định sau\s+(đúng|là đúng)|phát biểu sau\s+(đúng|sai))",
    re.IGNORECASE | re.UNICODE,
)

_PROTOCOL_NUM_RE = re.compile(
    r"\b(?:CAN\s*2\.0\w*|RS-?\d+|IEEE\s*[\d.]+|IEC\s*[\d.-]+|IPv[46]|1000?BASE-?\w+|10BASE-?\w+|"
    r"AS-i\s*(?:phiên\s+bản\s*)?[\d.]+|lớp\s+[1-7]|tầng\s+[1-7]|OSI\s*7|Class\s+[12]|Cat\s*\d\w*)\b",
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
    if options and _is_tf_options(options):
        return "tf"
    if TF_RE.search(q) and _is_tf_options(options):
        return "tf"
    # Calc questions combine calc intent with numeric operands in the question (ignoring protocol version digits like CAN 2.0 or RS-485)
    q_operands = _PROTOCOL_NUM_RE.sub(" ", q)
    has_digit = bool(re.search(r"\d", q_operands))
    if CALC_RE.search(q) and has_digit:
        return "calc"
    return "single"
