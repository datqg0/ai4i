"""AST-validated, subprocess-isolated Python execution sandbox and unit-aware numeric matcher."""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

ALLOWED_IMPORTS = {"math", "fractions", "decimal", "statistics"}
FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "os",
    "sys",
    "subprocess",
    "socket",
    "pathlib",
    "shutil",
    "urllib",
    "http",
}

UNIT_FACTORS: Dict[str, Tuple[str, float]] = {
    # bit rate -> bit/s
    "bit/s": ("rate", 1.0),
    "bits/s": ("rate", 1.0),
    "bps": ("rate", 1.0),
    "kbit/s": ("rate", 1e3),
    "kbps": ("rate", 1e3),
    "kibit/s": ("rate", 1024.0),
    "mbit/s": ("rate", 1e6),
    "mbps": ("rate", 1e6),
    "mibit/s": ("rate", 1024.0 * 1024.0),
    "gbit/s": ("rate", 1e9),
    "gbps": ("rate", 1e9),
    "baud": ("baud", 1.0),
    "kbaud": ("baud", 1e3),
    "mbaud": ("baud", 1e6),
    # time -> seconds
    "ns": ("time", 1e-9),
    "µs": ("time", 1e-6),
    "us": ("time", 1e-6),
    "ms": ("time", 1e-3),
    "s": ("time", 1.0),
    "giây": ("time", 1.0),
    "min": ("time", 60.0),
    "phút": ("time", 60.0),
    # length -> meters
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "m": ("length", 1.0),
    "km": ("length", 1e3),
    # data size -> bits
    "bit": ("size", 1.0),
    "bits": ("size", 1.0),
    "kbit": ("size", 1e3),
    "mbit": ("size", 1e6),
    "byte": ("size", 8.0),
    "bytes": ("size", 8.0),
    "b": ("size", 8.0),
    "kb": ("size", 8.0 * 1024.0),
    "mb": ("size", 8.0 * 1024.0 * 1024.0),
    # frequency -> Hz
    "hz": ("freq", 1.0),
    "khz": ("freq", 1e3),
    "mhz": ("freq", 1e6),
    "ghz": ("freq", 1e9),
}

_NUM_UNIT_RE = re.compile(
    r"([-+]?\d+(?:[.,]\d+)?(?:\s*[eE][-+]?\d+)?)\s*"
    r"(kibit/s|mibit/s|kbit/s|mbit/s|gbit/s|bits/s|bit/s|kbps|mbps|gbps|bps|"
    r"kbaud|mbaud|baud|khz|mhz|ghz|hz|bytes|byte|kbit|mbit|bits|bit|kb|mb|"
    r"ms|µs|us|ns|giây|phút|min|km|mm|cm|m|s|%)?",
    re.IGNORECASE | re.UNICODE,
)


@dataclass
class SandboxResult:
    ok: bool
    value: Optional[float]
    stdout: str
    error: Optional[str] = None


def validate_code_ast(code: str) -> Tuple[bool, Optional[str]]:
    """Reject any unsafe imports, builtins, or dunder attribute access via AST inspection."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                return False, f"Disallowed import-from: {node.module}"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                return False, f"Disallowed identifier: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"Disallowed dunder attribute: {node.attr}"
    return True, None


_SANDBOX_RUNNER = """
import json, math, fractions, decimal, statistics, io, contextlib

def to_bps(val, unit="bit/s"):
    u = unit.lower().strip()
    m = {"bit/s": 1, "bps": 1, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9, "gbps": 1e9}
    return float(val) * m[u]

def to_seconds(val, unit="s"):
    u = unit.lower().strip()
    m = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}
    return float(val) * m[u]

def to_meters(val, unit="m"):
    u = unit.lower().strip()
    m = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3}
    return float(val) * m[u]

safe_builtins = {
    "abs": abs, "min": min, "max": max, "sum": sum, "round": round, "pow": pow,
    "len": len, "range": range, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
    "int": int, "float": float, "str": str, "bool": bool, "list": list, "dict": dict, "tuple": tuple, "set": set,
    "print": print, "__import__": __import__,
}
ns = {
    "__builtins__": safe_builtins,
    "math": math,
    "to_bps": to_bps,
    "to_seconds": to_seconds,
    "to_meters": to_meters,
}
code = {CODE_JSON}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, "<sandbox>", "exec"), ns, ns)
res = ns.get("result", None)
print("__AI4I_JSON__" + json.dumps({"result": res, "stdout": buf.getvalue()}))
"""


def run_python_sandbox(code: str, timeout_s: float = 5.0) -> SandboxResult:
    """Validate and run generated Python calculation code in an isolated subprocess."""
    ok, err = validate_code_ast(code)
    if not ok:
        return SandboxResult(ok=False, value=None, stdout="", error=err)

    script = _SANDBOX_RUNNER.replace("{CODE_JSON}", json.dumps(code))
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(ok=False, value=None, stdout="", error="TimeoutExpired")
    except Exception as exc:
        return SandboxResult(ok=False, value=None, stdout="", error=str(exc))

    if proc.returncode != 0:
        return SandboxResult(ok=False, value=None, stdout=proc.stdout, error=proc.stderr.strip())

    marker = "__AI4I_JSON__"
    if marker not in proc.stdout:
        return SandboxResult(ok=False, value=None, stdout=proc.stdout, error="Missing sandbox marker")

    payload_str = proc.stdout.split(marker, 1)[1].strip()
    try:
        payload = json.loads(payload_str)
    except Exception as exc:
        return SandboxResult(ok=False, value=None, stdout=proc.stdout, error=f"JSON parse error: {exc}")

    stdout_text = str(payload.get("stdout", ""))
    val = payload.get("result")
    num_val: Optional[float] = None
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        num_val = float(val)
    else:
        # Try extracting final number printed to stdout
        nums = extract_numbers_with_units(stdout_text)
        if nums:
            num_val = nums[-1][0]
    return SandboxResult(ok=num_val is not None, value=num_val, stdout=stdout_text)


def extract_numbers_with_units(text: str) -> list[Tuple[float, Optional[str], Optional[float]]]:
    """Extract (raw_value, unit_str, base_si_value) tuples from text."""
    results: list[Tuple[float, Optional[str], Optional[float]]] = []
    for m in _NUM_UNIT_RE.finditer(text or ""):
        num_str = m.group(1).replace(",", ".").replace(" ", "")
        try:
            raw_val = float(num_str)
        except ValueError:
            continue
        unit = m.group(2).lower() if m.group(2) else None
        base_val: Optional[float] = None
        if unit and unit in UNIT_FACTORS:
            base_val = raw_val * UNIT_FACTORS[unit][1]
        elif unit == "%":
            base_val = raw_val / 100.0
        results.append((raw_val, unit, base_val))
    return results


def match_numeric_to_option(
    computed_val: float,
    options: Dict[str, str],
    computed_unit: Optional[str] = None,
) -> Tuple[Optional[str], float]:
    """Match a computed number against multiple-choice options, accounting for unit conversions."""
    if not options:
        return None, 0.0

    computed_dim: Optional[str] = None
    computed_base: Optional[float] = None
    if computed_unit and computed_unit.lower() in UNIT_FACTORS:
        computed_dim, factor = UNIT_FACTORS[computed_unit.lower()]
        computed_base = computed_val * factor

    def _score_extracted(extracted: list[Tuple[float, Optional[str], Optional[float]]]) -> float:
        local_best = float("inf")
        for raw_val, opt_unit, opt_base in extracted:
            candidates = [(computed_val, raw_val)]
            if computed_base is not None and opt_base is not None and opt_unit in UNIT_FACTORS:
                if UNIT_FACTORS[opt_unit][0] == computed_dim:
                    candidates.append((computed_base, opt_base))
            elif opt_unit == "%" and 0.0 <= computed_val <= 1.0:
                candidates.append((computed_val * 100.0, raw_val))
            elif opt_base is not None:
                candidates.append((computed_val, opt_base))

            for a, b in candidates:
                denom = max(abs(b), abs(a), 1e-9)
                rel_err = abs(a - b) / denom
                if rel_err < local_best:
                    local_best = rel_err
        return local_best

    # Pass 1: prioritize primary leading value before any parenthetical explanation
    best_key: Optional[str] = None
    best_rel_err = float("inf")
    for key, text in options.items():
        s = str(text)
        primary_part = s.split("(", 1)[0].strip() if "(" in s else s
        extracted_primary = extract_numbers_with_units(primary_part)
        if extracted_primary:
            err = _score_extracted(extracted_primary)
            if err < best_rel_err:
                best_rel_err = err
                best_key = key

    if best_key is not None and best_rel_err <= 0.08:
        confidence = max(0.5, min(0.99, 1.0 - best_rel_err * 5.0))
        return best_key, round(confidence, 4)

    # Pass 2: fallback over all numbers in each option text
    best_key = None
    best_rel_err = float("inf")
    for key, text in options.items():
        extracted = extract_numbers_with_units(str(text))
        if extracted:
            err = _score_extracted(extracted)
            if err < best_rel_err:
                best_rel_err = err
                best_key = key

    if best_key is None or best_rel_err > 0.08:
        return None, 0.0
    confidence = max(0.5, min(0.99, 1.0 - best_rel_err * 5.0))
    return best_key, round(confidence, 4)
