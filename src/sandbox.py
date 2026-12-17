"""AST-validated, subprocess-isolated Python execution sandbox and unit-aware numeric matcher."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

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
    "b/s": ("rate", 1.0),
    "bps": ("rate", 1.0),
    "kbit/s": ("rate", 1e3),
    "kbps": ("rate", 1e3),
    "kibit/s": ("rate", 1024.0),
    "mbit/s": ("rate", 1e6),
    "mbps": ("rate", 1e6),
    "mibit/s": ("rate", 1024.0 * 1024.0),
    "gbit/s": ("rate", 1e9),
    "gbps": ("rate", 1e9),
    "byte/s": ("rate", 8.0),
    "kbyte/s": ("rate", 8e3),
    "mbyte/s": ("rate", 8e6),
    "kb/s": ("rate", 8e3),
    "mb/s": ("rate", 8e6),
    "gb/s": ("rate", 8e9),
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
    "giay": ("time", 1.0),
    "min": ("time", 60.0),
    "phút": ("time", 60.0),
    "phut": ("time", 60.0),
    "giờ": ("time", 3600.0),
    "gio": ("time", 3600.0),
    "h": ("time", 3600.0),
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
    # decibel / electrical units
    "db": ("db", 1.0),
    "kohm": ("res", 1e3),
    "kω": ("res", 1e3),
    "mohm": ("res", 1e6),
    "ohm": ("res", 1.0),
    "ω": ("res", 1.0),
    "kv": ("volt", 1e3),
    "mv": ("volt", 1e-3),
    "v": ("volt", 1.0),
    "ma": ("curr", 1e-3),
    "µa": ("curr", 1e-6),
    "ua": ("curr", 1e-6),
    "a": ("curr", 1.0),
}

_NUM_UNIT_RE = re.compile(
    r"([-+]?\d+(?:[.,]\d+)?(?:\s*[eE][-+]?\d+)?)\s*"
    r"(?:(kibit/s|mibit/s|kbyte/s|mbyte/s|kbit/s|mbit/s|gbit/s|bits/s|byte/s|bit/s|"
    r"kbps|mbps|gbps|kb/s|mb/s|gb/s|b/s|bps|"
    r"kbaud|mbaud|baud|khz|mhz|ghz|hz|kohm|mohm|ohm|kω|ω|"
    r"bytes|byte|kbit|mbit|bits|bit|kb|mb|"
    r"ms|µs|us|ns|giây|giay|phút|phut|giờ|gio|min|km|mm|cm|kv|mv|ma|µa|ua|db|m|s|h|v|a|b|%)(?![A-Za-zÀ-ỹà-ỹ_]))?",
    re.IGNORECASE | re.UNICODE,
)


@dataclass
class SandboxResult:
    ok: bool
    value: Optional[float]
    stdout: str
    error: Optional[str] = None
    raw_str: Optional[str] = None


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
    m = {"bit/s": 1, "bps": 1, "b/s": 1, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9, "gbps": 1e9}
    return float(val) * m[u]

def to_seconds(val, unit="s"):
    u = unit.lower().strip()
    m = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}
    return float(val) * m[u]

def to_meters(val, unit="m"):
    u = unit.lower().strip()
    m = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3}
    return float(val) * m[u]

def db_to_linear(db):
    return 10.0 ** (float(db) / 10.0)

def linear_to_db(x):
    return 10.0 * math.log10(float(x))

safe_builtins = {
    "abs": abs, "min": min, "max": max, "sum": sum, "round": round, "pow": pow,
    "len": len, "range": range, "enumerate": enumerate, "zip": zip, "map": map, "filter": filter,
    "int": int, "float": float, "str": str, "bool": bool, "list": list, "dict": dict, "tuple": tuple, "set": set,
    "print": print, "__import__": __import__,
}
ns = {
    "__builtins__": safe_builtins,
    "math": math,
    "log2": math.log2, "log10": math.log10, "log": math.log,
    "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor, "pi": math.pi,
    "to_bps": to_bps, "to_seconds": to_seconds, "to_meters": to_meters,
    "db_to_linear": db_to_linear, "linear_to_db": linear_to_db,
}
code = {CODE_JSON}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, "<sandbox>", "exec"), ns, ns)
res = ns.get("result", None)
if res is None:
    for _alt in ("ans", "res", "answer"):
        if ns.get(_alt) is not None:
            res = ns[_alt]
            break
print("__AI4I_JSON__" + json.dumps({"result": res, "stdout": buf.getvalue()}))
"""


def _to_bps(val: float, unit: str = "bit/s") -> float:
    u = unit.lower().strip()
    m = {"bit/s": 1.0, "bps": 1.0, "b/s": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9, "gbps": 1e9}
    return float(val) * m[u]


def _to_seconds(val: float, unit: str = "s") -> float:
    u = unit.lower().strip()
    m = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}
    return float(val) * m[u]


def _to_meters(val: float, unit: str = "m") -> float:
    u = unit.lower().strip()
    m = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3}
    return float(val) * m[u]


def _db_to_linear(db: float) -> float:
    return 10.0 ** (float(db) / 10.0)


def _linear_to_db(x: float) -> float:
    return 10.0 * math.log10(float(x))


_COMPLEX_AST_NODES = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.ClassDef,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)


def _is_simple_loop_free(code: str) -> bool:
    """Return True if AST is straight-line math safe for fast in-process evaluation."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, _COMPLEX_AST_NODES):
            return False
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] != "math" for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] != "math":
                return False
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            right = node.right
            if isinstance(right, ast.UnaryOp) and isinstance(right.op, (ast.UAdd, ast.USub)):
                right = right.operand
            if isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                if abs(right.value) > 1000:
                    return False
    return True


def _parse_sandbox_output(val: Any, stdout_text: str) -> SandboxResult:
    num_val: Optional[float] = None
    raw_str: Optional[str] = None
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        num_val = float(val)
    elif isinstance(val, str) and re.fullmatch(r"[01]{2,64}", val.strip()):
        raw_str = val.strip()
        num_val = float(int(raw_str, 2))
    else:
        nums = extract_numbers_with_units(stdout_text)
        if nums:
            num_val = nums[-1][0]
    return SandboxResult(ok=num_val is not None or raw_str is not None, value=num_val, stdout=stdout_text, raw_str=raw_str)


def _run_in_process(code: str) -> SandboxResult:
    def _safe_import(name: str, *_args: Any, **_kwargs: Any) -> Any:
        if name == "math":
            return math
        raise ImportError(f"Disallowed import: {name}")

    safe_builtins: Dict[str, Any] = {
        "abs": abs, "min": min, "max": max, "sum": sum, "round": round, "pow": pow,
        "len": len, "int": int, "float": float, "str": str, "bool": bool,
        "list": list, "dict": dict, "tuple": tuple, "set": set,
        "print": print, "__import__": _safe_import,
    }
    ns: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "math": math,
        "log2": math.log2,
        "log10": math.log10,
        "log": math.log,
        "sqrt": math.sqrt,
        "ceil": math.ceil,
        "floor": math.floor,
        "pi": math.pi,
        "to_bps": _to_bps,
        "to_seconds": _to_seconds,
        "to_meters": _to_meters,
        "db_to_linear": _db_to_linear,
        "linear_to_db": _linear_to_db,
    }
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<sandbox>", "exec"), ns, ns)
    except Exception as exc:
        return SandboxResult(ok=False, value=None, stdout=buf.getvalue(), error=f"{type(exc).__name__}: {exc}")

    val = ns.get("result", None)
    if val is None:
        for alt in ("ans", "res", "answer"):
            if ns.get(alt) is not None:
                val = ns[alt]
                break
    return _parse_sandbox_output(val, buf.getvalue())


def run_python_sandbox(code: str, timeout_s: float = 5.0) -> SandboxResult:
    """Validate and run generated Python calculation code safely (in-process fast path or isolated subprocess)."""
    ok, err = validate_code_ast(code)
    if not ok:
        return SandboxResult(ok=False, value=None, stdout="", error=err)

    if _is_simple_loop_free(code):
        return _run_in_process(code)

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

    return _parse_sandbox_output(payload.get("result"), str(payload.get("stdout", "")))


_SUPERSCRIPT_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SCI_NOTATION_RE = re.compile(
    r"(?:([-+]?\d+(?:[.,]\d+)?)\s*(?:×|x|\*|·)\s*)?10\s*(?:\^|\*\*)\s*([-+]?\d+)",
    re.IGNORECASE | re.UNICODE,
)


def extract_numbers_with_units(text: str) -> list[Tuple[float, Optional[str], Optional[float]]]:
    """Extract (raw_value, unit_str, base_si_value) tuples from text."""
    results: list[Tuple[float, Optional[str], Optional[float]]] = []
    # Normalize Greek mu (U+03BC) and micro sign (U+00B5) so μs and µs match identically
    norm_text = (text or "").replace("\u03bc", "\u00b5")
    # Convert Unicode superscript exponents (e.g. 10⁶ -> 10^6) before numeric parsing
    norm_text = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        lambda m: "^" + m.group(1).translate(_SUPERSCRIPT_TRANS),
        norm_text,
    )
    # Convert textbook scientific notation (e.g. 3.0 × 10^7 -> 3.0e7, 10^6 -> 1e6)
    norm_text = _SCI_NOTATION_RE.sub(
        lambda m: f"{(m.group(1) or '1').replace(',', '.')}e{m.group(2)}",
        norm_text,
    )
    for m in _NUM_UNIT_RE.finditer(norm_text):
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
    raw_str: Optional[str] = None,
) -> Tuple[Optional[str], float]:
    """Match a computed number (or binary code string) against multiple-choice options."""
    if not options:
        return None, 0.0

    if raw_str:
        target = raw_str.strip()
        for key, text in options.items():
            if target in str(text).split():
                return key, 0.99

    computed_dim: Optional[str] = None
    computed_base: Optional[float] = None
    if computed_unit and computed_unit.lower() in UNIT_FACTORS:
        computed_dim, factor = UNIT_FACTORS[computed_unit.lower()]
        computed_base = computed_val * factor

    best_key: Optional[str] = None
    best_rel_err = float("inf")

    for key, text in options.items():
        extracted = extract_numbers_with_units(str(text))
        for raw_val, opt_unit, opt_base in extracted:
            # Candidate comparisons: raw-to-raw, and base-SI if dimensions align
            candidates = [(computed_val, raw_val)]
            if computed_base is not None and opt_base is not None and opt_unit in UNIT_FACTORS:
                if UNIT_FACTORS[opt_unit][0] == computed_dim:
                    candidates.append((computed_base, opt_base))
            elif opt_unit == "%" and 0.0 <= computed_val <= 1.0:
                candidates.append((computed_val * 100.0, raw_val))
            elif opt_base is not None:
                # Try matching computed_val directly as SI base against option's SI base
                candidates.append((computed_val, opt_base))

            for a, b in candidates:
                denom = max(abs(b), abs(a), 1e-9)
                rel_err = abs(a - b) / denom
                if rel_err < best_rel_err:
                    best_rel_err = rel_err
                    best_key = key

    if best_key is None or best_rel_err > 0.08:
        return None, 0.0
    confidence = max(0.5, min(0.99, 1.0 - best_rel_err * 5.0))
    return best_key, round(confidence, 4)
