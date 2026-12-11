"""Vietnamese text normalization, tokenization, and glossary correction utilities."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Iterable, List, Sequence

try:
    from unidecode import unidecode as _unidecode
except ImportError:  # pragma: no cover
    _unidecode = None

try:
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz import process as _rf_process
except ImportError:  # pragma: no cover
    _rf_fuzz = None
    _rf_process = None


_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹà-ỹ_/.-]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_unicode(text: str) -> str:
    """Normalize Vietnamese text to NFC and collapse redundant spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def strip_accents(text: str) -> str:
    """Convert Vietnamese text into lowercase ASCII-folded form for OCR-resilient BM25."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("đ", "d").replace("Đ", "D")
    if _unidecode is not None:
        return _unidecode(text).lower()
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def tokenize_vi(text: str, fold_accents: bool = False) -> List[str]:
    """Tokenize Vietnamese technical text while preserving hyphenated standards (e.g., 10BASE-T, RS-485)."""
    norm = normalize_unicode(text)
    if fold_accents:
        norm = strip_accents(norm)
    else:
        norm = norm.lower()
    raw_tokens = _WORD_RE.findall(norm)
    tokens: List[str] = []
    for tok in raw_tokens:
        tok = tok.strip(".,;:/")
        if not tok:
            continue
        tokens.append(tok)
        if "-" in tok and len(tok) > 3:
            for part in tok.split("-"):
                if part:
                    tokens.append(part)
    return tokens


def fix_contextual_ocr_digits(token: str) -> str:
    """Fix common OCR digit/letter confusions (O/0, l/1, S/5) only inside numeric-looking tokens."""
    if not token:
        return token
    has_digit = any(ch.isdigit() for ch in token)
    if not has_digit:
        return token
    # Only fix tokens that are mostly numeric/unit-like or pure misread numbers (e.g., 1O0 -> 100, l0BASE -> avoid breaking 10BASE)
    m = re.fullmatch(r"([0-9OlIS]+)(ms|us|µs|s|m|km|kbps|mbps|bps|hz|khz|mhz|v|ma|a)?", token, re.IGNORECASE)
    if not m:
        return token
    num_part, unit_part = m.group(1), m.group(2) or ""
    trans = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5"})
    return num_part.translate(trans) + unit_part


def _best_fuzzy_match(tok: str, candidates: Sequence[str], thr: int) -> str | None:
    if not candidates:
        return None
    if _rf_process is not None and _rf_fuzz is not None:
        match = _rf_process.extractOne(tok, candidates, scorer=_rf_fuzz.ratio, score_cutoff=thr)
        return match[0] if match else None
    best_cand = None
    best_score = float(thr)
    tok_low = tok.lower()
    for cand in candidates:
        score = SequenceMatcher(None, tok_low, cand.lower()).ratio() * 100.0
        if score >= best_score:
            best_score = score
            best_cand = cand
    return best_cand


def fix_terms_with_glossary(text: str, glossary_terms: Iterable[str], thr: int = 88) -> str:
    """Correct OCR term typos using a domain glossary without altering numbers or units."""
    terms = [t.strip() for t in glossary_terms if t and len(t.strip()) >= 4]
    if not text:
        return ""
    term_set_lower = {t.lower(): t for t in terms}
    out_lines: List[str] = []
    for line in text.splitlines():
        fixed_tokens: List[str] = []
        for raw_tok in line.split():
            tok = fix_contextual_ocr_digits(raw_tok)
            stripped = tok.strip(",.;:()[]{}")
            if len(stripped) < 4 or any(ch.isdigit() for ch in stripped) or not terms:
                fixed_tokens.append(tok)
                continue
            if stripped.lower() in term_set_lower:
                fixed_tokens.append(tok)
                continue
            cand = _best_fuzzy_match(stripped, terms, thr)
            if cand is not None:
                fixed_tokens.append(tok.replace(stripped, cand, 1))
            else:
                fixed_tokens.append(tok)
        out_lines.append(" ".join(fixed_tokens))
    return "\n".join(out_lines)
