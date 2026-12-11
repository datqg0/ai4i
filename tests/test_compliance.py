import re
from pathlib import Path

import pytest

from src.config import Settings
from src.vision import OfflineVLM

FORBIDDEN_EXTERNAL_PATTERNS = [
    re.compile(r"\bopenai\b", re.I),
    re.compile(r"\banthropic\b", re.I),
    re.compile(r"\brequests\b", re.I),
    re.compile(r"\bhttpx\b", re.I),
    re.compile(r"\bgoogle\.genai\b", re.I),
]


def test_no_external_api_references_in_src():
    src_dir = Path(__file__).resolve().parent.parent / "src"
    for py_file in src_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for pat in FORBIDDEN_EXTERNAL_PATTERNS:
            assert not pat.search(content), f"Forbidden external API pattern {pat.pattern} found in {py_file.name}"


def test_parameter_budget_strictly_under_7b():
    settings = Settings()
    assert settings.total_params_b() < 7.0
    # Adding a huge VLM must be rejected
    bad_settings = Settings(vlm_enabled=True, vlm_params_b=3.0)
    with pytest.raises(ValueError, match="7.0B"):
        OfflineVLM(bad_settings)
