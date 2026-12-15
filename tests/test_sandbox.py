from src.sandbox import match_numeric_to_option, run_python_sandbox, validate_code_ast


def test_sandbox_valid_math():
    code = "rate = to_bps(10, 'Mbit/s')\nresult = 1.0 / rate * 1e6"
    res = run_python_sandbox(code, timeout_s=5.0)
    assert res.ok
    assert res.value is not None
    assert abs(res.value - 0.1) < 1e-6


def test_sandbox_blocks_unsafe_code():
    for bad in [
        "import os\nresult = 1",
        "from subprocess import run\nresult = 1",
        "result = open('/etc/passwd').read()",
        "x = ().__class__.__bases__",
        "result = __import__('os').listdir('.')",
    ]:
        ok, err = validate_code_ast(bad)
        assert not ok
        assert err
        res = run_python_sandbox(bad, timeout_s=2.0)
        assert not res.ok


def test_sandbox_timeout():
    res = run_python_sandbox("while True:\n    pass", timeout_s=0.5)
    assert not res.ok
    assert res.error == "TimeoutExpired"


def test_match_numeric_with_unit_conversion():
    options = {"A": "0.1 µs", "B": "1 µs", "C": "10 ms", "D": "100 ns"}
    # 1e-7 s == 0.1 us
    k, conf = match_numeric_to_option(1e-7, options, computed_unit="s")
    assert k in {"A", "D"}
    assert conf > 0.8

    opts2 = {"A": "500 kbps", "B": "12 Mbit/s", "C": "100 bps", "D": "1.5 Mbps"}
    k2, _ = match_numeric_to_option(12_000_000, opts2, computed_unit="bit/s")
    assert k2 == "B"

    # Greek mu (U+03BC) should convert just like micro sign (U+00B5)
    opts3 = {"A": "10 \u03bcs", "B": "1 \u03bcs", "C": "2 \u03bcs"}
    k3, c3 = match_numeric_to_option(2e-6, opts3)
    assert k3 == "C" and c3 > 0.9

    # Binary code string result preserves leading zeros
    sb_bin = run_python_sandbox("result = '001'", timeout_s=5.0)
    assert sb_bin.ok and sb_bin.raw_str == "001"
    kb, _ = match_numeric_to_option(0.0, {"A": "001", "B": "010", "C": "100"}, raw_str=sb_bin.raw_str)
    assert kb == "A"
