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


def test_match_numeric_scientific_notation():
    opts = {"A": "1.5 × 10^7 bit/s", "B": "3.0 × 10^7 bit/s", "C": "6.0 × 10^7 bit/s"}
    k, conf = match_numeric_to_option(3e7, opts, computed_unit="bit/s")
    assert k == "B" and conf > 0.95

    opts_sup = {"A": "10⁵ Hz", "B": "10⁶ Hz", "C": "1.5 × 10⁻⁶ s"}
    k2, _ = match_numeric_to_option(1_000_000.0, {"A": "10⁵ Hz", "B": "10⁶ Hz"}, computed_unit="Hz")
    assert k2 == "B"
    k3, _ = match_numeric_to_option(1.5e-6, {"A": "1.5 × 10⁻⁶ s", "B": "15 × 10⁻⁶ s"}, computed_unit="s")
    assert k3 == "A"
    # Ensure ordinary numbers starting with 10 are NOT corrupted
    k4, _ = match_numeric_to_option(1024.0, {"A": "1000", "B": "1024"}, computed_unit=None)
    assert k4 == "B"


def test_fast_in_process_sandbox_and_expanded_units():
    import time

    t0 = time.perf_counter()
    res = run_python_sandbox("sn = db_to_linear(60)\nans = 5e6 * log2(1 + sn)", timeout_s=5.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.ok and res.value is not None
    assert abs(res.value - 5e6 * 19.931568569) < 1e3
    assert elapsed_ms < 50.0  # In-process path runs in <1ms (no subprocess overhead)

    # Expanded units + boundary safety ('100 ms' != 'm', '10 bit' != 'b')
    k_res, _ = match_numeric_to_option(220.0, {"A": "120 Ω", "B": "0.22 kΩ", "C": "1 MΩ"}, computed_unit="ohm")
    assert k_res == "B"
    k_rate, _ = match_numeric_to_option(8000.0, {"A": "1 kB/s", "B": "10 kB/s"}, computed_unit="bit/s")
    assert k_rate == "A"
    k_curr, _ = match_numeric_to_option(0.02, {"A": "20 mA", "B": "200 mA"}, computed_unit="a")
    assert k_curr == "A"
    k_time, _ = match_numeric_to_option(0.1, {"A": "100 ms", "B": "100 m"}, computed_unit="s")
    assert k_time == "A"
