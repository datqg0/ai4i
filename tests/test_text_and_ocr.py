import base64

from src.config import Settings
from src.ocr import OfflineOCR
from src.text_utils import fix_contextual_ocr_digits, fix_terms_with_glossary, strip_accents, tokenize_vi
from tools.make_image_questions import image_to_base64, render_question_image


def test_vietnamese_tokenization_and_folding():
    txt = "Chuẩn 10BASE-T sử dụng cáp xoắn cặp RS-485."
    toks = tokenize_vi(txt, fold_accents=False)
    assert "10base-t" in toks
    assert "rs-485" in toks
    folded = strip_accents("Mạng truyền thông công nghiệp PROFIBUS-DP")
    assert "mang truyen thong cong nghiep" in folded


def test_contextual_digit_and_glossary_fix():
    assert fix_contextual_ocr_digits("1O0ms") == "100ms"
    assert fix_contextual_ocr_digits("12Mbit/s") == "12Mbit/s"

    glossary = ["PROFIBUS-DP", "Ethernet", "Manchester", "Modbus-RTU"]
    fixed = fix_terms_with_glossary("Chuẩn PR0FIBUS-DP và Ethenet dùng mã Manchesterr 100ms", glossary, thr=82)
    assert "Ethernet" in fixed
    assert "Manchester" in fixed
    assert "100ms" in fixed  # numbers/units must never be altered


def test_ocr_never_crashes_on_bad_inputs():
    ocr = OfflineOCR(Settings(), glossary_terms=["10BASE-T", "PROFIBUS"])
    res_empty = ocr.ocr_bytes(b"")
    assert res_empty.kind == "empty"
    assert res_empty.low_conf

    res_corrupt = ocr.ocr_bytes(b"not-a-valid-image")
    assert res_corrupt.kind == "empty"
    assert res_corrupt.low_conf


def test_synthetic_image_generator_clean_and_noisy():
    img_clean = render_question_image("Câu hỏi kiểm tra 10BASE-T", {"A": "Đúng", "B": "Sai"}, noisy=False)
    img_noisy = render_question_image("Câu hỏi kiểm tra 10BASE-T", {"A": "Đúng", "B": "Sai"}, noisy=True, seed=42)
    b64_clean = image_to_base64(img_clean, noisy=False)
    b64_noisy = image_to_base64(img_noisy, noisy=True, seed=42)
    assert len(base64.b64decode(b64_clean)) > 100
    assert len(base64.b64decode(b64_noisy)) > 100

    ocr = OfflineOCR(Settings())
    decoded = ocr.decode_image_payload({"base64": f"data:image/png;base64,{b64_clean}"})
    assert decoded is not None and len(decoded) > 100


def test_ocr_preprocess_upscales_and_pads_small_strips():
    import numpy as np

    small_strip = np.full((36, 180, 3), 255, dtype=np.uint8)
    proc = OfflineOCR.preprocess(small_strip, max_side=1600)
    # 36 * 2 + 2 * 12 = 96, 180 * 2 + 2 * 12 = 384
    assert proc.shape == (96, 384)
