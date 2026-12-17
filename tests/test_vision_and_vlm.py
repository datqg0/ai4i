import io
import sys
import types
from pathlib import Path
from PIL import Image
import pytest

from src.config import Settings
from src.vision import OfflineVLM


def _make_png_bytes(width: int, height: int) -> bytes:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_vlm_disabled_or_missing_dir_stays_disabled(tmp_path: Path):
    v1 = OfflineVLM(Settings(vlm_enabled=False, models_dir=tmp_path))
    assert not v1.enabled
    assert v1.describe_diagram(_make_png_bytes(100, 100)) == ""

    v2 = OfflineVLM(Settings(vlm_enabled=True, models_dir=tmp_path))
    assert not v2.enabled


def test_vlm_parameter_budget_guard(tmp_path: Path):
    bad = Settings(models_dir=tmp_path, vlm_enabled=True, vlm_params_b=2.5, rerank_enabled=True)
    assert bad.total_params_b() >= 7.0
    with pytest.raises(ValueError, match="7.0B"):
        OfflineVLM(bad)


def test_prepare_image_downsizes_and_upscales_safely():
    assert OfflineVLM._prepare_image(b"invalid-image") is None

    huge = OfflineVLM._prepare_image(_make_png_bytes(2048, 1024), max_side=1024)
    assert huge is not None and max(huge.size) == 1024

    tiny = OfflineVLM._prepare_image(_make_png_bytes(400, 140), max_side=1024, min_side=280)
    assert tiny is not None and tiny.size[1] == 280 and tiny.size[0] == 800


def test_llamacpp_vlm_missing_mmproj_returns_disabled(tmp_path: Path):
    vlm_dir = tmp_path / "vlm"
    vlm_dir.mkdir()
    (vlm_dir / "model.gguf").write_bytes(b"GGUF")

    fake_llama_mod = types.ModuleType("llama_cpp")
    fake_llama_mod.Llama = object
    fake_llama_mod.llama_supports_gpu_offload = lambda: False
    fake_chat_mod = types.ModuleType("llama_cpp.llama_chat_format")
    fake_chat_mod.MTMDChatHandler = object

    old_llama = sys.modules.get("llama_cpp")
    old_chat = sys.modules.get("llama_cpp.llama_chat_format")
    sys.modules["llama_cpp"] = fake_llama_mod
    sys.modules["llama_cpp.llama_chat_format"] = fake_chat_mod
    try:
        v = OfflineVLM(Settings(models_dir=tmp_path, vlm_enabled=True, vlm_backend="llamacpp"))
        assert not v.enabled
    finally:
        if old_llama is not None:
            sys.modules["llama_cpp"] = old_llama
        else:
            sys.modules.pop("llama_cpp", None)
        if old_chat is not None:
            sys.modules["llama_cpp.llama_chat_format"] = old_chat
        else:
            sys.modules.pop("llama_cpp.llama_chat_format", None)


def test_llamacpp_vlm_gpu_fallback_and_describe(tmp_path: Path):
    vlm_dir = tmp_path / "vlm"
    vlm_dir.mkdir()
    (vlm_dir / "qwen3vl.gguf").write_bytes(b"GGUF")
    (vlm_dir / "mmproj-qwen3vl.gguf").write_bytes(b"GGUF")

    seen_calls = []

    class FakeHandler:
        def __init__(self, clip_model_path, verbose=False, use_gpu=True):
            self.use_gpu = use_gpu

    class FakeLlama:
        def __init__(self, model_path, chat_handler, n_ctx, n_gpu_layers, verbose=False):
            seen_calls.append(("init", n_gpu_layers, chat_handler.use_gpu))
            if n_gpu_layers != 0:
                raise RuntimeError("Out of VRAM")

        def create_chat_completion(self, messages, max_tokens=180, temperature=0.0, repeat_penalty=1.0):
            seen_calls.append(("chat", max_tokens, repeat_penalty, messages[0]["content"][0]["type"]))
            return {"choices": [{"message": {"content": "Sơ đồ nối vào đường trục chung."}}]}

    fake_llama_mod = types.ModuleType("llama_cpp")
    fake_llama_mod.Llama = FakeLlama
    fake_llama_mod.llama_supports_gpu_offload = lambda: True
    fake_chat_mod = types.ModuleType("llama_cpp.llama_chat_format")
    fake_chat_mod.MTMDChatHandler = FakeHandler

    old_llama = sys.modules.get("llama_cpp")
    old_chat = sys.modules.get("llama_cpp.llama_chat_format")
    sys.modules["llama_cpp"] = fake_llama_mod
    sys.modules["llama_cpp.llama_chat_format"] = fake_chat_mod
    try:
        v = OfflineVLM(
            Settings(
                models_dir=tmp_path,
                vlm_enabled=True,
                vlm_backend="llamacpp",
                vlm_gpu_layers=-1,
            )
        )
        assert v.enabled and v.mode == "llamacpp"
        desc = v.describe_diagram(_make_png_bytes(320, 240), question="Sơ đồ gì?")
        assert "đường trục chung" in desc
        assert ("init", -1, True) in seen_calls
        assert ("init", 0, False) in seen_calls
        assert ("chat", 180, 1.15, "image_url") in seen_calls

        # Repeated describe_diagram call on identical (image, question) hits cache
        img_bytes = _make_png_bytes(320, 240)
        d1 = v.describe_diagram(img_bytes, question="Câu hỏi lặp?")
        d2 = v.describe_diagram(img_bytes, question="Câu hỏi lặp?")
        assert d1 == d2
        chat_calls = [c for c in seen_calls if c[0] == "chat"]
        assert len(chat_calls) == 2
    finally:
        if old_llama is not None:
            sys.modules["llama_cpp"] = old_llama
        else:
            sys.modules.pop("llama_cpp", None)
        if old_chat is not None:
            sys.modules["llama_cpp.llama_chat_format"] = old_chat
        else:
            sys.modules.pop("llama_cpp.llama_chat_format", None)
