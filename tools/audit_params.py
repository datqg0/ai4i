"""Exact parameter count auditor for all inference-time weights (strictly <= 7,000,000,000)."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional

MAX_PARAMS_EXACT = 7_000_000_000
TESSERACT_OCR_PARAMS_EXACT = 10_000_000

WEIGHT_SUFFIXES = {".safetensors", ".gguf", ".bin", ".pt", ".pth"}

# GGUF value types (spec v1/v2/v3)
_GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def count_safetensors_params(path: Path) -> int:
    """Count exact parameter count from a .safetensors file header without loading tensors."""
    with path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) < 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", len_bytes)
        if header_len <= 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header_raw = f.read(header_len)
        if len(header_raw) < header_len:
            raise ValueError(f"Incomplete safetensors JSON header in {path}")
    header = json.loads(header_raw.decode("utf-8"))
    total = 0
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        shape = meta.get("shape")
        if isinstance(shape, list):
            total += math.prod(int(d) for d in shape) if shape else 1
    return int(total)


def _gguf_read_str(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_skip_value(f: BinaryIO, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[vtype], 1)
        return
    if vtype == 8:  # STRING
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
        return
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _gguf_skip_value(f, elem_type)
        return
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def count_gguf_params(path: Path) -> int:
    """Count exact parameters from a GGUF binary header (tensor dimensions)."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        (version,) = struct.unpack("<I", f.read(4))
        if version not in (1, 2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")
        if version == 1:
            tensor_count, kv_count = struct.unpack("<II", f.read(8))
        else:
            tensor_count, kv_count = struct.unpack("<QQ", f.read(16))

        for _ in range(kv_count):
            _gguf_read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            _gguf_skip_value(f, vtype)

        total = 0
        for _ in range(tensor_count):
            _gguf_read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            f.seek(4 + 8, 1)  # ggml_type (uint32) + offset (uint64)
            total += math.prod(int(d) for d in dims) if dims else 1
        return int(total)


def _count_torch_bin_params(path: Path) -> int:
    import torch  # type: ignore

    obj = torch.load(str(path), map_location="meta", weights_only=True)
    if isinstance(obj, dict):
        state = obj.get("state_dict", obj)
        if isinstance(state, dict):
            return sum(int(v.numel()) for v in state.values() if hasattr(v, "numel"))
    return 0


def count_model_dir_params(model_dir: Path) -> Dict[str, Any]:
    """Count exact parameters for a single model directory without loading weights to GPU."""
    info: Dict[str, Any] = {
        "path": str(model_dir),
        "name": model_dir.name,
        "params_exact": 0,
        "format": "none",
        "files": [],
    }
    if not model_dir.exists() or not model_dir.is_dir():
        return info

    # 1. Safetensors (prefer index.json to avoid double counting)
    index_json = model_dir / "model.safetensors.index.json"
    st_files = sorted(model_dir.glob("*.safetensors"))
    if index_json.exists():
        try:
            idx_data = json.loads(index_json.read_text(encoding="utf-8"))
            wmap = idx_data.get("weight_map", {})
            shard_names = sorted({str(v) for v in wmap.values()})
            shards = [model_dir / s for s in shard_names if (model_dir / s).exists()]
            if shards:
                st_files = shards
        except Exception:
            pass

    if st_files:
        total = sum(count_safetensors_params(p) for p in st_files)
        info["params_exact"] = int(total)
        info["format"] = "safetensors"
        info["files"] = [p.name for p in st_files]
        return info

    # 2. GGUF
    gguf_files = sorted(model_dir.glob("*.gguf"))
    if gguf_files:
        total = 0
        warnings: List[str] = []
        for p in gguf_files:
            try:
                total += count_gguf_params(p)
            except Exception as exc:
                warnings.append(f"{p.name}: {exc}")
        info["params_exact"] = int(total)
        info["format"] = "gguf"
        info["files"] = [p.name for p in gguf_files]
        if warnings:
            info["warnings"] = warnings
        return info

    # 3. PyTorch .bin / .pt fallback
    bin_files = sorted(
        list(model_dir.glob("*.bin")) + list(model_dir.glob("*.pt")) + list(model_dir.glob("*.pth"))
    )
    if bin_files:
        total = 0
        warnings = []
        for p in bin_files:
            try:
                total += _count_torch_bin_params(p)
            except Exception as exc:
                warnings.append(f"{p.name}: {exc}")
        info["params_exact"] = int(total)
        info["format"] = "pytorch_bin"
        info["files"] = [p.name for p in bin_files]
        if warnings:
            info["warnings"] = warnings
        return info

    return info


def _find_unmerged_loras(models_dir: Path) -> List[str]:
    found: List[str] = []
    if not models_dir.exists():
        return found
    for cfg in models_dir.rglob("adapter_config.json"):
        found.append(str(cfg.parent))
    for gguf in models_dir.rglob("*lora*.gguf"):
        found.append(str(gguf))
    return sorted(set(found))


def audit_models_dir(
    models_dir: Path,
    include_tesseract: bool = True,
    ocr_params_exact: int = TESSERACT_OCR_PARAMS_EXACT,
    reject_unmerged_lora: bool = False,
) -> Dict[str, Any]:
    """Audit all model directories under models_dir against the strict 7,000,000,000 limit."""
    entries: List[Dict[str, Any]] = []
    has_weights = False

    if models_dir.exists():
        subdirs = sorted(p for p in models_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        for sub in subdirs:
            if sub.name == "adapters":
                continue
            item = count_model_dir_params(sub)
            if item["params_exact"] > 0 or item["files"]:
                has_weights = True
                entries.append(item)

    if include_tesseract:
        entries.append(
            {
                "path": "system:tesseract-ocr-vie",
                "name": "tesseract-ocr-vie",
                "params_exact": int(ocr_params_exact),
                "format": "lstm",
                "files": [],
            }
        )

    total_exact = sum(int(e["params_exact"]) for e in entries)
    unmerged_loras = _find_unmerged_loras(models_dir)
    compliant = total_exact <= MAX_PARAMS_EXACT
    if reject_unmerged_lora and unmerged_loras:
        compliant = False

    return {
        "models_dir": str(models_dir),
        "models": entries,
        "has_weights": has_weights,
        "total_params_exact": int(total_exact),
        "total_params_b": round(total_exact / 1e9, 4),
        "limit_params_exact": MAX_PARAMS_EXACT,
        "margin_params_exact": MAX_PARAMS_EXACT - int(total_exact),
        "unmerged_lora_paths": unmerged_loras,
        "compliant": bool(compliant),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit total exact model parameters <= 7,000,000,000")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if limit exceeded or missing weights")
    parser.add_argument("--allow-empty", action="store_true", help="Allow empty models/ directory during CI builds")
    parser.add_argument("--reject-unmerged-lora", action="store_true", help="Fail if unmerged LoRA files are found")
    parser.add_argument("--no-tesseract", action="store_true", help="Exclude Tesseract LSTM parameter budget")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON audit report")
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir)
    report = audit_models_dir(
        models_dir,
        include_tesseract=not args.no_tesseract,
        reject_unmerged_lora=args.reject_unmerged_lora,
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Audit [{models_dir}]: total={report['total_params_exact']:,} "
        f"({report['total_params_b']:.4f}B) / limit={MAX_PARAMS_EXACT:,} | "
        f"has_weights={report['has_weights']} | compliant={report['compliant']}"
    )
    for m in report["models"]:
        print(f"  - {m['name']} ({m['format']}): {m['params_exact']:,}")
    if report["unmerged_lora_paths"]:
        print(f"  ! Unmerged LoRA detected: {report['unmerged_lora_paths']}")

    if args.strict:
        if not report["has_weights"] and not args.allow_empty:
            print("ERROR: No model weights found in models_dir (use --allow-empty to permit).", file=sys.stderr)
            return 1
        if not report["compliant"]:
            print("ERROR: Parameter audit FAILED compliance check!", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
