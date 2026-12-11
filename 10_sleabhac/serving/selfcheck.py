"""Verify the sleabhac runtime environment on one GPU: OpenCV, PyTorch CUDA, flash-linear-attention,
ONNX Runtime CUDAExecutionProvider + PP-OCRv5 live OCR, and repository files.

Usage:
  uv run --frozen python selfcheck.py
  uv run --frozen python selfcheck.py --load-engine   # also loads weights & runs Text + Vision smoke tests
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("ORT_ALGO", "HEURISTIC")


def fail(msg: str) -> None:
    print("selfcheck: FAILED: " + msg, file=sys.stderr)
    sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-engine", action="store_true", help="Also load sleabhac weights and run Text + Vision smoke calls")
    args = ap.parse_args()

    try:
        import cv2  # noqa: F401
    except ImportError as e:
        fail(f"OpenCV does not import ({e}); install system packages libgl1 and libglib2.0-0")

    try:
        import torch
    except ImportError as e:
        fail(f"torch does not import ({e}); run `uv sync --frozen`")
    if not torch.cuda.is_available():
        fail("torch sees no CUDA GPU")

    x = torch.randn(4, 3, 64, 64, device="cuda:0", dtype=torch.bfloat16)
    y = torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device="cuda:0", dtype=torch.bfloat16))
    torch.cuda.synchronize()
    if not bool(torch.isfinite(y.float()).all()):
        fail("GPU bfloat16 conv2d produced non-finite values")

    try:
        import fla  # noqa: F401
    except ImportError as e:
        fail(f"flash-linear-attention does not import ({e})")

    try:
        import onnxruntime as ort
    except ImportError as e:
        fail(f"onnxruntime does not import ({e})")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        fail(f"CUDAExecutionProvider missing from onnxruntime providers: {ort.get_available_providers()}")

    required = [
        "config.json",
        "model.safetensors.index.json",
        "q38_config.json",
        "readout.safetensors",
        "sleabhac_engine.py",
        "q38_engine.py",
        "q38_layout.py",
        "q38_loop.py",
        "q38_ocr.py",
    ]
    missing = [f for f in required if not (HERE / f).is_file()]
    if missing:
        fail(f"missing required files: {missing}")

    idx = json.loads((HERE / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    missing_shards = [s for s in shards if not (HERE / s).is_file()]
    if missing_shards:
        fail(f"missing {len(missing_shards)}/{len(shards)} weight shards, e.g. {missing_shards[:3]}")

    import sleabhac_engine as ENG
    import q38_ocr as OCR
    from PIL import Image, ImageDraw, ImageFont

    det_dir, rec_dir = ENG._resolve_ocr_dirs(HERE, None, None)
    ocr = OCR.LiveOCREngine(det_dir=det_dir, rec_dir=rec_dir, device="gpu:0")
    try:
        im = Image.new("RGB", (640, 160), (255, 255, 255))
        try:
            font = ImageFont.load_default(size=48)
        except TypeError:
            font = ImageFont.load_default()
        ImageDraw.Draw(im).text((30, 50), "SLEABHAC 2026", fill=(0, 0, 0), font=font)
        txt, ocr_ms = ocr.run_pil(im)
        if "2026" not in txt:
            fail(f"live ONNX-GPU PP-OCRv5 read {txt!r} instead of containing '2026'")
    finally:
        ocr.close()

    if args.load_engine:
        eng = ENG.Engine()
        res_t, raw_t = eng(
            {"text": "Water boils at 100 degrees Celsius at standard atmospheric pressure."},
            {
                "q1": {
                    "type": "choice",
                    "instructions": "At what temperature does water boil at standard pressure?",
                    "criteria": {"A": "0 C", "B": "50 C", "C": "100 C", "D": "212 C"},
                }
            },
        )
        assert res_t["answers"]["q1"]["choice"] == "C", f"Text smoke failed: {res_t}"
        res_v, raw_v = eng(
            "",
            {
                "q1": {
                    "type": "choice",
                    "instructions": "What number is shown in the image?",
                    "criteria": {"A": "1999", "B": "2026", "C": "3000", "D": "4040"},
                }
            },
            images=[im],
        )
        assert res_v["answers"]["q1"]["choice"] == "B", f"Vision smoke failed: {res_v}"
        print(
            f"selfcheck: engine smoke OK (text={raw_t['engine_ms']}ms, vision={raw_v['engine_ms']}ms, ocr={raw_v['ocr_ms']}ms)"
        )

    print(
        f"selfcheck: passed (torch {torch.__version__}, ort {ort.__version__}, "
        f"{torch.cuda.get_device_name(0)}, {len(shards)} shards present, OCR={txt!r} in {ocr_ms:.1f}ms)"
    )


if __name__ == "__main__":
    main()
