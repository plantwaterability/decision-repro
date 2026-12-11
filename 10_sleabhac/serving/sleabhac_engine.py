"""Decision Index unified Text + Vision engine for sleabhac (Qwen/Qwen3.8-27B).

Zero-option entrypoint (`sleabhac_engine:Engine`) serving both Decision Index Text 0.3/0.4
and Vision 0.3 from one single checkpoint:
- Bidirectional full-attention on all 16 full-attention layers (48 Gated DeltaNet layers causal).
- 2-pass damped mid-layer refinement loop on layers [24, 44) (loop_eta = 0.22474).
- Calibrated 255-way FP32 linear readout (`readout.safetensors`, held-out temperature T = 0.97).
- Context-first shared-prefix `TwoPassLoopCache` for multi-question Text requests (`use_prefix_cache=True`).
- Entropy-gated reversed-option 2nd pass on uncertain Text choice questions (`gate_text_entropy=0.25`).
- Concurrent ONNX-GPU PP-OCRv5 (`ORT_ALGO=HEURISTIC`) on Vision requests only (zero OCR on Text).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("ORT_ALGO", "HEURISTIC")

import q38_engine as _q38_engine  # noqa: E402

OCR_DET_REPO = ("PaddlePaddle/PP-OCRv5_mobile_det_onnx", "e6f4fa85f00e168c862bc462aebca69eef9b3d3d")
OCR_REC_REPO = ("PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx", "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b")


def _resolve_ocr_dirs(ckpt_dir: Path, ocr_det_dir: str | None, ocr_rec_dir: str | None) -> tuple[str, str]:
    if ocr_det_dir and ocr_rec_dir:
        return str(ocr_det_dir), str(ocr_rec_dir)
    local_det = ckpt_dir / "ocr_models_onnx" / "PP-OCRv5_mobile_det"
    local_rec = ckpt_dir / "ocr_models_onnx" / "en_PP-OCRv5_mobile_rec"
    if (local_det / "inference.onnx").is_file() and (local_rec / "inference.onnx").is_file():
        return str(local_det), str(local_rec)
    from huggingface_hub import snapshot_download

    det = snapshot_download(OCR_DET_REPO[0], revision=OCR_DET_REPO[1])
    rec = snapshot_download(OCR_REC_REPO[0], revision=OCR_REC_REPO[1])
    return str(det), str(rec)


class SleabhacEngine(_q38_engine.Q38UnifiedEngine):
    name = "sleabhac"

    def __init__(
        self,
        model: str | None = None,
        device: str = "cuda:0",
        temperature: float | None = None,
        image_root: str | None = None,
        gate_text_entropy: float = 0.25,
        gate_vis_entropy: float = 0.0,
        use_prefix_cache: bool = True,
        ocr_det_dir: str | None = None,
        ocr_rec_dir: str | None = None,
        ocr_device: str = "gpu:0",
        label: str | None = "sleabhac",
        **options: Any,
    ):
        ckpt_dir = Path(model) if model else HERE
        det_dir, rec_dir = _resolve_ocr_dirs(ckpt_dir, ocr_det_dir, ocr_rec_dir)
        super().__init__(
            model=str(ckpt_dir),
            device=device,
            temperature=temperature,
            image_root=image_root,
            gate_text_entropy=gate_text_entropy,
            gate_vis_entropy=gate_vis_entropy,
            use_prefix_cache=use_prefix_cache,
            ocr_det_dir=det_dir,
            ocr_rec_dir=rec_dir,
            ocr_device=ocr_device,
            label=label,
            **options,
        )


Engine = SleabhacEngine
