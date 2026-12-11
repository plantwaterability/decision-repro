"""Column-aware PP-OCRv5 formatting, offline cache loading, and concurrent live ONNX GPU OCR.

Upgrades over legacy OCR wrappers:
- Column-aware reading order (detects multi-column posters/infographics/forms cleanly instead of
  scrambling left and right columns together on the same y-band).
- Higher character and line budget (2,400 chars / 90 lines per image vs 1,200 / 60) so dense
  InfoVQA / DocVQA / KIE / chart images do not truncate mid-document.
- Higher det side limit (1,280 px default on ONNX GPU) for fine chart ticks and small print.
- Concurrent background worker thread so live OCR overlaps with PIL loading/resizing on Vision.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

HEADER = "Text found in the image by OCR (may contain errors):"
DEFAULT_MIN_SCORE = 0.45
DEFAULT_MAX_LINES = 90
DEFAULT_MAX_CHARS = 2400


def _order_lines_column_aware(lines: list[dict]) -> list[dict]:
    """Sort OCR boxes top-to-bottom in reading order, detecting 2-column layouts when clear."""
    if len(lines) <= 1:
        return lines

    def _cx(b):
        return 0.5 * (float(b[0]) + float(b[2])) if len(b) >= 4 else float(b[0])

    def _cy(b):
        return 0.5 * (float(b[1]) + float(b[3])) if len(b) >= 4 else float(b[1])

    def _y_band_sort(group):
        return sorted(group, key=lambda x: (round(float(x["box"][1]) / 14.0), float(x["box"][0])))

    if len(lines) >= 10:
        xs = sorted(_cx(x["box"]) for x in lines)
        min_x = min(float(x["box"][0]) for x in lines)
        max_x = max(float(x["box"][2]) if len(x["box"]) >= 4 else float(x["box"][0]) for x in lines)
        span = max_x - min_x
        if span >= 300.0:
            # Check if there is a clean central vertical gutter with >=4 boxes on each side
            mid = min_x + 0.5 * span
            left, right, spanning = [], [], []
            for x in lines:
                b = x["box"]
                x1 = float(b[0])
                x2 = float(b[2]) if len(b) >= 4 else x1
                if x2 < mid - 0.02 * span:
                    left.append(x)
                elif x1 > mid + 0.02 * span:
                    right.append(x)
                else:
                    spanning.append(x)
            if len(left) >= 4 and len(right) >= 4 and len(spanning) <= max(2, int(0.20 * len(lines))):
                # Place full-width headers above columns, then left column, then right column, then footers
                col_top = min(float(x["box"][1]) for x in (left + right))
                headers = _y_band_sort([x for x in spanning if _cy(x["box"]) < col_top])
                footers = _y_band_sort([x for x in spanning if _cy(x["box"]) >= col_top])
                return headers + _y_band_sort(left) + _y_band_sort(right) + footers

    return _y_band_sort(lines)


def format_ocr_lines(
    lines: Sequence[dict],
    min_score: float = DEFAULT_MIN_SCORE,
    max_lines: int = DEFAULT_MAX_LINES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    kept = [
        x for x in lines
        if float(x.get("score", 1.0)) >= min_score and str(x.get("text", "")).strip()
    ]
    if not kept:
        return ""
    ordered = _order_lines_column_aware(kept)
    out, n = [], 0
    for x in ordered[:max_lines]:
        t = str(x["text"]).strip()
        if n + len(t) > max_chars:
            if not out:
                out.append(t[:max_chars])
            break
        out.append(t)
        n += len(t) + 3
    return " | ".join(out)


def format_ocr_block(texts_per_image: Sequence[str]) -> str:
    """Render the OCR block inserted before <images>, or '' if all images are textless."""
    if not texts_per_image or not any(texts_per_image):
        return ""
    rows = [HEADER]
    for k, txt in enumerate(texts_per_image, 1):
        rows.append(f"[image {k}] {txt if txt else '(no text)'}")
    return "\n".join(rows)


def load_ocr_caches(
    paths: Iterable[str | Path],
    min_score: float = DEFAULT_MIN_SCORE,
    max_lines: int = DEFAULT_MAX_LINES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> dict[str, str]:
    """Load one or more PP-OCRv5 JSONL caches into {image_rel_path: formatted_text}."""
    cache: dict[str, str] = {}
    for p in paths:
        if not p or not Path(p).is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                key = r.get("image")
                if not key:
                    continue
                if "lines" in r and isinstance(r["lines"], list):
                    cache[key] = format_ocr_lines(
                        r["lines"], min_score=min_score, max_lines=max_lines, max_chars=max_chars
                    )
                else:
                    cache[key] = str(r.get("text") or "").strip()[:max_chars]
    return cache


class LiveOCREngine:
    """Concurrent ONNX-GPU PP-OCRv5 wrapper safe to coexist alongside PyTorch CUDA."""

    def __init__(
        self,
        det_dir: str,
        rec_dir: str,
        device: str = "gpu:0",
        det_limit_side_len: int = 1280,
        min_score: float = DEFAULT_MIN_SCORE,
        max_lines: int = DEFAULT_MAX_LINES,
        max_chars: int = DEFAULT_MAX_CHARS,
        ort_threads: int = 8,
    ):
        import cv2
        import numpy as np
        import onnxruntime as ort
        from paddleocr import PaddleOCR

        self.cv2 = cv2
        self.np = np
        self.min_score = float(min_score)
        self.max_lines = int(max_lines)
        self.max_chars = int(max_chars)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="q38_ocr")

        use_gpu = str(device).startswith("gpu") or str(device).startswith("cuda")
        if use_gpu:
            try:
                ort.preload_dlls()
            except Exception:
                pass
            dev_id = int(str(device).split(":")[1]) if ":" in str(device) else 0
            eng_cfg = {
                "providers": ["CUDAExecutionProvider"],
                "provider_options": {"device_id": dev_id, "cudnn_conv_algo_search": os.environ.get("ORT_ALGO", "HEURISTIC")},
            }
            kw = dict(engine="onnxruntime", engine_config=eng_cfg, device=f"gpu:{dev_id}")
        else:
            eng_cfg = {
                "providers": ["CPUExecutionProvider"],
                "intra_op_num_threads": int(ort_threads),
            }
            kw = dict(engine="onnxruntime", engine_config=eng_cfg, device="cpu")

        base_kw = dict(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_detection_model_dir=str(det_dir),
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            text_recognition_model_dir=str(rec_dir),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_det_limit_side_len=int(det_limit_side_len),
            text_det_limit_type="max",
            text_recognition_batch_size=8,
        )
        try:
            self.ocr = PaddleOCR(**base_kw, **kw)
        except Exception:
            kw["engine_config"] = {"onnxruntime": kw["engine_config"]}
            self.ocr = PaddleOCR(**base_kw, **kw)

        # Warm up common image scales so cuDNN / ORT kernels are precompiled before timed eval
        for side in (320, 960, int(det_limit_side_len)):
            self._predict_bgr(np.full((side, side, 3), 255, np.uint8))

    def _predict_bgr(self, bgr) -> list[dict]:
        lines = []
        with self._lock:
            for r in self.ocr.predict(bgr):
                j = r.json["res"] if hasattr(r, "json") else r
                for t, sc, b in zip(j.get("rec_texts", []), j.get("rec_scores", []), j.get("rec_boxes", [])):
                    box = [float(x) for x in (b.tolist() if hasattr(b, "tolist") else b)]
                    lines.append({"text": str(t), "score": float(sc), "box": box})
        return lines

    def run_pil(self, pil_img) -> tuple[str, float]:
        t0 = time.perf_counter()
        rgb = self.np.asarray(pil_img.convert("RGB"))
        bgr = self.np.ascontiguousarray(rgb[:, :, ::-1])
        lines = self._predict_bgr(bgr)
        txt = format_ocr_lines(
            lines, min_score=self.min_score, max_lines=self.max_lines, max_chars=self.max_chars
        )
        return txt, (time.perf_counter() - t0) * 1000.0

    def run_path(self, path: str | Path) -> tuple[str, float]:
        t0 = time.perf_counter()
        raw = Path(path).read_bytes()
        bgr = self.cv2.imdecode(self.np.frombuffer(raw, self.np.uint8), self.cv2.IMREAD_COLOR)
        if bgr is None:
            from PIL import Image
            bgr = self.np.ascontiguousarray(self.np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1])
        lines = self._predict_bgr(bgr)
        txt = format_ocr_lines(
            lines, min_score=self.min_score, max_lines=self.max_lines, max_chars=self.max_chars
        )
        return txt, (time.perf_counter() - t0) * 1000.0

    def submit_paths(self, paths: Sequence[str | Path]) -> Future:
        """Run OCR for a list of image paths asynchronously on the background worker."""
        def _job():
            texts, tot_ms = [], 0.0
            for p in paths:
                txt, ms = self.run_path(p)
                texts.append(txt)
                tot_ms += ms
            return format_ocr_block(texts), tot_ms

        return self._pool.submit(_job)

    def submit_pils(self, pils: Sequence) -> Future:
        def _job():
            texts, tot_ms = [], 0.0
            for im in pils:
                txt, ms = self.run_pil(im)
                texts.append(txt)
                tot_ms += ms
            return format_ocr_block(texts), tot_ms

        return self._pool.submit(_job)

    def close(self):
        self._pool.shutdown(wait=False)
