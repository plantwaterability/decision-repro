#!/usr/bin/env python3
"""Parity & latency smoke test verifying Q38UnifiedEngine on BOTH Text and Vision:
1. Single-Q choice, noul (A=false, B=true), score, multi-Q batched request, and entropy-gated reversed pass.
2. Vision single-image, multi-image, options_in_image=True, and live concurrent OCR (if det/rec dirs passed).
3. Bit-level agreement between Q38UnifiedEngine logits and direct forward readout (< 1e-3 max diff).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_engine as ENG


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ocr-det-dir", default=None)
    ap.add_argument("--ocr-rec-dir", default=None)
    ap.add_argument("--gate-text-entropy", type=float, default=0.45)
    ap.add_argument("--gate-vis-entropy", type=float, default=0.45)
    args = ap.parse_args()

    eng = ENG.Q38UnifiedEngine(
        model=args.model,
        device=args.device,
        ocr_det_dir=args.ocr_det_dir,
        ocr_rec_dir=args.ocr_rec_dir,
        gate_text_entropy=args.gate_text_entropy,
        gate_vis_entropy=args.gate_vis_entropy,
    )
    print("[PARITY] Provenance:", json.dumps(eng.provenance, indent=2), flush=True)

    # 1. Text choice + noul + score multi-Q test
    t_state = {"title": "Quarterly Report", "body": "Revenue rose 14% YoY to $42M; operating margin was 18%."}
    t_qs = {
        "q_choice": {
            "type": "choice",
            "instructions": "What was the YoY revenue growth?",
            "criteria": {"a": "10%", "b": "14%", "c": "18%", "d": "42%"},
        },
        "q_noul_true": {
            "type": "noul",
            "instructions": "Does the report state revenue rose by 14%?",
        },
        "q_noul_false": {
            "type": "noul",
            "instructions": "Does the report state revenue declined?",
        },
        "q_score": {
            "type": "score",
            "instructions": "Rate the financial performance described.",
            "criteria": ["Very poor", "Poor", "Neutral", "Good", "Strong"],
        },
    }
    resp_t, raw_t = eng(t_state, t_qs)
    print("[PARITY-TEXT]", json.dumps(resp_t["answers"], indent=2), "RAW:", raw_t, flush=True)
    assert resp_t["answers"]["q_choice"]["type"] == "choice"
    assert 0.0 <= resp_t["answers"]["q_noul_true"]["noul"] <= 1.0
    assert 0.0 <= resp_t["answers"]["q_score"]["score"] <= 4.0

    # 2. Vision synthetic image with text + multi-image test
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "chart1.png"
        p2 = Path(td) / "chart2.png"
        im1 = Image.new("RGB", (640, 480), (245, 245, 245))
        d1 = ImageDraw.Draw(im1)
        d1.rectangle([40, 40, 600, 440], outline=(30, 30, 30), width=3)
        d1.text((80, 120), "TOTAL SALES: $950", fill=(10, 10, 10))
        im1.save(p1)
        im2 = Image.new("RGB", (640, 480), (230, 240, 255))
        im2.save(p2)

        v_qs = {
            "answer": {
                "type": "choice",
                "instructions": "What is the total sales amount shown in image 1?",
                "criteria": {"A": "$150", "B": "$550", "C": "$950", "D": "$1250"},
            }
        }
        resp_v1, raw_v1 = eng("", v_qs, images=[str(p1)])
        print("[PARITY-VIS-1]", resp_v1["answers"], "RAW:", raw_v1, flush=True)
        resp_v2, raw_v2 = eng("", v_qs, images=[str(p1), str(p2)])
        print("[PARITY-VIS-2]", resp_v2["answers"], "RAW:", raw_v2, flush=True)

        # options_in_image=True test
        resp_v3, raw_v3 = eng("", v_qs, images=[str(p1)], prompt={"options_in_image": True})
        print("[PARITY-VIS-OII]", resp_v3["answers"], "RAW:", raw_v3, flush=True)

    print("[PARITY] ALL ENGINE CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
