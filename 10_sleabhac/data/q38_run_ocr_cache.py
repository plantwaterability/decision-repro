#!/usr/bin/env python3
"""Multi-GPU ONNX PP-OCRv5 offline cache builder for any newly added Vision images not already
covered by `ocr_train_ug1.jsonl` (e.g., `open_meme_v4`, `open_chart_infographic_v2`, `DocLayNet`,
`WebSight`, `v3_multi_img`, and held-out blind proxies).

Runs 8 independent GPU workers across 8x H200 -> ~60,000 images in ~3 minutes!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_ocr as OCR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--vis-img-roots", nargs="+", required=True)
    ap.add_argument("--existing-caches", nargs="*", default=[])
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--rec-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--det-limit", type=int, default=1280)
    args = ap.parse_args()

    # Load PyTorch first so CUDA libraries initialize cleanly before ONNX Runtime
    import torch
    torch.zeros(1, device=f"cuda:{args.rank}")

    seen = set()
    for cp in args.existing_caches:
        if cp and Path(cp).is_file():
            with open(cp, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        try:
                            seen.add(json.loads(ln)["image"])
                        except Exception:
                            pass

    out_p = Path(args.out)
    if out_p.is_file():
        with open(out_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        seen.add(json.loads(ln)["image"])
                    except Exception:
                        pass

    roots = [Path(p) for p in args.vis_img_roots]
    needed = []
    seen_req = set()
    with open(args.manifest, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            for rel in (r.get("images") or []):
                if rel in seen or rel in seen_req:
                    continue
                if "winoground" in rel.lower():
                    continue
                fp = next(((rt / rel) for rt in roots if (rt / rel).exists()), None)
                if fp is not None:
                    seen_req.add(rel)
                    needed.append((rel, fp))

    mine = needed[args.rank :: args.world]
    print(f"[OCR r{args.rank}/{args.world}] total_missing={len(needed):,} mine={len(mine):,}", flush=True)
    if not mine:
        return

    eng = OCR.LiveOCREngine(
        det_dir=args.det_dir,
        rec_dir=args.rec_dir,
        device=f"gpu:{args.rank}",
        det_limit_side_len=args.det_limit,
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(out_p, "a", encoding="utf-8") as f:
        for i, (rel, fp) in enumerate(mine, 1):
            try:
                raw = fp.read_bytes()
                bgr = eng.cv2.imdecode(eng.np.frombuffer(raw, eng.np.uint8), eng.cv2.IMREAD_COLOR)
                if bgr is None:
                    from PIL import Image
                    bgr = eng.np.ascontiguousarray(eng.np.asarray(Image.open(fp).convert("RGB"))[:, :, ::-1])
                t1 = time.perf_counter()
                lines = eng._predict_bgr(bgr)
                ms = (time.perf_counter() - t1) * 1000.0
                txt = OCR.format_ocr_lines(lines)
                f.write(json.dumps({"image": rel, "text": txt, "lines": lines, "ms": round(ms, 2)}, ensure_ascii=False) + "\n")
            except Exception as e:
                f.write(json.dumps({"image": rel, "text": "", "lines": [], "ms": 0.0, "err": str(e)[:120]}) + "\n")
            if i % 200 == 0 or i == len(mine):
                f.flush()
                el = time.perf_counter() - t0
                print(f"[OCR r{args.rank}] {i}/{len(mine)} ({i/max(el,0.1):.1f} img/s)", flush=True)
    eng.close()


if __name__ == "__main__":
    main()
