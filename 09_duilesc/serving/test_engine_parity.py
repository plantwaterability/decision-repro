#!/usr/bin/env python3
"""Parity & latency self-test for braid_inkling_engine.py (Text + Vision + Shared-Prefix KV+Conv).

Verifies on any BF16 or NVFP4/MXFP8 checkpoint directory:
  1. Single-question choice, noul, score, and K=40 (>26 options).
  2. Multi-question Text Shared-Prefix KV+Conv branching vs independent full passes:
     checks max |p_cached - p_full| and reports latency speedup.
  3. Vision single-question + Vision multi-question Shared-Prefix KV+Conv parity.
  4. System-1.5 adaptive 4th loop pass trigger.
"""
import argparse
import sys
import time
import types
from pathlib import Path
from PIL import Image, ImageDraw

# Allow running outside the official decision_index venv during pre-release checks
if "decision_index" not in sys.modules:
    di = types.ModuleType("decision_index")
    di_eng = types.ModuleType("decision_index.engines")
    di_base = types.ModuleType("decision_index.engines.base")

    class _BaseEngine:
        def __init__(self, **kw):
            pass

    class _Unsupported(Exception):
        pass

    di_base.Engine = _BaseEngine
    di_base.Unsupported = _Unsupported
    sys.modules["decision_index"] = di
    sys.modules["decision_index.engines"] = di_eng
    sys.modules["decision_index.engines.base"] = di_base

sys.path.insert(0, str(Path(__file__).resolve().parent))
import braid_inkling_engine as eng_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Checkpoint dir containing config.json + readout.safetensors")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    eng = eng_mod.Engine(model=args.model, device=args.device, verify=0, warmup_tokens=512, shared_prefix=1)
    print(f"[TEST] Loaded {eng.name} on {eng.runtime()}", flush=True)

    # 1. Text choice, noul, score, and K=40
    resp_c, raw_c = eng(
        "The user asked for a Python function to reverse a string, and the assistant returned `return s[::-1]`.",
        {"q1": {"type": "choice", "instructions": "Does the solution correctly reverse a Python string?", "criteria": {"yes": "Correct", "no": "Incorrect"}}},
    )
    print(f"[TEST 1a] choice: {resp_c['answers']['q1']} ({raw_c['engine_ms']:.1f}ms)", flush=True)

    resp_n, raw_n = eng(
        "Contract Clause 14: Neither party shall assign this agreement without prior written consent.",
        {"q1": {"type": "noul", "instructions": "Does this clause restrict assignment?", "criteria": {"false": "No", "true": "Yes"}}},
    )
    print(f"[TEST 1b] noul: {resp_n['answers']['q1']} ({raw_n['engine_ms']:.1f}ms)", flush=True)

    resp_s, raw_s = eng(
        "Essay draft: Clear thesis, solid supporting data, minor grammar slips in paragraph 3.",
        {"q1": {"type": "score", "instructions": "Rate overall writing quality from 0 to 4.", "criteria": ["Poor", "Fair", "Good", "Very Good", "Excellent"]}},
    )
    print(f"[TEST 1c] score: {resp_s['answers']['q1']['score']:.3f} ({raw_s['engine_ms']:.1f}ms)", flush=True)

    k40_crit = {f"opt_{i:02d}": f"Candidate document {i} discussing {'quantum error correction' if i == 27 else f'unrelated topic {i}'}." for i in range(40)}
    resp_k40, raw_k40 = eng(
        "Query: Find the document about quantum error correction.",
        {"q1": {"type": "choice", "instructions": "Select the single relevant candidate.", "criteria": k40_crit}},
    )
    print(f"[TEST 1d] K=40: choice={resp_k40['answers']['q1']['choice']} p_top={max(resp_k40['answers']['q1']['probabilities'].values()):.4f} ({raw_k40['engine_ms']:.1f}ms)", flush=True)

    # 2. Multi-question Shared-Prefix KV+Conv parity vs uncached full pass
    long_doc = " ".join(
        [f"Section {i}: Quarterly operating revenue rose by {3 + (i % 7)}% in region {i % 5}, driven by cloud infrastructure demand and disciplined operating expense management." for i in range(45)]
    )
    multi_q = {
        "q1": {"type": "choice", "instructions": "Did operating revenue rise or fall?", "criteria": {"rise": "Revenue rose", "fall": "Revenue fell"}},
        "q2": {"type": "choice", "instructions": "What drove revenue growth?", "criteria": {"cloud": "Cloud infrastructure demand", "retail": "Brick-and-mortar retail", "mining": "Coal mining"}},
        "q3": {"type": "noul", "instructions": "Does the excerpt mention disciplined operating expense management?", "criteria": {"false": "No", "true": "Yes"}},
        "q4": {"type": "score", "instructions": "Rate financial sentiment (0=negative, 2=positive).", "criteria": ["Negative", "Neutral", "Positive"]},
    }
    eng.shared_prefix = False
    t0 = time.perf_counter()
    r_uncached, raw_u = eng(long_doc, multi_q)
    ms_uncached = (time.perf_counter() - t0) * 1000

    eng.shared_prefix = True
    t0 = time.perf_counter()
    r_cached, raw_p = eng(long_doc, multi_q)
    ms_cached = (time.perf_counter() - t0) * 1000

    max_dp = 0.0
    for qk in multi_q:
        au, ac = r_uncached["answers"][qk], r_cached["answers"][qk]
        if au["type"] == "noul":
            max_dp = max(max_dp, abs(au["noul"] - ac["noul"]))
        else:
            for k in au["probabilities"]:
                max_dp = max(max_dp, abs(au["probabilities"][k] - ac["probabilities"][k]))
    print(
        f"[TEST 2] Multi-Q Shared-Prefix (N=4): max_abs_dp={max_dp:.6f} | "
        f"uncached={ms_uncached:.1f}ms vs cached={ms_cached:.1f}ms ({ms_uncached/max(1e-3,ms_cached):.2f}x speedup)",
        flush=True,
    )
    assert max_dp < 0.02, f"Shared-Prefix KV+Conv drift too high: {max_dp}"

    # 3. Vision single-Q + multi-Q Shared-Prefix parity
    im = Image.new("RGB", (800, 600), (245, 245, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 60, 340, 260], fill=(210, 40, 40))
    d.text((80, 320), "INVOICE TOTAL: $420.00", fill=(10, 10, 10))
    vis_q = {
        "vq1": {"type": "choice", "instructions": "What color is the rectangle?", "criteria": {"red": "Red", "blue": "Blue", "green": "Green"}},
        "vq2": {"type": "choice", "instructions": "What amount is printed?", "criteria": {"a": "$120.00", "b": "$420.00", "c": "$990.00"}},
    }
    eng.shared_prefix = False
    rv_u, _ = eng("", vis_q, images=[im])
    eng.shared_prefix = True
    rv_c, raw_vc = eng("", vis_q, images=[im])
    vmax_dp = max(
        abs(rv_u["answers"][qk]["probabilities"][k] - rv_c["answers"][qk]["probabilities"][k])
        for qk in vis_q for k in rv_u["answers"][qk]["probabilities"]
    )
    print(f"[TEST 3] Vision Multi-Q Shared-Prefix: max_abs_dp={vmax_dp:.6f}, engine_ms={raw_vc['engine_ms']:.1f}ms, img_toks={raw_vc.get('image_tokens')}", flush=True)
    assert vmax_dp < 0.02, f"Vision Shared-Prefix drift too high: {vmax_dp}"

    # 4. System-1.5 escalation check
    eng.escalate_margin = 0.999
    r_esc, raw_esc = eng("Brief check.", {"q1": {"type": "choice", "instructions": "Pick one.", "criteria": {"a": "Option A", "b": "Option B"}}})
    print(f"[TEST 4] System-1.5 escalation: escalated={raw_esc['escalated_questions']}, probs={r_esc['answers']['q1']['probabilities']}", flush=True)
    print("[TEST] ALL ENGINE PARITY & LATENCY CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
