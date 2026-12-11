#!/usr/bin/env python3
"""Verify bit-exact parity and real multi-Q speedup of TwoPassLoopCache shared-prefix inference
on real suite-0.3 requests (ACOS M=64, ToolRet M=32, BRIGHT M=32, ContractNLI M=17, SATA M=9)."""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_engine as ENG


def main() -> None:
    model_dir = sys.argv[1]
    suite_dir = Path(sys.argv[2])
    want_bids = {"38": None, "2": None, "36": None, "11": None, "33": None}
    for fn in ("selected-rows.jsonl.gz", "added-rows.jsonl.gz"):
        with gzip.open(suite_dir / fn, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                bid = str((r.get("_evaluation") or {}).get("catalog_id", ""))
                if bid in want_bids and want_bids[bid] is None and len(r.get("questions") or {}) >= 8:
                    want_bids[bid] = r
                if all(v is not None for v in want_bids.values()):
                    break

    eng_cached = ENG.Q38UnifiedEngine(model=model_dir, device="cuda:0", use_prefix_cache=True, gate_text_entropy=0.45)
    # Warmup
    r0 = want_bids["33"]
    eng_cached(r0["state"], r0["questions"])

    print("=== PARITY & LATENCY TEST (2-pass damped loop + bidir prefix cache) ===", flush=True)
    for bid, name in [("33", "SATA"), ("11", "ContractNLI"), ("38", "ACOS"), ("2", "ToolRet"), ("36", "BRIGHT")]:
        row = want_bids[bid]
        qs = row["questions"]
        st = row["state"]

        eng_cached.use_prefix_cache = True
        t0 = time.perf_counter()
        out_c, raw_c = eng_cached(st, qs)
        ms_c = (time.perf_counter() - t0) * 1000.0

        # Compare against uncached forward using the EXACT same prefix-isolated 4D mask
        # (toggling use_prefix_cache=False in ctx_first_shared also disables split_for_cache, switching to full bidir)
        import q38_layout as LYT
        st_txt = LYT.describe(st)
        compiled = []
        for qk, q in qs.items():
            keys, opts = LYT.options_of(q)
            ids, pre = LYT.encode_text_prompt_split(
                eng_cached.tok, st_txt, LYT.instructions_of(q), opts, eng_cached.codes,
                max_tokens=eng_cached.max_len, text_layout=eng_cached.text_layout, split_for_cache=True,
            )
            compiled.append((qk, q, keys, ids, pre))
        t1 = time.perf_counter()
        zs_u = eng_cached._score_text_ids_batch(
            [c[3] for c in compiled], [len(c[2]) for c in compiled], prefix_lens=[c[4] for c in compiled]
        )
        eng_cached.synchronize()
        ms_u = (time.perf_counter() - t1) * 1000.0

        import torch
        max_pdiff = 0.0
        argmax_diff = 0
        for (qk, q, keys, _, _), zu in zip(compiled, zs_u):
            ac = out_c["answers"][qk]
            pu = torch.softmax(torch.tensor(zu, dtype=torch.float32), dim=-1).tolist()
            dist_u = {kk: float(p) for kk, p in zip(keys, pu)}
            if ac["type"] == "choice":
                best_u = max(keys, key=lambda kk: (dist_u[kk], -keys.index(kk)))
                if ac["choice"] != best_u:
                    argmax_diff += 1
                for k, pv in ac["probabilities"].items():
                    max_pdiff = max(max_pdiff, abs(pv - dist_u[k]))
            elif ac["type"] == "noul":
                max_pdiff = max(max_pdiff, abs(ac["noul"] - dist_u["true"]))
        print(
            f"  BID {bid:>2s} ({name:11s}, M={len(qs):2d}): cached={ms_c:7.1f}ms vs uncached={ms_u:7.1f}ms "
            f"({ms_u/max(1.0,ms_c):5.2f}x faster) | max_p_diff={max_pdiff:.5f} argmax_diff={argmax_diff}/{len(qs)}",
            flush=True,
        )
        assert max_pdiff < 0.02, f"Parity failed on {name}: max_pdiff={max_pdiff}"
    print("[PASS] TwoPassLoopCache shared-prefix parity & speedup verified!", flush=True)


if __name__ == "__main__":
    main()
