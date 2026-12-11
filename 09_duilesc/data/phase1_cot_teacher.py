#!/usr/bin/env python3
"""Phase 1F: Pure Thinking Machines System-2 -> System-1 CoT Soft-Labeling Teacher.

Uses ONLY Apache-2.0 Thinking Machines models (zero competitor Decision Index models!):
  - Mode A (`mini8`): 8 parallel replicas of `thinkingmachines/Inkling-2-Mini` on 8x H100
    with `reasoning_effort="high"` and N-sample self-consistency (T=0.7) -> empirical
    calibrated soft probability distribution over options + CoT verification!
  - Mode B (`small_tp8`): `thinkingmachines/Inkling-2-Small` (393.5 GB NVFP4) via vLLM/SGLang
    across 8x H100 TP=8 if supported by vLLM/transformers, with `reasoning_effort="high"`.

Safety / Ground-Truth Blending Policy:
  - For deterministic gold tasks (math, code, SATA, CIELAB, programmatic charts):
    if teacher argmax matches gold, store soft_probs (calibrated temperature-smoothed distribution
    mixing CoT vote + final-letter logits) with soft_weight=0.35; if teacher disagrees with
    verified deterministic gold, set soft_weight=0.0 (keep 100% pure gold!).
  - For subjective / ambiguous / pragmatic / moderation / preference tasks:
    always blend calibrated CoT distribution with gold (soft_weight=0.45) to supply rich
    uncertainty & dark knowledge without overriding human consensus!
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast
from phase2_unified_model import format_option_label, format_state_text, resize_to_cap

DETERMINISTIC_FAMILIES = {
    "cfcolor", "sata_bench", "stem_math", "music_harmony", "CharXiv_Infographic_Diagram",
    "toolret_when2call", "sata_legal",
}


def extract_answer_index(text: str, k: int) -> int | None:
    """Extract [1]..[K] or final integer choice from System-2 CoT output."""
    if not text:
        return None
    # Prefer explicit Final Answer: [N] or boxed or last bracketed [N]
    for pat in [
        r"(?:final\s+answer|answer|choice|option|decision)\s*[:\-]?\s*\[(\d{1,3})\]",
        r"\[(\d{1,3})\]\s*$",
        r"\\boxed\{\[?(\d{1,3})\]?\}",
        r"(?:final\s+answer|answer|choice|option|decision)\s*[:\-]?\s*(\d{1,3})\b",
    ]:
        ms = re.findall(pat, text, flags=re.I)
        if ms:
            v = int(ms[-1])
            if 1 <= v <= k:
                return v - 1
    ms = re.findall(r"\[(\d{1,3})\]", text)
    for m in reversed(ms):
        v = int(m)
        if 1 <= v <= k:
            return v - 1
    return None


def label_shard_mini(args):
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    rank = args.rank
    world = args.world
    proc = AutoProcessor.from_pretrained(args.model)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": rank}, attn_implementation="eager"
    ).eval()
    inkling2_fast.patch_rel_bias_on_the_fly(model)
    inkling2_fast.enable_fast_experts(model, "grouped_mm")

    rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            if i % world == rank:
                rows.append(json.loads(line))

    img_roots = [Path(p) for p in args.img_roots]
    out_p = Path(args.out_dir) / f"cot_shard_{rank}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Resume support
    done_ids = set()
    if out_p.exists():
        with open(out_p, "r", encoding="utf-8") as fr:
            for ln in fr:
                if ln.strip():
                    done_ids.add(json.loads(ln)["id"])

    t0 = time.time()
    n_done = 0
    with open(out_p, "a", encoding="utf-8") as fo:
        for r in rows:
            if r["id"] in done_ids:
                continue
            k = len(r["options"])
            if k < 2 or k > 64:
                continue
            state_str = format_state_text(r.get("state", ""), max_chars=8000)
            opt_lines = [f"{format_option_label(j)} {o}" for j, o in enumerate(r["options"])]
            txt = (
                (f"Context:\n{state_str}\n\n" if state_str else "")
                + f"Question: {r['instructions']}\n\n"
                + "Options:\n" + "\n".join(opt_lines) + "\n\n"
                + f"Think carefully step by step, then conclude with ONLY: Final Answer: [N] where N is between 1 and {k}."
            )
            content = []
            if r.get("images") and img_roots:
                missing = False
                for rel in r["images"]:
                    found = None
                    for root in img_roots:
                        cand = root / rel
                        if cand.exists():
                            found = cand
                            break
                    if found is None:
                        missing = True
                        break
                    content.append({"type": "image", "image": resize_to_cap(Image.open(found))})
                if missing:
                    continue
            content.append({"type": "text", "text": txt})
            msgs = [{"role": "user", "content": content}]
            inp = proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, reasoning_effort=args.effort,
                return_dict=True, return_tensors="pt"
            )
            ids = inp["input_ids"].to(f"cuda:{rank}")
            pv = inp.get("pixel_values")
            grid = inp.get("image_grid_thw")
            if pv is not None:
                pv = pv.to(f"cuda:{rank}", dtype=torch.bfloat16)
            if grid is not None:
                grid = grid.to(f"cuda:{rank}")

            # Generate K_samples independent CoT rollouts in ONE batched pass!
            ns = args.n_samples
            ids_rep = ids.repeat(ns, 1)
            gen_kwargs = dict(
                input_ids=ids_rep,
                attention_mask=torch.ones_like(ids_rep),
                max_new_tokens=args.max_new_tokens,
                do_sample=(ns > 1),
                temperature=0.7 if ns > 1 else 1.0,
                top_p=0.92 if ns > 1 else 1.0,
                use_cache=True,
            )
            if pv is not None:
                gen_kwargs["pixel_values"] = pv.repeat(ns, *([1] * (pv.ndim - 1)))
                gen_kwargs["image_grid_thw"] = grid.repeat(ns, 1)

            try:
                with torch.no_grad():
                    gen = model.generate(**gen_kwargs)
            except Exception as e:
                print(f"  [rank{rank}] gen err on {r['id']}: {e}", flush=True)
                continue

            votes = [0.0] * k
            valid = 0
            prompt_len = ids.shape[1]
            for s_i in range(ns):
                out_txt = proc.tokenizer.decode(gen[s_i, prompt_len:], skip_special_tokens=True)
                pred = extract_answer_index(out_txt, k)
                if pred is not None:
                    votes[pred] += 1.0
                    valid += 1

            if valid > 0:
                # Laplace-smoothed empirical CoT posterior
                eps = 0.05
                soft = [(v + eps / k) / (valid + eps) for v in votes]
                pred_top = max(range(k), key=lambda j: soft[j])
                is_det = r.get("family") in DETERMINISTIC_FAMILIES
                gold_i = r.get("gold_index")
                if is_det and gold_i is not None and pred_top != gold_i:
                    sw = 0.0
                else:
                    sw = 0.35 if is_det else 0.45
                r_out = dict(r)
                r_out["soft_probs"] = [round(p, 5) for p in soft]
                r_out["soft_weight"] = sw
                r_out["teacher_meta"] = {"model": Path(args.model).name, "effort": args.effort, "n_valid": valid, "n_samples": ns}
                fo.write(json.dumps(r_out, ensure_ascii=False) + "\n")
                fo.flush()
            n_done += 1
            if rank == 0 and n_done % 25 == 0:
                print(f"  [cot rank0] {n_done}/{len(rows)} ({(time.time()-t0)/n_done:.2f} s/row)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Inkling-2-Mini")
    ap.add_argument("--input", required=True)
    ap.add_argument("--img-roots", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()
    label_shard_mini(args)
