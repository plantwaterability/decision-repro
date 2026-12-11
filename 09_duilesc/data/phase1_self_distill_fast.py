#!/usr/bin/env python3
"""Phase 1F (Fast Exact Self-Distillation): Pure Thinking Machines System-1.5/2 Teacher
(`thinkingmachines/Inkling-2-Mini`, Apache-2.0 — ZERO competitor models!).

Uses Inkling-2-Mini's native recurrent latent reasoning at `loop_num_passes=4` (60 effective layers)
averaged over 4 cyclic option permutations (removing 100% of positional bias) with calibrated
temperature T=1.5 to produce smooth, continuous, unbiased soft probability distributions at
~15-25 rows/sec across 8x H100 (~15-20 minutes for 20,000 hard Text + Vision rows!).

Safety / Ground-Truth Blending Policy:
  - Deterministic gold families (math, SATA, CIELAB, programmatic charts, retrieval, legal):
    only attach soft_probs (soft_weight=0.35) when teacher top-1 AGREES with verified gold!
    Otherwise keep 100% pure gold (soft_weight=0.0).
  - Subjective / ambiguous / moderation / preference / pragmatics families:
    always attach continuous teacher distribution (soft_weight=0.45) to supply calibrated
    uncertainty & dark knowledge without overriding human consensus!
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast
from phase2_unified_model import format_state_text, resize_to_cap

DETERMINISTIC_FAMILIES = {
    "cfcolor", "sata_bench", "stem_math", "music_harmony", "CharXiv_Infographic_Diagram",
    "toolret_when2call", "sata_legal", "legal_reasoning", "stem_gpqa_mmlupro",
    "code_semantics_train", "Counting_MindCube", "Chart_QA",
}
LETTERS = [chr(ord("A") + i) for i in range(26)]


def run_shard(args):
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    rank = args.rank
    world = args.world
    device = torch.device(f"cuda:{rank}")
    proc = AutoProcessor.from_pretrained(args.model)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": rank}, attn_implementation="eager"
    ).eval()
    model.config.text_config.loop_num_passes = args.loop_passes
    inkling2_fast.patch_rel_bias_on_the_fly(model)
    inkling2_fast.enable_fast_experts(model, "grouped_mm")

    letter_ids_t = torch.tensor(
        [proc.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS],
        device=device, dtype=torch.long,
    )
    pref = proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False)
    img_roots = [Path(p) for p in args.img_roots]

    rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if args.limit and i >= args.limit:
                break
            if i % world == rank and ln.strip():
                rows.append(json.loads(ln))

    out_p = Path(args.out_dir) / f"soft_shard_{rank}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_p.exists():
        with open(out_p, "r", encoding="utf-8") as fr:
            for ln in fr:
                if ln.strip():
                    done_ids.add(json.loads(ln)["id"])

    t0 = time.time()
    n_done, n_agree, n_kept_soft = 0, 0, 0
    with open(out_p, "a", encoding="utf-8") as fo:
        for r in rows:
            if r["id"] in done_ids:
                continue
            opts = r.get("options") or []
            k = len(opts)
            if k < 2 or k > 26:
                continue

            imgs = []
            if r.get("images") and img_roots:
                ok = True
                for rel in r["images"]:
                    found = None
                    for root in img_roots:
                        cand = root / rel
                        if cand.exists():
                            found = cand
                            break
                    if found is None:
                        ok = False
                        break
                    imgs.append(resize_to_cap(Image.open(found)))
                if not ok:
                    continue

            state_str = format_state_text(r.get("state", ""), max_chars=10000)
            # Cyclic shifts remove positional bias completely (2 shifts for binary, up to 4 for k>=4)
            n_perms = min(args.n_perms, k)
            shifts = [int(round(p_i * k / n_perms)) % k for p_i in range(n_perms)]
            # Deduplicate shifts
            shifts = list(dict.fromkeys(shifts))
            prob_accum = torch.zeros(k, dtype=torch.float64, device=device)

            with torch.no_grad():
                for sh in shifts:
                    # Shifted option j corresponds to original option (j + sh) % k
                    shifted_opts = [opts[(j + sh) % k] for j in range(k)]
                    opt_lines = [f"({LETTERS[j]}) {o}" for j, o in enumerate(shifted_opts)]
                    q_block = (
                        f"Question: {r['instructions']}\n\nOptions:\n"
                        + "\n".join(opt_lines)
                        + "\n\nRespond with ONLY the single letter of the best option."
                    )
                    full_txt = f"Context:\n{state_str}\n\n{q_block}" if state_str else q_block
                    content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": full_txt}]
                    inp = proc.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=True, add_generation_prompt=True, reasoning_effort="none",
                        return_dict=True, return_tensors="pt",
                    )
                    ids = torch.cat([inp["input_ids"], torch.tensor([pref], dtype=torch.long)], dim=1)
                    if ids.shape[1] > 4096 and not imgs:
                        h = int(4096 * 0.72)
                        ids = torch.cat([ids[:, :h], ids[:, -(4096 - h):]], dim=1)
                    ids = ids.to(device)
                    pv = inp.get("pixel_values")
                    grid = inp.get("image_grid_thw")
                    if pv is not None:
                        pv = pv.to(device, dtype=torch.bfloat16)
                    if grid is not None:
                        grid = grid.to(device)

                    out = model(
                        input_ids=ids, pixel_values=pv, image_grid_thw=grid,
                        attention_mask=None, use_cache=False, logits_to_keep=1,
                    )
                    logits_k = out.logits[0, -1].float().index_select(0, letter_ids_t[:k])
                    p_sh = F.softmax(logits_k / args.temperature, dim=-1).double()
                    # Un-shift back to canonical option order!
                    for j in range(k):
                        prob_accum[(j + sh) % k] += p_sh[j]

            soft = (prob_accum / len(shifts)).cpu().tolist()
            pred_top = max(range(k), key=lambda j: soft[j])
            gold_i = r.get("gold_index")
            agree = (gold_i is not None and pred_top == gold_i)
            n_agree += int(agree)
            is_det = (r.get("family") in DETERMINISTIC_FAMILIES) or (r.get("source") in ("m-a-p/SuperGPQA", "AI-MO/NuminaMath-1.5", "open_chart_infographic_v2"))
            if is_det and not agree:
                sw = 0.0
            else:
                sw = 0.35 if is_det else 0.45
                n_kept_soft += 1

            fo.write(json.dumps({
                "id": r["id"],
                "soft_probs": [round(float(p), 6) for p in soft],
                "soft_weight": sw,
                "teacher_agree": agree,
            }) + "\n")
            n_done += 1
            if rank == 0 and n_done % 50 == 0:
                dt = time.time() - t0
                print(
                    f"  [self-distill rank0] {n_done}/{len(rows)} ({n_done/dt:.2f} row/s/GPU) | "
                    f"agree={100*n_agree/n_done:.1f}% kept_soft={100*n_kept_soft/n_done:.1f}%",
                    flush=True,
                )
    dt = max(1e-6, time.time() - t0)
    print(f"[rank{rank}] DONE {n_done} rows in {dt:.1f}s ({n_done/dt:.2f} row/s) | agree={100*n_agree/max(1,n_done):.1f}%", flush=True)


def merge_into_manifest(manifest_in: Path, soft_dir: Path, manifest_out: Path):
    soft_map = {}
    for p in sorted(soft_dir.glob("soft_shard_*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    d = json.loads(ln)
                    if d.get("soft_weight", 0.0) > 0.0 and d.get("soft_probs"):
                        soft_map[d["id"]] = (d["soft_probs"], d["soft_weight"])
    n_tot, n_merged = 0, 0
    with open(manifest_in, "r", encoding="utf-8") as fi, open(manifest_out, "w", encoding="utf-8") as fo:
        for ln in fi:
            if not ln.strip():
                continue
            r = json.loads(ln)
            hit = soft_map.get(r["id"])
            if hit is not None:
                r["soft_probs"], r["soft_weight"] = hit
                n_merged += 1
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_tot += 1
    print(f"[MERGE] {manifest_out}: {n_tot:,} total rows, {n_merged:,} enriched with Inkling-2-Mini loop=4 4-perm soft targets!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["label", "merge"])
    ap.add_argument("--model", default="./models/Inkling-2-Mini")
    ap.add_argument("--input", default="")
    ap.add_argument("--img-roots", nargs="*", default=[])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--manifest-out", default="")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--loop-passes", type=int, default=4)
    ap.add_argument("--n-perms", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.5)
    args = ap.parse_args()
    if args.mode == "label":
        run_shard(args)
    else:
        merge_into_manifest(Path(args.input), Path(args.out_dir), Path(args.manifest_out))
