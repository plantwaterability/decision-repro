#!/usr/bin/env python3
"""Benchmark fast kernels (grouped_mm + O(N) chunked attention + 24k tokens) and
run 8-GPU zero-shot stock Inkling-2-Mini baseline on Text (dev, gde1v3s) & Vision (priv_rows).
Logs full predicted probability distributions so we can compute exact DI metrics.
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast

MODEL = "./models/Inkling-2-Mini"
LETTERS = [chr(ord("A") + i) for i in range(26)]


def run_kernel_bench():
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    proc = AutoProcessor.from_pretrained(MODEL)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager"
    ).eval()

    msgs = [{"role": "user", "content": [{"type": "text", "text": "Which is larger: A) 9.11 or B) 9.9? Answer with one letter (A or B)."}]}]
    inp = proc.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt"
    ).to("cuda:0")
    pref = proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False, return_tensors="pt").to("cuda:0")
    inp["input_ids"] = torch.cat([inp["input_ids"], pref], dim=1)
    inp["attention_mask"] = torch.ones_like(inp["input_ids"])

    with torch.no_grad():
        _ = model(**inp, logits_to_keep=1)
        torch.cuda.synchronize()
        t0 = time.time()
        ref = model(**inp, logits_to_keep=1).logits[0, -1].float()
        torch.cuda.synchronize()
        dt_eager = (time.time() - t0) * 1000
    top5 = torch.topk(ref, 5)
    toks = [(proc.tokenizer.decode([i]), round(v, 2)) for i, v in zip(top5.indices.tolist(), top5.values.tolist())]
    print(f"EAGER ({inp['input_ids'].shape[1]} tok): {dt_eager:.1f} ms | top5={toks}", flush=True)

    n = inkling2_fast.patch_rel_bias_on_the_fly(model)
    print(f"Patched {n} attention layers", flush=True)
    inkling2_fast.enable_fast_experts(model, "grouped_mm")
    with torch.no_grad():
        _ = model(**inp, logits_to_keep=1)
        torch.cuda.synchronize()
        t0 = time.time()
        out = model(**inp, logits_to_keep=1).logits[0, -1].float()
        torch.cuda.synchronize()
        dt = (time.time() - t0) * 1000
    cos = torch.nn.functional.cosine_similarity(ref.unsqueeze(0), out.unsqueeze(0)).item()
    print(f"  patched grouped_mm: {dt:.1f} ms | cos={cos:.6f} | max_diff={(ref-out).abs().max().item():.4f}", flush=True)


def render_text_prompt(row: dict) -> tuple[str, list[str]]:
    req = row["request"]
    state = req.get("state")
    state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    if len(state_str) > 24000:
        state_str = state_str[:24000] + "\n...[truncated]"
    qs = req["questions"]
    qname = next(iter(qs.keys()))
    q = qs[qname]
    instr = q.get("instructions", "")
    crit = q.get("criteria") or {}
    keys = row.get("keys") or list(crit.keys())
    k = len(keys)
    opts_lines = []
    use_letters = k <= 26
    for i, key in enumerate(keys):
        lbl = LETTERS[i] if use_letters else str(i + 1)
        desc = crit.get(key, key)
        opts_lines.append(f"({lbl}) {desc}" if desc and desc != key else f"({lbl}) {key}")
    tail = (
        "Respond with ONLY the single letter of the best option."
        if use_letters
        else f"Respond with ONLY the single number (1 to {k}) of the best option."
    )
    prompt = f"Context:\n{state_str}\n\nQuestion: {instr}\n\nOptions:\n" + "\n".join(opts_lines) + "\n\n" + tail
    return prompt, keys


def eval_text_shard(args):
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    rank = args.rank
    world = args.world
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": rank}, attn_implementation="eager"
    ).eval()
    if args.loop_passes:
        model.config.text_config.loop_num_passes = args.loop_passes
    inkling2_fast.patch_rel_bias_on_the_fly(model)
    inkling2_fast.enable_fast_experts(model, args.experts_impl)

    letter_ids = [proc.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
    letter_ids_t = torch.tensor(letter_ids, device=f"cuda:{rank}", dtype=torch.long)
    # Single-token numeric IDs for 1..255 (fallback if k > 26)
    num_ids = [proc.tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(1, 256)]
    num_ids_t = torch.tensor(num_ids, device=f"cuda:{rank}", dtype=torch.long)
    pref = proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False)

    opener = gzip.open if args.input.endswith(".gz") else open
    rows = []
    with opener(args.input, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            if i % world == rank:
                rows.append((i, json.loads(line)))

    out_path = Path(args.out_dir) / f"shard_{rank}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok, n_tot = 0, 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for idx, row in rows:
            prompt, keys = render_text_prompt(row)
            k = len(keys)
            if k < 2:
                continue
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            inp = proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt"
            )
            ids = torch.cat([inp["input_ids"], torch.tensor([pref], dtype=torch.long)], dim=1)
            if ids.shape[1] > 8192:
                ids = torch.cat([ids[:, :6000], ids[:, -2192:]], dim=1)
            ids = ids.to(f"cuda:{rank}")
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=None, logits_to_keep=1).logits[0, -1].float()
            tok_ids = letter_ids_t[:k] if k <= 26 else num_ids_t[:k]
            opt_logits = logits[tok_ids]
            probs = torch.softmax(opt_logits, dim=-1).cpu().tolist()
            pred_i = int(opt_logits.argmax().item())
            gold = row.get("gold") or {}
            gold_key = max(gold.items(), key=lambda kv: kv[1])[0] if gold else None
            hit = int(keys[pred_i] == gold_key)
            n_ok += hit
            n_tot += 1
            fo.write(json.dumps({
                "idx": idx, "id": row.get("id"), "set": row.get("set", row.get("fam", "")),
                "fam": row.get("fam", ""), "qtype": row.get("qtype", ""),
                "k": k, "hit": hit,
                "probs": [round(p, 5) for p in probs],
                "gold_vec": [round(float(gold.get(key, 0.0)), 5) for key in keys],
            }) + "\n")
            if rank == 0 and n_tot % 200 == 0:
                print(f"  [rank0] {n_tot}/{len(rows)} acc={100*n_ok/n_tot:.2f}% ({(time.time()-t0)/n_tot*1000:.1f} ms/row)", flush=True)
    print(f"[rank{rank}] DONE {n_tot} rows, acc={100*n_ok/max(1,n_tot):.2f}%, elapsed={time.time()-t0:.1f}s", flush=True)


def eval_vision_shard(args):
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    rank = args.rank
    world = args.world
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": rank}, attn_implementation="eager"
    ).eval()
    if args.loop_passes:
        model.config.text_config.loop_num_passes = args.loop_passes
    inkling2_fast.patch_rel_bias_on_the_fly(model)
    inkling2_fast.enable_fast_experts(model, args.experts_impl)

    letter_ids = [proc.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
    letter_ids_t = torch.tensor(letter_ids, device=f"cuda:{rank}", dtype=torch.long)
    pref = proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False)

    img_root = Path(args.img_root)
    rows = []
    with open(args.input, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.limit and i >= args.limit:
                break
            if i % world == rank:
                rows.append((i, json.loads(line)))

    out_path = Path(args.out_dir) / f"shard_{rank}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok, n_tot = 0, 0
    with open(out_path, "w", encoding="utf-8") as fo:
        for idx, row in rows:
            qs = row["questions"]
            qname = next(iter(qs.keys()))
            q = qs[qname]
            crit = q.get("criteria") or {}
            keys = list(crit.keys())
            k = len(keys)
            if k < 2 or k > 26:
                continue
            imgs = []
            for rel in row.get("images") or []:
                p = img_root / rel
                if not p.exists():
                    p = img_root / "img_priv" / rel
                im = Image.open(p).convert("RGB")
                w, h = im.size
                if w * h > 1638400:
                    s = math.sqrt(1638400 / (w * h))
                    im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)
                imgs.append(im)
            opts_lines = [f"({LETTERS[i]}) {crit[key]}" if crit[key] != key else f"({LETTERS[i]}) {key}" for i, key in enumerate(keys)]
            txt = q.get("instructions", "") + "\n\nOptions:\n" + "\n".join(opts_lines) + "\n\nRespond with ONLY the single letter of the best option."
            content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": txt}]
            msgs = [{"role": "user", "content": content}]
            inp = proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt"
            )
            ids = torch.cat([inp["input_ids"], torch.tensor([pref], dtype=torch.long)], dim=1).to(f"cuda:{rank}")
            pv = inp.get("pixel_values")
            grid = inp.get("image_grid_thw")
            if pv is not None:
                pv = pv.to(f"cuda:{rank}", dtype=torch.bfloat16)
            if grid is not None:
                grid = grid.to(f"cuda:{rank}")
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=None, pixel_values=pv, image_grid_thw=grid, logits_to_keep=1).logits[0, -1].float()
            opt_logits = logits[letter_ids_t[:k]]
            probs = torch.softmax(opt_logits, dim=-1).cpu().tolist()
            pred_i = int(opt_logits.argmax().item())
            exp = (row.get("expected") or {}).get(qname)
            hit = int(keys[pred_i] == exp)
            n_ok += hit
            n_tot += 1
            fo.write(json.dumps({
                "idx": idx, "id": row.get("id"), "benchmark": row.get("benchmark", ""), "set": row.get("set", ""),
                "hit": hit, "k": k, "probs": [round(p, 5) for p in probs],
                "gold_idx": keys.index(exp) if exp in keys else -1,
            }) + "\n")
            if rank == 0 and n_tot % 50 == 0:
                print(f"  [vis rank0] {n_tot}/{len(rows)} acc={100*n_ok/n_tot:.2f}% ({(time.time()-t0)/n_tot*1000:.1f} ms/row)", flush=True)
    print(f"[vis rank{rank}] DONE {n_tot} rows, acc={100*n_ok/max(1,n_tot):.2f}%, elapsed={time.time()-t0:.1f}s", flush=True)


def row_metrics(r: dict):
    k = r["k"]
    probs = r.get("probs") or []
    hit = r["hit"]
    skill = (hit - 1.0 / k) / (1.0 - 1.0 / k)
    if "gold_vec" in r:
        g = r["gold_vec"]
        s = sum(g)
        if s > 0:
            g = [x / s for x in g]
        # Brier & log-score vs soft target
        brier = sum((p - q) ** 2 for p, q in zip(probs, g))
        p_gold = sum(p * q for p, q in zip(probs, g))
        # DI-style normalized log-likelihood / cross-entropy relative to uniform
        ce = -sum(q * math.log(max(p, 1e-7)) for p, q in zip(probs, g))
        h_g = -sum(q * math.log(max(q, 1e-12)) for q in g if q > 0)
        kl = max(0.0, ce - h_g)
        brier_skill = 1.0 - brier / max(1e-9, (1.0 - 1.0 / k))
    else:
        gi = r.get("gold_idx", -1)
        p_g = probs[gi] if 0 <= gi < len(probs) else 0.0
        brier = sum((p - (1.0 if i == gi else 0.0)) ** 2 for i, p in enumerate(probs))
        kl = -math.log(max(p_g, 1e-7))
        brier_skill = 1.0 - brier / max(1e-9, (1.0 - 1.0 / k))
    return hit, skill, brier_skill, kl


def aggregate(out_dir: str, label: str, group_key: str = "set"):
    by_g = defaultdict(list)
    all_m = []
    for p in sorted(Path(out_dir).glob("shard_*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            m = row_metrics(r)
            by_g[r[group_key]].append(m)
            all_m.append(m)
    acc_micro = 100 * sum(x[0] for x in all_m) / len(all_m)
    sk_micro = 100 * sum(x[1] for x in all_m) / len(all_m)
    bs_micro = 100 * sum(x[2] for x in all_m) / len(all_m)
    kl_micro = sum(x[3] for x in all_m) / len(all_m)
    g_acc = [100 * sum(x[0] for x in v) / len(v) for v in by_g.values()]
    g_sk = [100 * sum(x[1] for x in v) / len(v) for v in by_g.values()]
    g_bs = [100 * sum(x[2] for x in v) / len(v) for v in by_g.values()]
    print(f"\n=== {label} (n={len(all_m)}, {len(by_g)} groups) ===")
    print(
        f"  MICRO: acc={acc_micro:.2f}%  skill={sk_micro:.2f}  brier_sk={bs_micro:.2f}  kl={kl_micro:.4f}\n"
        f"  MACRO: acc={sum(g_acc)/len(g_acc):.2f}%  skill={sum(g_sk)/len(g_sk):.2f}  brier_sk={sum(g_bs)/len(g_bs):.2f}"
    )
    for g, v in sorted(by_g.items()):
        a = 100 * sum(x[0] for x in v) / len(v)
        sk = 100 * sum(x[1] for x in v) / len(v)
        bs = 100 * sum(x[2] for x in v) / len(v)
        kl = sum(x[3] for x in v) / len(v)
        print(f"    {g:34s} n={len(v):5d}  acc={a:6.2f}%  skill={sk:6.2f}  bs={bs:6.2f}  kl={kl:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["bench", "text", "vision", "agg"])
    p.add_argument("--input", default="")
    p.add_argument("--img-root", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--experts-impl", default="grouped_mm")
    p.add_argument("--loop-passes", type=int, default=0)
    p.add_argument("--label", default="")
    p.add_argument("--group-key", default="set")
    args = p.parse_args()
    if args.mode == "bench":
        run_kernel_bench()
    elif args.mode == "text":
        eval_text_shard(args)
    elif args.mode == "vision":
        eval_vision_shard(args)
    elif args.mode == "agg":
        aggregate(args.out_dir, args.label, args.group_key)
