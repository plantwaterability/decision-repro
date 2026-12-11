#!/usr/bin/env python3
"""Phase 2 & 3: Fast 8-GPU Evaluator for BraidInkling (BF16 or NVFP4/MXFP8 + readout.safetensors)
across ALL Blind OOD Proxies + dev + gde1v3s + calibration split + System-1.5 margin gate.

Never touches public Decision Index suites (strictly reserved for single final Phase 4 run!).
"""
import argparse
import gzip
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast
from phase2_unified_model import (
    DecisionReadoutHead,
    build_answer_codes,
    build_answer_codes_prompt,
    build_bidir_codes_prompt,
    build_question_block,
    format_state_text,
    resize_to_cap,
)


def load_rows(path: Path, kind: str) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with op(path, "rt", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if kind == "req":
                req = r["request"]
                qs = req["questions"]
                qname = next(iter(qs.keys()))
                q = qs[qname]
                crit = q.get("criteria") or {}
                keys = r.get("keys") or list(crit.keys())
                opts = [str(crit.get(k, k)) for k in keys]
                gold = r.get("gold") or {}
                gvec = [float(gold.get(k, 0.0)) for k in keys]
                s = sum(gvec)
                gvec = [x / s for x in gvec] if s > 0 else [1.0 / len(keys)] * len(keys)
                gi = max(range(len(keys)), key=lambda j: gvec[j])
                rows.append({
                    "idx": i, "id": r.get("id"), "group": r.get("set", r.get("fam", "")),
                    "qtype": r.get("qtype", q.get("type", "choice")),
                    "state": req.get("state", ""), "images": [],
                    "instructions": q.get("instructions", ""), "options": opts,
                    "gold_index": gi, "gold_probs": gvec,
                })
            elif kind == "vis_priv":
                qs = r["questions"]
                qname = next(iter(qs.keys()))
                q = qs[qname]
                crit = q.get("criteria") or {}
                keys = list(crit.keys())
                opts = [str(crit[k]) for k in keys]
                exp = (r.get("expected") or {}).get(qname)
                gi = keys.index(exp) if exp in keys else 0
                rows.append({
                    "idx": i, "id": r.get("id"), "group": r.get("benchmark", r.get("set", "")),
                    "qtype": "choice", "state": "", "images": r.get("images") or [],
                    "instructions": q.get("instructions", ""), "options": opts,
                    "gold_index": gi, "gold_probs": [1.0 if j == gi else 0.0 for j in range(len(opts))],
                })
            else:
                # Unified schema (blind_text_nd_proxy, blind_vision_ood_proxy, calib)
                opts = r["options"]
                gi = r.get("gold_index")
                gp = r.get("gold_probs") or ([1.0 if j == gi else 0.0 for j in range(len(opts))] if gi is not None else [1.0 / len(opts)] * len(opts))
                if gi is None:
                    gi = max(range(len(opts)), key=lambda j: gp[j])
                rows.append({
                    "idx": i, "id": r.get("id"),
                    "group": r.get("sector") or r.get("bucket") or r.get("family") or r.get("source") or "all",
                    "qtype": r.get("qtype", "choice"),
                    "qid": r.get("qid", ""),
                    "state": r.get("state", ""), "images": r.get("images") or [],
                    "instructions": r.get("instructions", ""), "options": opts,
                    "gold_index": gi, "gold_probs": gp,
                })
    return rows


def eval_shard(args):
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    rank = args.rank
    world = args.world
    device = torch.device(f"cuda:{rank}")
    proc = AutoProcessor.from_pretrained(args.base_model)
    meta = {}
    meta_p = Path(args.model) / "train_meta.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text())

    if args.bidir_full_attn == "auto":
        use_bidir = bool(meta.get("bidir_full_attn", False))
    else:
        use_bidir = args.bidir_full_attn == "1"

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": rank}, attn_implementation="eager"
    ).eval()
    inkling2_fast.patch_rel_bias_on_the_fly(model, bidir_full_attn=use_bidir)
    inkling2_fast.enable_fast_experts(model, "grouped_mm")

    hdim = model.config.text_config.hidden_size
    head = None
    letters = [chr(ord("A") + i) for i in range(26)]
    letter_ids_t = torch.tensor(
        [proc.tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in letters],
        device=device, dtype=torch.long,
    )
    if not args.zero_shot:
        head = DecisionReadoutHead(hdim, 255).to(device).eval()
        if args.readout and Path(args.readout).exists():
            head.load_state_dict(load_file(args.readout, device=str(device)))
        else:
            raise FileNotFoundError(f"Missing readout.safetensors at {args.readout}")

    prompt_style = args.prompt_style
    if prompt_style == "auto":
        prompt_style = meta.get("prompt_style", "bracket")

    answer_codes = None
    if prompt_style in ("answer_codes", "bidir_codes"):
        answer_codes, _ = build_answer_codes(proc.tokenizer, 255)
        pref = proc.tokenizer.encode("<|message_model|><|content_text|>Answer: (", add_special_tokens=False)
    else:
        pref = proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False)
    rows = load_rows(Path(args.input), args.kind)
    if args.limit:
        rows = rows[: args.limit]
    my_rows = [r for i, r in enumerate(rows) if i % world == rank]
    img_roots = [Path(p) for p in args.img_roots]

    out_p = Path(args.out_dir) / f"shard_{rank}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok, n_tot, n_esc = 0, 0, 0
    with open(out_p, "w", encoding="utf-8") as fo:
        for r in my_rows:
            k = len(r["options"])
            if k < 2 or k > 255:
                continue
            state_str = format_state_text(r["state"], max_chars=24000)
            if args.zero_shot and k <= 26:
                opt_lines = [f"({letters[j]}) {o}" for j, o in enumerate(r["options"])]
                q_block = (
                    f"Question: {r['instructions']}\n\nOptions:\n"
                    + "\n".join(opt_lines)
                    + "\n\nRespond with ONLY the single letter of the best option."
                )
                full_txt = f"Context:\n{state_str}\n\n{q_block}" if state_str else q_block
            elif prompt_style == "bidir_codes":
                full_txt = build_bidir_codes_prompt(
                    state_str=state_str, instructions=r["instructions"],
                    options=r["options"], codes=answer_codes, qtype=r["qtype"],
                )
            elif prompt_style == "answer_codes":
                full_txt = build_answer_codes_prompt(
                    state_str=state_str, instructions=r["instructions"],
                    options=r["options"], codes=answer_codes, qtype=r["qtype"],
                )
            else:
                q_block = build_question_block(r["instructions"], r["options"], qtype=r["qtype"])
                full_txt = f"Context:\n{state_str}\n\n{q_block}" if state_str else q_block
            imgs = []
            n_im = max(1, len(r["images"]))
            per_im_cap = max(262_144, min(1_638_400, 2_200_000 // n_im)) if n_im > 1 else 1_638_400
            for rel in r["images"]:
                found = None
                for root in img_roots:
                    for cand in (root / rel, root / "img_priv" / rel):
                        if cand.exists():
                            found = cand
                            break
                    if found:
                        break
                if found is None:
                    imgs = None
                    break
                imgs.append(resize_to_cap(Image.open(found), max_pixels=per_im_cap))
            if imgs is None:
                continue

            content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": full_txt}]
            inp = proc.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt",
            )
            ids = torch.cat([inp["input_ids"], torch.tensor([pref], dtype=torch.long)], dim=1)
            if ids.shape[1] > args.max_tokens and not imgs:
                h = int(args.max_tokens * 0.72)
                ids = torch.cat([ids[:, :h], ids[:, -(args.max_tokens - h):]], dim=1)
            ids = ids.to(device)
            pv = inp.get("pixel_values")
            grid = inp.get("image_grid_thw")
            if pv is not None:
                pv = pv.to(device, dtype=torch.bfloat16)
            if grid is not None:
                grid = grid.to(device)

            def get_logits_for_last_h(last_h):
                if args.zero_shot:
                    full_l = model.lm_head(last_h).float()[0]
                    return full_l.index_select(0, letter_ids_t[:k])
                return head(last_h)[0, :k]

            with torch.no_grad():
                model.config.text_config.loop_num_passes = args.loop_passes
                out = model.model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
                logits = get_logits_for_last_h(out.last_hidden_state[:, -1, :])
                probs = F.softmax(logits, dim=-1)

                esc = False
                if args.escalate_margin > 0.0 and k >= 2:
                    top2 = torch.topk(probs, 2).values
                    if float((top2[0] - top2[1]).item()) < args.escalate_margin:
                        model.config.text_config.loop_num_passes = args.loop_passes + 1
                        out4 = model.model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
                        logits4 = get_logits_for_last_h(out4.last_hidden_state[:, -1, :])
                        probs = 0.5 * probs + 0.5 * F.softmax(logits4, dim=-1)
                        logits = 0.5 * logits + 0.5 * logits4
                        esc = True
                        n_esc += 1

            pred_i = int(probs.argmax().item())
            hit = int(pred_i == r["gold_index"])
            n_ok += hit
            n_tot += 1
            rec = {
                "idx": r["idx"], "id": r["id"], "group": r["group"], "k": k,
                "qtype": r.get("qtype", "choice"), "qid": r.get("qid", ""),
                "hit": hit, "gold_index": r["gold_index"], "escalated": esc,
                "probs": [round(p, 5) for p in probs.cpu().tolist()],
                "gold_probs": [round(p, 5) for p in r["gold_probs"]],
            }
            if args.save_logits:
                rec["logits"] = [round(v, 5) for v in logits.cpu().tolist()]
                rec["slice"] = args.slice_name or r["group"]
            fo.write(json.dumps(rec) + "\n")
    print(f"[rank{rank}] DONE {n_tot} rows acc={100*n_ok/max(1,n_tot):.2f}% esc={n_esc} elapsed={time.time()-t0:.1f}s", flush=True)


def compute_ece(probs_list, gold_list, n_bins=15):
    confs = [max(p) for p in probs_list]
    hits = [1.0 if p.index(max(p)) == g else 0.0 for p, g in zip(probs_list, gold_list)]
    ece, n = 0.0, max(1, len(confs))
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if idxs:
            ece += (len(idxs) / n) * abs(sum(hits[i] for i in idxs) / len(idxs) - sum(confs[i] for i in idxs) / len(idxs))
    return ece


def aggregate(out_dir: Path, label: str):
    by_g = defaultdict(list)
    all_rows = []
    for p in sorted(out_dir.glob("shard_*.jsonl")):
        for ln in open(p):
            if ln.strip():
                r = json.loads(ln)
                by_g[r["group"]].append(r)
                all_rows.append(r)

    def summarize(rs):
        n = len(rs)
        acc = 100 * sum(r["hit"] for r in rs) / n
        sk = 100 * sum((r["hit"] - 1.0 / r["k"]) / (1.0 - 1.0 / r["k"]) for r in rs) / n
        nll = sum(-math.log(max(r["probs"][r["gold_index"]], 1e-7)) for r in rs) / n
        ece = compute_ece([r["probs"] for r in rs], [r["gold_index"] for r in rs])
        esc = 100 * sum(1 for r in rs if r.get("escalated")) / n
        # Extra binary F1 / pos-rate / nDCG@10 diagnostics for binary `noul` suites
        bin_noul = [r for r in rs if r["k"] == 2 and r.get("qtype") == "noul"]
        extra = ""
        if len(bin_noul) >= max(1, n // 2):
            tp = sum(1 for r in bin_noul if r["probs"][1] >= 0.5 and r["gold_index"] == 1)
            fp = sum(1 for r in bin_noul if r["probs"][1] >= 0.5 and r["gold_index"] == 0)
            fn = sum(1 for r in bin_noul if r["probs"][1] < 0.5 and r["gold_index"] == 1)
            prec = tp / max(1, tp + fp)
            rec_ = tp / max(1, tp + fn)
            f1 = 200 * prec * rec_ / max(1e-9, prec + rec_) if (tp > 0) else 0.0
            p_gold = 100 * sum(r["gold_index"] for r in bin_noul) / len(bin_noul)
            p_pred = 100 * sum(1 for r in bin_noul if r["probs"][1] >= 0.5) / len(bin_noul)
            mean_p = 100 * sum(r["probs"][1] for r in bin_noul) / len(bin_noul)
            # Compute grouped nDCG@10 when qid is populated
            by_q = defaultdict(list)
            for r in bin_noul:
                if r.get("qid"):
                    by_q[r["qid"]].append((r["probs"][1], r["gold_index"]))
            ndcgs = []
            for items in by_q.values():
                if sum(y for _, y in items) == 0:
                    continue
                ranked = sorted(items, key=lambda x: x[0], reverse=True)[:10]
                ideal = sorted(items, key=lambda x: x[1], reverse=True)[:10]
                dcg = sum(y / math.log2(i + 2) for i, (_, y) in enumerate(ranked))
                idcg = sum(y / math.log2(i + 2) for i, (_, y) in enumerate(ideal))
                if idcg > 0:
                    ndcgs.append(dcg / idcg)
            nd_s = f" nDCG@10={100*sum(ndcgs)/len(ndcgs):.2f}" if ndcgs else ""
            extra = f" | F1={f1:.2f} pos={p_pred:.1f}%/{p_gold:.1f}% meanP={mean_p:.1f}%{nd_s}"
        return acc, sk, nll, ece, esc, extra

    acc, sk, nll, ece, esc, extra_all = summarize(all_rows)
    g_stats = {g: summarize(v) for g, v in sorted(by_g.items())}
    mac_acc = sum(v[0] for v in g_stats.values()) / len(g_stats)
    mac_sk = sum(v[1] for v in g_stats.values()) / len(g_stats)
    print(f"\n=== {label} (n={len(all_rows)}, {len(by_g)} groups, esc={esc:.1f}%) ===")
    print(f"  MICRO: acc={acc:.2f}%  skill={sk:.2f}  nll={nll:.4f}  ECE={ece:.4f}{extra_all}")
    print(f"  MACRO: acc={mac_acc:.2f}%  skill={mac_sk:.2f}")
    for g, (ga, gs, gn, ge, _, gex) in g_stats.items():
        print(f"    {g:34s} n={len(by_g[g]):5d}  acc={ga:6.2f}%  skill={gs:6.2f}  nll={gn:.3f}  ECE={ge:.3f}{gex}")

    # Official arXiv:2611.33307v1 multilingual cross-lingual Gap summary when `ml_en` is present!
    if "ml_en" in by_g:
        def _ac(rs):
            a = 100.0 * sum(r["hit"] for r in rs) / max(1, len(rs))
            c = 100.0 * sum(max(r["probs"]) for r in rs) / max(1, len(rs))
            return a, c
        en_a, en_c = _ac(by_g["ml_en"])
        print(f"  --- Multilingual Parallel vs English (arXiv:2611.33307v1: en Acc={en_a:.2f}%, Conf={en_c:.2f}%) ---")
        d_accs, d_confs, gaps = [], [], []
        for g in sorted(by_g):
            if not g.startswith("ml_") or g == "ml_en":
                continue
            la, lc = _ac(by_g[g])
            da, dc = la - en_a, lc - en_c
            gap = dc - da
            d_accs.append(da); d_confs.append(dc); gaps.append(gap)
            print(f"    {g:12s} Acc={la:6.2f}% (dAcc={da:+6.2f})  Conf={lc:6.2f}% (dConf={dc:+6.2f})  Gap={gap:+6.2f}")
        if gaps:
            print(f"    NON-EN MEAN: dAcc={sum(d_accs)/len(d_accs):+.2f}  dConf={sum(d_confs)/len(d_confs):+.2f}  Gap={sum(gaps)/len(gaps):+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "agg"])
    ap.add_argument("--model", default="")
    ap.add_argument("--base-model", default="./models/Inkling-2-Mini")
    ap.add_argument("--readout", default="")
    ap.add_argument("--input", default="")
    ap.add_argument("--kind", default="unified", choices=["unified", "req", "vis_priv"])
    ap.add_argument("--img-roots", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--loop-passes", type=int, default=3)
    ap.add_argument("--escalate-margin", type=float, default=0.0)
    ap.add_argument("--save-logits", action="store_true")
    ap.add_argument("--slice-name", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--prompt-style", default="auto", choices=["auto", "bracket", "answer_codes", "bidir_codes"])
    ap.add_argument("--bidir-full-attn", default="auto", choices=["auto", "0", "1"])
    ap.add_argument("--zero-shot", action="store_true")
    args = ap.parse_args()
    if args.mode == "eval":
        eval_shard(args)
    else:
        aggregate(Path(args.out_dir), args.label)
