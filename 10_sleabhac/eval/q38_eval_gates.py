#!/usr/bin/env python3
"""Fast 8-GPU distributed evaluator & WiSE-FT / calibration runner for Qwen/Qwen3.8-27B.

Evaluates a single checkpoint (or WiSE-FT / multi-seed FP32 weight average) across ALL held-out
OOD & blind proxy suites (ZERO test contamination):
  TEXT:
    - blind_text_nd_proxy.jsonl (`eq_O` canary!)
    - blind_v3_highk.jsonl, blind_v3_multilingual.jsonl, blind_v3_sparse_noul.jsonl
    - pools/v9/heldout/HO_*.jsonl (exact Loom held-out reasoning!)
    - heldout_chess.jsonl.gz (Stockfish held-out Chess!)
    - libeval_clean.jsonl (held-out general reasoning)
    - calib_text.jsonl (temperature & ECE calibration)
  VISION:
    - recipe_privlike/priv_rows_v2.jsonl (12 Vision Private twins!)
    - blind_vision_ood_proxy.jsonl, blind_v3_multi_image.jsonl, blind_v3_contrastive_meme.jsonl
    - calib_vision.jsonl (temperature & ECE calibration)

Supports `--loop-passes 1|2` and `--gate-text-entropy` / `--gate-vis-entropy` so we can cleanly
ablate the damped mid-layer loop and entropy-gated 2nd pass on held-out proxies!
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_layout as LYT
import q38_loop as LOOP
import q38_ocr as OCR


def load_eval_suite(path: Path, kind: str) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with op(path, "rt", encoding="utf-8") as f:
        for idx, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if kind == "vis_priv":
                qs = r["questions"]
                qk, q = next(iter(qs.items()))
                keys, opts = LYT.options_of(q)
                exp = (r.get("expected") or {}).get(qk)
                gi = keys.index(exp) if exp in keys else 0
                pr = r.get("prompt") or {}
                rows.append({
                    "idx": idx,
                    "group": r.get("benchmark", r.get("set", "priv")),
                    "qtype": q.get("type", "choice"),
                    "state": r.get("state", ""),
                    "images": r.get("images") or [],
                    "instructions": LYT.instructions_of(q),
                    "options": opts,
                    "options_in_image": bool(pr.get("options_in_image", False)),
                    "gold_index": gi,
                    "gold_probs": [1.0 if j == gi else 0.0 for j in range(len(opts))],
                })
            elif kind == "esbar_req":
                qs = r.get("questions") or (r.get("request") or {}).get("questions") or {}
                qk, q = next(iter(qs.items()))
                keys, opts = LYT.options_of(q)
                exp = (r.get("expected") or {}).get(qk)
                sg = r.get("soft_gold") or {}
                if isinstance(sg, dict) and qk in sg and isinstance(sg[qk], dict):
                    sg = sg[qk]
                if sg:
                    gp = [max(0.0, float(sg.get(k, 0.0))) for k in keys]
                    s = sum(gp)
                    gp = [x / s for x in gp] if s > 0 else [1.0 / len(keys)] * len(keys)
                    gi = max(range(len(keys)), key=lambda j: gp[j])
                elif exp in keys:
                    gi = keys.index(exp)
                    gp = [1.0 if j == gi else 0.0 for j in range(len(keys))]
                else:
                    continue
                rows.append({
                    "idx": idx,
                    "group": r.get("family", r.get("set", path.stem)),
                    "qtype": q.get("type", "choice"),
                    "state": r.get("state", (r.get("request") or {}).get("state", "")),
                    "images": [],
                    "instructions": LYT.instructions_of(q),
                    "options": opts,
                    "options_in_image": False,
                    "gold_index": gi,
                    "gold_probs": gp,
                })
            else:
                opts = r["options"]
                gi = r.get("gold_index")
                gp = r.get("gold_probs") or (
                    [1.0 if j == gi else 0.0 for j in range(len(opts))] if gi is not None else [1.0 / len(opts)] * len(opts)
                )
                if gi is None:
                    gi = max(range(len(opts)), key=lambda j: gp[j])
                rows.append({
                    "idx": idx,
                    "group": str(r.get("sector") or r.get("bucket") or r.get("family") or r.get("source") or "all"),
                    "qtype": r.get("qtype", "choice"),
                    "state": r.get("state", ""),
                    "images": r.get("images") or [],
                    "instructions": str(r.get("instructions") or LYT.DEFAULT_INSTRUCTIONS),
                    "options": opts,
                    "options_in_image": bool(r.get("options_in_image", False)),
                    "gold_index": gi,
                    "gold_probs": gp,
                })
    return rows


def compute_suite_metrics(results: list[dict]) -> dict:
    """Compute overall accuracy, macro group accuracy, NLL, Brier/ECE, and per-group breakdown."""
    by_grp = collections.defaultdict(list)
    nlls = []
    corrects = []
    confs = []
    for r in results:
        by_grp[r["group"]].append(r)
        nlls.append(r["nll"])
        corrects.append(float(r["correct"]))
        confs.append(float(r["conf"]))
    grp_acc = {g: round(100.0 * sum(x["correct"] for x in xs) / max(1, len(xs)), 2) for g, xs in sorted(by_grp.items())}
    macro = round(sum(grp_acc.values()) / max(1, len(grp_acc)), 2)
    micro = round(100.0 * sum(corrects) / max(1, len(corrects)), 2)
    mean_nll = round(sum(nlls) / max(1, len(nlls)), 4)

    # 10-bin ECE
    ece = 0.0
    n = max(1, len(results))
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == 9 and c == 1.0)]
        if idxs:
            acc_b = sum(corrects[i] for i in idxs) / len(idxs)
            conf_b = sum(confs[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(acc_b - conf_b)

    # Optimal scalar temperature minimizing NLL on this split
    best_t, best_nll = 1.0, mean_nll
    if results and "logits" in results[0]:
        for t_int in range(50, 255, 5):
            T = t_int / 100.0
            s = 0.0
            for r in results:
                z = torch.tensor(r["logits"], dtype=torch.float32) / T
                gp = torch.tensor(r["gold_probs"], dtype=torch.float32)
                s += float(-(gp * F.log_softmax(z, dim=-1)).sum().item())
            m = s / n
            if m < best_nll:
                best_nll, best_t = m, T

    return {
        "n": len(results),
        "micro_acc": micro,
        "macro_acc": macro,
        "nll": mean_nll,
        "ece": round(ece, 4),
        "opt_temp": round(best_t, 2),
        "opt_nll": round(best_nll, 4),
        "groups": grp_acc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-model", default="", help="Stock Qwen/Qwen3.8-27B dir for WiSE-FT interpolation if wise_lambda > 0")
    ap.add_argument("--wise-lambda", type=float, default=0.0, help="WiSE-FT weight on stock base: theta = (1-lam)*FT + lam*stock")
    ap.add_argument("--suites", nargs="+", required=True, help="List of name:kind:path entries")
    ap.add_argument("--vis-img-roots", nargs="*", default=[])
    ap.add_argument("--ocr-caches", nargs="*", default=[])
    ap.add_argument("--use-ocr", action="store_true")
    ap.add_argument("--no-bidir", action="store_true")
    ap.add_argument("--loop-passes", type=int, default=0, help="0=auto from q38_config.json, 1=disable loop, 2=enable loop")
    ap.add_argument("--gate-text-entropy", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    ckpt_dir = Path(args.model)
    cfg_p = ckpt_dir / "q38_config.json"
    qcfg = json.loads(cfg_p.read_text()) if cfg_p.is_file() else {}

    proc = AutoProcessor.from_pretrained(str(ckpt_dir))
    LYT.set_processor_pixel_cap(proc, LYT.DEFAULT_MAX_PIXELS_SINGLE)
    tok = proc.tokenizer
    codes, code_ids = LYT.build_codes(tok, LYT.N_CODES)

    use_bidir = (not args.no_bidir) and bool(qcfg.get("bidir_full_attn", True))
    text_layout = str(qcfg.get("text_layout", "sandwich"))
    loop_passes = args.loop_passes if args.loop_passes > 0 else int(qcfg.get("loop_passes", 1))
    loop_start = int(qcfg.get("loop_start", 24))
    loop_end = int(qcfg.get("loop_end", 44))

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).to(dev)

    # Optional in-memory WiSE-FT interpolation with stock base on GPU (zero disk writes needed for sweep!)
    lam = float(args.wise_lambda)
    if lam > 0.0 and args.base_model:
        base_m = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.base_model, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        base_sd = base_m.state_dict()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in base_sd:
                    bp = base_sd[name].to(device=dev, dtype=torch.float32)
                    p.copy_(((1.0 - lam) * p.float() + lam * bp).to(dtype=p.dtype))
        del base_sd, base_m
        torch.cuda.empty_cache()

    if use_bidir:
        LYT.enable_bidir_on_model(model)

    hdim = int(model.config.text_config.hidden_size)
    use_loop = loop_passes >= 2
    head = LOOP.DecisionReadoutHead(hdim, len(codes), use_loop=use_loop).to(dev)
    rp = ckpt_dir / "readout.safetensors"
    if rp.is_file():
        sd = load_file(str(rp), device=str(dev))
        if "loop_eta_logit" not in sd and use_loop:
            use_loop = False
            loop_passes = 1
            head = LOOP.DecisionReadoutHead(hdim, len(codes), use_loop=False).to(dev)
        head.load_state_dict(sd, strict=False)
        if lam > 0.0 and args.base_model:
            # Interpolate readout head weight with stock lm_head codes as well!
            w0 = model.lm_head.weight.detach()[code_ids].float()
            with torch.no_grad():
                head.proj.weight.copy_((1.0 - lam) * head.proj.weight + lam * (w0 / 1.5))
                head.proj.bias.mul_(1.0 - lam)
    else:
        head.init_from_lm_head(model.lm_head.weight, code_ids, temp=1.0, balance_norms=False)

    if use_loop:
        LOOP.install_damped_loop(
            model.model.language_model,
            loop_start=loop_start,
            loop_end=loop_end,
            loop_passes=loop_passes,
            eta_fn=lambda: head.current_eta(),
        )

    model.eval()
    head.eval()
    vis_roots = [Path(p) for p in args.vis_img_roots]
    ocr_cache = OCR.load_ocr_caches(args.ocr_caches) if (args.use_ocr and args.ocr_caches) else {}

    summary = {
        "model": str(ckpt_dir),
        "wise_lambda": lam,
        "bidir": use_bidir,
        "loop_passes": loop_passes,
        "loop_eta": round(float(head.current_eta().item()), 5) if use_loop else 0.0,
        "suites": {},
    }

    for spec in args.suites:
        sname, skind, spath = spec.split(":", 2)
        p = Path(spath)
        if not p.exists():
            if rank == 0:
                print(f"[EVAL] Skipping missing suite {sname}: {spath}", flush=True)
            continue
        all_rows = load_eval_suite(p, skind)
        mine = all_rows[rank::world]
        t0 = time.perf_counter()
        local_res = []
        with torch.inference_mode():
            for r in mine:
                k = len(r["options"])
                if k < 2 or k > len(codes):
                    continue
                if r["images"]:
                    per_cap = LYT.per_image_pixel_cap(len(r["images"]))
                    pils, otxts = [], []
                    ok = True
                    for rel in r["images"]:
                        fp = next(((rt / rel) for rt in vis_roots if (rt / rel).exists()), None)
                        if fp is None:
                            ok = False
                            break
                        pils.append(LYT.resize_to_cap(Image.open(fp), per_cap))
                        if args.use_ocr:
                            otxts.append(ocr_cache.get(rel, ""))
                    if not ok:
                        continue
                    ob = OCR.format_ocr_block(otxts) if args.use_ocr else ""
                    prompt = LYT.render_vision_prompt(
                        proc, r["instructions"], r["options"], codes, len(pils),
                        ocr_block=ob, state_text=LYT.describe(r["state"]),
                        options_in_image=bool(r.get("options_in_image", False)),
                    )
                    enc = proc(text=[prompt], images=pils, return_tensors="pt")
                    ids = enc["input_ids"].to(dev)
                    pv = enc["pixel_values"].to(dev, dtype=torch.bfloat16) if enc.get("pixel_values") is not None else None
                    grid = enc["image_grid_thw"].to(dev) if enc.get("image_grid_thw") is not None else None
                    mm_tt = enc["mm_token_type_ids"].to(dev) if enc.get("mm_token_type_ids") is not None else None
                    out = model.model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_tt, use_cache=False)
                    z = head(out.last_hidden_state[0, -1])[:k].float()
                else:
                    prompt = LYT.render_text_prompt(
                        tok, LYT.describe(r["state"]), r["instructions"], r["options"], codes, text_layout=text_layout
                    )
                    ids_l = tok.encode(prompt, add_special_tokens=False)
                    if len(ids_l) > args.max_tokens:
                        hd = int(args.max_tokens * 0.55)
                        ids_l = ids_l[:hd] + ids_l[-(args.max_tokens - hd):]
                    ids = torch.tensor([ids_l], dtype=torch.long, device=dev)
                    out = model.model(input_ids=ids, use_cache=False)
                    z = head(out.last_hidden_state[0, -1])[:k].float()

                    if args.gate_text_entropy > 0.0 and r["qtype"] == "choice" and k >= 2:
                        p1 = torch.softmax(z, dim=-1).tolist()
                        h = -sum(px * math.log(max(px, 1e-12)) for px in p1) / math.log(k)
                        if h >= args.gate_text_entropy:
                            rev_p = LYT.render_text_prompt(
                                tok, LYT.describe(r["state"]), r["instructions"], list(reversed(r["options"])), codes, text_layout=text_layout
                            )
                            r_ids = tok.encode(rev_p, add_special_tokens=False)
                            if len(r_ids) > args.max_tokens:
                                hd = int(args.max_tokens * 0.55)
                                r_ids = r_ids[:hd] + r_ids[-(args.max_tokens - hd):]
                            out2 = model.model(input_ids=torch.tensor([r_ids], dtype=torch.long, device=dev), use_cache=False)
                            z2_rev = head(out2.last_hidden_state[0, -1])[:k].float()
                            z2 = torch.flip(z2_rev, dims=[0])
                            z = 0.5 * (z - z.mean()) + 0.5 * (z2 - z2.mean())

                probs = torch.softmax(z, dim=-1)
                pred = int(probs.argmax().item())
                gp = torch.tensor(r["gold_probs"], device=dev, dtype=torch.float32)
                gp = gp / gp.sum().clamp(min=1e-12)
                nll = float(-(gp * F.log_softmax(z, dim=-1)).sum().item())
                local_res.append({
                    "group": r["group"],
                    "correct": int(pred == r["gold_index"]),
                    "conf": float(probs[pred].item()),
                    "nll": nll,
                    "logits": [round(float(x), 4) for x in z.cpu().tolist()],
                    "gold_probs": r["gold_probs"],
                })

        gathered = [None] * world
        dist.all_gather_object(gathered, local_res)
        if rank == 0:
            flat = [x for sub in gathered for x in sub]
            met = compute_suite_metrics(flat)
            met["sec"] = round(time.perf_counter() - t0, 1)
            summary["suites"][sname] = met
            print(
                f"[EVAL] {sname:22s} n={met['n']:5d} micro={met['micro_acc']:6.2f} "
                f"macro={met['macro_acc']:6.2f} nll={met['nll']:.4f} ece={met['ece']:.4f} "
                f"T*={met['opt_temp']:.2f} ({met['sec']}s)",
                flush=True,
            )

    if rank == 0:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"[EVAL] Saved summary -> {out_p}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
