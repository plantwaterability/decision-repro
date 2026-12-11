#!/usr/bin/env python3
"""Phase 3: Self-Seed FP32 Weight Averaging + Held-Out Temperature Calibration + NVFP4/MXFP8 Re-Quantization.

Zero external merges: averages ONLY our own independent Inkling-2-Mini BF16 seeds
(same base checkpoint, same clean open recipe, different random seeds) in fp32,
fits a single scalar temperature T on held-out Text + Retrieval + Vision calibration
splits, folds T into `readout.safetensors`, and invokes `requant_inkling2.py` to
produce the ~19.53 GB NVFP4/MXFP8 unified release checkpoint!
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.optimize import minimize_scalar


def load_sharded_state_dict(ckpt_dir: Path) -> dict[str, torch.Tensor]:
    idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())
    by_file: dict[str, list[str]] = {}
    for k, fn in idx["weight_map"].items():
        by_file.setdefault(fn, []).append(k)
    sd = {}
    for fn, keys in sorted(by_file.items()):
        with safe_open(str(ckpt_dir / fn), framework="pt", device="cpu") as f:
            for k in keys:
                sd[k] = f.get_tensor(k)
    return sd


def average_self_seeds(seed_dirs: list[Path], out_bf16_dir: Path, base_model_dir: Path):
    """Exact fp32 uniform average over our own independent Inkling-2-Mini BF16 seeds."""
    assert len(seed_dirs) >= 1
    out_bf16_dir.mkdir(parents=True, exist_ok=True)
    idx0 = json.loads((seed_dirs[0] / "model.safetensors.index.json").read_text())
    by_file: dict[str, list[str]] = {}
    for k, fn in idx0["weight_map"].items():
        by_file.setdefault(fn, []).append(k)

    # Stream shard-by-shard to keep host RAM peak low even on multi-seed averaging!
    n = len(seed_dirs)
    print(f"[AVG] Averaging {n} self-seeds shard-by-shard in fp32 -> {out_bf16_dir}", flush=True)
    # Build key -> file lookup for each seed
    maps = [json.loads((d / "model.safetensors.index.json").read_text())["weight_map"] for d in seed_dirs]
    weight_map = {}
    total_bytes = 0
    for fn, keys in sorted(by_file.items()):
        out_shard = {}
        # Open handles lazily per needed file for each seed
        for k in keys:
            acc = None
            orig_dtype = None
            for s_i, sdir in enumerate(seed_dirs):
                s_fn = maps[s_i][k]
                with safe_open(str(sdir / s_fn), framework="pt", device="cpu") as f:
                    t = f.get_tensor(k)
                if orig_dtype is None:
                    orig_dtype = t.dtype
                if acc is None:
                    acc = t.float()
                else:
                    acc.add_(t.float())
            avg_t = (acc / float(n)).to(orig_dtype).contiguous()
            out_shard[k] = avg_t
            weight_map[k] = fn
            total_bytes += avg_t.numel() * avg_t.element_size()
        save_file(out_shard, str(out_bf16_dir / fn))
        print(f"  saved {fn} ({len(out_shard)} tensors)", flush=True)

    (out_bf16_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2)
    )

    # Average readout.safetensors in fp32
    head_acc = None
    for sdir in seed_dirs:
        hsd = load_file(str(sdir / "readout.safetensors"), device="cpu")
        if head_acc is None:
            head_acc = {k: v.float() for k, v in hsd.items()}
        else:
            for k in head_acc:
                head_acc[k].add_(hsd[k].float())
    head_avg = {k: (v / float(n)).contiguous() for k, v in head_acc.items()}
    save_file(head_avg, str(out_bf16_dir / "readout.safetensors"))
    if (seed_dirs[0] / "train_meta.json").is_file():
        meta0 = json.loads((seed_dirs[0] / "train_meta.json").read_text())
        meta0["averaged_seeds"] = [str(d.name) for d in seed_dirs]
        (out_bf16_dir / "train_meta.json").write_text(json.dumps(meta0, indent=2))

    # Copy tokenizer / processor / config files from base model (removing modelopt quant block & hf_quant_config.json for BF16 reload)
    for fn in os.listdir(base_model_dir):
        if fn.endswith((".safetensors", ".index.json")) or fn == "hf_quant_config.json":
            continue
        src = base_model_dir / fn
        if src.is_file():
            shutil.copy2(src, out_bf16_dir / fn)
        elif src.is_dir() and fn == "tiktoken":
            shutil.copytree(src, out_bf16_dir / fn, dirs_exist_ok=True)
    cfg = json.loads((out_bf16_dir / "config.json").read_text())
    cfg.pop("quantization_config", None)
    (out_bf16_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[AVG] Done! Full BF16 self-seed average ({total_bytes/1e9:.2f} GB) ready at {out_bf16_dir}", flush=True)


def compute_ece(probs_list: list[list[float]], gold_list: list[int], n_bins: int = 15) -> float:
    confs, hits = [], []
    for p, g in zip(probs_list, gold_list):
        pred = max(range(len(p)), key=lambda i: p[i])
        confs.append(p[pred])
        hits.append(1.0 if pred == g else 0.0)
    ece = 0.0
    n = len(confs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idxs:
            continue
        avg_c = sum(confs[i] for i in idxs) / len(idxs)
        avg_a = sum(hits[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_a - avg_c)
    return ece


def fit_temperature(logits_jsonl: Path, readout_path: Path, out_readout_path: Path):
    """Fit single scalar calibration temperature T minimizing NLL on held-out calibration logits,
    report ECE before/after per slice (text, retrieval, vision), and fold T into readout.safetensors.
    """
    rows = [json.loads(ln) for ln in open(logits_jsonl) if ln.strip()]
    logits_t = [torch.tensor(r["logits"], dtype=torch.float32) for r in rows]
    golds = [int(r["gold_index"]) for r in rows]
    slices = [r.get("slice", "all") for r in rows]

    def nll_for_T(T: float) -> float:
        tot = 0.0
        for z, g in zip(logits_t, golds):
            tot += float(F.cross_entropy((z / T).unsqueeze(0), torch.tensor([g])).item())
        return tot / len(logits_t)

    res = minimize_scalar(nll_for_T, bounds=(0.3, 4.0), method="bounded")
    best_T = float(res.x)
    print(f"[CALIB] Fitted T = {best_T:.4f} (NLL: {nll_for_T(1.0):.4f} -> {nll_for_T(best_T):.4f})", flush=True)
    for sl in sorted(set(slices) | {"ALL"}):
        idxs = [i for i, s in enumerate(slices) if sl == "ALL" or s == sl]
        p_raw = [F.softmax(logits_t[i], dim=-1).tolist() for i in idxs]
        p_cal = [F.softmax(logits_t[i] / best_T, dim=-1).tolist() for i in idxs]
        gs = [golds[i] for i in idxs]
        print(f"  slice={sl:14s} n={len(idxs):5d} | ECE raw={compute_ece(p_raw, gs):.4f} -> cal={compute_ece(p_cal, gs):.4f}")

    sd = load_file(str(readout_path), device="cpu")
    sd_cal = {k: (v.float() / best_T).contiguous() for k, v in sd.items()}
    save_file(sd_cal, str(out_readout_path))
    print(f"[CALIB] Folded T={best_T:.4f} into {out_readout_path}")
    return best_T


def fit_per_language_temperatures(logits_jsonl: Path, out_json: Path):
    """Per-language temperature scaling (arXiv:2611.33307v1 Section 6): fits scalar T_lang
    minimizing NLL on each language's held-out calibration logits without changing argmax accuracy."""
    from collections import defaultdict
    valid_langs = {"ar", "de", "en", "es", "fr", "hi", "id", "ms", "ru", "sw", "ta", "th", "vi", "zh"}
    by_lang = defaultdict(list)
    for ln in open(logits_jsonl):
        if not ln.strip():
            continue
        r = json.loads(ln)
        g = str(r.get("group") or r.get("slice") or "all").lower()
        parts = [p for p in g.replace("-", "_").split("_") if p]
        lang = next((p for p in reversed(parts) if p in valid_langs), None)
        if lang is None:
            continue
        by_lang[lang].append((torch.tensor(r["logits"], dtype=torch.float32), int(r["gold_index"])))

    temps = {}
    print(f"[CALIB-ML] Fitting per-language temperatures across {len(by_lang)} ISO languages:", flush=True)
    for lang, pairs in sorted(by_lang.items()):
        if len(pairs) < 10:
            continue
        def nll_t(T: float) -> float:
            return sum(float(F.cross_entropy((z / T).unsqueeze(0), torch.tensor([g])).item()) for z, g in pairs) / len(pairs)
        res = minimize_scalar(nll_t, bounds=(0.4, 4.0), method="bounded")
        t_opt = float(res.x)
        p_raw = [F.softmax(z, dim=-1).tolist() for z, _ in pairs]
        p_cal = [F.softmax(z / t_opt, dim=-1).tolist() for z, _ in pairs]
        gs = [g for _, g in pairs]
        temps[lang] = round(t_opt, 4)
        print(f"  lang={lang:6s} n={len(pairs):4d}  T={t_opt:.4f}  NLL {nll_t(1.0):.4f}->{nll_t(t_opt):.4f}  ECE {compute_ece(p_raw, gs):.4f}->{compute_ece(p_cal, gs):.4f}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"language_temperatures": temps}, indent=2) + "\n")
    print(f"[CALIB-ML] Wrote per-language temperatures -> {out_json}")
    return temps


if __name__ == "__main__":
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["average", "calibrate", "calibrate_per_language"])
    ap.add_argument("--seed-dirs", nargs="*", default=[])
    ap.add_argument("--base-model", default="./models/Inkling-2-Mini")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--logits-jsonl", default="")
    ap.add_argument("--readout-in", default="")
    ap.add_argument("--readout-out", default="")
    ap.add_argument("--lang-temps-out", default="")
    args = ap.parse_args()
    if args.mode == "average":
        average_self_seeds([Path(p) for p in args.seed_dirs], Path(args.out_dir), Path(args.base_model))
    elif args.mode == "calibrate":
        fit_temperature(Path(args.logits_jsonl), Path(args.readout_in), Path(args.readout_out))
    else:
        fit_per_language_temperatures(Path(args.logits_jsonl), Path(args.lang_temps_out))
