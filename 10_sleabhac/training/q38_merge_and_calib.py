#!/usr/bin/env python3
"""Uniform multi-seed FP32 weight averaging + WiSE-FT stock interpolation + temperature folding
for Qwen/Qwen3.8-27B unified checkpoints.

100% merge-free with respect to external/competitor models: ONLY averages our own independent
training seeds plus optional WiSE-FT interpolation with stock Apache-2.0 Qwen/Qwen3.8-27B.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def load_index_map(ckpt_dir: Path) -> tuple[dict[str, str], dict[str, Path]]:
    idx_p = ckpt_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        wm = json.loads(idx_p.read_text())["weight_map"]
        return wm, {fn: ckpt_dir / fn for fn in set(wm.values())}
    single = ckpt_dir / "model.safetensors"
    if single.is_file():
        sd = load_file(str(single), device="cpu")
        return {k: "model.safetensors" for k in sd.keys()}, {"model.safetensors": single}
    raise FileNotFoundError(f"No safetensors index or model.safetensors in {ckpt_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="One or more fine-tuned Qwen3.8-27B checkpoint dirs")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Optional weights for --ckpts (default uniform)")
    ap.add_argument("--base-model", default="", help="Stock Qwen/Qwen3.8-27B dir for WiSE-FT interpolation")
    ap.add_argument("--wise-lambda", type=float, default=0.0, help="WiSE-FT weight on stock Qwen3.8-27B (0..1)")
    ap.add_argument("--temperature", type=float, default=1.0, help="Calibration temperature folded into readout.safetensors")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ckpts = [Path(p) for p in args.ckpts]
    n = len(ckpts)
    if args.weights:
        assert len(args.weights) == n
        s = sum(args.weights)
        ws = [w / s for w in args.weights]
    else:
        ws = [1.0 / n] * n

    lam = float(args.wise_lambda)
    assert 0.0 <= lam < 1.0
    if lam > 0.0 and not args.base_model:
        raise ValueError("--base-model required when --wise-lambda > 0")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stream shard-by-shard using ckpt[0]'s shard layout so host RAM stays < 18 GB!
    wm0, files0 = load_index_map(ckpts[0])
    other_maps = [load_index_map(c) for c in ckpts[1:]]
    base_map = load_index_map(Path(args.base_model)) if lam > 0.0 else None

    # Group keys by ckpt0 shard filename
    shard_to_keys: dict[str, list[str]] = {}
    for k, fn in wm0.items():
        shard_to_keys.setdefault(fn, []).append(k)

    # Cache open shard dicts minimally per source to avoid repeated reads
    total_bytes = 0
    new_weight_map: dict[str, str] = {}

    def _load_key_from(src_wm, src_files, shard_cache, key):
        fn = src_wm[key]
        if fn not in shard_cache:
            if len(shard_cache) >= 2:
                shard_cache.clear()
            shard_cache[fn] = load_file(str(src_files[fn]), device="cpu")
        return shard_cache[fn][key]

    other_caches = [{} for _ in other_maps]
    base_cache: dict = {}

    for shard_fn, keys in sorted(shard_to_keys.items()):
        sd0 = load_file(str(files0[shard_fn]), device="cpu")
        out_shard: dict[str, torch.Tensor] = {}
        for k in keys:
            t0 = sd0[k]
            dt = t0.dtype
            if not dt.is_floating_point:
                out_shard[k] = t0.clone()
                continue
            acc = t0.float() * ((1.0 - lam) * ws[0])
            for oi, (owm, ofiles) in enumerate(other_maps):
                ti = _load_key_from(owm, ofiles, other_caches[oi], k)
                acc.add_(ti.float(), alpha=(1.0 - lam) * ws[oi + 1])
            if lam > 0.0 and base_map is not None and k in base_map[0]:
                tb = _load_key_from(base_map[0], base_map[1], base_cache, k)
                acc.add_(tb.float(), alpha=lam)
            t_out = acc.to(dtype=dt).contiguous()
            out_shard[k] = t_out
            total_bytes += t_out.numel() * t_out.element_size()
            new_weight_map[k] = shard_fn
        save_file(out_shard, str(out_dir / shard_fn))
        del sd0, out_shard
        print(f"[MERGE] Wrote {shard_fn} ({len(keys)} tensors)", flush=True)

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, indent=2)
    )

    # Average readout.safetensors + optional stock lm_head anchor + fold calibration temperature
    ro0 = load_file(str(ckpts[0] / "readout.safetensors"), device="cpu")
    ro_out = {}
    qcfg0 = json.loads((ckpts[0] / "q38_config.json").read_text()) if (ckpts[0] / "q38_config.json").is_file() else {}

    base_lm_codes = None
    if lam > 0.0 and base_map is not None and "lm_head.weight" in base_map[0] and qcfg0.get("code_ids"):
        lm_w = _load_key_from(base_map[0], base_map[1], base_cache, "lm_head.weight")
        base_lm_codes = lm_w[qcfg0["code_ids"]].float() / 1.5

    for rk in ro0.keys():
        if rk == "loop_eta_logit":
            # Average loop_eta in probability space (or logit space across seeds) without pulling to 0
            acc = ro0[rk].float() * ws[0]
            for oi, c in enumerate(ckpts[1:]):
                roi = load_file(str(c / "readout.safetensors"), device="cpu")
                acc.add_(roi[rk].float(), alpha=ws[oi + 1])
            ro_out[rk] = acc.contiguous()
        else:
            acc = ro0[rk].float() * ((1.0 - lam) * ws[0])
            for oi, c in enumerate(ckpts[1:]):
                roi = load_file(str(c / "readout.safetensors"), device="cpu")
                acc.add_(roi[rk].float(), alpha=(1.0 - lam) * ws[oi + 1])
            if lam > 0.0 and rk == "proj.weight" and base_lm_codes is not None:
                acc.add_(base_lm_codes, alpha=lam)
            # Fold scalar temperature T directly into readout weight & bias so T=1.0 at inference!
            acc = acc / float(args.temperature)
            ro_out[rk] = acc.contiguous()

    save_file(ro_out, str(out_dir / "readout.safetensors"))

    # Copy config & tokenizer JSONs from ckpts[0]
    for f in ckpts[0].iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("model.safetensors.index.json", "q38_config.json"):
            shutil.copy2(f, out_dir / f.name)

    qcfg_out = dict(qcfg0)
    qcfg_out["temperature"] = 1.0  # already folded into readout.safetensors!
    qcfg_out["folded_temperature"] = float(args.temperature)
    qcfg_out["merged_ckpts"] = [str(c) for c in ckpts]
    qcfg_out["merged_weights"] = ws
    qcfg_out["wise_lambda"] = lam
    if "loop_eta_logit" in ro_out:
        qcfg_out["loop_eta"] = round(float(0.75 * torch.sigmoid(ro_out["loop_eta_logit"]).item()), 6)
    (out_dir / "q38_config.json").write_text(json.dumps(qcfg_out, indent=2))
    print(
        f"[MERGE] Done -> {out_dir} ({total_bytes / 1e9:.2f} GB, seeds={n}, wise_lambda={lam}, folded_T={args.temperature})",
        flush=True,
    )


if __name__ == "__main__":
    main()
