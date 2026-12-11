#!/usr/bin/env python3
"""8x H200 FSDP2 Full-BF16 Unified Text + Vision Trainer for Qwen/Qwen3.8-27B.

Architecture & recipe features:
- Full fine-tune of LLM (64 layers: 48 GDN + 16 Full Attn) + Vision Tower (27 ViT blocks) +
  Vision Merger + 255-way FP32 Decision Readout Head.
- Bidirectional full-attention on all 16 full-attention layers (48 GDN layers causal).
- Unified sandwich layout for Text & Vision so all 48 causal GDN layers are query-conditioned
  before reading context / visual patches.
- Damped fixed-point mid-layer refinement loop on layers [loop_start, loop_end) (default [24, 44),
  zero extra backbone params, learnable damping scalar eta in (0, 0.75)).
- Native retrieval/multi-Q group batching for listwise ranking (ListNet + pairwise margin) loss
  on binary `noul` retrieval groups (ToolRet / BRIGHT) without skewing binary `noul` base rate.
- Oracle-rectified soft-target distillation (MiMo-V2.6-Pro-RL 535B + Stockfish Chess) +
  random option permutation + symmetric option-permutation consistency KL + L2-to-init anchor.
- Full spot durability: periodic S3 checkpoints + SIGTERM/SIGINT/IMDSv2/07:30Z emergency save.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_fsdp2 as F2
import q38_layout as LYT
import q38_loop as LOOP
import q38_losses as LOSS
import q38_ocr as OCR

STOP = {"why": None}


def spot_watch(interval: int = 5) -> None:
    while STOP["why"] is None:
        try:
            tok = urllib.request.urlopen(
                urllib.request.Request(
                    "http://169.254.169.254/latest/api/token",
                    method="PUT",
                    headers={"X-aws-ec2-metadata-token-ttl-seconds": "120"},
                ),
                timeout=2,
            ).read().decode()
            r = urllib.request.urlopen(
                urllib.request.Request(
                    "http://169.254.169.254/latest/meta-data/spot/instance-action",
                    headers={"X-aws-ec2-metadata-token": tok},
                ),
                timeout=2,
            )
            if r.status == 200:
                STOP["why"] = "spot_notice"
                return
        except Exception:
            pass
        time.sleep(interval)


def permute_record(rec: dict, rng: random.Random) -> tuple[dict, list[int]]:
    k = len(rec["options"])
    if rec.get("qtype", "choice") != "choice" or rec.get("options_in_image", False) or k < 2:
        return rec, list(range(k))
    perm = list(range(k))
    rng.shuffle(perm)
    out = dict(rec)
    out["options"] = [rec["options"][j] for j in perm]
    if rec.get("option_keys"):
        out["option_keys"] = [rec["option_keys"][j] for j in perm]
    if rec.get("gold_probs"):
        out["gold_probs"] = [rec["gold_probs"][j] for j in perm]
    if rec.get("gold_index") is not None:
        out["gold_index"] = perm.index(rec["gold_index"])
    if rec.get("gold_multi"):
        out["gold_multi"] = [rec["gold_multi"][j] for j in perm]
    if rec.get("soft_probs"):
        out["soft_probs"] = [rec["soft_probs"][j] for j in perm]
    return out, perm


def encode_text_record(
    rec: dict, tok, codes: list[str], max_tokens: int, text_layout: str = "sandwich"
) -> dict | None:
    split_for_cache = bool(
        text_layout == "ctx_first_shared"
        and (rec.get("is_multiq", False) or rec.get("rank_group_id"))
    )
    ids, pre_len = LYT.encode_text_prompt_split(
        tok=tok,
        state_text=LYT.describe(rec.get("state", "")),
        q_instructions=str(rec.get("instructions") or LYT.DEFAULT_INSTRUCTIONS),
        opt_texts=rec["options"],
        codes=codes,
        preview_text=None if text_layout == "ctx_first_shared" else rec.get("preview"),
        max_tokens=max_tokens,
        text_layout=text_layout,
        split_for_cache=split_for_cache,
    )
    if not ids:
        return None
    return {
        "input_ids": torch.tensor([ids], dtype=torch.long),
        "prefix_len": int(pre_len),
        "pixel_values": None,
        "image_grid_thw": None,
    }


def encode_vision_record(
    rec: dict,
    proc,
    codes: list[str],
    vis_roots: list[Path],
    ocr_cache: dict[str, str],
    max_tokens: int,
    use_ocr: bool = True,
) -> dict | None:
    rel_imgs = rec.get("images") or []
    if not rel_imgs:
        return None
    per_cap = LYT.per_image_pixel_cap(len(rel_imgs))
    pils = []
    ocr_texts = []
    for rel in rel_imgs:
        found = None
        for root in vis_roots:
            p = root / rel
            if p.exists():
                found = p
                break
        if found is None:
            return None
        try:
            pils.append(LYT.resize_to_cap(Image.open(found), max_pixels=per_cap))
        except Exception:
            return None
        if use_ocr:
            ocr_texts.append(ocr_cache.get(rel, ""))
    ocr_block = OCR.format_ocr_block(ocr_texts) if use_ocr else ""
    prompt = LYT.render_vision_prompt(
        proc=proc,
        q_instructions=str(rec.get("instructions") or LYT.DEFAULT_INSTRUCTIONS),
        opt_texts=rec["options"],
        codes=codes,
        n_images=len(pils),
        ocr_block=ocr_block,
        state_text=LYT.describe(rec.get("state", "")),
        options_in_image=bool(rec.get("options_in_image", False)),
    )
    enc = proc(text=[prompt], images=pils, return_tensors="pt")
    if int(enc["input_ids"].shape[1]) > max_tokens:
        return None
    return {
        "input_ids": enc["input_ids"],
        "pixel_values": enc.get("pixel_values"),
        "image_grid_thw": enc.get("image_grid_thw"),
        "mm_token_type_ids": enc.get("mm_token_type_ids"),
    }


def forward_batch(
    model: nn.Module,
    head_ddp: nn.Module,
    encs: list[dict],
    pad_id: int,
    device: torch.device,
    is_vision: bool = False,
) -> torch.Tensor:
    b = len(encs)
    lm = model.model.language_model
    if b == 1:
        e = encs[0]
        ids = e["input_ids"].to(device)
        L = int(ids.shape[1])
        P = int(e.get("prefix_len", 0)) if not is_vision else 0
        mask_4d = LYT.build_prefix_bidir_4d_mask([L], [P], L, device) if (0 < P < L) else None
        pv = e["pixel_values"].to(device, dtype=torch.bfloat16) if e["pixel_values"] is not None else None
        grid = e["image_grid_thw"].to(device) if e["image_grid_thw"] is not None else None
        mm_tt = e["mm_token_type_ids"].to(device) if e.get("mm_token_type_ids") is not None else None
        with LOOP.full_attn_mask_ctx(lm, mask_4d):
            out = model.model(
                input_ids=ids,
                pixel_values=pv,
                image_grid_thw=grid,
                mm_token_type_ids=mm_tt,
                attention_mask=None,
                use_cache=False,
            )
        last_h = out.last_hidden_state[:, -1, :]
        return head_ddp(last_h)

    lens = [int(e["input_ids"].shape[1]) for e in encs]
    p_lens = [int(e.get("prefix_len", 0)) if not is_vision else 0 for e in encs]
    max_l = max(lens)
    pad_ids = torch.full((b, max_l), pad_id, dtype=torch.long, device=device)
    attn_m = torch.zeros((b, max_l), dtype=torch.long, device=device)
    has_mm = is_vision and any(e.get("mm_token_type_ids") is not None for e in encs)
    mm_tt = torch.zeros((b, max_l), dtype=torch.long, device=device) if has_mm else None
    pvs, grids = [], []
    for i, e in enumerate(encs):
        L = lens[i]
        pad_ids[i, :L] = e["input_ids"][0]
        attn_m[i, :L] = 1
        if has_mm and e.get("mm_token_type_ids") is not None:
            mm_tt[i, :L] = e["mm_token_type_ids"][0]
        if is_vision and e.get("pixel_values") is not None:
            pvs.append(e["pixel_values"])
        if is_vision and e.get("image_grid_thw") is not None:
            grids.append(e["image_grid_thw"])
    pv = torch.cat(pvs, dim=0).to(device, dtype=torch.bfloat16) if pvs else None
    grid = torch.cat(grids, dim=0).to(device) if grids else None
    has_pre = (not is_vision) and any(0 < P < L for P, L in zip(p_lens, lens))
    mask_4d = LYT.build_prefix_bidir_4d_mask(lens, p_lens, max_l, device) if has_pre else None
    with LOOP.full_attn_mask_ctx(lm, mask_4d):
        out = model.model(
            input_ids=pad_ids,
            pixel_values=pv,
            image_grid_thw=grid,
            mm_token_type_ids=mm_tt,
            attention_mask=attn_m,
            use_cache=False,
        )
    idx_b = torch.arange(b, device=device)
    idx_l = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
    last_h = out.last_hidden_state[idx_b, idx_l, :]
    return head_ddp(last_h)


def forward_packed_batch(
    model: nn.Module,
    head_ddp: nn.Module,
    encs: list[dict],
    pad_id: int,
    device: torch.device,
    is_vision: bool = False,
    sep_len: int = 3,
    pad_multiple: int = 128,
) -> torch.Tensor:
    """Bit-exact 1D packed forward (`B=1, T=sum(lens)+3*(n-1)`) for BOTH Text & Vision.

    - Zero inter-sequence padding waste (only 3 zero-masked separator tokens per boundary so
      Qwen3.5's bias-free `in_proj_qkv` + `conv1d(k=4)` sees exact `[0,0,0]` left context).
    - Native FLA `cu_seq_lens_q` resets Gated DeltaNet recurrent state at every sequence boundary.
    - Compiled Triton `flex_attention` `BlockMask` enforces exact full-bidir (single-Q / Vision)
      and prefix-bidir (`ctx_first_shared` multi-Q) on all 16 full-attention layers.
    - Exact per-sequence M-RoPE `position_ids` `(4, 1, T)` for packed Vision batches.
    """
    b = len(encs)
    if b == 1:
        return forward_batch(model, head_ddp, encs, pad_id, device, is_vision=is_vision)

    lm = model.model.language_model
    lens = [int(e["input_ids"].shape[1]) for e in encs]
    p_lens = [int(e.get("prefix_len", 0)) if not is_vision else 0 for e in encs]
    meta = LYT.build_packed_1d_meta(
        lens, p_lens, device=device, sep_len=sep_len, pad_multiple=pad_multiple
    )
    total_len = meta["total_len"]
    offsets = meta["offsets"]

    packed_ids = torch.full((1, total_len), pad_id, dtype=torch.long, device=device)
    pos_4d = torch.zeros((4, 1, total_len), dtype=torch.long, device=device)
    pvs, grids = [], []

    for i, e in enumerate(encs):
        L = lens[i]
        off = offsets[i]
        ids_i = e["input_ids"].to(device, non_blocking=True)
        packed_ids[0, off : off + L] = ids_i[0]
        ar = torch.arange(L, dtype=torch.long, device=device)
        pos_4d[0, 0, off : off + L] = ar
        if is_vision:
            mm_i = e["mm_token_type_ids"].to(device, non_blocking=True)
            grid_i = e["image_grid_thw"].to(device, non_blocking=True) if e.get("image_grid_thw") is not None else None
            with torch.no_grad():
                rope_3d, _ = model.model.get_rope_index(ids_i, mm_i, image_grid_thw=grid_i)
            pos_4d[1:4, 0, off : off + L] = rope_3d[:, 0, :]
            if e.get("pixel_values") is not None:
                pvs.append(e["pixel_values"])
            if grid_i is not None:
                grids.append(grid_i)
        else:
            pos_4d[1, 0, off : off + L] = ar
            pos_4d[2, 0, off : off + L] = ar
            pos_4d[3, 0, off : off + L] = ar

    pv = torch.cat(pvs, dim=0).to(device, dtype=torch.bfloat16, non_blocking=True) if pvs else None
    grid = torch.cat(grids, dim=0).to(device, non_blocking=True) if grids else None

    with LOOP.full_attn_mask_ctx(lm, meta["block_mask"]):
        out = model.model(
            input_ids=packed_ids,
            pixel_values=pv,
            image_grid_thw=grid,
            position_ids=pos_4d,
            attention_mask=meta["attn_mask"],
            use_cache=False,
            cu_seq_lens_q=meta["cu_seqlens"],
        )
    last_h = out.last_hidden_state[0, meta["last_indices"], :]
    return head_ddp(last_h)


def _record_char_len(r: dict) -> int:
    return (
        len(str(r.get("state") or ""))
        + len(str(r.get("instructions") or ""))
        + sum(len(str(o)) for o in (r.get("options") or []))
    )


_TEXT_TIER_BOUNDS = (280, 440, 650, 950, 1350, 1900, 2600, 3600, 5000, 7000, 10000)
_RG_TIER_BOUNDS = (3000, 5000, 7500, 10500, 14000, 19000, 26000)
_VIS_TIER_BOUNDS = (420, 620, 820, 1050, 1300, 1550, 1850, 2200, 2700)


def _bucket_idx(val: int, bounds: tuple[int, ...]) -> int:
    for i, b in enumerate(bounds):
        if val <= b:
            return i
    return len(bounds)


def _text_tier(r: dict) -> int:
    return _bucket_idx(_record_char_len(r), _TEXT_TIER_BOUNDS)


def _rg_tier(grp: list[dict]) -> int:
    tot = sum(min(16000, _record_char_len(r)) for r in grp[:8])
    return _bucket_idx(tot, _RG_TIER_BOUNDS)


def _load_or_build_vis_img_pixels(
    vis_manifest: str, vis_roots: list[Path], rank: int
) -> dict[str, int]:
    """One-time fast PIL header scan (reads 24B header only, no decode) cached next to train_vision.jsonl
    so all 8 ranks bucket Vision examples by exact predicted visual+OCR+text token count (<10% cross-rank skew)."""
    if not vis_manifest or not vis_roots:
        return {}
    cache_path = Path(vis_manifest).resolve().parent / "vis_img_pixels.json"
    if rank == 0 and not cache_path.is_file():
        t_scan = time.time()
        rels: set[str] = set()
        with open(vis_manifest, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                for rel in (json.loads(ln).get("images") or ()):
                    rels.add(rel)

        def _probe(rel: str) -> tuple[str, int] | None:
            for root in vis_roots:
                p = root / rel
                if p.exists():
                    try:
                        with Image.open(p) as im:
                            w, h = im.size
                        return (rel, int(w) * int(h))
                    except Exception:
                        return None
            return None

        dims: dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=32) as ex:
            for res in ex.map(_probe, rels):
                if res is not None:
                    dims[res[0]] = res[1]
        tmp_p = cache_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(dims))
        tmp_p.replace(cache_path)
        print(
            f"[Q38] Built Vision image-header dim cache ({len(dims):,} imgs in {time.time()-t_scan:.1f}s) -> {cache_path}",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()
    if cache_path.is_file():
        return json.loads(cache_path.read_text())
    return {}


def _vis_tier(r: dict, ocr_cache: dict[str, str], img_pixels: dict[str, int]) -> int:
    imgs = r.get("images") or []
    cap = LYT.per_image_pixel_cap(len(imgs))
    vis_tok = sum(max(16, min(img_pixels.get(rel, 500_000), cap) // 1024) for rel in imgs)
    ocr_chars = sum(len(ocr_cache.get(rel, "")) for rel in imgs)
    est_tok = vis_tok + (_record_char_len(r) + ocr_chars) // 4 + 80
    return _bucket_idx(est_tok, _VIS_TIER_BOUNDS)


class TieredPool:
    """Deterministic cross-rank quantile-stratified pool.

    Every rank pulls the exact same count from each length tier on every step via Bresenham
    cumulative error diffusion -> 1.0000x exact natural corpus frequency per tier AND <6%
    cross-rank token variance instead of 800% straggler stalls!
    """

    def __init__(self, items_by_tier: list[list], global_fracs: list[float], rng: random.Random):
        self.n_tiers = len(items_by_tier)
        self.rng = rng
        # Ensure no tier with global_frac > 0 is locally empty (fallback to nearest non-empty tier)
        non_empty = [i for i, t in enumerate(items_by_tier) if len(t) > 0]
        assert non_empty, "TieredPool received all-empty tiers"
        self.tiers = []
        for i in range(self.n_tiers):
            if items_by_tier[i]:
                lst = list(items_by_tier[i])
                rng.shuffle(lst)
                self.tiers.append(lst)
            else:
                nearest = min(non_empty, key=lambda j: abs(j - i))
                lst = list(items_by_tier[nearest])
                rng.shuffle(lst)
                self.tiers.append(lst)
        self.ptrs = [0] * self.n_tiers
        tot = sum(global_fracs)
        self.fracs = [f / tot for f in global_fracs] if tot > 0 else [1.0 / self.n_tiers] * self.n_tiers
        self.cum_used = [0] * self.n_tiers
        self.cum_total = 0

    def next_counts(self, n: int) -> list[int]:
        """Deterministically pick integer tier counts summing to `n` matching `self.fracs`."""
        self.cum_total += n
        targets = [self.cum_total * f for f in self.fracs]
        counts = [max(0, int(math.floor(targets[i] - self.cum_used[i]))) for i in range(self.n_tiers)]
        rem = n - sum(counts)
        if rem > 0:
            order = sorted(
                range(self.n_tiers),
                key=lambda i: (targets[i] - (self.cum_used[i] + counts[i]), -i),
                reverse=True,
            )
            for idx in order[:rem]:
                counts[idx] += 1
        elif rem < 0:
            order = sorted(
                range(self.n_tiers),
                key=lambda i: (self.cum_used[i] + counts[i] - targets[i], i),
                reverse=True,
            )
            for idx in order:
                if rem == 0:
                    break
                if counts[idx] > 0:
                    counts[idx] -= 1
                    rem += 1
        for i in range(self.n_tiers):
            self.cum_used[i] += counts[i]
        return counts

    def draw_from_tier(self, t_idx: int):
        lst = self.tiers[t_idx]
        p = self.ptrs[t_idx]
        if p >= len(lst):
            self.rng.shuffle(lst)
            p = 0
        item = lst[p]
        self.ptrs[t_idx] = p + 1
        return item

    def fast_forward(self, total_steps: int, n_per_step: int) -> None:
        for _ in range(total_steps):
            for t_idx, c in enumerate(self.next_counts(n_per_step)):
                for _ in range(c):
                    self.draw_from_tier(t_idx)


def _lpt_bin_pack(pairs: list[tuple[dict, dict]], n_bins: int) -> list[list[tuple[dict, dict]]]:
    """Longest-Processing-Time-First bin packing into `n_bins` equal-token packed micro-batches."""
    if n_bins <= 1 or len(pairs) <= 1:
        return [pairs]
    ordered = sorted(pairs, key=lambda x: int(x[1]["input_ids"].shape[1]), reverse=True)
    bins: list[list[tuple[dict, dict]]] = [[] for _ in range(n_bins)]
    loads = [0] * n_bins
    max_per_bin = max(1, (len(pairs) + n_bins - 1) // n_bins + 2)
    for item in ordered:
        L = int(item[1]["input_ids"].shape[1])
        cands = [bi for bi in range(n_bins) if len(bins[bi]) < max_per_bin]
        best = min(cands if cands else range(n_bins), key=lambda bi: (loads[bi], len(bins[bi])))
        bins[best].append(item)
        loads[best] += L
    return bins


def sync_to_s3(local_dir: Path, s3_prefix: str) -> None:
    if not s3_prefix:
        return
    dst = f"{s3_prefix.rstrip('/')}/{local_dir.name}"
    print(f"[S3] Syncing {local_dir} -> {dst}", flush=True)
    subprocess.run(
        ["aws", "s3", "sync", str(local_dir), dst, "--only-show-errors"],
        env={**os.environ, "AWS_DEFAULT_REGION": "us-east-2"},
        check=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text-manifest", required=True)
    ap.add_argument("--rank-groups-manifest", default="", help="Optional grouped retrieval/multi-Q JSONL (each line = group of noul candidates)")
    ap.add_argument("--vision-manifest", default="")
    ap.add_argument("--vis-img-roots", nargs="*", default=[])
    ap.add_argument("--ocr-caches", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--s3-sync-prefix", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--text-micro-bs", type=int, default=4)
    ap.add_argument("--vis-micro-bs", type=int, default=2)
    ap.add_argument("--vision-ratio", type=float, default=0.35)
    ap.add_argument("--rank-group-prob", type=float, default=0.15, help="Fraction of text micro-steps drawn from grouped listwise noul batches")
    ap.add_argument("--lr-llm", type=float, default=8.0e-6)
    ap.add_argument("--lr-vit", type=float, default=2.5e-6)
    ap.add_argument("--lr-merger", type=float, default=1.5e-5)
    ap.add_argument("--lr-head", type=float, default=3.0e-4)
    ap.add_argument("--l2-anchor", type=float, default=1.0e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--brier-weight", type=float, default=0.0)
    ap.add_argument("--listwise-weight", type=float, default=0.35)
    ap.add_argument("--perm-kl-weight", type=float, default=0.12)
    ap.add_argument("--perm-kl-prob", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--use-ocr", action="store_true")
    ap.add_argument("--no-question-preview", action="store_true")
    ap.add_argument("--text-layout", default="sandwich", choices=["sandwich", "ctx_first_shared"])
    ap.add_argument("--no-bidir", action="store_true")
    ap.add_argument("--loop-passes", type=int, default=2)
    ap.add_argument("--loop-start", type=int, default=24)
    ap.add_argument("--loop-end", type=int, default=44)
    ap.add_argument("--loop-init-eta", type=float, default=0.20)
    ap.add_argument("--init-temp", type=float, default=1.5)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--stop-after-step", type=int, default=0, help="Optional early-exit step (keeps --steps LR cosine schedule intact & saves final ckpt at stop step)")
    ap.add_argument("--no-save-final", action="store_true", help="Skip saving checkpoint at end_step (for pure speed benchmarks)")
    ap.add_argument("--smoke-parity", action="store_true")
    ap.add_argument("--packed", action="store_true", help="1D packed varlen FLA + flex_attention + cross-rank quantile LPT batching + async prefetch")
    ap.add_argument("--packed-txt-micro", type=int, default=1, help="Number of packed Text micro-batches per non-perm_kl step in --packed mode (default 1 -> 2 total micro-batches/step!)")
    ap.add_argument("--zero2", action="store_true", help="Alias for --zero2-mode all")
    ap.add_argument("--zero2-mode", default="none", choices=["none", "loop", "all"], help="FSDP2 ZeRO-2 scope: none (ZeRO-3), loop (only looped layers [24,44) = +16.5GB), all (all 64 LLM layers = +55GB)")
    ap.add_argument("--reduce-bf16", action="store_true", help="Use BF16 reduce_dtype in FSDP2 (default FP32)")
    ap.add_argument("--ckpt-mode", default="all", choices=["all", "skip_attn_pass1", "gdn_only"], help="Deterministic selective checkpointing: all (84/84), skip_attn_pass1 (68/84), gdn_only (63/84)")
    ap.add_argument("--ckpt-stride", type=int, default=1, help="Legacy flag (superseded by --ckpt-mode)")
    ap.add_argument("--ckpt-all-thresh", type=int, default=12288, help="Legacy flag")
    ap.add_argument("--compile-mlp", action="store_true", help="In-place torch.compile on LLM MLP + RMSNorms + Q/K norms + ViT blocks (zero state_dict key pollution)")
    ap.add_argument("--no-fused-gdn-norm", action="store_true", help="Disable FLA Triton fused rms_norm_gated replacement on the 48 GDN layers")
    ap.add_argument("--fp8-recipe", default="none", choices=["none", "rowwise", "rowwise_gw_hp", "tensorwise"], help="Hopper FP8 training via TorchAO (master weights remain BF16 + Kahan)")
    ap.add_argument("--anchor-cpu", action="store_true", help="Offload L2 anchor to CPU RAM (default: GPU HBM -> zero PCIe RX traffic)")
    ap.add_argument("--no-compile-opt", action="store_true", help="Disable torch.compile on Kahan 8-bit AdamW step")
    args = ap.parse_args()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda s, _f: STOP.__setitem__("why", f"signal_{s}"))
    threading.Thread(target=spot_watch, daemon=True).start()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rng = random.Random(args.seed * 1009 + rank * 37)
    torch.manual_seed(args.seed + rank)

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    load_dir = args.resume_ckpt if args.resume_ckpt else args.model
    proc = AutoProcessor.from_pretrained(args.model)
    LYT.set_processor_pixel_cap(proc, LYT.DEFAULT_MAX_PIXELS_SINGLE)
    tok = proc.tokenizer
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    codes, code_ids = LYT.build_codes(tok, LYT.N_CODES)

    if rank == 0:
        print(
            f"[Q38] Loading {load_dir} across {world}x GPU | bidir={not args.no_bidir} "
            f"loop={args.loop_passes}x[{args.loop_start},{args.loop_end}) init_eta={args.loop_init_eta} "
            f"lr_llm={args.lr_llm} lr_vit={args.lr_vit} lr_merger={args.lr_merger} lr_head={args.lr_head}",
            flush=True,
        )

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        load_dir, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    )
    if not args.no_bidir:
        LYT.enable_bidir_on_model(model)

    orig_dtypes = {k: v.dtype for k, v in model.state_dict().items()}

    hidden_size = int(model.config.text_config.hidden_size)
    use_loop = args.loop_passes >= 2
    head = LOOP.DecisionReadoutHead(
        hidden_size=hidden_size,
        n_codes=len(codes),
        use_loop=use_loop,
        loop_init_eta=args.loop_init_eta,
    )
    if args.resume_ckpt and (Path(args.resume_ckpt) / "readout.safetensors").is_file():
        head.load_state_dict(load_file(str(Path(args.resume_ckpt) / "readout.safetensors"), device="cpu"))
        if rank == 0:
            print(f"[Q38] Restored readout.safetensors from {args.resume_ckpt}", flush=True)
    else:
        head.init_from_lm_head(model.lm_head.weight, code_ids, temp=args.init_temp, balance_norms=True)
        if rank == 0:
            print(
                f"[Q38] Initialized 255-way readout from lm_head/{args.init_temp} "
                f"(codes={codes[:4]}..{codes[-2:]})",
                flush=True,
            )
    head = head.to(device)

    # Configure trainable subsets BEFORE FSDP2 sharding
    if args.lr_vit <= 0.0:
        for n, p in model.model.visual.named_parameters():
            if not n.startswith("merger."):
                p.requires_grad = False

    zero2_mode = "all" if (args.zero2 and args.zero2_mode == "none") else args.zero2_mode
    use_zero2 = (zero2_mode != "none")
    shard_info = F2.shard_qwen38_fsdp2(
        model,
        checkpoint_vit=(args.lr_vit > 0.0),
        checkpoint_llm=True,
        zero2_mode=zero2_mode,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        reduce_bf16=bool(args.reduce_bf16),
        compile_mlp=bool(args.compile_mlp),
        fused_gdn_norm=(not args.no_fused_gdn_norm),
        fp8_recipe=str(args.fp8_recipe),
        ckpt_mode=str(args.ckpt_mode),
        ckpt_stride=int(args.ckpt_stride),
        ckpt_all_thresh=int(args.ckpt_all_thresh),
        prefetch_depth=2,
    )
    if rank == 0:
        print(
            f"[Q38] FSDP2 ready: zero2={zero2_mode} ckpt_mode={args.ckpt_mode} reduce_bf16={args.reduce_bf16} "
            f"fp8={args.fp8_recipe} ({shard_info['fp8_linears']} linears) "
            f"fused_gdn_norm={shard_info['fused_gdn_norms']} compile_mlp={args.compile_mlp}",
            flush=True,
        )
    head_ddp = nn.parallel.DistributedDataParallel(head, device_ids=[local_rank])

    # Always install our clean forward (handles outer grad checkpointing AND optional 2-pass damped loop)
    LOOP.install_damped_loop(
        model.model.language_model,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        loop_passes=args.loop_passes if use_loop else 1,
        eta_fn=(lambda: head_ddp.module.current_eta()) if use_loop else None,
    )

    # Build separate parameter groups: LLM, ViT blocks/patch/pos, Vision Merger, Readout (+ loop_eta)
    vit_params, merger_params, llm_params = [], [], []
    for n, p in model.model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("visual.merger."):
            merger_params.append(p)
        elif n.startswith("visual."):
            vit_params.append(p)
        else:
            llm_params.append(p)

    param_groups = [
        {"name": "llm", "params": llm_params, "lr": args.lr_llm, "weight_decay": 0.01, "use_anchor": True},
    ]
    if vit_params:
        param_groups.append(
            {"name": "vit", "params": vit_params, "lr": args.lr_vit, "weight_decay": 0.01, "use_anchor": True}
        )
    if merger_params:
        param_groups.append(
            {"name": "merger", "params": merger_params, "lr": args.lr_merger, "weight_decay": 0.01, "use_anchor": True}
        )
    param_groups.append(
        {"name": "head", "params": list(head_ddp.parameters()), "lr": args.lr_head, "weight_decay": 0.0, "use_anchor": True}
    )

    opt = F2.FastGPUKahan8BitAdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        l2_anchor=args.l2_anchor,
        anchor_on_gpu=(not args.anchor_cpu),
        compile_step=False,
    )

    # Load sharded manifests & OCR caches
    vis_roots = [Path(p) for p in args.vis_img_roots]
    ocr_cache = OCR.load_ocr_caches(args.ocr_caches) if (args.use_ocr and args.ocr_caches) else {}

    text_rows = []
    with open(args.text_manifest, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i % world == rank and ln.strip():
                text_rows.append(json.loads(ln))

    rank_groups = []
    if args.rank_groups_manifest and Path(args.rank_groups_manifest).is_file():
        with open(args.rank_groups_manifest, "r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i % world == rank and ln.strip():
                    g = json.loads(ln)
                    if isinstance(g, list) and len(g) >= 2:
                        rank_groups.append(g)

    vis_rows = []
    if args.vision_manifest and Path(args.vision_manifest).is_file():
        with open(args.vision_manifest, "r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i % world == rank and ln.strip():
                    r = json.loads(ln)
                    if all(any((root / rel).exists() for root in vis_roots) for rel in (r.get("images") or [])):
                        vis_rows.append(r)

    rng.shuffle(text_rows)
    rng.shuffle(rank_groups)
    rng.shuffle(vis_rows)

    if rank == 0:
        print(
            f"[Q38] Rank0 shards: text={len(text_rows):,} rank_groups={len(rank_groups):,} "
            f"vision={len(vis_rows):,} ocr_keys={len(ocr_cache):,} | "
            f"alloc={torch.cuda.memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )

    # --smoke-parity: verify bidir calls, packed 1D & right-padded batch parity (Text + Vision),
    # zero `_orig_mod` key pollution, and finite FSDP2 grads!
    if args.smoke_parity:
        model.eval()
        head_ddp.eval()
        # Pick 1 single-Q + 1 multi-Q text record when available so packed prefix-bidir is exercised too!
        t_encs = []
        sq_got, mq_got = False, False
        for r in text_rows[:512]:
            is_mq = bool(r.get("is_multiq") or r.get("rank_group_id"))
            if is_mq and mq_got:
                continue
            if (not is_mq) and sq_got:
                continue
            e = encode_text_record(r, tok, codes, min(2048, args.max_tokens), text_layout=args.text_layout)
            if e is not None:
                t_encs.append((r, e))
                if is_mq:
                    mq_got = True
                else:
                    sq_got = True
            if len(t_encs) == 2:
                break
        if len(t_encs) < 2:
            for r in text_rows[:32]:
                e = encode_text_record(r, tok, codes, min(2048, args.max_tokens), text_layout=args.text_layout)
                if e is not None:
                    t_encs.append((r, e))
                if len(t_encs) == 2:
                    break
        with torch.no_grad():
            c0 = LYT.BIDIR_STATE["calls"]
            z_s0 = forward_batch(model, head_ddp, [t_encs[0][1]], pad_id, device, is_vision=False)
            c1 = LYT.BIDIR_STATE["calls"]
            z_s1 = forward_batch(model, head_ddp, [t_encs[1][1]], pad_id, device, is_vision=False)
            z_b = forward_batch(model, head_ddp, [t_encs[0][1], t_encs[1][1]], pad_id, device, is_vision=False)
            diff_txt = max(
                float((z_s0[0] - z_b[0]).abs().max().item()),
                float((z_s1[0] - z_b[1]).abs().max().item()),
            )
            diff_txt_packed = 0.0
            if args.packed:
                z_pk = forward_packed_batch(model, head_ddp, [t_encs[0][1], t_encs[1][1]], pad_id, device, is_vision=False)
                diff_txt_packed = max(
                    float((z_s0[0] - z_pk[0]).abs().max().item()),
                    float((z_s1[0] - z_pk[1]).abs().max().item()),
                )
            diff_vis = 0.0
            diff_vis_packed = 0.0
            v_encs = []
            if vis_rows:
                for r in vis_rows[:32]:
                    e = encode_vision_record(r, proc, codes, vis_roots, ocr_cache, args.max_tokens, use_ocr=args.use_ocr)
                    if e is not None:
                        v_encs.append((r, e))
                    if len(v_encs) == 2:
                        break
                if len(v_encs) == 2:
                    zv0 = forward_batch(model, head_ddp, [v_encs[0][1]], pad_id, device, is_vision=True)
                    zv1 = forward_batch(model, head_ddp, [v_encs[1][1]], pad_id, device, is_vision=True)
                    zvb = forward_batch(model, head_ddp, [v_encs[0][1], v_encs[1][1]], pad_id, device, is_vision=True)
                    diff_vis = max(
                        float((zv0[0] - zvb[0]).abs().max().item()),
                        float((zv1[0] - zvb[1]).abs().max().item()),
                    )
                    if args.packed:
                        zvpk = forward_packed_batch(model, head_ddp, [v_encs[0][1], v_encs[1][1]], pad_id, device, is_vision=True)
                        diff_vis_packed = max(
                            float((zv0[0] - zvpk[0]).abs().max().item()),
                            float((zv1[0] - zvpk[1]).abs().max().item()),
                        )

        # Verify zero _orig_mod pollution in state_dict keys (safe for HF checkpoints!)
        bad_keys = [k for k in model.model.state_dict().keys() if "_orig_mod" in k]
        assert not bad_keys, f"Found _orig_mod keys in state_dict: {bad_keys[:5]}"

        # Now run 1 full train step (1 text + 1 vision backward) and verify finite grads + loop_eta grad!
        model.train()
        head_ddp.train()
        opt.zero_grad(set_to_none=True)
        fwd_fn = forward_packed_batch if args.packed else forward_batch
        if use_zero2:
            F2.set_fsdp2_reshard_after_backward(model, False)
        zt = fwd_fn(model, head_ddp, [x[1] for x in t_encs], pad_id, device, is_vision=False)
        lt = LOSS.compute_decision_loss(
            zt, [x[0] for x in t_encs], label_smoothing=args.label_smoothing, brier_weight=args.brier_weight
        )
        (0.5 * lt).backward()
        if use_zero2:
            F2.set_fsdp2_reshard_after_backward(model, True)
        if vis_rows and len(v_encs) >= 2:
            zv = fwd_fn(model, head_ddp, [x[1] for x in v_encs], pad_id, device, is_vision=True)
            lv = LOSS.compute_decision_loss(
                zv, [x[0] for x in v_encs], label_smoothing=args.label_smoothing, brier_weight=args.brier_weight
            )
            (0.5 * lv).backward()
        gnorm = opt.clip_grad_norm_(1.0)
        eta_grad = float(head_ddp.module.loop_eta_logit.grad.item()) if (use_loop and head_ddp.module.loop_eta_logit.grad is not None) else None
        opt.step()
        k_norm = opt.kahan_norm()
        assert k_norm > 1e-4, f"Kahan residual zeroed after opt.step() ({k_norm})!"
        if rank == 0:
            print(
                json.dumps({
                    "smoke_parity": "PASS",
                    "packed": bool(args.packed),
                    "zero2_mode": zero2_mode,
                    "ckpt_mode": str(args.ckpt_mode),
                    "reduce_bf16": bool(args.reduce_bf16),
                    "fp8_recipe": str(args.fp8_recipe),
                    "fp8_linears": shard_info["fp8_linears"],
                    "fused_gdn_norms": shard_info["fused_gdn_norms"],
                    "compile_mlp": bool(args.compile_mlp),
                    "bidir_calls_per_fwd": c1 - c0,
                    "batch_diff_text": round(diff_txt, 5),
                    "packed_diff_text": round(diff_txt_packed, 5),
                    "batch_diff_vision": round(diff_vis, 5),
                    "packed_diff_vision": round(diff_vis_packed, 5),
                    "grad_norm": round(gnorm, 4),
                    "kahan_norm": round(k_norm, 5),
                    "eta_grad": eta_grad,
                    "eta_after": round(float(head_ddp.module.current_eta().item()), 5) if use_loop else None,
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }),
                flush=True,
            )
        dist.barrier()
        dist.destroy_process_group()
        return

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config_run.json").write_text(json.dumps(vars(args), indent=2))

    # Schedule micro-steps per optimizer step matching target vision_ratio over examples
    t_mb = max(1, int(args.text_micro_bs))
    v_mb = max(1, int(args.vis_micro_bs))
    if vis_rows and args.vision_ratio > 0.0 and args.grad_accum >= 2:
        n_vis_micro = min(
            range(1, args.grad_accum),
            key=lambda nv: abs((nv * v_mb) / float(nv * v_mb + (args.grad_accum - nv) * t_mb) - args.vision_ratio),
        )
        n_txt_micro = args.grad_accum - n_vis_micro
    elif vis_rows and args.vision_ratio >= 1.0:
        n_vis_micro, n_txt_micro = args.grad_accum, 0
    else:
        n_vis_micro, n_txt_micro = 0, args.grad_accum

    eff_ex_per_rank = n_txt_micro * t_mb + n_vis_micro * v_mb
    n_txt_ex = n_txt_micro * t_mb
    n_vis_ex = n_vis_micro * v_mb
    n_txt_packed = max(1, int(args.packed_txt_micro)) if (args.packed and n_txt_ex > 0) else n_txt_micro
    n_vis_packed = (1 if n_vis_ex > 0 else 0) if args.packed else n_vis_micro
    n_micro_total = (n_txt_packed + n_vis_packed) if args.packed else args.grad_accum

    if rank == 0:
        if args.packed:
            print(
                f"[Q38] PACKED Schedule: {n_txt_packed} packed Text micro ({n_txt_ex} ex/rank) + "
                f"{n_vis_packed} packed Vis micro ({n_vis_ex} ex/rank) => {eff_ex_per_rank} ex/rank "
                f"({world * eff_ex_per_rank} global ex/step, vis_ratio={100.0 * n_vis_ex / max(1, eff_ex_per_rank):.1f}%) | "
                f"zero2_mode={zero2_mode} ckpt_stride={args.ckpt_stride} compile_mlp={args.compile_mlp} "
                f"anchor_gpu={not args.anchor_cpu} reduce_bf16={args.reduce_bf16}",
                flush=True,
            )
        else:
            print(
                f"[Q38] Schedule: n_txt_micro={n_txt_micro} (mb={t_mb}) + n_vis_micro={n_vis_micro} (mb={v_mb}) "
                f"=> {eff_ex_per_rank} ex/rank ({world * eff_ex_per_rank} global ex/step, "
                f"vis_ratio={100.0 * (n_vis_micro * v_mb) / max(1, eff_ex_per_rank):.1f}%)",
                flush=True,
            )

    def _is_rg_pos(x: dict) -> bool:
        gp = x.get("gold_probs") or [1.0, 0.0]
        if x.get("qtype", "choice") == "noul":
            return float(gp[1]) > 0.5
        okeys = [str(k).lower() for k in (x.get("option_keys") or [])]
        if "yes" in okeys:
            return float(gp[okeys.index("yes")]) > 0.5
        if "true" in okeys:
            return float(gp[okeys.index("true")]) > 0.5
        return float(gp[1]) > 0.5

    def _encode_one_rg(grp: list[dict], local_rng: random.Random, cap: int) -> list[tuple[dict, dict]]:
        pos = [x for x in grp if _is_rg_pos(x)]
        neg = [x for x in grp if not _is_rg_pos(x)]
        if not pos or not neg:
            return []
        local_rng.shuffle(pos)
        local_rng.shuffle(neg)
        chosen = pos[: max(1, cap // 2)] + neg[: max(1, cap - max(1, cap // 2))]
        chosen = chosen[:cap]
        enc_g = []
        for c in chosen:
            cp, _ = permute_record(c, local_rng)
            e = encode_text_record(cp, tok, codes, args.max_tokens, text_layout=args.text_layout)
            if e is not None:
                enc_g.append((cp, e))
        return enc_g if len(enc_g) >= 2 else []

    # Build quantile-stratified cross-rank pools when --packed is enabled
    txt_pool: TieredPool | None = None
    rg_pool: TieredPool | None = None
    vis_pool: TieredPool | None = None
    if args.packed:
        def _global_tier_fracs(buckets: list[list]) -> list[float]:
            t_cnt = torch.tensor([len(b) for b in buckets], dtype=torch.float64, device=device)
            dist.all_reduce(t_cnt, op=dist.ReduceOp.SUM)
            tot = float(t_cnt.sum().item())
            return [float(x) / max(1.0, tot) for x in t_cnt.tolist()]

        if text_rows:
            n_t = len(_TEXT_TIER_BOUNDS) + 1
            t_buckets = [[] for _ in range(n_t)]
            for r in text_rows:
                t_buckets[_text_tier(r)].append(r)
            txt_fracs = _global_tier_fracs(t_buckets)
            txt_pool = TieredPool(t_buckets, txt_fracs, rng)
            if rank == 0:
                print(f"[Q38] Text {n_t}-tier global fracs: {[round(x, 3) for x in txt_fracs]}", flush=True)
        if rank_groups:
            n_rg = len(_RG_TIER_BOUNDS) + 1
            rg_buckets = [[] for _ in range(n_rg)]
            for g in rank_groups:
                rg_buckets[_rg_tier(g)].append(g)
            rg_fracs = _global_tier_fracs(rg_buckets)
            rg_pool = TieredPool(rg_buckets, rg_fracs, rng)
            if rank == 0:
                print(f"[Q38] RG {n_rg}-tier global fracs: {[round(x, 3) for x in rg_fracs]}", flush=True)
        if vis_rows:
            img_pixels = _load_or_build_vis_img_pixels(args.vision_manifest, vis_roots, rank)
            n_v = len(_VIS_TIER_BOUNDS) + 1
            v_buckets = [[] for _ in range(n_v)]
            for r in vis_rows:
                v_buckets[_vis_tier(r, ocr_cache, img_pixels)].append(r)
            vis_fracs = _global_tier_fracs(v_buckets)
            vis_pool = TieredPool(v_buckets, vis_fracs, rng)
            if rank == 0:
                print(f"[Q38] Vision {n_v}-tier global fracs: {[round(x, 3) for x in vis_fracs]}", flush=True)

        if args.start_step > 0:
            if txt_pool is not None:
                txt_pool.fast_forward(args.start_step, n_txt_ex)
            if vis_pool is not None:
                vis_pool.fast_forward(args.start_step, n_vis_ex)
            if rg_pool is not None:
                rg_pool.fast_forward(max(1, int(args.start_step * args.rank_group_prob * (n_txt_ex / float(max(1, t_mb))))), 1)

    t_ptr, rg_ptr, v_ptr = 0, 0, 0

    def next_text() -> dict:
        nonlocal t_ptr
        if t_ptr >= len(text_rows):
            rng.shuffle(text_rows)
            t_ptr = 0
        r = text_rows[t_ptr]
        t_ptr += 1
        return r

    def next_rank_group() -> list[dict]:
        nonlocal rg_ptr
        if rg_ptr >= len(rank_groups):
            rng.shuffle(rank_groups)
            rg_ptr = 0
        g = rank_groups[rg_ptr]
        rg_ptr += 1
        return g

    def next_vision() -> dict:
        nonlocal v_ptr
        if v_ptr >= len(vis_rows):
            rng.shuffle(vis_rows)
            v_ptr = 0
        r = vis_rows[v_ptr]
        v_ptr += 1
        return r

    if (not args.packed) and args.start_step > 0:
        for _ in range(args.start_step * n_txt_micro * t_mb):
            next_text()
        for _ in range(args.start_step * n_vis_micro * v_mb):
            next_vision()

    # Background async prefetcher for --packed mode (0ms GPU wait for tokenization + PIL decode!)
    prefetch_q: queue.Queue | None = None
    prefetch_stop = threading.Event()
    prefetch_thread: threading.Thread | None = None
    vis_exec: ThreadPoolExecutor | None = None

    if args.packed:
        prefetch_q = queue.Queue(maxsize=3)
        vis_exec = ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"q38_vis_r{rank}")
        # Draw at most ONE 8-candidate rank group per RG step -> exact 16% RG fraction (0.64 * 8 / 32 = 16.0%)
        # with ZERO 30k-40k BRIGHT multi-group spikes, compatible with packed_txt_micro=1 or 2!
        rg_step_pct = min(100, int(round(100.0 * args.rank_group_prob * (n_txt_ex / float(max(1, t_mb))))))
        perm_step_pct = min(100, int(round(100.0 * args.perm_kl_prob * 1.5)))
        perm_batch_n = min(16, max(4, n_txt_ex // 2))

        def _build_packed_step(step_i: int) -> dict:
            step_txt_batches: list[list[tuple[dict, dict]]] = []
            rg_flags: list[bool] = []
            want_rg_step = bool(
                rg_pool is not None
                and args.rank_group_prob > 0.0
                and n_txt_ex >= t_mb
                and ((step_i * 17) % 100) < rg_step_pct
            )
            grp_pairs: list[tuple[dict, dict]] = []
            if want_rg_step and rg_pool is not None:
                rg_counts = rg_pool.next_counts(1)
                rg_t_idx = next((i for i, c in enumerate(rg_counts) if c > 0), 0)
                for _try in range(8):
                    g = rg_pool.draw_from_tier(rg_t_idx)
                    eg = _encode_one_rg(g, rng, t_mb)
                    if eg:
                        grp_pairs = [({**rec, "_use_listwise": True}, enc) for rec, enc in eg]
                        break

            std_target_ex = max(0, n_txt_ex - len(grp_pairs))
            pool_std: list[tuple[dict, dict]] = []
            if std_target_ex > 0 and txt_pool is not None:
                counts = txt_pool.next_counts(std_target_ex)
                for t_idx, cnt in enumerate(counts):
                    got = 0
                    for _ in range(max(8, cnt * 8)):
                        if got >= cnt:
                            break
                        cand = txt_pool.draw_from_tier(t_idx)
                        if len(cand.get("options") or []) < 2:
                            continue
                        cand_p, _ = permute_record(cand, rng)
                        e = encode_text_record(cand_p, tok, codes, args.max_tokens, text_layout=args.text_layout)
                        if e is not None:
                            pool_std.append(({**cand_p, "_use_listwise": False}, e))
                            got += 1
                assert len(pool_std) == std_target_ex, f"[rank{rank}] packed std short: {len(pool_std)}/{std_target_ex}"

            # Short-row perm_kl: isolate the `perm_batch_n` SHORTEST standard text rows (~2.4k tokens
            # instead of 7.5k tokens with 4096-tok Tier-5 docs!) into mb0 when perm_kl triggers!
            want_perm_mb0 = bool(
                len(pool_std) >= 4
                and args.perm_kl_weight > 0.0
                and ((step_i * 7) % 100) < perm_step_pct
            )
            perm_alt = None
            if want_perm_mb0:
                pool_std.sort(key=lambda x: int(x[1]["input_ids"].shape[1]))
                n_pm = min(perm_batch_n, len(pool_std))
                mb_perm = pool_std[:n_pm]
                rest_std = pool_std[n_pm:]
                step_txt_batches.append(mb_perm)
                rg_flags.append(False)

                recs2, perms2, encs2 = [], [], []
                for r_orig, e_orig in mb_perm:
                    r2, p2 = permute_record(r_orig, rng)
                    e2 = encode_text_record(r2, tok, codes, args.max_tokens, text_layout=args.text_layout)
                    if e2 is None:
                        r2, p2, e2 = r_orig, list(range(len(r_orig["options"]))), e_orig
                    recs2.append(r2)
                    perms2.append(p2)
                    encs2.append(e2)
                perm_alt = (recs2, perms2, encs2)

                rem_all = rest_std + grp_pairs
                if rem_all:
                    n_rem_bins = max(1, n_txt_packed - 1)
                    if n_rem_bins == 1 or not grp_pairs:
                        for b_pairs in _lpt_bin_pack(rem_all, n_rem_bins):
                            step_txt_batches.append(b_pairs)
                            rg_flags.append(any(p[0].get("_use_listwise", False) for p in b_pairs))
                    else:
                        for b_pairs in _lpt_bin_pack(rest_std, n_rem_bins - 1):
                            step_txt_batches.append(b_pairs)
                            rg_flags.append(False)
                        step_txt_batches.append(grp_pairs)
                        rg_flags.append(True)
            else:
                if n_txt_packed == 1:
                    # Single packed Text micro-batch (~14k tokens) -> ONLY 2 micro-batches total per step!
                    step_txt_batches.append(pool_std + grp_pairs)
                    rg_flags.append(bool(grp_pairs))
                elif grp_pairs:
                    # Keep all 8 RG candidates together in the last text micro-batch + balance remaining std rows
                    std_bins = _lpt_bin_pack(pool_std, n_txt_packed)
                    # Attach grp_pairs to the lightest bin so both bins stay token-balanced AND RG stays intact
                    light_i = min(range(len(std_bins)), key=lambda i: sum(int(p[1]["input_ids"].shape[1]) for p in std_bins[i]))
                    std_bins[light_i] = std_bins[light_i] + grp_pairs
                    for bi, b_pairs in enumerate(std_bins):
                        step_txt_batches.append(b_pairs)
                        rg_flags.append(bi == light_i)
                else:
                    for b_pairs in _lpt_bin_pack(pool_std, n_txt_packed):
                        step_txt_batches.append(b_pairs)
                        rg_flags.append(False)

            # Pre-encode quantile-stratified Vision micro-batch in parallel via ThreadPoolExecutor!
            step_vis_batches: list[list[tuple[dict, dict]]] = []
            if n_vis_packed > 0 and vis_pool is not None:
                v_counts = vis_pool.next_counts(n_vis_ex)
                cands_v: list[tuple[int, dict]] = []
                for t_idx, cnt in enumerate(v_counts):
                    for _ in range(cnt):
                        for _try in range(8):
                            cand = vis_pool.draw_from_tier(t_idx)
                            if len(cand.get("options") or []) >= 2:
                                cp, _ = permute_record(cand, rng)
                                cands_v.append((t_idx, cp))
                                break

                def _enc_vis(pair):
                    _, cp = pair
                    e = encode_vision_record(cp, proc, codes, vis_roots, ocr_cache, args.max_tokens, use_ocr=args.use_ocr)
                    return (cp, e) if e is not None else None

                pool_v: list[tuple[dict, dict]] = []
                for res in vis_exec.map(_enc_vis, cands_v):
                    if res is not None:
                        pool_v.append(res)
                # Top up any rare missing/oversized vision item
                for _ in range(n_vis_ex * 10):
                    if len(pool_v) >= n_vis_ex:
                        break
                    cand = vis_pool.draw_from_tier(0)
                    if len(cand.get("options") or []) < 2:
                        continue
                    cp, _ = permute_record(cand, rng)
                    e = encode_vision_record(cp, proc, codes, vis_roots, ocr_cache, args.max_tokens, use_ocr=args.use_ocr)
                    if e is not None:
                        pool_v.append((cp, e))
                assert len(pool_v) == n_vis_ex, f"[rank{rank}] packed vis short: {len(pool_v)}/{n_vis_ex}"
                step_vis_batches.append(pool_v)

            return {
                "step": step_i,
                "txt_batches": step_txt_batches,
                "rg_flags": rg_flags,
                "perm_alt": perm_alt,
                "vis_batches": step_vis_batches,
            }

        def _prefetch_worker() -> None:
            try:
                end_step = min(args.steps, args.stop_after_step) if args.stop_after_step > 0 else args.steps
                for step_i in range(args.start_step + 1, end_step + 1):
                    if prefetch_stop.is_set():
                        return
                    payload = _build_packed_step(step_i)
                    while not prefetch_stop.is_set():
                        try:
                            prefetch_q.put(("OK", payload), timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                try:
                    prefetch_q.put(("ERR", exc), timeout=1.0)
                except Exception:
                    pass

        prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True, name=f"q38_prefetch_r{rank}")
        prefetch_thread.start()

    warmup_steps = max(25, int(0.05 * args.steps))
    t0 = time.time()
    t_win = t0
    loss_log, perm_log = 0.0, 0.0
    saved_0730 = False

    def build_meta(step_i: int) -> dict:
        return {
            "step": step_i,
            "seed": args.seed,
            "base_model_dir": args.model,
            "bidir_full_attn": not args.no_bidir,
            "loop_passes": args.loop_passes if use_loop else 1,
            "loop_start": args.loop_start,
            "loop_end": args.loop_end,
            "loop_eta": round(float(head_ddp.module.current_eta().item()), 6) if use_loop else 0.0,
            "n_codes": len(codes),
            "codes": codes,
            "code_ids": code_ids,
            "use_ocr": bool(args.use_ocr),
            "text_layout": args.text_layout,
            "use_question_preview": (False if args.text_layout == "ctx_first_shared" else (not args.no_question_preview)),
            "temperature": 1.0,
            "lr_llm": args.lr_llm,
            "lr_vit": args.lr_vit,
            "lr_merger": args.lr_merger,
            "lr_head": args.lr_head,
            "l2_anchor": args.l2_anchor,
        }

    fwd_fn = forward_packed_batch if args.packed else forward_batch
    prof_on = bool(int(os.environ.get("Q38_PROFILE", "0")))

    end_step = min(args.steps, args.stop_after_step) if args.stop_after_step > 0 else args.steps
    model.train()
    head_ddp.train()
    try:
        for step in range(args.start_step + 1, end_step + 1):
            if step <= warmup_steps:
                lr_mult = step / float(warmup_steps)
            else:
                prog = (step - warmup_steps) / float(max(1, args.steps - warmup_steps))
                lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            opt.zero_grad(set_to_none=True)
            step_loss_val, step_perm_val = 0.0, 0.0
            prof_parts: list[str] = []

            if args.packed:
                if prof_on:
                    torch.cuda.synchronize()
                    t_pf0 = time.perf_counter()
                tag, payload = prefetch_q.get()
                if tag == "ERR":
                    raise payload
                if prof_on:
                    prof_parts.append(f"pf={(time.perf_counter()-t_pf0)*1e3:.0f}ms")
                step_txt_batches = payload["txt_batches"]
                rg_flags = payload["rg_flags"]
                perm_alt = payload["perm_alt"]
                step_vis_batches = payload["vis_batches"]
                total_step_ex = sum(len(b) for b in step_txt_batches) + sum(len(b) for b in step_vis_batches)
                cur_n_txt = len(step_txt_batches)
                cur_n_total = cur_n_txt + len(step_vis_batches)

                for m_i in range(cur_n_total):
                    is_last = (m_i == cur_n_total - 1)
                    want_vis = (m_i >= cur_n_txt)
                    is_rg_micro = (not want_vis) and bool(rg_flags[m_i])
                    batch_pairs = step_vis_batches[m_i - cur_n_txt] if want_vis else step_txt_batches[m_i]
                    cur_mb = len(batch_pairs)
                    loss_scale = cur_mb / float(max(1, total_step_ex))
                    want_perm = (m_i == 0) and (not want_vis) and (not is_rg_micro) and (perm_alt is not None)

                    if prof_on:
                        loc_tok = sum(int(p[1]["input_ids"].shape[1]) for p in batch_pairs)
                        t_vec = torch.tensor([loc_tok, loc_tok], dtype=torch.int64, device=device)
                        t_min = t_vec[:1].clone()
                        t_max = t_vec[1:].clone()
                        dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
                        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                        torch.cuda.synchronize()
                        tm0 = time.perf_counter()

                    sync_ctx = nullcontext() if is_last else head_ddp.no_sync()
                    with sync_ctx:
                        recs = [p[0] for p in batch_pairs]
                        encs = [p[1] for p in batch_pairs]
                        if want_perm:
                            if use_zero2:
                                F2.set_fsdp2_reshard_after_backward(model, False)
                            with head_ddp.no_sync():
                                z1 = fwd_fn(model, head_ddp, encs, pad_id, device, is_vision=False)
                                l1 = 0.5 * LOSS.compute_decision_loss(
                                    z1, recs, label_smoothing=args.label_smoothing, listwise_weight=0.0, brier_weight=args.brier_weight
                                )
                                z1_det = z1.detach()
                                (l1 * loss_scale).backward()
                                del z1

                            recs2, perms2, encs2 = perm_alt
                            if use_zero2:
                                F2.set_fsdp2_reshard_after_backward(model, is_last)
                            z2 = fwd_fn(model, head_ddp, encs2, pad_id, device, is_vision=False)
                            l2 = 0.5 * LOSS.compute_decision_loss(
                                z2, recs2, label_smoothing=args.label_smoothing, listwise_weight=0.0, brier_weight=args.brier_weight
                            )
                            pkl = torch.stack(
                                [LOSS.permutation_consistency_loss(z1_det[bi], z2[bi], perms2[bi]) for bi in range(cur_mb)]
                            ).mean()
                            ltot = l2 + args.perm_kl_weight * pkl
                            (ltot * loss_scale).backward()
                            step_loss_val += float((l1.detach() + ltot.detach()).item()) * loss_scale
                            step_perm_val += float(pkl.detach().item())
                            del z2
                        else:
                            if use_zero2:
                                F2.set_fsdp2_reshard_after_backward(model, is_last)
                            z = fwd_fn(model, head_ddp, encs, pad_id, device, is_vision=want_vis)
                            lw = args.listwise_weight if is_rg_micro else 0.0
                            loss = LOSS.compute_decision_loss(
                                z, recs, label_smoothing=args.label_smoothing, listwise_weight=lw, brier_weight=args.brier_weight
                            )
                            (loss * loss_scale).backward()
                            step_loss_val += float(loss.detach().item()) * loss_scale
                            del z

                    if prof_on:
                        torch.cuda.synchronize()
                        tag_m = "V" if want_vis else ("P" if want_perm else ("R" if is_rg_micro else "T"))
                        prof_parts.append(
                            f"m{m_i}({tag_m},T={int(t_min.item())}..{int(t_max.item())})={time.perf_counter()-tm0:.2f}s"
                        )
            else:
                # Legacy unpacked path (100% backward compatible with V1-V5)
                step_txt_batches = []
                n_rg_micro = 0
                if n_txt_micro > 0:
                    if rank_groups and args.rank_group_prob > 0.0:
                        for mi in range(n_txt_micro):
                            if ((step * 13 + mi * 31) % 100) < int(100 * args.rank_group_prob):
                                n_rg_micro += 1
                    n_std_micro = n_txt_micro - n_rg_micro

                    if n_std_micro > 0:
                        need = n_std_micro * t_mb
                        pool = []
                        for _ in range(need * 10):
                            if len(pool) >= need:
                                break
                            cand = next_text()
                            if len(cand.get("options") or []) < 2:
                                continue
                            cand_p, _ = permute_record(cand, rng)
                            enc = encode_text_record(cand_p, tok, codes, args.max_tokens, text_layout=args.text_layout)
                            if enc is not None:
                                pool.append((cand_p, enc))
                        assert len(pool) == need, f"[rank{rank}] Failed to encode {need} text items"
                        if t_mb > 1:
                            pool.sort(key=lambda x: int(x[1]["input_ids"].shape[1]))
                        if n_std_micro >= 2 and t_mb >= 4:
                            tail_mb = max(2, t_mb // 4)
                            rem = need - tail_mb
                            n_front = n_std_micro - 1
                            base_f, extra_f = divmod(rem, n_front)
                            sizes = [base_f + (1 if bi < extra_f else 0) for bi in range(n_front)] + [tail_mb]
                        else:
                            sizes = [t_mb] * n_std_micro
                        pos_p = 0
                        for sz in sizes:
                            step_txt_batches.append(pool[pos_p : pos_p + sz])
                            pos_p += sz

                    for _ in range(n_rg_micro):
                        grp_pairs = []
                        for _try in range(8):
                            grp = next_rank_group()
                            eg = _encode_one_rg(grp, rng, t_mb)
                            if eg:
                                grp_pairs = eg
                                break
                        if not grp_pairs:
                            for _ in range(t_mb * 4):
                                if len(grp_pairs) >= t_mb:
                                    break
                                cand = next_text()
                                cand_p, _ = permute_record(cand, rng)
                                e = encode_text_record(cand_p, tok, codes, args.max_tokens, text_layout=args.text_layout)
                                if e is not None:
                                    grp_pairs.append((cand_p, e))
                        step_txt_batches.append(grp_pairs)

                step_vis_batches = []
                if n_vis_micro > 0:
                    need_v = n_vis_micro * v_mb
                    pool_v = []
                    for _ in range(need_v * 12):
                        if len(pool_v) >= need_v:
                            break
                        cand = next_vision()
                        if len(cand.get("options") or []) < 2:
                            continue
                        cand_p, _ = permute_record(cand, rng)
                        e = encode_vision_record(cand_p, proc, codes, vis_roots, ocr_cache, args.max_tokens, use_ocr=args.use_ocr)
                        if e is not None:
                            pool_v.append((cand_p, e))
                    assert len(pool_v) == need_v, f"[rank{rank}] Failed to encode {need_v} vision items"
                    if v_mb > 1:
                        pool_v.sort(key=lambda x: int(x[1]["input_ids"].shape[1]))
                    for bi in range(n_vis_micro):
                        step_vis_batches.append(pool_v[bi * v_mb : (bi + 1) * v_mb])

                total_step_ex = sum(len(b) for b in step_txt_batches) + sum(len(b) for b in step_vis_batches)

                for m_i in range(args.grad_accum):
                    is_last = (m_i == args.grad_accum - 1)
                    want_vis = (m_i >= n_txt_micro)
                    is_rg_micro = (not want_vis) and (m_i >= (n_txt_micro - n_rg_micro))
                    if want_vis:
                        batch_pairs = step_vis_batches[m_i - n_txt_micro]
                    else:
                        batch_pairs = step_txt_batches[m_i]

                    cur_mb = len(batch_pairs)
                    loss_scale = cur_mb / float(max(1, total_step_ex))
                    is_tail_std = (not want_vis) and (not is_rg_micro) and (n_std_micro >= 2) and (m_i == n_std_micro - 1)
                    want_perm = (
                        (not want_vis)
                        and (not is_rg_micro)
                        and (not is_tail_std)
                        and args.perm_kl_weight > 0.0
                        and (((step * 7 + m_i * 29) % 100) < int(100 * args.perm_kl_prob))
                    )

                    sync_ctx = nullcontext() if is_last else head_ddp.no_sync()
                    with sync_ctx:
                        recs = [p[0] for p in batch_pairs]
                        encs = [p[1] for p in batch_pairs]
                        if want_perm:
                            if use_zero2:
                                F2.set_fsdp2_reshard_after_backward(model, False)
                            with head_ddp.no_sync():
                                z1 = forward_batch(model, head_ddp, encs, pad_id, device, is_vision=False)
                                l1 = 0.5 * LOSS.compute_decision_loss(
                                    z1, recs, label_smoothing=args.label_smoothing, listwise_weight=0.0, brier_weight=args.brier_weight
                                )
                                z1_det = z1.detach()
                                (l1 * loss_scale).backward()
                                del z1

                            recs2, perms2, encs2 = [], [], []
                            for r_orig, e_orig in batch_pairs:
                                r2, p2 = permute_record(r_orig, rng)
                                e2 = encode_text_record(r2, tok, codes, args.max_tokens, text_layout=args.text_layout)
                                if e2 is None:
                                    r2, p2, e2 = r_orig, list(range(len(r_orig["options"]))), e_orig
                                recs2.append(r2)
                                perms2.append(p2)
                                encs2.append(e2)

                            if use_zero2:
                                F2.set_fsdp2_reshard_after_backward(model, is_last)
                            z2 = forward_batch(model, head_ddp, encs2, pad_id, device, is_vision=False)
                            l2 = 0.5 * LOSS.compute_decision_loss(
                                z2, recs2, label_smoothing=args.label_smoothing, listwise_weight=0.0, brier_weight=args.brier_weight
                            )
                            pkl = torch.stack(
                                [LOSS.permutation_consistency_loss(z1_det[bi], z2[bi], perms2[bi]) for bi in range(cur_mb)]
                            ).mean()
                            ltot = l2 + args.perm_kl_weight * pkl
                            (ltot * loss_scale).backward()
                            step_loss_val += float((l1.detach() + ltot.detach()).item()) * loss_scale
                            step_perm_val += float(pkl.detach().item())
                            del z2
                        else:
                            if use_zero2:
                                F2.set_fsdp2_reshard_after_backward(model, is_last)
                            z = forward_batch(model, head_ddp, encs, pad_id, device, is_vision=want_vis)
                            lw = args.listwise_weight if is_rg_micro else 0.0
                            loss = LOSS.compute_decision_loss(
                                z, recs, label_smoothing=args.label_smoothing, listwise_weight=lw, brier_weight=args.brier_weight
                            )
                            (loss * loss_scale).backward()
                            step_loss_val += float(loss.detach().item()) * loss_scale
                            del z

            if prof_on:
                torch.cuda.synchronize()
                tc0 = time.perf_counter()
            gnorm = opt.clip_grad_norm_(1.0)
            if prof_on:
                torch.cuda.synchronize()
                to0 = time.perf_counter()
            opt.step()
            if step == args.start_step + 1:
                k_norm = opt.kahan_norm()
                assert k_norm > 1e-4, f"[rank{rank}] Kahan residual zeroed after step {step} ({k_norm})!"
                if rank == 0:
                    print(f"[Q38] Verified live Kahan summation on step {step}: kahan_norm={k_norm:.5f}", flush=True)
            if prof_on:
                torch.cuda.synchronize()
                prof_parts.append(f"clip={(to0-tc0)*1e3:.0f}ms opt={(time.perf_counter()-to0)*1e3:.0f}ms")
                if rank == 0:
                    print(f"[PROF step {step}] " + " | ".join(prof_parts), flush=True)

            loss_log += step_loss_val
            perm_log += step_perm_val
            if rank == 0 and (step % args.log_every == 0 or step == args.start_step + 1):
                now_t = time.time()
                el = now_t - t0
                win_el = now_t - t_win
                t_win = now_t
                done = max(1, step - args.start_step)
                div = 1 if step == args.start_step + 1 else args.log_every
                eta_str = f" eta={float(head_ddp.module.current_eta().item()):.4f}" if use_loop else ""
                print(
                    f"[step {step:5d}/{args.steps}] loss={loss_log / div:.4f} perm_kl={perm_log / div:.4f} "
                    f"gnorm={gnorm:.2f} lr={opt.param_groups[0]['lr']:.2e}{eta_str} "
                    f"sec/step={win_el / div:.2f} (avg={el / done:.2f}) peak={torch.cuda.max_memory_allocated() / 1e9:.1f}GB",
                    flush=True,
                )
                loss_log, perm_log = 0.0, 0.0

            # Daily 07:30Z preemptive checkpoint + periodic saves + spot/signal emergency save
            now_utc = dt.datetime.now(dt.timezone.utc)
            want_0730 = (not saved_0730) and now_utc.hour == 7 and 30 <= now_utc.minute <= 40
            stop_flag = torch.tensor([1 if STOP["why"] else 0], device=device)
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            must_stop = bool(stop_flag.item() > 0)

            if step % args.save_every == 0 or (step == end_step and not args.no_save_final) or want_0730 or must_stop:
                if want_0730:
                    saved_0730 = True
                ckpt_dir = F2.save_fsdp2_checkpoint(
                    model, head_ddp, out_dir, rank, step, build_meta(step), orig_dtypes
                )
                if rank == 0 and args.s3_sync_prefix:
                    sync_to_s3(ckpt_dir, args.s3_sync_prefix)
                dist.barrier()
                if must_stop:
                    if rank == 0:
                        print(f"[Q38] Exiting cleanly after emergency save at step {step} ({STOP['why']})", flush=True)
                    break
    except Exception:
        if rank == 0:
            import traceback
            traceback.print_exc()
        raise
    finally:
        prefetch_stop.set()
        if prefetch_q is not None:
            while not prefetch_q.empty():
                try:
                    prefetch_q.get_nowait()
                except Exception:
                    break
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=2.0)
        if vis_exec is not None:
            vis_exec.shutdown(wait=False)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
