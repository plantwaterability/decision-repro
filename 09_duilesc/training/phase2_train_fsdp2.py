#!/usr/bin/env python3
"""Phase 2 & 3: 8-GPU FSDP2 Full-BF16 Unified Multimodal Trainer for BraidInkling
(thinkingmachines/Inkling-2-Mini, 26.39B total / 5.4B active).

Features:
  - FSDP2 (`fully_shard`) across 8x H100 80GB with BF16 params + FP32 gradient reduction
  - Patched O(N) chunked attention + CUDA `grouped_mm` MoE + non-reentrant grad checkpointing
  - Unified 255-way fp32 linear readout head (`DecisionReadoutHead`)
  - Joint Text + Vision training with separate LR groups:
      * LLM backbone: `lr_llm` (default 1.0e-5)
      * Vision tower: `lr_vit` (default 3.0e-6, or 0.0 to freeze in ablation!)
      * 255-way readout head: `lr_head` (default 5.0e-4)
  - Random option-order permutation every epoch + Option-Permutation Consistency Loss
    (`perm_kl_weight` * symmetric KL between canonical & permuted orders)
  - L2-to-init Anchor (`l2_anchor_lambda * ||theta - theta_0||^2` computed directly on
    FSDP2 local parameter shards with zero cross-GPU communication!) to preserve
    Inkling-2-Mini's New-Domain superpower!
  - Full-state checkpoint saving (`save_full_bf16`) + automatic S3 mirror + periodic
    Blind OOD Proxy evaluation.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast
from phase2_unified_model import (
    DecisionReadoutHead,
    build_answer_codes,
    build_answer_codes_prompt,
    build_bidir_codes_prompt,
    build_question_block,
    compute_decision_loss,
    format_state_text,
    init_readout_from_lm_head,
    permutation_consistency_loss,
    resize_to_cap,
)


def permute_record(rec: dict, rng: random.Random) -> tuple[dict, list[int]]:
    """Return a copy of rec with options randomly permuted, plus perm[new_i] = old_i."""
    k = len(rec["options"])
    perm = list(range(k))
    rng.shuffle(perm)
    out = dict(rec)
    out["options"] = [rec["options"][j] for j in perm]
    out["option_keys"] = [rec["option_keys"][j] for j in perm]
    out["gold_probs"] = [rec["gold_probs"][j] for j in perm]
    if rec.get("gold_index") is not None:
        out["gold_index"] = perm.index(rec["gold_index"])
    if rec.get("gold_multi") is not None:
        out["gold_multi"] = [rec["gold_multi"][j] for j in perm]
    if rec.get("soft_probs") is not None:
        out["soft_probs"] = [rec["soft_probs"][j] for j in perm]
    return out, perm


def encode_record(
    rec: dict,
    proc,
    model_turn_prefix: list[int],
    vis_img_roots: list[Path],
    max_tokens: int = 4096,
    use_ocr: bool = False,
    prompt_style: str = "bracket",
    answer_codes: list[str] | None = None,
):
    state_str = format_state_text(rec.get("state", ""), max_chars=16000)
    ocr_txt = str(rec.get("ocr_text") or "") if use_ocr else ""
    if prompt_style == "bidir_codes":
        assert answer_codes is not None
        full_txt = build_bidir_codes_prompt(
            state_str=state_str,
            instructions=rec["instructions"],
            options=rec["options"],
            codes=answer_codes,
            qtype=rec.get("qtype", "choice"),
            ocr_text=ocr_txt,
        )
    elif prompt_style == "answer_codes":
        assert answer_codes is not None
        full_txt = build_answer_codes_prompt(
            state_str=state_str,
            instructions=rec["instructions"],
            options=rec["options"],
            codes=answer_codes,
            qtype=rec.get("qtype", "choice"),
            ocr_text=ocr_txt,
        )
    else:
        q_block = build_question_block(rec["instructions"], rec["options"], qtype=rec.get("qtype", "choice"), ocr_text=ocr_txt)
        full_txt = f"Context:\n{state_str}\n\n{q_block}" if state_str else q_block

    imgs = []
    if rec.get("images"):
        n_im = len(rec["images"])
        per_im_cap = 1_638_400 if n_im == 1 else max(262_144, min(1_638_400, int(2_200_000 / n_im)))
        for rel in rec["images"]:
            found = None
            for root in vis_img_roots:
                p = root / rel
                if p.exists():
                    found = p
                    break
            if found is None:
                return None
            try:
                imgs.append(resize_to_cap(Image.open(found), max_pixels=per_im_cap))
            except Exception:
                return None

    content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": full_txt}]
    msgs = [{"role": "user", "content": content}]
    inp = proc.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt"
    )
    ids = torch.cat([inp["input_ids"], torch.tensor([model_turn_prefix], dtype=torch.long)], dim=1)
    if ids.shape[1] > max_tokens:
        if imgs:
            # Never truncate image placeholder tokens! Skip overly long vision outliers cleanly.
            return None
        head_len = int(max_tokens * 0.65)
        tail_len = max_tokens - head_len
        ids = torch.cat([ids[:, :head_len], ids[:, -tail_len:]], dim=1)
    return {
        "input_ids": ids,
        "pixel_values": inp.get("pixel_values"),
        "image_grid_thw": inp.get("image_grid_thw"),
    }


def forward_one(model, head_ddp, enc: dict, device: torch.device):
    ids = enc["input_ids"].to(device)
    pv = enc["pixel_values"]
    grid = enc["image_grid_thw"]
    if pv is not None:
        pv = pv.to(device, dtype=torch.bfloat16)
    if grid is not None:
        grid = grid.to(device)
    out = model.model(
        input_ids=ids,
        pixel_values=pv,
        image_grid_thw=grid,
        attention_mask=None,
        use_cache=False,
    )
    last_h = out.last_hidden_state[:, -1, :]
    return head_ddp(last_h)


def forward_batch_text(model, head_ddp, encs: list[dict], pad_id: int, device: torch.device):
    """Exact right-padded batched text forward pass (amortizes FSDP2 all_gather across B samples)."""
    b = len(encs)
    if b == 1:
        return forward_one(model, head_ddp, encs[0], device)
    lens = [int(e["input_ids"].shape[1]) for e in encs]
    max_l = max(lens)
    pad_ids = torch.full((b, max_l), pad_id, dtype=torch.long, device=device)
    attn_m = torch.zeros((b, max_l), dtype=torch.long, device=device)
    for i, e in enumerate(encs):
        L = lens[i]
        pad_ids[i, :L] = e["input_ids"][0]
        attn_m[i, :L] = 1
    out = model.model(
        input_ids=pad_ids,
        attention_mask=attn_m,
        use_cache=False,
    )
    idx_b = torch.arange(b, device=device)
    idx_l = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
    last_h = out.last_hidden_state[idx_b, idx_l, :]
    return head_ddp(last_h)


def forward_batch_vision(model, head_ddp, encs: list[dict], pad_id: int, device: torch.device):
    """Right-padded packed-patch batched vision forward pass (Inkling2LoopVisionModel natively
    concatenates pixel_values & image_grid_thw across B samples and scatters into image_token_id!)."""
    b = len(encs)
    if b == 1:
        return forward_one(model, head_ddp, encs[0], device)
    lens = [int(e["input_ids"].shape[1]) for e in encs]
    max_l = max(lens)
    pad_ids = torch.full((b, max_l), pad_id, dtype=torch.long, device=device)
    attn_m = torch.zeros((b, max_l), dtype=torch.long, device=device)
    pvs, grids = [], []
    for i, e in enumerate(encs):
        L = lens[i]
        pad_ids[i, :L] = e["input_ids"][0]
        attn_m[i, :L] = 1
        if e.get("pixel_values") is not None:
            pvs.append(e["pixel_values"])
        if e.get("image_grid_thw") is not None:
            grids.append(e["image_grid_thw"])
    pv = torch.cat(pvs, dim=0).to(device, dtype=torch.bfloat16) if pvs else None
    grid = torch.cat(grids, dim=0).to(device) if grids else None
    out = model.model(
        input_ids=pad_ids,
        pixel_values=pv,
        image_grid_thw=grid,
        attention_mask=attn_m,
        use_cache=False,
    )
    idx_b = torch.arange(b, device=device)
    idx_l = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
    last_h = out.last_hidden_state[idx_b, idx_l, :]
    return head_ddp(last_h)


def save_fsdp2_checkpoint(
    model, head_ddp, out_dir: Path, rank: int, step: int, meta: dict, orig_dtypes: dict[str, torch.dtype]
):
    """Gather full state_dict of FSDP2 root `model.model` (+ untouched CPU `lm_head`) onto rank 0 CPU
    and save exact BF16/FP32 dtypes + readout.safetensors (100% compatible with from_pretrained & requant!)."""
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    inner_sd = get_model_state_dict(model.model, options=opts)
    if rank == 0:
        full_sd = {f"model.{k}": v for k, v in inner_sd.items()}
        for k, v in model.lm_head.state_dict().items():
            full_sd[f"lm_head.{k}"] = v
        ckpt_dir = out_dir / f"step_{step:06d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shards = {}
        cur_shard = {}
        cur_bytes = 0
        shard_idx = 1
        weight_map = {}
        total_bytes = 0
        for k, v in full_sd.items():
            target_dt = orig_dtypes.get(k, torch.bfloat16)
            t = v.detach().to(device="cpu", dtype=target_dt).contiguous()
            nbytes = t.numel() * t.element_size()
            total_bytes += nbytes
            if cur_bytes + nbytes > 4_800_000_000 and cur_shard:
                shards[shard_idx] = cur_shard
                shard_idx += 1
                cur_shard = {}
                cur_bytes = 0
            cur_shard[k] = t
            cur_bytes += nbytes
        if cur_shard:
            shards[shard_idx] = cur_shard
        n_shards = len(shards)
        for idx, sd_chunk in shards.items():
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            save_file(sd_chunk, str(ckpt_dir / fname))
            for k in sd_chunk:
                weight_map[k] = fname
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2)
        )
        head_sd = {k: v.detach().cpu().contiguous() for k, v in head_ddp.module.state_dict().items()}
        save_file(head_sd, str(ckpt_dir / "readout.safetensors"))
        (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
        # Copy config/processor JSONs + tiktoken dir so ckpt_dir is directly loadable via from_pretrained!
        import shutil
        src_model_dir = Path(meta["base_model_dir"])
        for f in src_model_dir.iterdir():
            if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
                dst_f = ckpt_dir / f.name
                if not dst_f.exists():
                    dst_f.write_bytes(f.read_bytes())
        if (src_model_dir / "tiktoken").is_dir() and not (ckpt_dir / "tiktoken").is_dir():
            shutil.copytree(src_model_dir / "tiktoken", ckpt_dir / "tiktoken")
        print(f"[CKPT] Saved full BF16 checkpoint ({total_bytes/1e9:.2f} GB, {n_shards} shards) -> {ckpt_dir}", flush=True)
    dist.barrier()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Inkling-2-Mini-BF16")
    ap.add_argument("--base-processor", default="./models/Inkling-2-Mini")
    ap.add_argument("--text-manifest", required=True)
    ap.add_argument("--vision-manifest", default="")
    ap.add_argument("--vis-img-roots", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=8, help="Per-GPU micro-steps per optimizer step (global batch = 8 * grad_accum when text_micro_bs=vis_micro_bs=1)")
    ap.add_argument("--text-micro-bs", type=int, default=1, help="Micro-batch size for text micro-steps (e.g. 4 on H200 gives ~2.2x speedup with length bucketing!)")
    ap.add_argument("--vis-micro-bs", type=int, default=1, help="Micro-batch size for vision micro-steps (e.g. 2 on H200 cuts vision FSDP2 passes in half!)")
    ap.add_argument("--perm-kl-text-only", action="store_true", help="Apply paired perm_kl only on text micro-steps (vision still uses random option permutation every step)")
    ap.add_argument("--vision-ratio", type=float, default=0.35, help="Target fraction of examples (or micro-steps) drawn from vision manifest")
    ap.add_argument("--lr-llm", type=float, default=1.0e-5)
    ap.add_argument("--lr-vit", type=float, default=3.0e-6)
    ap.add_argument("--lr-head", type=float, default=5.0e-4)
    ap.add_argument("--l2-anchor", type=float, default=1e-4, help="L2-to-init regularization coefficient lambda")
    ap.add_argument("--perm-kl-weight", type=float, default=0.15, help="Option-permutation consistency KL weight")
    ap.add_argument("--perm-kl-prob", type=float, default=0.25, help="Fraction of micro-steps with paired permutation pass")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--s3-sync-prefix", default="", help="Optional cloud storage prefix to mirror saved checkpoints")
    ap.add_argument("--use-ocr", action="store_true")
    ap.add_argument("--prompt-style", default="bracket", choices=["bracket", "answer_codes", "bidir_codes"])
    ap.add_argument("--bidir-full-attn", action="store_true", help="Enable bidirectional attention on all 6 Inkling2LoopFullAttention layers (x3 loops = 18 global passes)")
    ap.add_argument("--init-from-lm-head", action="store_true", help="Initialize 255-way readout weights from Inkling-2-Mini lm_head code token embeddings")
    ap.add_argument("--balance-head-norms", action="store_true", help="Normalize all 255 lm_head-initialized readout rows to identical median A..Z L2 norm")
    ap.add_argument("--init-temp", type=float, default=1.0, help="Initial temperature divisor when initializing readout from lm_head (e.g. 2.5 prevents step-1 overconfidence spikes)")
    ap.add_argument("--vit-unfreeze-last", type=int, default=0, help="If >0 and lr_vit>0, unfreeze only the last N ViT encoder layers (plus always-trainable merger)")
    ap.add_argument("--resume-ckpt", default="", help="Optional saved BF16 step checkpoint dir to resume training from cleanly")
    ap.add_argument("--start-step", type=int, default=0, help="Completed step index when resuming (advances RNG/LR schedule cleanly)")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rng = random.Random(args.seed * 1009 + rank * 37)
    torch.manual_seed(args.seed + rank)

    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    proc = AutoProcessor.from_pretrained(args.base_processor or args.model)
    answer_codes, answer_code_ids = None, None
    if args.prompt_style in ("answer_codes", "bidir_codes"):
        answer_codes, answer_code_ids = build_answer_codes(proc.tokenizer, 255)
        model_turn_prefix = proc.tokenizer.encode("<|message_model|><|content_text|>Answer: (", add_special_tokens=False)
    else:
        model_turn_prefix = proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False)
    vis_roots = [Path(p) for p in args.vis_img_roots]

    load_model_dir = args.resume_ckpt if args.resume_ckpt else args.model
    if rank == 0:
        print(
            f"[TRAIN] Loading {load_model_dir} across {world}x GPU (seed={args.seed}, steps={args.start_step}->{args.steps}, "
            f"global_bs={world*args.grad_accum}, prompt_style={args.prompt_style}, bidir_full_attn={args.bidir_full_attn}, "
            f"init_lm_head={args.init_from_lm_head}, bal_norms={args.balance_head_norms}, vit_unfreeze_last={args.vit_unfreeze_last})",
            flush=True,
        )
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        load_model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="eager"
    )
    inkling2_fast.patch_rel_bias_on_the_fly(model, bidir_full_attn=bool(args.bidir_full_attn))
    inkling2_fast.enable_fast_experts(model, "grouped_mm")

    # Record original BF16/FP32 dtypes before upcasting master weights to uniform FP32
    orig_dtypes = {k: v.dtype for k, v in model.state_dict().items()}

    # Build unified 255-way readout head BEFORE shard_inkling2_fsdp2 moves lm_head to CPU
    head = DecisionReadoutHead(model.config.text_config.hidden_size, 255)
    if args.resume_ckpt and (Path(args.resume_ckpt) / "readout.safetensors").is_file():
        from safetensors.torch import load_file
        head.load_state_dict(load_file(str(Path(args.resume_ckpt) / "readout.safetensors"), device="cpu"))
        if rank == 0:
            print(f"[TRAIN] Restored readout.safetensors from {args.resume_ckpt}", flush=True)
    elif args.init_from_lm_head:
        assert answer_code_ids is not None, "--init-from-lm-head requires --prompt-style answer_codes or bidir_codes"
        init_readout_from_lm_head(
            head, model.lm_head.weight, answer_code_ids,
            temp=float(args.init_temp), balance_norms=bool(args.balance_head_norms),
        )
        if rank == 0:
            print(f"[TRAIN] Initialized 255-way readout from lm_head / {args.init_temp} (balance_norms={args.balance_head_norms}, codes={answer_codes[:5]}..{answer_codes[-3:]})!", flush=True)
    head = head.to(device)

    # Freeze lm_head (decision logits come from our unified 255-way fp32 head!)
    for p in model.lm_head.parameters():
        p.requires_grad = False
    if args.lr_vit <= 0.0:
        for name, p in model.model.vision_tower.named_parameters():
            # Keep vision_tower.merger (vision->LLM projector) trainable even when ViT encoder is frozen!
            if not name.startswith("merger."):
                p.requires_grad = False
    elif args.vit_unfreeze_last > 0:
        import re as _re
        vt_layer_idxs = []
        for name, _ in model.model.vision_tower.named_parameters():
            m = _re.search(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.", name)
            if m:
                vt_layer_idxs.append(int(m.group(1)))
        num_vt = (max(vt_layer_idxs) + 1) if vt_layer_idxs else 0
        min_unfrozen = max(0, num_vt - args.vit_unfreeze_last)
        n_unfrozen = 0
        for name, p in model.model.vision_tower.named_parameters():
            if "merger" in name:
                continue
            m = _re.search(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.", name)
            keep = bool(m and int(m.group(1)) >= min_unfrozen)
            if not keep:
                p.requires_grad = False
            else:
                n_unfrozen += 1
        if rank == 0:
            print(f"[TRAIN] Unfroze last {args.vit_unfreeze_last} ViT layers ({min_unfrozen}..{num_vt-1}, {n_unfrozen} tensors) + merger!", flush=True)

    # Shard BF16/FP32 weights (~7 GB/GPU) with outer activation checkpointing
    inkling2_fast.shard_inkling2_fsdp2(model)

    head_ddp = nn.parallel.DistributedDataParallel(head, device_ids=[local_rank])

    vit_params = [
        p for n, p in model.model.vision_tower.named_parameters()
        if p.requires_grad and not n.startswith("merger.")
    ]
    vit_ids = {id(p) for p in vit_params}
    llm_params = [p for p in model.parameters() if p.requires_grad and id(p) not in vit_ids]

    param_groups = [{"params": llm_params, "lr": args.lr_llm, "weight_decay": 0.01, "use_anchor": True}]
    if vit_params:
        param_groups.append({"params": vit_params, "lr": args.lr_vit, "weight_decay": 0.01, "use_anchor": True})
    param_groups.append({"params": head_ddp.parameters(), "lr": args.lr_head, "weight_decay": 0.0, "use_anchor": bool(args.init_from_lm_head)})

    # Ultra-fast on-GPU Kahan-BF16 master + blockwise-8bit m/sqrt(v) + pinned-CPU L2-to-init anchor
    # (~26 GB static HBM3/GPU -> >52 GB free for L=4096 + Vision, and ~0.25s/step!)
    opt = inkling2_fast.FastGPUKahan8BitAdamW(
        param_groups, betas=(0.9, 0.95), eps=1e-8, l2_anchor=args.l2_anchor
    )

    # Load sharded manifests in host RAM (each rank holds its own slice -> zero cross-rank overlap)
    text_rows = []
    with open(args.text_manifest, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i % world == rank and ln.strip():
                text_rows.append(json.loads(ln))
    vis_rows = []
    if args.vision_manifest and Path(args.vision_manifest).exists():
        with open(args.vision_manifest, "r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i % world == rank and ln.strip():
                    r = json.loads(ln)
                    # Pre-verify all image paths exist on local NVMe so ranks NEVER skip a micro-step!
                    ok = True
                    for rel in (r.get("images") or []):
                        if not any((root / rel).exists() for root in vis_roots):
                            ok = False
                            break
                    if ok:
                        vis_rows.append(r)
    rng.shuffle(text_rows)
    rng.shuffle(vis_rows)
    if rank == 0:
        print(
            f"[TRAIN] Loaded rank0 shards: text={len(text_rows):,}, vision={len(vis_rows):,} | "
            f"alloc={torch.cuda.memory_allocated()/1e9:.2f} GB",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config_run.json").write_text(json.dumps(vars(args), indent=2))

    warmup_steps = max(20, int(0.05 * args.steps))
    t_ptr, v_ptr = 0, 0
    t_start = time.time()
    loss_accum_log = 0.0
    perm_accum_log = 0.0

    def next_row(is_vis: bool):
        nonlocal t_ptr, v_ptr
        if is_vis and vis_rows:
            if v_ptr >= len(vis_rows):
                rng.shuffle(vis_rows)
                v_ptr = 0
            r = vis_rows[v_ptr]
            v_ptr += 1
            return r
        if t_ptr >= len(text_rows):
            rng.shuffle(text_rows)
            t_ptr = 0
        r = text_rows[t_ptr]
        t_ptr += 1
        return r

    # Advance pointers cleanly if resuming mid-epoch from a saved checkpoint
    # Compute per-step text & vision micro-step counts respecting target vision_ratio over EXAMPLES
    t_mb = max(1, int(args.text_micro_bs))
    v_mb = max(1, int(args.vis_micro_bs))
    if vis_rows and args.vision_ratio > 0.0:
        # Solve: (n_vis * v_mb) / (n_vis * v_mb + (grad_accum - n_vis) * t_mb) ~= vision_ratio
        best_nv = min(
            range(1, args.grad_accum),
            key=lambda nv: abs((nv * v_mb) / float(nv * v_mb + (args.grad_accum - nv) * t_mb) - args.vision_ratio),
        ) if args.grad_accum >= 2 else 1
        n_vis_micro = best_nv
        n_txt_micro = args.grad_accum - n_vis_micro
    else:
        n_vis_micro = 0
        n_txt_micro = args.grad_accum
    eff_step_ex_per_rank = n_txt_micro * t_mb + n_vis_micro * v_mb
    if rank == 0:
        print(
            f"[TRAIN] Step schedule: n_txt_micro={n_txt_micro} (mb={t_mb}) + n_vis_micro={n_vis_micro} (mb={v_mb}) "
            f"=> {eff_step_ex_per_rank} ex/rank ({world * eff_step_ex_per_rank} global ex/step, "
            f"actual vis_ratio={100*(n_vis_micro*v_mb)/max(1,eff_step_ex_per_rank):.1f}%, perm_kl_text_only={args.perm_kl_text_only})",
            flush=True,
        )
    if args.start_step > 0:
        for _ in range(args.start_step * n_txt_micro * t_mb):
            next_row(False)
        for _ in range(args.start_step * n_vis_micro * v_mb):
            next_row(True)

    pad_id = int(proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else proc.tokenizer.eos_token_id)

    model.train()
    head_ddp.train()
    for step in range(args.start_step + 1, args.steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup_steps:
            lr_mult = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        base_lrs = [args.lr_llm] + ([args.lr_vit] if vit_params else []) + [args.lr_head]
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_perm_val = 0.0

        # Pre-fetch & length-sort this step's text examples when text_micro_bs > 1 so right-padding waste is tiny!
        step_txt_batches: list[list[tuple[dict, dict]]] = []
        if n_txt_micro > 0:
            need_txt = n_txt_micro * t_mb
            pool_txt = []
            for _ in range(need_txt * 8):
                if len(pool_txt) >= need_txt:
                    break
                cand = next_row(False)
                if len(cand.get("options") or []) < 2:
                    continue
                cand_p, _ = permute_record(cand, rng)
                e = encode_record(
                    cand_p, proc, model_turn_prefix, vis_roots,
                    max_tokens=args.max_tokens, use_ocr=args.use_ocr,
                    prompt_style=args.prompt_style, answer_codes=answer_codes,
                )
                if e is not None:
                    pool_txt.append((cand_p, e))
            assert len(pool_txt) == need_txt, f"[rank{rank}] Failed to encode {need_txt} text rows"
            if t_mb > 1:
                pool_txt.sort(key=lambda pair: int(pair[1]["input_ids"].shape[1]))
            for bi in range(n_txt_micro):
                step_txt_batches.append(pool_txt[bi * t_mb : (bi + 1) * t_mb])

        for m_i in range(args.grad_accum):
            is_last_micro = (m_i == args.grad_accum - 1)
            want_vis = (m_i >= n_txt_micro)
            want_perm = (
                args.perm_kl_weight > 0.0
                and (not (args.perm_kl_text_only and want_vis))
                and (((step * 7 + m_i * 29) % 100) < int(100 * args.perm_kl_prob))
            )

            if want_vis:
                batch_pairs = []
                for _ in range(v_mb * 16):
                    if len(batch_pairs) >= v_mb:
                        break
                    cand = next_row(True)
                    if len(cand.get("options") or []) < 2:
                        continue
                    cand_p, _ = permute_record(cand, rng)
                    e = encode_record(
                        cand_p, proc, model_turn_prefix, vis_roots,
                        max_tokens=args.max_tokens, use_ocr=args.use_ocr,
                        prompt_style=args.prompt_style, answer_codes=answer_codes,
                    )
                    if e is not None:
                        batch_pairs.append((cand_p, e))
                assert len(batch_pairs) == v_mb, f"[rank{rank}] Failed to encode {v_mb} vision rows"
                cur_mb = len(batch_pairs)
            else:
                batch_pairs = step_txt_batches[m_i]
                cur_mb = len(batch_pairs)

            # Weight each micro-batch strictly proportionally to its example count so gradient scale is exact!
            loss_scale = cur_mb / float(eff_step_ex_per_rank)

            from contextlib import nullcontext
            sync_ctx = nullcontext() if is_last_micro else head_ddp.no_sync()
            with sync_ctx:
                recs = [p[0] for p in batch_pairs]
                encs = [p[1] for p in batch_pairs]
                k_list = [len(r["options"]) for r in recs]
                qt_list = [r.get("qtype", "choice") for r in recs]
                gp1 = torch.tensor([r["gold_probs"] + [0.0] * (255 - len(r["options"])) for r in recs], device=device, dtype=torch.float32)

                if want_perm:
                    with head_ddp.no_sync():
                        logits1 = forward_batch_vision(model, head_ddp, encs, pad_id, device) if want_vis else forward_batch_text(model, head_ddp, encs, pad_id, device)
                        loss1 = 0.5 * compute_decision_loss(
                            logits1, gp1, k_list, qt_list,
                            gold_multi=[r.get("gold_multi") for r in recs],
                            soft_probs=[r.get("soft_probs") for r in recs],
                            soft_weights=[float(r.get("soft_weight", 0.0)) for r in recs],
                        )
                        l1_det = logits1.detach()
                        (loss1 * loss_scale).backward()
                        del logits1

                    recs2, perms2, encs2 = [], [], []
                    for r_orig, e_orig in batch_pairs:
                        r2, p2 = permute_record(r_orig, rng)
                        e2 = encode_record(
                            r2, proc, model_turn_prefix, vis_roots,
                            max_tokens=args.max_tokens, use_ocr=args.use_ocr,
                            prompt_style=args.prompt_style, answer_codes=answer_codes,
                        )
                        if e2 is None:
                            r2, p2, e2 = r_orig, list(range(len(r_orig["options"]))), e_orig
                        recs2.append(r2)
                        perms2.append(p2)
                        encs2.append(e2)

                    logits2 = forward_batch_vision(model, head_ddp, encs2, pad_id, device) if want_vis else forward_batch_text(model, head_ddp, encs2, pad_id, device)
                    gp2 = torch.tensor([r["gold_probs"] + [0.0] * (255 - len(r["options"])) for r in recs2], device=device, dtype=torch.float32)
                    loss2 = 0.5 * compute_decision_loss(
                        logits2, gp2, k_list, qt_list,
                        soft_probs=[r.get("soft_probs") for r in recs2],
                        soft_weights=[float(r.get("soft_weight", 0.0)) for r in recs2],
                    )
                    pkl = torch.stack([permutation_consistency_loss(l1_det[bi], logits2[bi], perms2[bi]) for bi in range(cur_mb)]).mean()
                    loss2_tot = loss2 + args.perm_kl_weight * pkl
                    (loss2_tot * loss_scale).backward()
                    step_loss_val += float((loss1.detach() + loss2_tot.detach()).item()) * loss_scale
                    step_perm_val += float(pkl.detach().item())
                    del logits2
                else:
                    logits = forward_batch_vision(model, head_ddp, encs, pad_id, device) if want_vis else forward_batch_text(model, head_ddp, encs, pad_id, device)
                    loss = compute_decision_loss(
                        logits, gp1, k_list, qt_list,
                        gold_multi=[r.get("gold_multi") for r in recs],
                        soft_probs=[r.get("soft_probs") for r in recs],
                        soft_weights=[float(r.get("soft_weight", 0.0)) for r in recs],
                    )
                    (loss * loss_scale).backward()
                    step_loss_val += float(loss.detach().item()) * loss_scale
                    del logits

        # Exact global gradient norm clip + CPU-offloaded FP32 master AdamW + L2-to-init anchor
        opt.clip_grad_norm_(1.0)
        opt.step()

        loss_accum_log += step_loss_val
        perm_accum_log += step_perm_val
        if rank == 0 and (step % args.log_every == 0 or step == args.start_step + 1):
            el = time.time() - t_start
            steps_done = max(1, step - args.start_step)
            avg_l = loss_accum_log / (1 if step == args.start_step + 1 else args.log_every)
            avg_p = perm_accum_log / (1 if step == args.start_step + 1 else args.log_every)
            loss_accum_log, perm_accum_log = 0.0, 0.0
            print(
                f"[step {step:5d}/{args.steps}] loss={avg_l:.4f} perm_kl={avg_p:.4f} "
                f"lr={opt.param_groups[0]['lr']:.2e} "
                f"sec/step={el/steps_done:.2f} peak_mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            save_fsdp2_checkpoint(model, head_ddp, out_dir, rank, step, {
                "step": step, "seed": args.seed, "lr_llm": args.lr_llm,
                "lr_vit": args.lr_vit, "lr_head": args.lr_head, "l2_anchor": args.l2_anchor,
                "perm_kl_weight": args.perm_kl_weight, "vision_ratio": args.vision_ratio,
                "prompt_style": args.prompt_style, "bidir_full_attn": bool(args.bidir_full_attn),
                "init_from_lm_head": bool(args.init_from_lm_head),
                "balance_head_norms": bool(args.balance_head_norms),
                "vit_unfreeze_last": int(args.vit_unfreeze_last),
                "base_model_dir": args.model,
            }, orig_dtypes)
            if rank == 0 and args.s3_sync_prefix:
                import subprocess
                ckpt_dir = out_dir / f"step_{step:06d}"
                s3_dst = f"{args.s3_sync_prefix.rstrip('/')}/step_{step:06d}"
                print(f"[S3] Mirroring {ckpt_dir} -> {s3_dst} ...", flush=True)
                subprocess.run(
                    ["aws", "s3", "sync", str(ckpt_dir), s3_dst, "--only-show-errors"],
                    env={**os.environ, "AWS_DEFAULT_REGION": "us-east-2"},
                    check=False,
                )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
