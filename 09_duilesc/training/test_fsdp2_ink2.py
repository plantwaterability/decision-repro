#!/usr/bin/env python3
"""Gate 0C: Verify 8-GPU FSDP2 full BF16 forward+backward+AdamW step on Inkling-2-Mini (26.39B).
Tests:
- FSDP2 fully_shard across 8x H100 80GB
- Gradient checkpointing on 24 decoder layers + vision tower
- Patched O(N) chunked attention + CUDA grouped_mm MoE
- Unified 255-way fp32 linear readout head
- Peak VRAM and step time at L=2048 and L=4096 (text + vision)
"""
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast

MODEL = "./models/Inkling-2-Mini-BF16"


class DecisionReadoutHead(nn.Module):
    """Unified 255-way fp32 linear readout head (handles choice, noul, score, K<=255)."""
    def __init__(self, hidden_size: int, max_options: int = 255):
        super().__init__()
        self.proj = nn.Linear(hidden_size, max_options, bias=True, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.zeros_(self.proj.bias)

    def forward(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(last_hidden.float())


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.time()
    from transformers import Inkling2LoopForConditionalGeneration

    # Load directly on CPU then shard via FSDP2 so we don't spike 53GB per rank
    # Staggered or single load? 2 TB host RAM easily holds 8 CPU copies or meta->broadcast!
    # Load on CPU in bf16 (~53 GB each -> 424 GB of 2048 GB RAM on p5.48xlarge)
    if rank == 0:
        print(f"[FSDP2] Loading Inkling-2-Mini BF16 across {world} ranks...", flush=True)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="eager"
    )
    inkling2_fast.patch_rel_bias_on_the_fly(model)
    inkling2_fast.enable_fast_experts(model, "grouped_mm")

    # Drop lm_head from gradient computation (we train our 255-way fp32 decision readout head!)
    for p in model.lm_head.parameters():
        p.requires_grad = False

    # Shard BF16/FP32 weights via FSDP2 (~7 GB/GPU) + exact FP32 master AdamW in host RAM!
    inkling2_fast.shard_inkling2_fsdp2(model)
    model.train()

    head = DecisionReadoutHead(model.config.text_config.hidden_size, 255).to(device)
    head_ddp = nn.parallel.DistributedDataParallel(head, device_ids=[local_rank])

    trainable_backbone = [p for p in model.parameters() if p.requires_grad]
    opt = inkling2_fast.FastGPUKahan8BitAdamW(
        [
            {"params": trainable_backbone, "lr": 1e-5, "weight_decay": 0.01, "use_anchor": True},
            {"params": head_ddp.parameters(), "lr": 5e-4, "weight_decay": 0.0, "use_anchor": False},
        ],
        betas=(0.9, 0.95),
        l2_anchor=1e-4,
    )
    torch.cuda.synchronize()
    if rank == 0:
        print(
            f"[FSDP2] Ready in {time.time()-t0:.1f}s | "
            f"alloc={torch.cuda.memory_allocated()/1e9:.2f} GB | "
            f"trainable_global_elems={sum(p.numel() for p in trainable_backbone)/1e9:.3f}B",
            flush=True,
        )

    for L in [512, 2048, 4096]:
        torch.cuda.reset_peak_memory_stats(local_rank)
        ids = torch.randint(100, 50000, (1, L), device=device)
        targets = torch.randint(0, 8, (1,), device=device)
        torch.cuda.synchronize()
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        out = model.model(input_ids=ids, attention_mask=None, use_cache=False)
        last_h = out.last_hidden_state[:, -1, :]
        logits = head_ddp(last_h)[:, :8]
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        gn = opt.clip_grad_norm_(1.0)
        t_opt = time.time()
        opt.step()
        torch.cuda.synchronize()
        dt = time.time() - ts
        if rank == 0:
            print(
                f"  TEXT STEP L={L:4d}: {dt:.2f}s (opt={time.time()-t_opt:.2f}s) | loss={loss.item():.4f} | gnorm={gn:.2f} | "
                f"peak_alloc={torch.cuda.max_memory_allocated()/1e9:.2f} GB | "
                f"peak_res={torch.cuda.max_memory_reserved()/1e9:.2f} GB",
                flush=True,
            )

    # Also test full Vision + Text multimodal forward + backward + AdamW step!
    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained("./models/Inkling-2-Mini")
    img = Image.new("RGB", (640, 480), color=(120, 180, 90))
    inp = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Which color is dominant? [1] Green [2] Red"}]}],
        tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt",
    )
    torch.cuda.reset_peak_memory_stats(local_rank)
    ids = inp["input_ids"].to(device)
    pv = inp["pixel_values"].to(device, dtype=torch.bfloat16)
    grid = inp["image_grid_thw"].to(device)
    targets = torch.randint(0, 2, (1,), device=device)
    torch.cuda.synchronize()
    ts = time.time()
    opt.zero_grad(set_to_none=True)
    out = model.model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
    last_h = out.last_hidden_state[:, -1, :]
    logits = head_ddp(last_h)[:, :2]
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    gn = opt.clip_grad_norm_(1.0)
    t_opt = time.time()
    opt.step()
    torch.cuda.synchronize()
    dt = time.time() - ts
    if rank == 0:
        print(
            f"  VISION+TEXT STEP (L={ids.shape[1]}, pv={tuple(pv.shape)}): {dt:.2f}s (opt={time.time()-t_opt:.2f}s) | "
            f"loss={loss.item():.4f} | gnorm={gn:.2f} | "
            f"peak_alloc={torch.cuda.max_memory_allocated()/1e9:.2f} GB | "
            f"peak_res={torch.cuda.max_memory_reserved()/1e9:.2f} GB",
            flush=True,
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
