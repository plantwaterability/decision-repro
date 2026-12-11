"""FSDP2 sharding, Fast GPU Kahan-BF16 + 8-bit AdamW with L2-to-init anchor, and full BF16
checkpoint saving for Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration).
"""
from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


def _wrap_vision_block_ckpt(blk: nn.Module) -> None:
    """Wrap an already-FSDP2-sharded Qwen3_5VisionBlock with outer non-reentrant checkpointing
    without changing state_dict parameter names."""
    orig_fwd = blk.forward

    def _ckpt_fwd(hidden_states, cu_seqlens, position_embeddings=None, **kw):
        if blk.training and torch.is_grad_enabled():
            if position_embeddings is not None:
                cos, sin = position_embeddings
                def _fn(h, cu, c, s):
                    return orig_fwd(h, cu_seqlens=cu, position_embeddings=(c, s), **kw)
                return torch.utils.checkpoint.checkpoint(_fn, hidden_states, cu_seqlens, cos, sin, use_reentrant=False)
            def _fn2(h, cu):
                return orig_fwd(h, cu_seqlens=cu, position_embeddings=None, **kw)
            return torch.utils.checkpoint.checkpoint(_fn2, hidden_states, cu_seqlens, use_reentrant=False)
        return orig_fwd(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings, **kw)

    blk.forward = _ckpt_fwd


def _patch_fla_stable_nb() -> int:
    """Prevent FLA's `l2norm_fwd_kernel` / `l2norm_bwd_kernel` from triggering 20s Triton
    re-autotunes whenever packed `T * num_heads` crosses a multiple of 65,536 on any rank.
    `NB` is an unused dummy autotune key in both kernels, so clamping `NB=1` is 100% bit-exact."""
    try:
        import fla.modules.l2norm as l2mod
    except Exception:
        return 0
    n = 0
    for attr in ("l2norm_fwd_kernel", "l2norm_bwd_kernel"):
        fn = getattr(l2mod, attr, None)
        if fn is None or getattr(fn, "_q38_stable_nb", False):
            continue

        class _StableNBProxy:
            _q38_stable_nb = True

            def __init__(self, target):
                self._t = target

            def __getitem__(self, grid):
                launcher = self._t[grid]

                def _call(*args, **kwargs):
                    if "NB" in kwargs:
                        kwargs["NB"] = 1
                    return launcher(*args, **kwargs)

                return _call

            def __getattr__(self, name):
                return getattr(self._t, name)

        setattr(l2mod, attr, _StableNBProxy(fn))
        n += 1
    return n


def _patch_fused_gdn_rms_norm_gated(lm: nn.Module) -> int:
    """Replace Qwen3_5RMSNormGated's 9-kernel eager forward with FLA's single fused Triton kernel
    (`fla.modules.fused_norm_gate.rms_norm_gated`) with ZERO state_dict key changes."""
    try:
        from fla.modules.fused_norm_gate import rms_norm_gated
    except Exception:
        return 0

    def _fused_fwd(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        if gate is None:
            input_dtype = hidden_states.dtype
            h = hidden_states.to(torch.float32)
            v = h.pow(2).mean(-1, keepdim=True)
            return (self.weight * (h * torch.rsqrt(v + self.variance_epsilon)).to(input_dtype)).to(input_dtype)
        return rms_norm_gated(
            hidden_states,
            gate,
            self.weight,
            None,
            activation="swish",
            eps=self.variance_epsilon,
        )

    n = 0
    for lyr in lm.layers:
        la = getattr(lyr, "linear_attn", None)
        nm = getattr(la, "norm", None) if la is not None else None
        if nm is not None and hasattr(nm, "variance_epsilon") and hasattr(nm, "weight"):
            nm.forward = types.MethodType(_fused_fwd, nm)
            n += 1
    return n


def _apply_fp8_training(lm: nn.Module, fp8_recipe: str) -> int:
    """Convert large LLM nn.Linear modules (>=512x512, %16==0) to TorchAO Float8Linear BEFORE FSDP2.

    Master weights remain exact BF16 parameters with identical HF state_dict keys; only the
    forward/backward GEMMs use Hopper FP8 Tensor Cores (`torch._scaled_mm`).
    """
    if not fp8_recipe or fp8_recipe == "none":
        return 0
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    recipe_map = {
        "rowwise": "rowwise",
        "rowwise_gw_hp": "rowwise_with_gw_hp",
        "tensorwise": "tensorwise",
    }
    if fp8_recipe not in recipe_map:
        raise ValueError(f"Unsupported fp8_recipe: {fp8_recipe!r}")

    if fp8_recipe == "tensorwise":
        cfg = Float8LinearConfig(enable_fsdp_float8_all_gather=True)
    else:
        cfg = Float8LinearConfig.from_recipe_name(recipe_map[fp8_recipe])

    converted = [0]

    def _filter(mod: nn.Module, fqn: str) -> bool:
        if not isinstance(mod, nn.Linear):
            return False
        ok = (
            mod.in_features >= 512
            and mod.out_features >= 512
            and (mod.in_features % 16 == 0)
            and (mod.out_features % 16 == 0)
        )
        if ok:
            converted[0] += 1
        return ok

    convert_to_float8_training(lm, module_filter_fn=_filter, config=cfg)
    return converted[0]


def shard_qwen38_fsdp2(
    model: nn.Module,
    checkpoint_vit: bool = True,
    checkpoint_llm: bool = True,
    reshard_after_forward: bool = True,
    zero2_mode: str = "none",
    loop_start: int = 24,
    loop_end: int = 44,
    reduce_bf16: bool = False,
    compile_mlp: bool = False,
    fused_gdn_norm: bool = True,
    fp8_recipe: str = "none",
    ckpt_mode: str = "all",
    ckpt_stride: int = 1,
    ckpt_all_thresh: int = 12288,
    prefetch_depth: int = 2,
) -> dict:
    """Wrap Qwen3_5ForConditionalGeneration for maximum-throughput 8x H200 FSDP2 full training.

    Order of transforms (exact PyTorch 2.13 + TorchAO best practice):
    1. Optional TorchAO FP8 conversion on large LLM linears (`rowwise` / `rowwise_gw_hp` / `tensorwise`).
    2. Fused FLA Triton `rms_norm_gated` on all 48 Gated DeltaNet layers.
    3. In-place `.compile(dynamic=True)` on LLM MLP, RMSNorms, Q/K norms, ViT MLPs/norms (plus
       FP8 attention/GDN projections when FP8 is enabled)  -  ZERO `_orig_mod` state_dict pollution!
    4. FSDP2 `fully_shard` with ZeRO-2 (`zero2_mode=all` or `loop`), ViT ZeRO-2 (`<0.8 GB`),
       and explicit forward/backward prefetch (`prefetch_depth=2`).
    """
    if hasattr(model, "lm_head") and model.lm_head is not None:
        for p in model.lm_head.parameters():
            p.requires_grad = False
        model.lm_head.to("cpu")

    if zero2_mode == "none" and not reshard_after_forward:
        zero2_mode = "all"

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16 if reduce_bf16 else torch.float32,
    )

    lm = model.model.language_model
    n_stable_nb = _patch_fla_stable_nb()
    n_fp8 = _apply_fp8_training(lm, fp8_recipe)
    n_fused_norm = _patch_fused_gdn_rms_norm_gated(lm) if fused_gdn_norm else 0

    visual = model.model.visual
    if compile_mlp or n_fp8 > 0:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.cache_size_limit = max(32, int(torch._dynamo.config.cache_size_limit))
        # Compile ONLY uniform 3D contiguous [1, T, D] LLM submodules (skip q_norm/k_norm which share
        # Qwen3_5RMSNorm.forward with rank-4/non-contiguous stride, and skip tiny ViT blocks).
        for lyr in lm.layers:
            if hasattr(lyr, "mlp"):
                lyr.mlp.compile(dynamic=True)
            if hasattr(lyr, "input_layernorm"):
                lyr.input_layernorm.compile(dynamic=True)
            if hasattr(lyr, "post_attention_layernorm"):
                lyr.post_attention_layernorm.compile(dynamic=True)
            if n_fp8 > 0:
                sa = getattr(lyr, "self_attn", None)
                if sa is not None:
                    for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        if hasattr(sa, pn):
                            getattr(sa, pn).compile(dynamic=True)
                la = getattr(lyr, "linear_attn", None)
                if la is not None:
                    for pn in ("in_proj_qkv", "in_proj_z", "out_proj"):
                        if hasattr(la, pn):
                            getattr(la, pn).compile(dynamic=True)

    # ViT is only ~0.8 GB total unsharded -> keeping ViT reshard_after_forward=False eliminates
    # 54 tiny ViT AllGathers in backward for virtually zero VRAM!
    vit_raf = (zero2_mode == "none")
    vit_fsdp = []
    for i in range(len(visual.blocks)):
        fully_shard(visual.blocks[i], mp_policy=mp_policy, reshard_after_forward=vit_raf)
        vit_fsdp.append(visual.blocks[i])
        if checkpoint_vit and any(p.requires_grad for p in visual.blocks[i].parameters()):
            _wrap_vision_block_ckpt(visual.blocks[i])
    fully_shard(visual.merger, mp_policy=mp_policy, reshard_after_forward=vit_raf)
    fully_shard(visual, mp_policy=mp_policy, reshard_after_forward=True)

    raf_all = (zero2_mode != "all")
    if hasattr(lm, "embed_tokens") and lm.embed_tokens is not None:
        fully_shard(lm.embed_tokens, mp_policy=mp_policy, reshard_after_forward=raf_all)
    llm_fsdp = []
    zero2_mods = []
    for i in range(len(lm.layers)):
        is_z2_layer = (zero2_mode == "all") or (zero2_mode == "loop" and loop_start <= i < loop_end)
        fully_shard(lm.layers[i], mp_policy=mp_policy, reshard_after_forward=(not is_z2_layer))
        llm_fsdp.append(lm.layers[i])
        if is_z2_layer:
            zero2_mods.append(lm.layers[i])
    lm._q38_outer_grad_ckpt = bool(checkpoint_llm)
    lm._q38_ckpt_mode = str(ckpt_mode)
    lm._q38_ckpt_stride = int(max(1, ckpt_stride))
    lm._q38_ckpt_all_thresh = int(ckpt_all_thresh)
    fully_shard(lm, mp_policy=mp_policy, reshard_after_forward=True)
    fully_shard(model.model, mp_policy=mp_policy, reshard_after_forward=True)

    # Explicit FSDP2 forward & backward prefetching so AllGather & ReduceScatter overlap with compute
    if prefetch_depth > 0:
        for i, blk in enumerate(llm_fsdp):
            fwd_next = llm_fsdp[i + 1 : i + 1 + prefetch_depth]
            if fwd_next and hasattr(blk, "set_modules_to_forward_prefetch"):
                blk.set_modules_to_forward_prefetch(fwd_next)
            bwd_prev = list(reversed(llm_fsdp[max(0, i - prefetch_depth) : i]))
            if bwd_prev and hasattr(blk, "set_modules_to_backward_prefetch"):
                blk.set_modules_to_backward_prefetch(bwd_prev)
        for i, blk in enumerate(vit_fsdp):
            fwd_next = vit_fsdp[i + 1 : i + 1 + min(2, prefetch_depth)]
            if fwd_next and hasattr(blk, "set_modules_to_forward_prefetch"):
                blk.set_modules_to_forward_prefetch(fwd_next)
            bwd_prev = list(reversed(vit_fsdp[max(0, i - min(2, prefetch_depth)) : i]))
            if bwd_prev and hasattr(blk, "set_modules_to_backward_prefetch"):
                blk.set_modules_to_backward_prefetch(bwd_prev)

    if zero2_mode == "all" and hasattr(lm, "embed_tokens") and lm.embed_tokens is not None:
        zero2_mods.append(lm.embed_tokens)
    model._q38_fsdp_mods = zero2_mods
    return {"fp8_linears": n_fp8, "fused_gdn_norms": n_fused_norm, "stable_fla_nb": n_stable_nb}


def set_fsdp2_reshard_after_backward(model: nn.Module, enabled: bool) -> None:
    """Toggle `reshard_after_backward` on all FSDP2 submodules (ZeRO-2 across micro-batches)."""
    for m in getattr(model, "_q38_fsdp_mods", ()):
        m.set_reshard_after_backward(bool(enabled))
    if hasattr(model.model, "set_is_last_backward"):
        model.model.set_is_last_backward(bool(enabled))


def _kahan_8bit_update_impl(
    loc_p_flat: torch.Tensor,
    kahan_flat: torch.Tensor,
    loc_g_flat: torch.Tensor,
    m_q: torch.Tensor,
    m_s: torch.Tensor,
    sv_q: torch.Tensor,
    sv_s: torch.Tensor,
    anc_g_flat: torch.Tensor | None,
    lr: float,
    wd: float,
    lam: float,
    b1: float,
    b2: float,
    lr_ss: float,
    inv_sqrt_bc2: float,
    eps: float,
    bs: int,
) -> None:
    """Exact eager Kahan-BF16 + blockwise 8-bit AdamW kernel.

    CRITICAL: Must NEVER be wrapped with `torch.compile`! PyTorch 2.13 Inductor's low-precision
    upcasting pass folds `w_bf16 = w_f.to(bf16); err = w_f - w_bf16.float()` into `w_f - w_f == 0.0`,
    silently destroying Kahan summation and freezing BF16 weights at small LR (`<= 3e-6`).
    """
    n = loc_p_flat.numel()
    n_blk = m_s.numel()
    pad = n_blk * bs - n
    g_f = loc_g_flat.float()
    w_f = loc_p_flat.float() + kahan_flat.float()
    if lam > 0.0 and anc_g_flat is not None:
        g_f.add_(w_f - anc_g_flat.float(), alpha=lam)
    if wd != 0.0:
        w_f.mul_(1.0 - lr * wd)

    if pad > 0:
        mq = F.pad(m_q, (0, pad)).view(n_blk, bs).float()
        svq = F.pad(sv_q, (0, pad)).view(n_blk, bs).float()
        m = (mq * m_s[:, None]).reshape(-1)[:n]
        sv = (svq * sv_s[:, None]).reshape(-1)[:n]
    else:
        m = (m_q.view(n_blk, bs).float() * m_s[:, None]).reshape(-1)
        sv = (sv_q.view(n_blk, bs).float() * sv_s[:, None]).reshape(-1)

    v = sv * sv
    m.mul_(b1).add_(g_f, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(g_f, g_f, value=1.0 - b2)
    sv_new = v.sqrt()
    denom = sv_new.mul(inv_sqrt_bc2).add_(eps)
    w_f.addcdiv_(m, denom, value=-lr_ss)

    w_bf16 = w_f.to(torch.bfloat16)
    err_bf16 = (w_f - w_bf16.float()).to(torch.bfloat16)
    loc_p_flat.copy_(w_bf16)
    kahan_flat.copy_(err_bf16)

    if pad > 0:
        m_blk = F.pad(m, (0, pad)).view(n_blk, bs)
        sv_blk = F.pad(sv_new, (0, pad)).view(n_blk, bs)
    else:
        m_blk = m.view(n_blk, bs)
        sv_blk = sv_new.view(n_blk, bs)
    ms = m_blk.abs().amax(dim=1).clamp(min=1e-12).div_(127.0)
    svs = sv_blk.amax(dim=1).clamp(min=1e-12).div_(255.0)
    m_s.copy_(ms)
    sv_s.copy_(svs)
    m_q.copy_((m_blk / ms[:, None]).round_().clamp_(-127, 127).to(torch.int8).reshape(-1)[:n])
    sv_q.copy_((sv_blk / svs[:, None]).round_().clamp_(0, 255).to(torch.uint8).reshape(-1)[:n])


class FastGPUKahan8BitAdamW:
    """On-GPU Kahan-BF16 master weights + blockwise 8-bit m / sqrt(v) + On-GPU L2-to-init anchor.

    - Keeps L2 anchor directly on GPU HBM (`anchor_on_gpu=True`, only ~7 GB/GPU on 141 GB H200)
      to eliminate 100% of the 56 GiB/step PCIe RX traffic!
    - Uses fused `_foreach_norm` / `_foreach_mul_` for grad clipping and optional `@torch.compile`
      for the 8-bit Kahan update kernel.
    """

    def __init__(
        self,
        param_groups: list[dict],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        l2_anchor: float = 0.0,
        block_size: int = 256,
        anchor_on_gpu: bool = True,
        compile_step: bool = False,
    ):
        self.param_groups = []
        self.betas = betas
        self.eps = float(eps)
        self.l2_anchor = float(l2_anchor)
        self.block_size = int(block_size)
        self.anchor_on_gpu = bool(anchor_on_gpu)
        self.step_count = 0
        # NEVER compile _kahan_8bit_update_impl: Inductor upcasts w_f.to(bf16) and zeroes Kahan residual!
        self._step_8bit = _kahan_8bit_update_impl

        for g in param_groups:
            gpu_params = [p for p in g["params"] if p.requires_grad]
            if not gpu_params:
                continue
            entries = []
            for p in gpu_params:
                loc = p.to_local() if hasattr(p, "to_local") else p
                n = loc.numel()
                use_8bit = (n >= 4096) and (loc.dtype == torch.bfloat16)
                anc_gpu = None
                anc_cpu = None
                if self.l2_anchor > 0.0 and g.get("use_anchor", True):
                    anc_dt = torch.bfloat16 if use_8bit else torch.float32
                    if self.anchor_on_gpu:
                        anc_gpu = loc.detach().to(device=loc.device, dtype=anc_dt).clone()
                    else:
                        anc_cpu = loc.detach().to(device="cpu", dtype=anc_dt).pin_memory()
                if use_8bit:
                    n_blk = (n + self.block_size - 1) // self.block_size
                    entries.append({
                        "p": p,
                        "is_8bit": True,
                        "kahan": torch.zeros_like(loc),
                        "m_q": torch.zeros(n, dtype=torch.int8, device=loc.device),
                        "m_s": torch.zeros(n_blk, dtype=torch.float32, device=loc.device),
                        "sv_q": torch.zeros(n, dtype=torch.uint8, device=loc.device),
                        "sv_s": torch.zeros(n_blk, dtype=torch.float32, device=loc.device),
                        "anc_gpu": anc_gpu,
                        "anc_cpu": anc_cpu,
                    })
                else:
                    entries.append({
                        "p": p,
                        "is_8bit": False,
                        "m": torch.zeros(n, dtype=torch.float32, device=loc.device),
                        "v": torch.zeros(n, dtype=torch.float32, device=loc.device),
                        "anc_gpu": anc_gpu,
                        "anc_cpu": anc_cpu,
                    })
            self.param_groups.append({
                "name": g.get("name", "group"),
                "gpu_params": gpu_params,
                "entries": entries,
                "base_lr": float(g["lr"]),
                "lr": float(g["lr"]),
                "weight_decay": float(g.get("weight_decay", 0.0)),
                "use_anchor": bool(g.get("use_anchor", True)),
            })

    def zero_grad(self, set_to_none: bool = True) -> None:
        for g in self.param_groups:
            for p in g["gpu_params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float = 1.0) -> float:
        dev = self.param_groups[0]["gpu_params"][0].device
        sharded_grads = []
        rep_grads = []
        for g in self.param_groups:
            for p in g["gpu_params"]:
                if p.grad is None:
                    continue
                if hasattr(p.grad, "to_local"):
                    sharded_grads.append(p.grad.to_local())
                else:
                    rep_grads.append(p.grad)
        sq_sharded = torch.zeros((), dtype=torch.float64, device=dev)
        sq_replicated = torch.zeros((), dtype=torch.float64, device=dev)
        if sharded_grads:
            norms = torch._foreach_norm(sharded_grads, 2.0)
            sq_sharded = torch.stack([x.double().pow(2) for x in norms]).sum()
        if rep_grads:
            norms_r = torch._foreach_norm(rep_grads, 2.0)
            sq_replicated = torch.stack([x.double().pow(2) for x in norms_r]).sum()
        if dist.is_initialized():
            dist.all_reduce(sq_sharded, op=dist.ReduceOp.SUM)
        total_norm = float((sq_sharded + sq_replicated).sqrt().item())
        if max_norm > 0.0 and total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-12)
            all_g = sharded_grads + rep_grads
            if all_g:
                torch._foreach_mul_(all_g, scale)
        return total_norm

    @torch.no_grad()
    def kahan_norm(self) -> float:
        """Compute L2 norm of local Kahan residual tensors to verify Kahan summation is alive (>0)."""
        ks = [e["kahan"] for g in self.param_groups for e in g["entries"] if e["is_8bit"]]
        if not ks:
            return 0.0
        norms = torch._foreach_norm(ks, 2.0)
        return float(torch.stack([x.double().pow(2) for x in norms]).sum().sqrt().item())

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        b1, b2 = self.betas
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)
        step_size = 1.0 / bc1
        inv_sqrt_bc2 = 1.0 / (bc2 ** 0.5)
        bs = self.block_size

        for g in self.param_groups:
            lr = g["lr"]
            wd = g["weight_decay"]
            lam = self.l2_anchor if g["use_anchor"] else 0.0
            lr_ss = lr * step_size
            for e in g["entries"]:
                p = e["p"]
                if p.grad is None:
                    continue
                loc_p = p.to_local() if hasattr(p, "to_local") else p
                loc_g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                anc_g = e["anc_gpu"]
                if anc_g is None and lam > 0.0 and e["anc_cpu"] is not None:
                    anc_g = e["anc_cpu"].to(device=loc_p.device, non_blocking=True)

                if e["is_8bit"]:
                    self._step_8bit(
                        loc_p.reshape(-1),
                        e["kahan"].reshape(-1),
                        loc_g.reshape(-1),
                        e["m_q"],
                        e["m_s"],
                        e["sv_q"],
                        e["sv_s"],
                        anc_g.reshape(-1) if anc_g is not None else None,
                        lr,
                        wd,
                        lam,
                        b1,
                        b2,
                        lr_ss,
                        inv_sqrt_bc2,
                        self.eps,
                        bs,
                    )
                else:
                    g_f = loc_g.reshape(-1).float()
                    w_f = loc_p.reshape(-1).float()
                    if lam > 0.0 and anc_g is not None:
                        g_f.add_(w_f - anc_g.reshape(-1).float(), alpha=lam)
                    if wd != 0.0:
                        w_f.mul_(1.0 - lr * wd)
                    m, v = e["m"], e["v"]
                    m.mul_(b1).add_(g_f, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g_f, g_f, value=1.0 - b2)
                    denom = (v.sqrt() * inv_sqrt_bc2).add_(self.eps)
                    w_f.addcdiv_(m, denom, value=-(lr * step_size))
                    loc_p.reshape(-1).copy_(w_f.to(dtype=loc_p.dtype))


def save_fsdp2_checkpoint(
    model: nn.Module,
    head_ddp: nn.Module,
    out_dir: Path,
    rank: int,
    step: int,
    meta: dict,
    orig_dtypes: dict[str, torch.dtype],
    tag: str | None = None,
) -> Path:
    """Gather full state_dict of FSDP2 root `model.model` (+ CPU `lm_head`) onto rank 0 CPU and
    save standard HF sharded safetensors + `readout.safetensors` + `q38_config.json`."""
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    inner_sd = get_model_state_dict(model.model, options=opts)
    ckpt_dir = out_dir / (tag if tag else f"step_{step:06d}")
    if rank == 0:
        full_sd = {f"model.{k}": v for k, v in inner_sd.items()}
        if hasattr(model, "lm_head") and model.lm_head is not None:
            for k, v in model.lm_head.state_dict().items():
                full_sd[f"lm_head.{k}"] = v
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shards: dict[int, dict[str, torch.Tensor]] = {}
        cur_shard: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        shard_idx = 1
        weight_map: dict[str, str] = {}
        total_bytes = 0
        for k, v in full_sd.items():
            target_dt = orig_dtypes.get(k, torch.bfloat16)
            vv = v.dequantize() if hasattr(v, "dequantize") else v
            t = vv.detach().to(device="cpu", dtype=target_dt).contiguous()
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
        head_mod = head_ddp.module if hasattr(head_ddp, "module") else head_ddp
        head_sd = {k: v.detach().cpu().contiguous() for k, v in head_mod.state_dict().items()}
        save_file(head_sd, str(ckpt_dir / "readout.safetensors"))
        (ckpt_dir / "q38_config.json").write_text(json.dumps(meta, indent=2))

        src_dir = Path(meta["base_model_dir"])
        if src_dir.is_dir():
            for f in src_dir.iterdir():
                if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
                    dst_f = ckpt_dir / f.name
                    if not dst_f.exists():
                        shutil.copy2(f, dst_f)
        print(
            f"[CKPT] Saved {ckpt_dir} ({total_bytes / 1e9:.2f} GB, {n_shards} shards)",
            flush=True,
        )
    if dist.is_initialized():
        dist.barrier()
    return ckpt_dir
