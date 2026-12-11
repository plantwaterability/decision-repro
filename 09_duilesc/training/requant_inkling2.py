#!/usr/bin/env python3
"""Exact inverse re-quantizer for Inkling-2-Mini (BF16 trained weights -> 19.5 GB NVFP4/MXFP8).

Inverts transformers' Inkling2LoopDequantizeExperts + Interleave(dim=1) +
Inkling2LoopMergeMessageQueries + weight renamings back into the exact native
thinkingmachines/Inkling-2-Mini checkpoint schema (40 NVFP4 + 8 MXFP8 expert
tensors; all 1,068 attention, loop controller, router, vision, embed, and
unembed tensors preserved in exact BF16/FP32).

Supports fouroversix_mae block-16 scale selection (picking max=4 vs max=6 per
16-element block to minimize MAE, matching hf_quant_config.json).
"""
import argparse
import json
import shutil
import time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# E2M1 non-negative magnitudes (codes 0..7); codes 8..15 are negative
E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_MID = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]  # tie/round boundaries
OUTER_SCALE_DENOM = 448.0 * 6.0  # 2688.0 (exact match to Thinking Machines checkpoints)


@torch.no_grad()
def quantize_nvfp4_fouroversix(w_bf16: torch.Tensor, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [E, R, C] expert weight tensor to exact Inkling-2-Mini NVFP4 format.

    Returns:
      weight_u8:  [E, R, C // 2] uint8 (low nibble = even col, high nibble = odd col)
      scale_fp8:  [E, R, C // 16] float8_e4m3fn
      amax_fp32:  [E] float32
      denom_fp32: [1] float32 (= 2688.0)
    """
    E, R, C = w_bf16.shape
    assert C % 16 == 0
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    lut_pos = torch.tensor(E2M1_POS, device=dev, dtype=torch.float32)
    mids = torch.tensor(E2M1_MID, device=dev, dtype=torch.float32)

    out_u8 = torch.empty((E, R, C // 2), dtype=torch.uint8, device="cpu")
    out_sc = torch.empty((E, R, C // 16), dtype=torch.float8_e4m3fn, device="cpu")
    out_amax = torch.empty((E,), dtype=torch.float32, device="cpu")
    denom = torch.tensor([OUTER_SCALE_DENOM], dtype=torch.float32)

    # Process in chunks of 16 experts on GPU (fast & low memory)
    chunk = 16
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        w = w_bf16[e0:e1].to(dev, dtype=torch.float32)  # [ec, R, C]
        ec = e1 - e0
        amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-12)  # [ec]
        out_amax[e0:e1] = amax.cpu()
        expert_factor = amax / OUTER_SCALE_DENOM  # [ec]

        # Normalized to global outer scale: w_norm in [-2688, 2688]
        w_blk = (w / expert_factor[:, None, None]).view(ec, R, C // 16, 16)
        blk_max = w_blk.abs().amax(dim=-1).clamp(min=1e-12)  # [ec, R, C//16]

        # Candidate 1: standard max=6.0 mapping (block_scale = blk_max / 6.0)
        sc6 = (blk_max / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        sc6_f = sc6.float().clamp(min=1e-12)
        q6_abs = (w_blk.abs() / sc6_f[..., None]).clamp(max=6.0)
        idx6 = torch.bucketize(q6_abs, mids)  # 0..7
        rec6 = lut_pos[idx6] * sc6_f[..., None]
        mae6 = (w_blk.abs() - rec6).abs().mean(dim=-1)

        # Candidate 2: fouroversix max=4.0 mapping (block_scale = blk_max / 4.0)
        sc4 = (blk_max / 4.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        sc4_f = sc4.float().clamp(min=1e-12)
        q4_abs = (w_blk.abs() / sc4_f[..., None]).clamp(max=6.0)
        idx4 = torch.bucketize(q4_abs, mids)
        rec4 = lut_pos[idx4] * sc4_f[..., None]
        mae4 = (w_blk.abs() - rec4).abs().mean(dim=-1)

        use4 = mae4 < mae6
        best_sc = torch.where(use4, sc4, sc6)
        best_idx = torch.where(use4[..., None], idx4, idx6)

        sign_bit = (w_blk < 0).to(torch.uint8) << 3
        nibbles = (best_idx.to(torch.uint8) | sign_bit).view(ec, R, C // 2, 2)
        packed = nibbles[..., 0] | (nibbles[..., 1] << 4)

        out_u8[e0:e1] = packed.cpu()
        out_sc[e0:e1] = best_sc.cpu()

    return out_u8, out_sc, out_amax, denom


@torch.no_grad()
def quantize_mxfp8(w_bf16: torch.Tensor, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, R, C] expert weight tensor to exact Inkling-2-Mini MXFP8 format (block=32, ue8m0)."""
    E, R, C = w_bf16.shape
    assert C % 32 == 0
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    out_fp8 = torch.empty((E, R, C), dtype=torch.float8_e4m3fn, device="cpu")
    out_sc = torch.empty((E, R, C // 32), dtype=torch.uint8, device="cpu")

    chunk = 16
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        w = w_bf16[e0:e1].to(dev, dtype=torch.float32)
        ec = e1 - e0
        w_blk = w.view(ec, R, C // 32, 32)
        blk_max = w_blk.abs().amax(dim=-1).clamp(min=1e-30)
        # Choose ue8m0 exponent e such that blk_max / 2^(e-127) <= 448.0 -> e = ceil(log2(blk_max / 448)) + 127
        exp_i = torch.ceil(torch.log2(blk_max / 448.0)).to(torch.int32) + 127
        exp_i = exp_i.clamp(1, 254)
        scale_f = torch.exp2((exp_i - 127).float())
        q = (w_blk / scale_f[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out_fp8[e0:e1] = q.view(ec, R, C).cpu()
        out_sc[e0:e1] = exp_i.to(torch.uint8).cpu()

    return out_fp8, out_sc


def deinterleave_dim1(t: torch.Tensor) -> torch.Tensor:
    """Inverse of transformers' Interleave(dim=1): maps HF gate_up_proj back to Inkling w13_weight."""
    E, R, C = t.shape
    return t.reshape(E, 2, R // 2, C).transpose(1, 2).reshape(E, R, C).contiguous()


def build_reverse_hf_to_orig_state_dict(model, template_dir: Path, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Convert trained BF16 Inkling2LoopForConditionalGeneration back to exact
    original Inkling-2-Mini safetensors keys (with NVFP4/MXFP8 experts).
    """
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping

    # Read exact target keys and quant groups from template checkpoint
    qcfg = json.load(open(template_dir / "hf_quant_config.json"))
    nvfp4_keys = set()
    mxfp8_keys = set()
    fp32_keys = set()
    for g in qcfg["model"]["parameter_groups"]:
        if g["compute_dtype"] == "nvfp4":
            nvfp4_keys.update(g["tensors"])
        elif g["compute_dtype"] == "mxfp8":
            mxfp8_keys.update(g["tensors"])
        elif g["compute_dtype"] == "float32":
            fp32_keys.update(g["tensors"])

    # Use transformers' own reverse weight renamings for all non-expert keys by inspecting the template keys
    # Load template safetensors metadata only (zero RAM overhead)
    with safe_open(str(template_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        orig_keys = set(f.keys())

    # Apply inverse mapping manually for full transparency & 100% key verification!
    hf_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out_sd = {}

    # 1. Split message_input.query [12, 4, H] -> middle_cycle_cross_pass_queries [24, H] & kv_queries [24, H]
    mq = hf_sd.pop("model.language_model.message_input.query").float()
    out_sd["model.llm.middle_cycle_cross_pass_queries"] = mq[:, [0, 3]].flatten(0, 1).contiguous()
    out_sd["model.llm.middle_cycle_cross_pass_kv_queries"] = mq[:, 1:3].flatten(0, 1).contiguous()

    # 2. Experts (layers 0..23): deinterleave gate_up_proj and quantize to NVFP4 or MXFP8
    for l in range(24):
        w13 = deinterleave_dim1(hf_sd.pop(f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"))
        w2 = hf_sd.pop(f"model.language_model.layers.{l}.mlp.experts.down_proj")
        k13 = f"model.llm.layers.{l}.mlp.experts.w13_weight"
        k2 = f"model.llm.layers.{l}.mlp.experts.w2_weight"
        if k13 in nvfp4_keys:
            u8, sc, amax, den = quantize_nvfp4_fouroversix(w13, device=device)
            out_sd[k13] = u8
            out_sd[k13 + "_scale"] = sc
            out_sd[k13 + "_amax"] = amax
            out_sd[k13 + "_outer_scale_denominator"] = den
        else:
            fp8, sc = quantize_mxfp8(w13, device=device)
            out_sd[k13] = fp8
            out_sd[k13 + "_scale"] = sc
        if k2 in nvfp4_keys:
            u8, sc, amax, den = quantize_nvfp4_fouroversix(w2, device=device)
            out_sd[k2] = u8
            out_sd[k2 + "_scale"] = sc
            out_sd[k2 + "_amax"] = amax
            out_sd[k2 + "_outer_scale_denominator"] = den
        else:
            fp8, sc = quantize_mxfp8(w2, device=device)
            out_sd[k2] = fp8
            out_sd[k2 + "_scale"] = sc

    # 3. Map all remaining HF keys back to original Thinking Machines key names
    import re
    # Handle lm_head padding (unpadded_vocab_size=200058 -> vocab_size=201024)
    lm_w = hf_sd.pop("lm_head.weight").to(torch.bfloat16)
    with safe_open(str(template_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        unembed_shape = tuple(f.get_slice("model.llm.unembed.weight").get_shape())
    if lm_w.shape[0] < unembed_shape[0]:
        pad = torch.zeros((unembed_shape[0] - lm_w.shape[0], lm_w.shape[1]), dtype=torch.bfloat16)
        lm_w = torch.cat([lm_w, pad], dim=0)
    out_sd["model.llm.unembed.weight"] = lm_w.contiguous()

    # Handle offset=1 on layers.{l}.attention_input.query -> attn_res.attn_queries.{l-1} (l=1..23)
    for l in range(1, 24):
        k_in = f"model.language_model.layers.{l}.attention_input.query"
        if k_in in hf_sd:
            out_sd[f"model.llm.attn_res.attn_queries.{l - 1}"] = hf_sd.pop(k_in).to(torch.float32).contiguous()

    renames = [
        (r"^model\.language_model\.embed_tokens\.weight$", "model.llm.embed.weight"),
        (r"^model\.language_model\.embed_tokens\.embed_norm\.weight$", "model.llm.embed_norm.weight"),
        (r"^model\.language_model\.norm\.weight$", "model.llm.norm.weight"),
        (r"^model\.language_model\.final_input\.query$", "model.llm.attn_res.output_query"),
        (r"^model\.language_model\.layers\.(\d+)\.mlp_input\.query$", r"model.llm.attn_res.mlp_queries.\1"),
        (r"^model\.language_model\.layers\.(\d+)\.q_message_gate\.down_proj\.weight$", r"model.llm.layers.\1.controllers.attn.down_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.q_message_gate\.message_gate_proj\.weight$", r"model.llm.layers.\1.controllers.attn.gain_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.q_message_gate\.forget_gate_proj\.weight$", r"model.llm.layers.\1.controllers.attn.forget_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.k_message_gate\.down_proj\.weight$", r"model.llm.layers.\1.controllers.k.down_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.k_message_gate\.message_gate_proj\.weight$", r"model.llm.layers.\1.controllers.k.gain_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.k_message_gate\.forget_gate_proj\.weight$", r"model.llm.layers.\1.controllers.k.forget_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.v_message_gate\.down_proj\.weight$", r"model.llm.layers.\1.controllers.v.down_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.v_message_gate\.message_gate_proj\.weight$", r"model.llm.layers.\1.controllers.v.gain_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.v_message_gate\.forget_gate_proj\.weight$", r"model.llm.layers.\1.controllers.v.forget_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.mlp_message_gate\.down_proj\.weight$", r"model.llm.layers.\1.controllers.mlp.down_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.mlp_message_gate\.message_gate_proj\.weight$", r"model.llm.layers.\1.controllers.mlp.gain_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.mlp_message_gate\.forget_gate_proj\.weight$", r"model.llm.layers.\1.controllers.mlp.forget_weight"),
        (r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.e_score_correction_bias$", r"model.llm.layers.\1.mlp.gate.bias"),
        (r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.weight$", r"model.llm.layers.\1.mlp.gate.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.post_attention_layernorm\.weight$", r"model.llm.layers.\1.mlp_norm.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.input_layernorm\.weight$", r"model.llm.layers.\1.attn_norm.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.q_input_layernorm\.weight$", r"model.llm.layers.\1.q_input_norm.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.k_input_layernorm\.weight$", r"model.llm.layers.\1.k_input_norm.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.v_input_layernorm\.weight$", r"model.llm.layers.\1.v_input_norm.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.post_attention_convolution\.conv1d\.weight$", r"model.llm.layers.\1.attn_sconv.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.post_mlp_convolution\.conv1d\.weight$", r"model.llm.layers.\1.mlp_sconv.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.q_proj\.linear\.weight$", r"model.llm.layers.\1.attn.wq_du.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.q_proj\.norm\.scale$", r"model.llm.layers.\1.attn.q_l2_clip.scale"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.linear\.weight$", r"model.llm.layers.\1.attn.wk_dv.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.sconv\.conv1d\.weight$", r"model.llm.layers.\1.attn.k_sconv.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.sconv\.static_weight$", r"model.llm.layers.\1.attn.k_sconv.static_w"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.sconv\.weight_proj\.weight$", r"model.llm.layers.\1.attn.k_sconv.weight_proj"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.linear\.weight$", r"model.llm.layers.\1.attn.wv_dv.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.sconv\.conv1d\.weight$", r"model.llm.layers.\1.attn.v_sconv.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.sconv\.static_weight$", r"model.llm.layers.\1.attn.v_sconv.static_w"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.sconv\.weight_proj\.weight$", r"model.llm.layers.\1.attn.v_sconv.weight_proj"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.o_proj\.linear\.weight$", r"model.llm.layers.\1.attn.wo_ud.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.o_proj\.gate_proj\.weight$", r"model.llm.layers.\1.attn.gate_attn.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.sink_proj\.weight$", r"model.llm.layers.\1.attn.attn_sink_proj.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.relative_position_bias\.linear\.weight$", r"model.llm.layers.\1.attn.wr_du.weight"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.relative_position_bias\.norm\.scale$", r"model.llm.layers.\1.attn.rel_l2_clip.scale"),
        (r"^model\.language_model\.layers\.(\d+)\.self_attn\.relative_position_bias\.proj$", r"model.llm.layers.\1.attn.rel_logits_proj.proj"),
        # Vision backbone & projector
        (r"^model\.vision_tower\.embeddings\.class_embedding$", "model.visual.backbone.embeddings.class_embedding"),
        (r"^model\.vision_tower\.embeddings\.cls_position_embedding$", "model.visual.backbone.embeddings.cls_position_embedding"),
        (r"^model\.vision_tower\.embeddings\.patch_embedding\.weight$", "model.visual.backbone.embeddings.patch_embedding.weight"),
        (r"^model\.vision_tower\.embeddings\.position_embedding\.weight$", "model.visual.backbone.embeddings.position_embedding"),
        (r"^model\.vision_tower\.pre_layernorm\.weight$", "model.visual.backbone.ln_pre.weight"),
        (r"^model\.vision_tower\.pre_layernorm\.bias$", "model.visual.backbone.ln_pre.bias"),
        (r"^model\.vision_tower\.merger\.linear_1\.weight$", "model.visual.proj_in.weight"),
        (r"^model\.vision_tower\.merger\.linear_2\.weight$", "model.visual.proj_out.weight"),
        (r"^model\.vision_tower\.layers\.(\d+)\.layernorm_before\.(weight|bias)$", r"model.visual.backbone.layers.\1.ln_1.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.layernorm_after\.(weight|bias)$", r"model.visual.backbone.layers.\1.ln_2.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.lambda_1$", r"model.visual.backbone.layers.\1.ls_1.gamma"),
        (r"^model\.vision_tower\.layers\.(\d+)\.lambda_2$", r"model.visual.backbone.layers.\1.ls_2.gamma"),
        (r"^model\.vision_tower\.layers\.(\d+)\.mlp\.fc1\.(weight|bias)$", r"model.visual.backbone.layers.\1.mlp.c_fc.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.mlp\.fc2\.(weight|bias)$", r"model.visual.backbone.layers.\1.mlp.c_proj.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$", r"model.visual.backbone.layers.\1.self_attn.q_proj.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.self_attn\.k_proj\.(weight|bias)$", r"model.visual.backbone.layers.\1.self_attn.k_proj.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.self_attn\.v_proj\.(weight|bias)$", r"model.visual.backbone.layers.\1.self_attn.v_proj.\2"),
        (r"^model\.vision_tower\.layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)$", r"model.visual.backbone.layers.\1.self_attn.out_proj.\2"),
    ]
    compiled = [(re.compile(p), r) for p, r in renames]

    unmatched_hf = []
    for k, v in hf_sd.items():
        nk = None
        for rx, rep in compiled:
            if rx.match(k):
                nk = rx.sub(rep, k)
                break
        if nk is None:
            unmatched_hf.append(k)
            continue
        # Restore exact original shapes/dtypes (sconv weights are [H, 1, 4] in HF vs [H, 4] or [H, 1, 4] in orig; check template!)
        if nk in fp32_keys:
            v = v.to(torch.float32)
        else:
            v = v.to(torch.bfloat16)
        out_sd[nk] = v.contiguous()

    # Check exact shape parity against template safetensors
    with safe_open(str(template_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        for k in list(out_sd.keys()):
            if k in orig_keys:
                ref_shape = tuple(f.get_slice(k).get_shape())
                if tuple(out_sd[k].shape) != ref_shape:
                    if out_sd[k].numel() == math.prod(ref_shape):
                        out_sd[k] = out_sd[k].reshape(ref_shape).contiguous()
                    else:
                        raise RuntimeError(f"Shape mismatch on {k}: got {tuple(out_sd[k].shape)} vs template {ref_shape}")

    missing = orig_keys - set(out_sd.keys())
    extra = set(out_sd.keys()) - orig_keys
    if unmatched_hf or missing or extra:
        print(f"WARN unmatched_hf={unmatched_hf[:10]} (n={len(unmatched_hf)})")
        print(f"WARN missing={sorted(missing)[:10]} (n={len(missing)})")
        print(f"WARN extra={sorted(extra)[:10]} (n={len(extra)})")
        raise RuntimeError("Key parity check failed!")
    return out_sd


import math


def save_requantized_checkpoint(model, template_dir: Path, out_dir: Path, device: str = "cuda"):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sd = build_reverse_hf_to_orig_state_dict(model, template_dir, device=device)
    st_out = out_dir / "model-00001-of-00001.safetensors"
    save_file(sd, str(st_out), metadata={"format": "pt"})
    sz_gb = st_out.stat().st_size / 1e9
    # Copy config, tokenizer, processor, quant config from template_dir
    for fn in [
        "config.json", "generation_config.json", "hf_quant_config.json",
        "model.safetensors.index.json", "processor_config.json",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    ]:
        src = template_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)
    if (template_dir / "tiktoken").is_dir():
        shutil.copytree(template_dir / "tiktoken", out_dir / "tiktoken", dirs_exist_ok=True)
    print(f"Saved exact NVFP4/MXFP8 checkpoint to {out_dir} ({sz_gb:.2f} GB, {len(sd)} tensors) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="./models/Inkling-2-Mini", help="Trained BF16 (or original) checkpoint dir")
    p.add_argument("--template", default="./models/Inkling-2-Mini", help="Original NVFP4/MXFP8 template dir")
    p.add_argument("--out", default="./work/test_requant")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    src_p = Path(args.src)
    tmpl_p = Path(args.template)
    out_p = Path(args.out)
    proc = AutoProcessor.from_pretrained(str(tmpl_p))
    m_orig = Inkling2LoopForConditionalGeneration.from_pretrained(
        str(src_p), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager"
    ).eval()

    # Capture reference hidden state & logits before re-quant
    msgs = [{"role": "user", "content": [{"type": "text", "text": "What is the capital of France? Answer with A (Berlin), B (Paris), or C (Madrid)."}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        ref_out = m_orig.model(**inp, use_cache=False).last_hidden_state[0, -1].float().cpu()

    save_requantized_checkpoint(m_orig, tmpl_p, out_p, device="cuda:0")
    for extra_fn in ("readout.safetensors", "train_meta.json"):
        if (src_p / extra_fn).exists():
            shutil.copy2(src_p / extra_fn, out_p / extra_fn)
            print(f"Copied {extra_fn} -> {out_p / extra_fn}")

    if args.verify:
        del m_orig
        torch.cuda.empty_cache()
        m_req = Inkling2LoopForConditionalGeneration.from_pretrained(
            str(out_p), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager"
        ).eval()
        with torch.no_grad():
            new_out = m_req.model(**inp, use_cache=False).last_hidden_state[0, -1].float().cpu()
        cos = torch.nn.functional.cosine_similarity(ref_out.unsqueeze(0), new_out.unsqueeze(0)).item()
        max_err = (ref_out - new_out).abs().max().item()
        mean_err = (ref_out - new_out).abs().mean().item()
        print(f"ROUND-TRIP VERIFY (last_hidden): cos={cos:.6f}, max_abs_err={max_err:.5f}, mean_abs_err={mean_err:.5f}")
        assert cos > 0.999, f"Round-trip cosine too low: {cos}"
        print("NVFP4/MXFP8 RE-QUANTIZATION VERIFIED!")
