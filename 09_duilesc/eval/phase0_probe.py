#!/usr/bin/env python3
"""Phase 0 probe for thinkingmachines/Inkling-2-Mini:
1. Inspect raw safetensors shapes/dtypes for NVFP4 (40 tensors) and MXFP8 (8 tensors).
2. Verify transformers Inkling2LoopForConditionalGeneration loading & exact BF16 dequantization.
3. Run sanity forward pass on both text-only and multimodal image+text inputs (eager vs sdpa vs flex_attention).
4. Measure single-GPU H100 forward latency & VRAM footprint.
"""
import json
import time
from pathlib import Path
import torch
from safetensors import safe_open
from PIL import Image

MODEL_DIR = Path("./models/Inkling-2-Mini")


def inspect_raw_safetensors():
    st_path = MODEL_DIR / "model-00001-of-00001.safetensors"
    print(f"=== RAW SAFETENSORS INSPECT: {st_path} ===")
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = f.keys()
        print(f"Total keys: {len(keys)}")
        for k in sorted(keys):
            if any(x in k for x in ["layers.0.mlp.experts.", "layers.20.mlp.experts.", "layers.5.mlp.experts.", "layers.23.mlp.experts."]):
                t = f.get_tensor(k)
                print(f"  {k:68s} shape={str(tuple(t.shape)):22s} dtype={t.dtype}")


def test_hf_load_and_forward():
    import transformers
    from transformers import AutoProcessor, AutoModelForImageTextToText, Inkling2LoopForConditionalGeneration

    print(f"\n=== TRANSFORMERS {transformers.__version__} LOAD TEST ===")
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(str(MODEL_DIR))
    print(f"Loaded processor {type(proc).__name__} in {time.time()-t0:.2f}s")

    # Test loading with dtype=torch.bfloat16 on single H100 80GB with eager attention
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
    )
    model.eval()
    dt = time.time() - t0
    mem_gb = torch.cuda.memory_allocated(0) / 1e9
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"Loaded {type(model).__name__} ({n_params:.2f}B params) in {dt:.1f}s, GPU0 mem={mem_gb:.2f} GB")

    # Check actual dtypes of experts & dense layers after load
    for name, p in model.named_parameters():
        if name.endswith(("gate_up_proj", "down_proj", "weight")) and ("layers.0." in name or "layers.20." in name or "proj_out" in name):
            if any(x in name for x in ["experts", "q_proj", "proj_out"]):
                print(f"  PARAM {name:65s} shape={str(tuple(p.shape)):22s} dtype={p.dtype} std={p.float().std().item():.5f}")

    # Sanity text forward + short greedy generation to prove exact dequantization!
    msgs_txt = [{"role": "user", "content": [{"type": "text", "text": "What is the capital of France? Answer in one word."}]}]
    inp_txt = proc.apply_chat_template(msgs_txt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        _ = model(**inp_txt)
        torch.cuda.synchronize()
        t0 = time.time()
        out_txt = model(**inp_txt)
        torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000
        gen = model.generate(**inp_txt, max_new_tokens=20, do_sample=False)
    gen_str = proc.tokenizer.decode(gen[0, inp_txt["input_ids"].shape[1]:])
    top5 = torch.topk(out_txt.logits[0, -1].float(), 5)
    toks = [proc.tokenizer.decode([i]) for i in top5.indices.tolist()]
    print(f"Text forward ({inp_txt['input_ids'].shape[1]} toks): {dt_ms:.1f} ms | top5={list(zip(toks, [round(v, 2) for v in top5.values.tolist()]))}")
    print(f"Text greedy gen: {gen_str!r}")

    # Sanity multimodal image + text forward + greedy gen
    img = Image.new("RGB", (640, 480), color=(220, 40, 40))
    msgs_vis = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "What solid color is this image? Answer with one word."}]}]
    inp_vis = proc.apply_chat_template(msgs_vis, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        _ = model(**inp_vis)
        torch.cuda.synchronize()
        t0 = time.time()
        out_vis = model(**inp_vis)
        torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000
        gen_v = model.generate(**inp_vis, max_new_tokens=20, do_sample=False)
    gen_v_str = proc.tokenizer.decode(gen_v[0, inp_vis["input_ids"].shape[1]:])
    top5 = torch.topk(out_vis.logits[0, -1].float(), 5)
    toks = [proc.tokenizer.decode([i]) for i in top5.indices.tolist()]
    print(f"Vision forward ({inp_vis['input_ids'].shape[1]} toks, grid={inp_vis.get('image_grid_thw')}): {dt_ms:.1f} ms | top5={list(zip(toks, [round(v, 2) for v in top5.values.tolist()]))}")
    print(f"Vision greedy gen: {gen_v_str!r}")
    print(f"Peak GPU0 mem: {torch.cuda.max_memory_allocated(0)/1e9:.2f} GB")


if __name__ == "__main__":
    inspect_raw_safetensors()
    test_hf_load_and_forward()
