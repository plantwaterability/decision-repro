#!/usr/bin/env python3
"""De-quantize thinkingmachines/Inkling-2-Mini ONCE on GPU 0 (~7s) and save a clean
pure-BF16 sharded checkpoint on local NVMe so 8-rank FSDP2 launches load in ~6s
instead of doing 8 concurrent CPU NVFP4 dequantizations!
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from transformers import Inkling2LoopForConditionalGeneration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./models/Inkling-2-Mini")
    ap.add_argument("--dst", default="./models/Inkling-2-Mini-BF16")
    args = ap.parse_args()
    t0 = time.time()
    print(f"[BF16-BASE] Loading {args.src} onto cuda:0 in bfloat16...", flush=True)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.src, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager"
    )
    print(f"[BF16-BASE] Loaded on GPU in {time.time()-t0:.1f}s. Moving to CPU RAM & saving pure BF16 shards -> {args.dst}", flush=True)
    model = model.to("cpu")
    torch.cuda.empty_cache()
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    # Remove modelopt quantization_config so future loads skip quant checks
    if hasattr(model.config, "quantization_config"):
        delattr(model.config, "quantization_config")
    model.save_pretrained(str(dst), safe_serialization=True, max_shard_size="5GB")
    for fn in os.listdir(args.src):
        if fn.endswith((".safetensors", ".index.json", "config.json")):
            continue
        p = Path(args.src) / fn
        if p.is_file() and not (dst / fn).exists():
            shutil.copy2(p, dst / fn)
    cfg = json.loads((dst / "config.json").read_text())
    cfg.pop("quantization_config", None)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[BF16-BASE] Saved cleanly in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
