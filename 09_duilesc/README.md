# duilesc: Unified Text + Vision Decision Index Recipe (`Inkling-2-Mini`)

Complete open-source data preparation, base-model self-distillation, FSDP2 full-BF16 training, uniform FP32 self-seed averaging, held-out calibration, packaging, and unified single-pass serving code for **`duilesc`**, a single merge-free multimodal decision model trained from `thinkingmachines/Inkling-2-Mini` (`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, Apache-2.0) for both the Decision Index Text 0.3 and Vision 0.3 boards.

- **Model repository (Apache-2.0):** `https://huggingface.co/plantwaterer/duilesc`
- **Training data and diagnostic proxy suites (CC BY-SA 4.0):** `https://huggingface.co/plantwaterer/duilesc-data`

## Core Properties

- **Single unified checkpoint for Text and Vision:** 26.39B total / 5.4B active parameters, 24 physical layers with `loop_num_passes=3` (48 effective layers), 128 MoE experts (top-8), and native 23-layer Vision Tower (`patch_size=20`, up to `1,638,400` pixels). Zero external OCR models.
- **Merge-free lineage:** Uniform FP32 weight average of three independent full-BF16 training runs from `thinkingmachines/Inkling-2-Mini` using the identical recipe and different random seeds (`501`, `502`, `503`), each trained for `3,000` optimizer steps (`global_bs=128`, `1,152,000` combined example-passes across the three runs). Zero external merges and zero third-party Decision Index models used as weights or teachers.
- **Base-model self-distillation only:** Soft targets (`45,915` text rows) come exclusively from `thinkingmachines/Inkling-2-Mini` itself (System-2 CoT self-distillation and unbiased multi-permutation self-distillation). Vision training rows (`284,410`) use gold labels only.
- **Open redistributable training corpus:** `894,500` text train rows (`8,263` held-out calibration rows; `304` sources across `245` families) and `284,410` vision train rows (`3,022` held-out calibration rows; `32` sources across `13` families) under permissive or share-alike licenses only (Apache-2.0, MIT, BSD, CC0, CC BY, CC BY-SA, ODC-By, CDLA-Permissive, OpenMDW). All non-commercial (`NC`), GPL/AGPL, research-only, Winoground, and Hateful Memes sources were excluded (`30,523` licence-blocked rows dropped), and exact + 8-gram shingle overlaps against the public Decision Index 0.3 evaluation suites were removed (`123` exact and `1,379` shingle overlaps dropped). Public training splits of permissive benchmarks (such as ContractNLI, ESCI, HoVer, iSarcasmEval, New Yorker, When2Call, GSM8K, CORD, and Multimodal-Mind2Web) and procedural/synthetic skill generators are included and recorded verbatim in `train_text_v3_ml.provenance.json` and `train_vision_v3.provenance.json`.
- **Readout and calibration:** 255-way FP32 linear readout initialized from `lm_head / 2.5` over boundary-stable single-token answer codes (`(A)..(HM)`), trained with random option permutation, option-permutation KL consistency loss (`perm_kl_weight=0.15`, `perm_kl_prob=0.20`), and `l2_anchor=1.5e-4` weight anchoring to the base weights. Scalar temperature calibration (`T = 1.0450`, fitted on `11,285` held-out text + vision calibration rows; overall held-out ECE `0.0089`: `0.0129` text, `0.0119` vision) is folded directly into `readout.safetensors`.
- **Lossless BF16 serving:** Shipped as standard sharded BF16 safetensors (`52.85 GB`) because `transformers` dequantizes quantized Inkling-2-Mini experts back to BF16 in VRAM at load time regardless of storage format.

## Official Decision Index 0.3 Public Runs

| Board | Score | Coverage | Sequential 1x RTX PRO 6000 Latency |
| :--- | :--- | :--- | :--- |
| **Text 0.3** | **58.77** (`balanced_raw` 68.99, `breadth_skill` 57.37) | 140,620 / 140,620 (`140,178` scored, `0` errors) | mean **390.1 ms**, p50 **266.3 ms**, p95 **738.9 ms** (`n=1,000` sequential sample) |
| **Vision 0.3** | **71.33** (10-bench excl. Winoground: 70.40; Winoground: 79.50) | 12,210 / 12,210 (`complete: true`, `0` errors) | mean **361.4 ms**, p50 **305.1 ms**, p95 **631.1 ms** (full `12,210`-row `--workers 1` run) |

## Repository Layout

- `serving/`
  - `braid_inkling_engine.py`: Self-contained `decision_index` `Engine` supporting Text (`choice`, `noul`, `score`, up to 255 options) and Vision (native ViT, zero OCR, up to `1,638,400` pixels) with tiled O(N)-memory relative-position-bias attention, CUDA `grouped_mm` MoE, Shared-Prefix KV+Conv `DynamicCache` branching (`lcp >= 1024`), and SHA-256 verification.
  - `pyproject.toml`, `uv.lock`: Pinned Python 3.12 / CUDA 13.0 Linux x86_64 environment (`uv sync --frozen`).
  - `test_engine_parity.py`: Single-GPU parity, `K=40` option-key, Vision, and Shared-Prefix verification tests.
- `training/`
  - `save_bf16_base.py`: Exact dequantization of `thinkingmachines/Inkling-2-Mini` NVFP4/MXFP8 to sharded BF16 for training.
  - `inkling2_fast.py`: O(N)-memory tiled relative-position-bias attention and `grouped_mm` MoE patches for training and evaluation.
  - `phase2_unified_model.py`: `bidir_codes` prompt formatting, 255-way `DecisionReadoutHead`, soft/hard/multi-label decision loss, and permutation consistency loss.
  - `phase2_train_fsdp2.py`: 8-GPU FSDP2 full-BF16 multimodal trainer (`lr_llm=7e-6`, `lr_vit=2.5e-6`, `vit_unfreeze_last=8`, `lr_head=4e-4`, `l2_anchor=1.5e-4`, `perm_kl_weight=0.15`, `perm_kl_prob=0.20`, `vision_ratio=0.25`, `grad_accum=16`, `max_tokens=3072`).
  - `phase3_average_and_calibrate.py`: Shard-by-shard FP32 uniform self-seed averaging and held-out temperature calibration.
  - `requant_inkling2.py`: Optional exact inverse NVFP4/MXFP8 re-quantizer utility.
  - `phase4_export_and_audit.py`: Release packager, SHA-256 manifest builder, `NOTICE` generator, and leak/integrity auditor.
  - `phase4_text03_sharded.py`: 8-way round-robin sharding and canonical merge/validation utility for official Decision Index Text 0.3 runs.
- `data/`
  - Base and V1/V2 open data builders (`phase1_build_clean_base.py`, `phase1_new_generators.py`, `phase1_sand_fetchers.py`, `phase1_vision_builders.py`, `fix_open_meme_v3.py`, `phase1_dedup_and_mix.py`, `phase1_extras_and_mix.py`, `phase1_build_ood_proxies.py`, `phase1_cot_teacher.py`, `phase1_sample_cot_subset.py`, `phase1_self_distill_fast.py`).
  - V3 + 14-language expansion builders (`v3_build_data.py`, `v3_build_meme_v4.py`, `v3_build_multilingual.py`, `v3_cot_self_distill.py`, `v3_assemble_mix.py`).
- `eval/`
  - `phase0_probe.py`, `phase0_baseline.py`, `phase2_eval_proxies.py`.

## Reproduction Summary

```bash
# 1. Dequantize base model to BF16
python training/save_bf16_base.py --src ./models/Inkling-2-Mini --dst ./models/Inkling-2-Mini-BF16

# 2. Download open training manifests and image archives from plantwaterer/duilesc-data
#    and train 3 independent BF16 self-seeds (8x H200 / H100)
for SEED in 501 502 503; do
  torchrun --nproc_per_node=8 training/phase2_train_fsdp2.py \
    --model ./models/Inkling-2-Mini-BF16 \
    --base-processor ./models/Inkling-2-Mini \
    --text-manifest ./data_v3/final/train_text_v3_ml.jsonl \
    --vision-manifest ./data_v3/final/train_vision_v3.jsonl \
    --vis-img-roots ./data/vis_imgs ./data/vis_imgs/ug1 \
    --out-dir ./runs/seed_${SEED} \
    --prompt-style bidir_codes --init-from-lm-head --init-temp 2.5 --balance-head-norms \
    --seed ${SEED} --steps 3000 --grad-accum 16 --vision-ratio 0.25 \
    --lr-llm 7e-6 --lr-vit 2.5e-6 --vit-unfreeze-last 8 --lr-head 4e-4 \
    --l2-anchor 1.5e-4 --perm-kl-weight 0.15 --perm-kl-prob 0.20 \
    --max-tokens 3072 --save-every 750
done

# 3. Uniform FP32 self-seed average + held-out temperature calibration (T = 1.0450)
python training/phase3_average_and_calibrate.py average \
  --seed-dirs ./runs/seed_501/step_003000 ./runs/seed_502/step_003000 ./runs/seed_503/step_003000 \
  --base-model ./models/Inkling-2-Mini --out-dir ./runs/avg_bf16
```

## License

All code in this repository is licensed under Apache-2.0 (`LICENSE`). Upstream datasets retain their respective open licenses as recorded in `NOTICE` and the provenance manifests in `plantwaterer/duilesc-data`.
