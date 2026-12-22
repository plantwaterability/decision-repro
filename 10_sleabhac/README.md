# sleabhac

Training, data-building, calibration, evaluation, and serving code for **sleabhac** ([plantwaterer/sleabhac](https://huggingface.co/plantwaterer/sleabhac)), a unified Text + Vision Decision Index model fine-tuned from `Qwen/Qwen3.8-27B` (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`).

## Results (Decision Index 0.3 Public Suites & Push 30 Full)

- **Vision 0.3:** **82.23** (`12,210 / 12,210`, `complete: true`, `full_ok: true`, Winoground zero-shot `93.38%` acc / `86.75%` skill). Decision Index Vision Full (Push 30): **77.08** (`#2`, Public `82.39`, Private `71.77`). Single-GPU RTX PRO 6000 Blackwell latency (`--workers 1`, live ONNX-GPU PP-OCRv5): median `455.8 ms`, mean `504.0 ms`, p80 `768.4 ms`.
- **Text 0.3:** **71.97** (`raw_index 78.61`, `140,620` requests run, `140,178` scored, `complete: true`). Decision Index Text Full (Push 30): **71.10** (Public `71.97`, Same Skills `66.63`, New Domains `61.20`). Single-GPU RTX PRO 6000 Blackwell sequential latency (`n=1,000`, `gate_text_entropy=0.25`, `use_prefix_cache=1`): median `121.5 ms`, mean `266.8 ms`, p80 `337.1 ms`, p95 `636.0 ms`.

## Companion Dataset

- **Open scrubbed text corpus, newly generated synthetic/exact pools, provenance manifests, and Dec 14 decontamination audit (CC BY-SA 4.0):** [plantwaterer/sleabhac-data](https://huggingface.co/datasets/plantwaterer/sleabhac-data)

## Repository Layout

- `serving/` - standalone zero-option Decision Index engine (`sleabhac_engine.py`, `q38_engine.py`, `q38_layout.py`, `q38_loop.py`, `q38_ocr.py`), locked environment (`pyproject.toml`, `uv.lock`, `install.sh`), and GPU verification (`selfcheck.py`).
- `training/` - FSDP2 ZeRO-2 BF16+Kahan trainer (`q38_train.py`, `q38_fsdp2.py`, `q38_losses.py`) and 3-seed uniform FP32 averaging + WiSE-FT + temperature calibration script (`q38_merge_and_calib.py`).
- `data/` - Complete V3-V6 corpus builder chain (`q38_build_data_v3.py`, `q38_build_data_v4.py`, `q38_build_data_v5.py`, `q38_build_data_v6.py`), exact programmatic generators (`q38_gen_exact_v4.py`, `q38_gen_exact_v5.py`, `q38_gen_exact_v6.py`), synthetic multi-question builders (`q38_gen_synth_q38_v5.py`, `q38_gen_synth_q38_v6.py`), rank-group builder (`q38_build_rank_groups.py`), multi-GPU ONNX OCR cache builder (`q38_run_ocr_cache.py`), and the hardened post-release decontamination builder (`q38_build_data_v8.py`).
- `eval/` - held-out blind proxy evaluator (`q38_eval_gates.py`), sharded Text 0.3 runner (`q38_text03_sharded.py`), hardened NFKC/shingle/pHash decontamination & audit tool (`scrub_and_audit_di_v2.py`), and engine/prefix-cache parity suites (`q38_test_engine_parity.py`, `q38_test_prefix_cache.py`).

## Serving Quickstart

```bash
uvx --from huggingface_hub hf download plantwaterer/sleabhac --local-dir sleabhac
cd sleabhac
bash install.sh

# Text 0.3 / 0.4
uv run --frozen python -m decision_index run --engine sleabhac_engine:Engine --compact --out runs/sleabhac-text

# Vision 0.3
uv run --frozen python -m decision_index vision pipeline --dir ../work/vision --engine sleabhac_engine:Engine --workers 1 --compact --out runs/sleabhac-vision
```

## Licence

Apache-2.0 (`LICENSE` and `NOTICE` included). See `NOTICE` and the [model card](https://huggingface.co/plantwaterer/sleabhac) for upstream dataset attributions and non-commercial vision subset disclosures.
