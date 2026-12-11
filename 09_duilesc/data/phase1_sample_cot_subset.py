#!/usr/bin/env python3
"""Build stratified high-leverage hard Text (12k) + hard Vision (8k) subsets for
pure Thinking Machines System-2 -> System-1 CoT Soft-Labeling (`phase1_cot_teacher.py`).
"""
import json
import random
from collections import defaultdict
from pathlib import Path

TEXT_TARGETS = {
    "m-a-p/SuperGPQA": 2600,
    "AI-MO/NuminaMath-1.5": 2200,
    "sata_multi_open": 1400,
    "retrieval_abstain_open": 1000,
    "nvidia/HelpSteer3:train": 1600,
    "google-research-datasets/go_emotions": 800,
    "google/civil_comments": 800,
    "coastalcph/lex_glue:case_hold": 800,
    "LOOMD-hover_v7": 400,
    "LOOMD-bfcl_v7": 400,
}

VISION_TARGETS = {
    "open_meme_v2": 2800,
    "open_chart_infographic_v2": 1800,
    "mindcube": 1000,
    "coco_count": 800,
    "chartnet": 600,
    "chartnet_mmmu": 500,
    "aokvqa_rw": 500,
}


def sample_subset(manifest: Path, targets: dict[str, int], out_path: Path, seed: int = 2026):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    with open(manifest, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            src = str(r.get("source") or "")
            if src in targets:
                # Filter very long texts for fast 4-sample batched CoT
                st = r.get("state", "")
                if isinstance(st, str) and len(st) > 6000:
                    continue
                if 2 <= len(r.get("options") or []) <= 16:
                    buckets[src].append(r)
    picked = []
    for src, cap in targets.items():
        pool = buckets[src]
        rng.shuffle(pool)
        take = pool[:cap]
        picked.extend(take)
        print(f"  {src:42s}: picked {len(take):5,} / {len(pool):6,}", flush=True)
    rng.shuffle(picked)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fo:
        for r in picked:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(picked):,} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    data = Path("./data/final")
    sample_subset(data / "train_text.jsonl", TEXT_TARGETS, data / "cot_subset_text.jsonl", seed=2026)
    sample_subset(data / "train_vision.jsonl", VISION_TARGETS, data / "cot_subset_vision.jsonl", seed=2027)
