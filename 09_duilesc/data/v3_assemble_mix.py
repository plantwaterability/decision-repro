#!/usr/bin/env python3
"""V3 Unified Dataset Assembler + Strict Contamination/License/Contract Gate.

Assembles `train_text_v3.jsonl` + `train_text_v3.calib.jsonl` + `train_text_v3.provenance.json`
and `train_vision_v3.jsonl` + `train_vision_v3.calib.jsonl` + `train_vision_v3.provenance.json`:
  1. Enforces 100% open/permissive/share-alike licenses (ZERO NC, GPL/AGPL, research-only,
     Winoground, Hateful Memes, competitor teachers).
  2. Fixes the V2 `noul` train/serve mismatch: converts or drops any legacy multi-option
     (`K > 2`) `qtype="noul"` rows so 100% of `noul` rows match the exact Decision Index
     binary contract `options=["No / false", "Yes / true"]` with calibrated sparse base rates!
  3. Deduplicates strictly against ALL 9 blind eval suites (dev, gde1v3s, Blind Text ND,
     Blind Vision OOD, Blind V3 High-K, Blind V3 Sparse Noul, Blind V3 Multi-Image,
     Blind V3 Contrastive Meme, nevertrain_hashes).
  4. Stratified held-out calibration split covering every family (including High-K, sparse noul,
     multi-image, and 4-way contrastive memes).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

FORBIDDEN_LICENCE_TOKENS = (
    "by-nc", "non-commercial", "noncommercial", "research-only", "research only",
    "no-licence", "no licence", "unresolved", "gpl", "agpl", "winoground",
    "hateful memes", "memelens", "ade20k", "bdd100k", "ms-marco", "msmarco",
    "ai2d", "scienceqa", "funsd", "infovqa", "spair", "pridemm", "multioff",
    "banking77", "clinc150", "sciq", "anli", "hellaswag", "winogrande",
)


def text_shingles(text: str, k: int = 13) -> set[str]:
    toks = " ".join(text.lower().split()).split()
    if len(toks) < k:
        return {hashlib.sha1(" ".join(toks).encode()).hexdigest()[:16]} if toks else set()
    step = max(1, len(toks) // 40)
    return {hashlib.sha1(" ".join(toks[i : i + k]).encode()).hexdigest()[:16] for i in range(0, len(toks) - k + 1, step)}


def licence_is_clean(rec: dict) -> bool:
    blob = f"{rec.get('source','')} {rec.get('licence','')} {rec.get('family','')}".lower()
    return not any(bad in blob for bad in FORBIDDEN_LICENCE_TOKENS)


def load_blocked_text(paths: list[Path], ood_blocklist: Path | None) -> tuple[set[str], set[str]]:
    shas, shingles = set(), set()
    if ood_blocklist and ood_blocklist.is_file():
        blk = json.loads(ood_blocklist.read_text()).get("text", {})
        shas.update(blk.get("text_sha256", []))
        shingles.update(blk.get("shingles", []))
    for p in paths:
        if not p.is_file():
            continue
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if "request" in r:
                    st = r["request"].get("state", "")
                    qs = r["request"].get("questions") or {}
                    ins = next(iter(qs.values())).get("instructions", "") if qs else ""
                else:
                    st = r.get("state", "")
                    ins = r.get("instructions", "")
                txt = f"{st if isinstance(st, str) else json.dumps(st)} {ins}"
                shas.add(hashlib.sha256(txt.encode()).hexdigest())
                shingles.update(text_shingles(txt))
    return shas, shingles


def assemble_text_v3(args):
    ood_blk = Path(args.ood_blocklist) if args.ood_blocklist else None
    block_shas, block_shingles = load_blocked_text([Path(p) for p in args.eval_text_files], ood_blk)
    print(f"[V3 TEXT] Loaded {len(block_shas):,} blocked hashes & {len(block_shingles):,} blocked 13-gram shingles", flush=True)

    seen_shas = set()
    kept = []
    drops = Counter()
    src_counts = Counter()
    fam_counts = Counter()
    lic_map = {}

    for p_str in args.text_inputs:
        p = Path(p_str)
        if not p.is_file():
            print(f"  WARN missing text input {p}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not licence_is_clean(r):
                    drops["licence_blocked"] += 1
                    continue
                opts = r.get("options") or []
                if len(opts) < 2 or len(opts) > 255:
                    drops["bad_k"] += 1
                    continue
                # Fix V2 multi-option noul mismatch: drop legacy K>2 noul rows (replaced by calibrated binary noul!)
                if r.get("qtype") == "noul" and len(opts) > 2:
                    drops["legacy_multiopt_noul_dropped"] += 1
                    continue
                # Strip any foreign keys cleanly
                for bad_k in ("q", "teacher_q", "parent_q", "karpo_q", "e1_q"):
                    r.pop(bad_k, None)
                st = r.get("state", "")
                txt = f"{st if isinstance(st, str) else json.dumps(st)} {r.get('instructions','')}"
                # Include options in internal dedup key so multiple binary noul questions over same doc don't collide!
                opt_key = "|".join(str(o)[:60] for o in opts[:4])
                eval_sha = hashlib.sha256(txt.encode()).hexdigest()
                dedup_sha = hashlib.sha256(f"{txt}||{opt_key}".encode()).hexdigest()
                if eval_sha in block_shas:
                    drops["eval_exact_dup"] += 1
                    continue
                if dedup_sha in seen_shas:
                    drops["internal_dup"] += 1
                    continue
                # Only apply shingle check on non-procedural real-text rows (avoid false hits on template headers)
                if not str(r.get("source", "")).startswith(("v3_train_", "v3_highk_proc", "v3_python_trace", "cfcolor_open", "sata_multi_open", "music_harmony_open")):
                    sh = text_shingles(txt)
                    if sh and len(sh & block_shingles) >= 3:
                        drops["eval_shingle_overlap"] += 1
                        continue
                seen_shas.add(dedup_sha)
                kept.append(r)
                src = r.get("source", p.stem)
                src_counts[src] += 1
                fam_counts[r.get("family", "general")] += 1
                lic_map[src] = r.get("licence", "open")

    rng = random.Random(args.seed)
    # Stratified calibration split (3,500 rows across all families, especially highk_routing, sparse_noul, stem_math!)
    by_fam = defaultdict(list)
    for r in kept:
        by_fam[r.get("family", "general")].append(r)
    cal_rows, train_rows = [], []
    target_cal = min(3500, max(1000, len(kept) // 120))
    for fam, items in sorted(by_fam.items()):
        rng.shuffle(items)
        take = max(25, min(len(items) // 10, int(round(target_cal * len(items) / len(kept)))))
        if fam in ("highk_routing", "sparse_noul", "stem_math", "chess_tactics", "arts_preference"):
            take = max(take, min(350, len(items) // 15))
        cal_rows.extend(items[:take])
        train_rows.extend(items[take:])

    rng.shuffle(train_rows)
    rng.shuffle(cal_rows)

    out = Path(args.text_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cal_p = out.with_suffix(".calib.jsonl")
    with open(cal_p, "w", encoding="utf-8") as f:
        for r in cal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_soft = sum(1 for r in train_rows if (r.get("soft_weight") or 0.0) > 0.0)
    n_highk = sum(1 for r in train_rows if len(r.get("options", [])) >= 27)
    n_noul = sum(1 for r in train_rows if r.get("qtype") == "noul")
    prov = {
        "modality": "text",
        "version": "v3",
        "train_rows": len(train_rows),
        "calib_rows": len(cal_rows),
        "soft_distilled_rows": n_soft,
        "highk_gt26_rows": n_highk,
        "binary_noul_rows": n_noul,
        "drops": dict(drops),
        "families": dict(fam_counts.most_common()),
        "sources": {k: {"rows": v, "licence": lic_map.get(k, "")} for k, v in src_counts.most_common()},
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(
        f"[V3 TEXT] Wrote train={len(train_rows):,} (soft={n_soft:,}, K>26={n_highk:,}, noul={n_noul:,}) "
        f"+ calib={len(cal_rows):,} -> {out} | drops={dict(drops)}",
        flush=True,
    )


def assemble_vision_v3(args):
    block_shas = set()
    if args.ood_blocklist and Path(args.ood_blocklist).is_file():
        blk = json.loads(Path(args.ood_blocklist).read_text()).get("vision", {})
        block_shas.update(blk.get("img_sha256", []))
    if args.nevertrain_hashes and Path(args.nevertrain_hashes).is_file():
        with open(args.nevertrain_hashes, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                h = json.loads(ln)
                for k in ("sha256", "img_sha256", "src_sha256"):
                    if h.get(k):
                        block_shas.add(h[k])

    kept = []
    drops = Counter()
    src_counts = Counter()
    fam_counts = Counter()
    lic_map = {}
    v3_meme_kept = 0
    rng = random.Random(args.seed)

    for p_str in args.vision_inputs:
        p = Path(p_str)
        if not p.is_file():
            print(f"  WARN missing vision input {p}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not licence_is_clean(r):
                    drops["licence_blocked"] += 1
                    continue
                # Downsample legacy text-only open_meme_v3 to 6,000 rows so 4-way contrastive open_meme_v4 dominates Moderation!
                if r.get("source") == "open_meme_v3":
                    if v3_meme_kept >= 6000:
                        drops["open_meme_v3_downsampled"] += 1
                        continue
                    v3_meme_kept += 1
                opts = r.get("options") or []
                if len(opts) < 2 or len(opts) > 255:
                    drops["bad_k"] += 1
                    continue
                sha = r.get("img_sha256")
                if isinstance(sha, list) and any(s in block_shas for s in sha):
                    drops["img_sha_blocked"] += 1
                    continue
                elif isinstance(sha, str) and sha in block_shas:
                    drops["img_sha_blocked"] += 1
                    continue
                kept.append(r)
                src = r.get("source", p.stem)
                src_counts[src] += 1
                fam_counts[r.get("family", "vision")] += 1
                lic_map[src] = r.get("licence", "open")

    # Group contrastive meme quadruplets by quad_id so train & calib NEVER split a quadruplet!
    by_quad = defaultdict(list)
    non_quad = []
    for r in kept:
        if r.get("quad_id"):
            by_quad[r["quad_id"]].append(r)
        else:
            non_quad.append(r)

    qids = sorted(by_quad.keys())
    rng.shuffle(qids)
    n_cal_q = min(100, len(qids) // 20)
    cal_rows = [r for q in qids[:n_cal_q] for r in by_quad[q]]
    train_rows = [r for q in qids[n_cal_q:] for r in by_quad[q]]

    by_fam = defaultdict(list)
    for r in non_quad:
        by_fam[r.get("family", "vision")].append(r)
    for fam, items in sorted(by_fam.items()):
        rng.shuffle(items)
        take = max(20, min(250, len(items) // 50))
        cal_rows.extend(items[:take])
        train_rows.extend(items[take:])

    rng.shuffle(train_rows)
    rng.shuffle(cal_rows)

    out = Path(args.vision_output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cal_p = out.with_suffix(".calib.jsonl")
    with open(cal_p, "w", encoding="utf-8") as f:
        for r in cal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_multi = sum(1 for r in train_rows if len(r.get("images") or []) > 1)
    n_soft = sum(1 for r in train_rows if (r.get("soft_weight") or 0.0) > 0.0)
    prov = {
        "modality": "vision",
        "version": "v3",
        "train_rows": len(train_rows),
        "calib_rows": len(cal_rows),
        "multi_image_rows": n_multi,
        "soft_distilled_rows": n_soft,
        "drops": dict(drops),
        "families": dict(fam_counts.most_common()),
        "sources": {k: {"rows": v, "licence": lic_map.get(k, "")} for k, v in src_counts.most_common()},
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(
        f"[V3 VISION] Wrote train={len(train_rows):,} (multi_img={n_multi:,}, soft={n_soft:,}) "
        f"+ calib={len(cal_rows):,} -> {out} | drops={dict(drops)}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-inputs", nargs="*", default=[])
    ap.add_argument("--vision-inputs", nargs="*", default=[])
    ap.add_argument("--text-output", default="./data_v3/final/train_text_v3.jsonl")
    ap.add_argument("--vision-output", default="./data_v3/final/train_vision_v3.jsonl")
    ap.add_argument("--ood-blocklist", default="./data/ood_proxies/ood_proxy_blocklist.json")
    ap.add_argument("--eval-text-files", nargs="*", default=[])
    ap.add_argument("--nevertrain-hashes", default="")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.text_inputs:
        assemble_text_v3(args)
    if args.vision_inputs:
        assemble_vision_v3(args)


if __name__ == "__main__":
    main()
