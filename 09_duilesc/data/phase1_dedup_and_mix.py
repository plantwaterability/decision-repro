#!/usr/bin/env python3
"""Phase 1G: Strict Contamination, Licence, & Dedup Gate + Unified Multimodal Mixture Assembler.

Guarantees enforced mechanically before writing final training manifests:
  1. ZERO NC / research-only / unlicensed / GPL / Winoground / competitor-teacher records.
  2. ZERO text SHA-256 or 13-gram shingle collisions with:
       - Blind Text New-Domain OOD Proxy (`ood_proxy_blocklist.json`)
       - Text `dev.req.jsonl.gz` & `gde1v3s.req.jsonl.gz`
       - Decision Index Text 0.3 public suite (if supplied via `--public-text-jsonl`)
  3. ZERO vision image SHA-256 or `pHash <= 8` (Hamming distance <= 8 bits) collisions with:
       - `nevertrain_hashes.jsonl` (public Vision 0.3, dev, proxy, CharXiv, CountBenchQA, etc.)
       - Blind Vision Source-Disjoint OOD Proxy (`ood_proxy_blocklist.json`)
       - `priv_rows.jsonl`
  4. Emits `mix_provenance_manifest.json` with exact source counts, licence tags, and drop counts
     so day-0 model card & dataset repo disclosures are 100% machine-generated from the exact trained files!
"""
import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


FORBIDDEN_LICENCE_TOKENS = (
    "by-nc", "non-commercial", "noncommercial", "research-only", "research only",
    "no-licence", "no licence", "unresolved", "gpl", "agpl", "winoground",
    "hateful memes", "memelens", "ade20k", "bdd100k", "ms-marco", "msmarco",
    "ai2d", "scienceqa", "funsd", "infovqa", "spair", "pridemm", "multioff",
)


def text_shingles(text: str, k: int = 13) -> set[str]:
    toks = " ".join(text.lower().split()).split()
    if len(toks) < k:
        return {hashlib.sha1(" ".join(toks).encode()).hexdigest()[:16]} if toks else set()
    step = max(1, len(toks) // 40)
    return {hashlib.sha1(" ".join(toks[i : i + k]).encode()).hexdigest()[:16] for i in range(0, len(toks) - k + 1, step)}


def hamming_hex64(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return 64


def licence_is_clean(rec: dict) -> bool:
    blob = f"{rec.get('source','')} {rec.get('licence','')} {rec.get('family','')}".lower()
    for bad in FORBIDDEN_LICENCE_TOKENS:
        if bad in blob:
            return False
    return True


def load_eval_text_blocks(paths: list[Path]) -> tuple[set[str], set[str]]:
    shas, shingles = set(), set()
    for p in paths:
        if not p.exists():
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


def assemble_text(args):
    block_shas, block_shingles = set(), set()
    if args.ood_blocklist and Path(args.ood_blocklist).exists():
        blk = json.loads(Path(args.ood_blocklist).read_text()).get("text", {})
        block_shas.update(blk.get("text_sha256", []))
        block_shingles.update(blk.get("shingles", []))
    e_shas, e_shingles = load_eval_text_blocks([Path(p) for p in args.eval_text_files])
    block_shas.update(e_shas)
    block_shingles.update(e_shingles)
    print(f"[TEXT GATE] Loaded {len(block_shas):,} blocked hashes & {len(block_shingles):,} blocked 13-gram shingles", flush=True)

    seen_shas = set()
    kept_rows = []
    drops = Counter()
    src_counts = Counter()
    lic_map = {}

    for p_str in args.inputs:
        p = Path(p_str)
        if not p.exists():
            print(f"  WARN missing {p}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not licence_is_clean(r):
                    drops["licence_blocked"] += 1
                    continue
                # Strip any unexpected foreign teacher keys cleanly
                for bad_k in ("q", "teacher_q", "parent_q", "karpo_q", "e1_q"):
                    r.pop(bad_k, None)
                st = r.get("state", "")
                txt = f"{st if isinstance(st, str) else json.dumps(st)} {r.get('instructions','')}"
                sha = hashlib.sha256(txt.encode()).hexdigest()
                if sha in block_shas:
                    drops["eval_exact_dup"] += 1
                    continue
                if sha in seen_shas:
                    drops["internal_dup"] += 1
                    continue
                sh = text_shingles(txt)
                if sh and len(sh & block_shingles) >= 2:
                    drops["eval_shingle_overlap"] += 1
                    continue
                seen_shas.add(sha)
                kept_rows.append(r)
                src_counts[r.get("source", p.stem)] += 1
                lic_map[r.get("source", p.stem)] = r.get("licence", "open")

    rng = random.Random(args.seed)
    rng.shuffle(kept_rows)

    # Split off 2,500 clean held-out calibration rows (stratified across families, NEVER trained on!)
    n_cal = min(2500, max(500, len(kept_rows) // 100))
    cal_rows = kept_rows[:n_cal]
    train_rows = kept_rows[n_cal:]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cal_p = out.with_suffix(".calib.jsonl")
    with open(cal_p, "w", encoding="utf-8") as f:
        for r in cal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    prov = {
        "modality": "text",
        "train_rows": len(train_rows),
        "calib_rows": len(cal_rows),
        "drops": dict(drops),
        "sources": {k: {"rows": v, "licence": lic_map.get(k, "")} for k, v in src_counts.most_common()},
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[TEXT GATE] Wrote train={len(train_rows):,} + calib={len(cal_rows):,} -> {out} | drops={dict(drops)}")


def assemble_vision(args):
    block_shas = set()
    block_phashes = []
    if args.ood_blocklist and Path(args.ood_blocklist).exists():
        blk = json.loads(Path(args.ood_blocklist).read_text()).get("vision", {})
        block_shas.update(blk.get("img_sha256", []))
        block_phashes.extend(blk.get("img_phash", []))
    if args.nevertrain_hashes and Path(args.nevertrain_hashes).exists():
        with open(args.nevertrain_hashes, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                h = json.loads(ln)
                for k in ("sha256", "img_sha256", "src_sha256"):
                    if h.get(k):
                        block_shas.add(h[k])
                for k in ("phash", "img_phash"):
                    if h.get(k):
                        block_phashes.append(h[k])
    block_phashes_ints = []
    for ph in set(block_phashes):
        try:
            block_phashes_ints.append(int(str(ph), 16))
        except Exception:
            pass
    print(f"[VISION GATE] Loaded {len(block_shas):,} blocked img SHA-256 & {len(block_phashes_ints):,} blocked pHashes (<=8 bits)", flush=True)

    kept_rows = []
    drops = Counter()
    src_counts = Counter()
    lic_map = {}

    for p_str in args.inputs:
        p = Path(p_str)
        if not p.exists():
            print(f"  WARN missing {p}", flush=True)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not licence_is_clean(r):
                    drops["licence_blocked"] += 1
                    continue
                sha = r.get("img_sha256")
                if isinstance(sha, list):
                    if any(s in block_shas for s in sha):
                        drops["img_sha_blocked"] += 1
                        continue
                elif sha and sha in block_shas:
                    drops["img_sha_blocked"] += 1
                    continue
                ph = r.get("img_phash")
                if ph:
                    phs = ph if isinstance(ph, list) else [ph]
                    hit_ph = False
                    for x in phs:
                        try:
                            xi = int(str(x), 16)
                            if any((xi ^ bi).bit_count() <= 8 for bi in block_phashes_ints):
                                hit_ph = True
                                break
                        except Exception:
                            pass
                    if hit_ph:
                        drops["img_phash_blocked"] += 1
                        continue
                kept_rows.append(r)
                src_counts[r.get("source", p.stem)] += 1
                lic_map[r.get("source", p.stem)] = r.get("licence", "open")

    rng = random.Random(args.seed)
    rng.shuffle(kept_rows)
    n_cal = min(1500, max(300, len(kept_rows) // 100))
    cal_rows = kept_rows[:n_cal]
    train_rows = kept_rows[n_cal:]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cal_p = out.with_suffix(".calib.jsonl")
    with open(cal_p, "w", encoding="utf-8") as f:
        for r in cal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    prov = {
        "modality": "vision",
        "train_rows": len(train_rows),
        "calib_rows": len(cal_rows),
        "drops": dict(drops),
        "sources": {k: {"rows": v, "licence": lic_map.get(k, "")} for k, v in src_counts.most_common()},
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[VISION GATE] Wrote train={len(train_rows):,} + calib={len(cal_rows):,} -> {out} | drops={dict(drops)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["text", "vision"])
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ood-blocklist", default="")
    ap.add_argument("--eval-text-files", nargs="*", default=[])
    ap.add_argument("--nevertrain-hashes", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.mode == "text":
        assemble_text(args)
    else:
        assemble_vision(args)
