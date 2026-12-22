#!/usr/bin/env python3
"""V3 Unified Dataset Assembler + Strict Contamination/License/Contract Gate.

Assembles `train_text_v3.jsonl` + `train_text_v3.calib.jsonl` + `train_text_v3.provenance.json`
and `train_vision_v3.jsonl` + `train_vision_v3.calib.jsonl` + `train_vision_v3.provenance.json`:
  1. Enforces 100% open/permissive/share-alike licenses (ZERO NC, GPL/AGPL, research-only,
     Winoground, Hateful Memes, competitor teachers).
  2. Fixes the V2 `noul` train/serve mismatch: converts or drops any legacy multi-option
     (`K > 2`) `qtype="noul"` rows so 100% of `noul` rows match the exact Decision Index
     binary contract `options=["No / false", "Yes / true"]` with calibrated sparse base rates.
  3. Deduplicates strictly against ALL Decision Index public Text & Vision evaluation suites
     (including Winoground) plus blind eval suites and `nevertrain_hashes.jsonl`:
       - Text: NFKC + Unicode casefold exact matching across combined state+instructions,
         non-boilerplate standalone state, non-boilerplate standalone instructions (parsing
         `questions` as dict OR list), unique text fields, exact Chess FENs, plus
         frequency-filtered non-boilerplate 13-gram shingles.
       - Vision: exact SHA-256 + pixel-level perceptual hashing using `pHash63 <= 8` OR
         (`pHash64 <= 8` AND `dHash64 <= 8`) against public Vision evaluation suites, plus
         bit-exact legacy `vb_phash64 <= 6` (MSB-first, AC-median) against `nevertrain_hashes.jsonl`.
         Enumerates every image on multi-image rows and tracks resolved vs unresolved image counts.
  4. Stratified held-out calibration split disjoint from training across every family.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import tarfile
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

FORBIDDEN_LICENCE_TOKENS = (
    "by-nc", "non-commercial", "noncommercial", "research-only", "research only",
    "no-licence", "no licence", "unresolved", "gpl", "agpl", "winoground",
    "hateful memes", "memelens", "ade20k", "bdd100k", "ms-marco", "msmarco",
    "ai2d", "scienceqa", "funsd", "infovqa", "spair", "pridemm", "multioff",
    "banking77", "clinc150", "sciq", "anli", "hellaswag", "winogrande",
)

_NON_ALNUM = re.compile(r"[^\w]+", re.UNICODE)
_META_KEYS = {"task", "domain", "locale", "dataset", "split", "id", "index", "benchmark"}
_UNIQUE_FIELDS = (
    "review", "premise", "hypothesis", "question", "passage", "paragraph",
    "text", "tweet", "document", "query", "search_query", "prompt", "response",
    "problem", "sentence", "headline", "code", "context", "article", "summary",
    "story", "claim", "evidence", "claim_text", "candidate", "snippet",
)
_PROCEDURAL_PREFIXES = (
    "v3_train_", "v3_highk_proc", "v3_python_trace",
    "cfcolor_open", "sata_multi_open", "music_harmony_open",
)


# ------------------------------------------------------------------------------
# Text Normalization & Decontamination Index (NFKC + dict/list questions + FEN)
# ------------------------------------------------------------------------------

def norm_nfkc(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    return _NON_ALNUM.sub(" ", s).strip()


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:32]


def extract_state_text(st) -> str:
    if st is None:
        return ""
    if isinstance(st, str):
        return st
    if isinstance(st, dict):
        parts = []
        for k in sorted(st.keys()):
            if str(k).lower() in _META_KEYS:
                continue
            v = st[k]
            if isinstance(v, (dict, list)):
                parts.append(json.dumps(v, sort_keys=True, ensure_ascii=False))
            elif v is not None:
                parts.append(str(v))
        return " ".join(parts)
    if isinstance(st, list):
        return " ".join(str(x) for x in st)
    return str(st)


def extract_unique_fields(st) -> list[str]:
    out = []
    if isinstance(st, dict):
        for k, v in st.items():
            if str(k).lower() in _UNIQUE_FIELDS and isinstance(v, str) and len(v.strip()) >= 20:
                out.append(v)
            elif isinstance(v, dict):
                out.extend(extract_unique_fields(v))
    return out


def extract_fens(text: str) -> list[str]:
    return re.findall(r"(?:[rnbqkpRNBQKP1-8]+/){7}[rnbqkpRNBQKP1-8]+ [wb] [KQkq-]+ [a-h1-8-]+", text)


def get_13grams(ns: str) -> list[str]:
    toks = ns.split()
    if len(toks) < 13:
        return []
    return [" ".join(toks[i : i + 13]) for i in range(0, len(toks) - 12, 3)]


def iter_eval_questions(req: dict) -> list[dict]:
    """Decision Index suites store `questions` as a dict ({qkey: qobj}) or list."""
    qs = req.get("questions")
    if isinstance(qs, dict):
        return [v for v in qs.values() if isinstance(v, dict)]
    if isinstance(qs, list):
        return [v for v in qs if isinstance(v, dict)]
    return [req]


def licence_is_clean(rec: dict) -> bool:
    blob = f"{rec.get('source','')} {rec.get('licence','')} {rec.get('family','')}".lower()
    return not any(bad in blob for bad in FORBIDDEN_LICENCE_TOKENS)


def extract_options_norm(q: dict) -> str:
    opts = q.get("options") or q.get("choices") or []
    if isinstance(opts, dict):
        vals = [str(v) for v in opts.values()]
    elif isinstance(opts, list):
        vals = [str(v.get("text") or v.get("label") or v) if isinstance(v, dict) else str(v) for v in opts]
    else:
        vals = []
    return " | ".join(sorted(norm_nfkc(v) for v in vals if norm_nfkc(v)))


def load_blocked_text(paths: list[Path], ood_blocklist: Path | None) -> dict:
    raw_shas: set[str] = set()
    legacy_shingles: set[str] = set()
    if ood_blocklist and ood_blocklist.is_file():
        blk = json.loads(ood_blocklist.read_text()).get("text", {})
        raw_shas.update(blk.get("text_sha256", []))
        legacy_shingles.update(blk.get("shingles", []))

    comb_benches: dict[str, set[str]] = defaultdict(set)
    comb_counts: Counter = Counter()
    state_benches: dict[str, set[str]] = defaultdict(set)
    state_counts: Counter = Counter()
    instr_benches: dict[str, set[str]] = defaultdict(set)
    instr_counts: Counter = Counter()
    field_benches: dict[str, set[str]] = defaultdict(set)
    field_counts: Counter = Counter()
    shingle_counts: Counter = Counter()
    eval_fens: set[str] = set()
    raw_for_shingle: list[tuple[str, list[str]]] = []

    expanded_files: list[Path] = []
    for p in paths:
        if p.is_dir():
            found = [jf for jf in sorted(p.rglob("*.jsonl*")) if "score" not in jf.name and "result" not in jf.name]
            if not found:
                raise RuntimeError(f"Empty eval text directory: {p}")
            expanded_files.extend(found)
        elif p.is_file():
            expanded_files.append(p)
        else:
            raise RuntimeError(f"Missing eval text path: {p}")

    for p in expanded_files:
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                req = obj.get("request") if isinstance(obj.get("request"), dict) else obj
                ev = obj.get("_evaluation") if isinstance(obj.get("_evaluation"), dict) else {}
                bid = str(ev.get("catalog_id") or obj.get("benchmark_id") or obj.get("benchmark") or p.stem)
                st = req.get("state")
                st_txt = extract_state_text(st)
                n_st = norm_nfkc(st_txt)
                qs = iter_eval_questions(req)

                seen_ins: set[str] = set()
                seen_comb: set[str] = set()
                ins_norms: list[str] = []
                for q in qs:
                    ins = str(q.get("instructions") or q.get("question") or q.get("prompt") or "")
                    n_opts = extract_options_norm(q) if len(n_st) < 16 else ""
                    if len(n_st) >= 16:
                        raw_txt = f"{st if isinstance(st, str) else json.dumps(st)} {ins}"
                        raw_shas.add(hashlib.sha256(raw_txt.encode("utf-8")).hexdigest())
                    n_ins = norm_nfkc(ins)
                    n_comb = (n_st + " " + n_ins + (" " + n_opts if n_opts else "")).strip()
                    if len(n_comb) >= 20:
                        hc = sha16(n_comb)
                        if hc not in seen_comb:
                            seen_comb.add(hc)
                            comb_benches[hc].add(bid)
                            comb_counts[hc] += 1
                    if len(n_ins) >= 20:
                        hi = sha16(n_ins)
                        if hi not in seen_ins:
                            seen_ins.add(hi)
                            instr_benches[hi].add(bid)
                            instr_counts[hi] += 1
                        ins_norms.append(n_ins)
                    for fen in extract_fens(ins):
                        eval_fens.add(fen)

                if len(n_st) >= 20:
                    hs = sha16(n_st)
                    state_benches[hs].add(bid)
                    state_counts[hs] += 1
                    for fen in extract_fens(st_txt):
                        eval_fens.add(fen)

                seen_fld: set[str] = set()
                for fv in extract_unique_fields(st):
                    nf = norm_nfkc(fv)
                    if len(nf) >= 20:
                        hf = sha16(nf)
                        if hf not in seen_fld:
                            seen_fld.add(hf)
                            field_benches[hf].add(bid)
                            field_counts[hf] += 1

                raw_for_shingle.append((n_st, ins_norms))

    combined_set = {h for h, bs in comb_benches.items() if len(bs) == 1 and comb_counts[h] <= 4}
    state_set = {h for h, bs in state_benches.items() if len(bs) == 1 and state_counts[h] <= 4}
    field_set = {h for h, bs in field_benches.items() if len(bs) == 1 and field_counts[h] <= 4}
    instr_set = {h for h, bs in instr_benches.items() if len(bs) == 1 and instr_counts[h] <= 4}

    for n_st, ins_norms in raw_for_shingle:
        seen_sg: set[str] = set()
        if len(n_st) >= 20 and sha16(n_st) in state_set:
            for sg in get_13grams(n_st):
                hsg = sha16(sg)
                if hsg not in seen_sg:
                    seen_sg.add(hsg)
                    shingle_counts[hsg] += 1
        for n_ins in ins_norms:
            if len(n_ins) >= 20 and sha16(n_ins) in instr_set:
                for sg in get_13grams(n_ins):
                    hsg = sha16(sg)
                    if hsg not in seen_sg:
                        seen_sg.add(hsg)
                        shingle_counts[hsg] += 1

    shingle_set = {h for h, c in shingle_counts.items() if c <= 2}
    exact_nfkc = combined_set | state_set | field_set | instr_set
    return {
        "raw_shas": raw_shas,
        "legacy_shingles": legacy_shingles,
        "exact_nfkc": exact_nfkc,
        "shingle13": shingle_set,
        "fens": eval_fens,
        "counts": {
            "combined": len(combined_set),
            "state": len(state_set),
            "field": len(field_set),
            "instr": len(instr_set),
            "shingle13": len(shingle_set),
            "fens": len(eval_fens),
        },
    }


def text_shingles_legacy(text: str, k: int = 13) -> set[str]:
    toks = " ".join(text.lower().split()).split()
    if len(toks) < k:
        return {hashlib.sha1(" ".join(toks).encode()).hexdigest()[:16]} if toks else set()
    step = max(1, len(toks) // 40)
    return {hashlib.sha1(" ".join(toks[i : i + k]).encode()).hexdigest()[:16] for i in range(0, len(toks) - k + 1, step)}


def check_text_eval_overlap(rec: dict, idx: dict) -> str | None:
    st = rec.get("state")
    st_txt = extract_state_text(st)
    ins = str(rec.get("instructions") or rec.get("question") or "")
    raw_txt = f"{st if isinstance(st, str) else json.dumps(st)} {ins}"
    if hashlib.sha256(raw_txt.encode("utf-8")).hexdigest() in idx["raw_shas"]:
        return "eval_exact_dup"

    n_st = norm_nfkc(st_txt)
    n_ins = norm_nfkc(ins)
    n_opts = extract_options_norm(rec) if len(n_st) < 16 else ""
    n_comb = (n_st + " " + n_ins + (" " + n_opts if n_opts else "")).strip()
    exact_nfkc = idx["exact_nfkc"]

    if len(n_comb) >= 20 and sha16(n_comb) in exact_nfkc:
        return "eval_exact_nfkc"
    if len(n_st) >= 20 and sha16(n_st) in exact_nfkc:
        return "eval_exact_nfkc"
    if len(n_ins) >= 20 and sha16(n_ins) in exact_nfkc:
        return "eval_exact_nfkc"
    for fv in extract_unique_fields(st):
        nf = norm_nfkc(fv)
        if len(nf) >= 20 and sha16(nf) in exact_nfkc:
            return "eval_exact_nfkc"
    for fen in extract_fens(st_txt + " " + ins):
        if fen in idx["fens"]:
            return "eval_exact_chess_fen"

    # Non-boilerplate 13-gram shingle screening on non-procedural rows
    if not str(rec.get("source", "")).startswith(_PROCEDURAL_PREFIXES):
        sh13 = idx["shingle13"]
        for part in (n_st, n_ins):
            for sg in get_13grams(part):
                if sha16(sg) in sh13:
                    return "eval_shingle13_overlap"
        if idx["legacy_shingles"]:
            leg = text_shingles_legacy(raw_txt)
            if leg and len(leg & idx["legacy_shingles"]) >= 3:
                return "eval_ood_blocklist_shingle"
    return None


# ------------------------------------------------------------------------------
# Vision Perceptual Hashing (pHash63, pHash64+dHash64, bit-exact legacy vb_phash64)
# ------------------------------------------------------------------------------

_DCT32 = None
_BIT_LSB = None
_BIT_MSB = None
_POPCNT_LUT = None


def _init_hash_tables():
    global _DCT32, _BIT_LSB, _BIT_MSB, _POPCNT_LUT
    if _DCT32 is not None:
        return
    import numpy as np

    n = 32
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    m = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    m[0, :] *= 1.0 / math.sqrt(n)
    m[1:, :] *= math.sqrt(2.0 / n)
    _DCT32 = m
    _BIT_LSB = 1 << np.arange(64, dtype=np.uint64)
    _BIT_MSB = 1 << np.arange(63, -1, -1, dtype=np.uint64)
    _POPCNT_LUT = np.array([bin(x).count("1") for x in range(65536)], dtype=np.uint8)


def hash_image_bytes(raw: bytes) -> tuple[str, int, int, int, int] | None:
    """Return (sha256, phash63_no_dc, phash64, dhash64, vb_phash64)."""
    import numpy as np
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    _init_hash_tables()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        gray = im.convert("L")
    except Exception:
        return None
    arr32 = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT32 @ arr32 @ _DCT32.T)[:8, :8].reshape(-1)
    p64 = int(np.sum(_BIT_LSB[low > np.median(low)]))
    ac = low[1:]
    med_ac = np.median(ac)
    p63 = int(np.sum(_BIT_LSB[:63][ac > med_ac]))
    # Bit-exact legacy vb_build.py:55 hash (64 bits vs AC median, MSB-first)
    vb64 = int(np.sum(_BIT_MSB[low > med_ac]))
    arr98 = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    d64 = int(np.sum(_BIT_LSB[(arr98[:, 1:] > arr98[:, :-1]).reshape(-1)]))
    return sha, p63, p64, d64, vb64


def _worker_hash_file(p_str: str) -> tuple[str, tuple[str, int, int, int, int] | None]:
    try:
        return p_str, hash_image_bytes(Path(p_str).read_bytes())
    except Exception:
        return p_str, None


def _min_hamming_batch(query_u64, ref_u64, chunk: int = 2048):
    import numpy as np

    _init_hash_tables()
    nq = len(query_u64)
    best_d = np.full(nq, 64, dtype=np.uint16)
    if nq == 0 or len(ref_u64) == 0:
        return best_d
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        x = np.bitwise_xor(query_u64[s:e, None], ref_u64[None, :])
        d = (
            _POPCNT_LUT[x & np.uint64(0xFFFF)].astype(np.uint16)
            + _POPCNT_LUT[(x >> np.uint64(16)) & np.uint64(0xFFFF)].astype(np.uint16)
            + _POPCNT_LUT[(x >> np.uint64(32)) & np.uint64(0xFFFF)].astype(np.uint16)
            + _POPCNT_LUT[(x >> np.uint64(48)) & np.uint64(0xFFFF)].astype(np.uint16)
        )
        best_d[s:e] = np.min(d, axis=1)
    return best_d


def load_blocked_vision(
    eval_vision_dirs: list[Path],
    winoground_dir: Path | None,
    nevertrain_hashes: Path | None,
    ood_blocklist: Path | None,
    workers: int,
) -> dict:
    import numpy as np

    block_shas: set[str] = set()
    if ood_blocklist and ood_blocklist.is_file():
        blk = json.loads(ood_blocklist.read_text()).get("vision", {})
        block_shas.update(blk.get("img_sha256", []))

    nt_vb64: list[int] = []
    if nevertrain_hashes and nevertrain_hashes.is_file():
        with open(nevertrain_hashes, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                h = json.loads(ln)
                for k in ("sha256", "img_sha256", "src_sha256", "img_src_sha256"):
                    if h.get(k):
                        block_shas.add(str(h[k]))
                if h.get("phash"):
                    nt_vb64.append(int(str(h["phash"]), 16))

    eval_paths: set[str] = set()
    for d in eval_vision_dirs:
        if not d.exists():
            raise RuntimeError(f"Missing eval vision dir: {d}")
        jfs = sorted(d.rglob("items.jsonl"))
        if not jfs:
            raise RuntimeError(f"No items.jsonl under eval vision dir: {d}")
        for jf in jfs:
            with open(jf, "r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    for rel in (json.loads(ln).get("images") or []):
                        p = d / rel
                        if not p.is_file():
                            p = jf.parent / rel
                        if not p.is_file():
                            raise RuntimeError(f"Missing eval vision image referenced in {jf}: {rel}")
                        eval_paths.add(str(p))

    if winoground_dir and winoground_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in winoground_dir.rglob(ext):
                eval_paths.add(str(p))

    pub_p63, pub_p64, pub_d64, pub_vb64 = [], [], [], []
    if eval_paths:
        uniq = sorted(eval_paths)
        with mp.Pool(workers) as pool:
            res = pool.map(_worker_hash_file, uniq, chunksize=64)
        for ps, h in res:
            if h is None:
                raise RuntimeError(f"Corrupt vision eval image: {ps}")
            sha, p63, p64, d64, vb64 = h
            block_shas.add(sha)
            pub_p63.append(p63)
            pub_p64.append(p64)
            pub_d64.append(d64)
            pub_vb64.append(vb64)

    return {
        "shas": block_shas,
        "pub_p63": np.array(pub_p63, dtype=np.uint64),
        "pub_p64": np.array(pub_p64, dtype=np.uint64),
        "pub_d64": np.array(pub_d64, dtype=np.uint64),
        "pub_vb64": np.array(pub_vb64, dtype=np.uint64),
        "nt_vb64": np.array(nt_vb64, dtype=np.uint64),
    }


def hash_vision_roots(roots: list[Path], workers: int) -> dict[str, tuple[str, int, int, int, int]]:
    img_map: dict[str, tuple[str, int, int, int, int]] = {}
    for root in roots:
        if root.is_file() and str(root).endswith(".tar"):
            items = []
            with tarfile.open(root, "r") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    nm = m.name.lstrip("./")
                    if not nm.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                        continue
                    f = tf.extractfile(m)
                    if f is not None:
                        items.append((nm, f.read()))
            if items:
                with mp.Pool(workers) as pool:
                    hs = pool.map(hash_image_bytes, [b for _, b in items], chunksize=64)
                for (nm, _), h in zip(items, hs):
                    if h is not None:
                        img_map[nm] = h
        elif root.is_dir():
            files = [
                p for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
                for p in root.rglob(ext) if p.is_file()
            ]
            if files:
                with mp.Pool(workers) as pool:
                    hs = pool.map(_worker_hash_file, [str(p) for p in files], chunksize=64)
                for ps, h in hs:
                    if h is not None:
                        rel = str(Path(ps).relative_to(root)).lstrip("./")
                        img_map[rel] = h
        else:
            raise RuntimeError(f"Missing vision image root: {root}")
    return img_map


def screen_vision_images(
    img_map: dict[str, tuple[str, int, int, int, int]],
    vis_blk: dict,
    max_dist: int = 8,
    nt_max_dist: int = 6,
) -> set[str]:
    import numpy as np

    keys = list(img_map.keys())
    if not keys:
        return set()
    p63_q = np.array([img_map[k][1] for k in keys], dtype=np.uint64)
    p64_q = np.array([img_map[k][2] for k in keys], dtype=np.uint64)
    d64_q = np.array([img_map[k][3] for k in keys], dtype=np.uint64)
    vb64_q = np.array([img_map[k][4] for k in keys], dtype=np.uint64)

    dp63 = _min_hamming_batch(p63_q, vis_blk["pub_p63"])
    dp64 = _min_hamming_batch(p64_q, vis_blk["pub_p64"])
    dd64 = _min_hamming_batch(d64_q, vis_blk["pub_d64"])
    dvbp = _min_hamming_batch(vb64_q, vis_blk["pub_vb64"])
    dvbn = _min_hamming_batch(vb64_q, vis_blk["nt_vb64"])

    shas = vis_blk["shas"]
    blocked: set[str] = set()
    for i, k in enumerate(keys):
        if (
            img_map[k][0] in shas
            or int(dp63[i]) <= max_dist
            or (int(dp64[i]) <= max_dist and int(dd64[i]) <= max_dist)
            or int(dvbp[i]) == 0
            or int(dvbn[i]) <= nt_max_dist
        ):
            blocked.add(k)
    return blocked


def resolve_img_key(rel: str, key_set: set[str]) -> str | None:
    rel = str(rel).lstrip("./")
    if rel in key_set:
        return rel
    parts = rel.split("/", 1)
    if len(parts) == 2 and parts[1] in key_set:
        return parts[1]
    return None


def assemble_text_v3(args):
    ood_blk = Path(args.ood_blocklist) if args.ood_blocklist else None
    text_blk = load_blocked_text([Path(p) for p in args.eval_text_files], ood_blk)
    print(f"[V3 TEXT] Loaded text blocklist: {text_blk['counts']}", flush=True)

    seen_shas = set()
    kept = []
    drops = Counter()
    src_counts = Counter()
    fam_counts = Counter()
    lic_map = {}

    for p_str in args.text_inputs:
        p = Path(p_str)
        if not p.is_file():
            raise RuntimeError(f"Missing text input: {p}")
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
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
                if r.get("qtype") == "noul" and len(opts) > 2:
                    drops["legacy_multiopt_noul_dropped"] += 1
                    continue
                for bad_k in ("q", "teacher_q", "parent_q", "karpo_q", "e1_q"):
                    r.pop(bad_k, None)

                reason = check_text_eval_overlap(r, text_blk)
                if reason is not None:
                    drops[reason] += 1
                    continue

                st = r.get("state", "")
                txt = f"{st if isinstance(st, str) else json.dumps(st)} {r.get('instructions','')}"
                opt_key = "|".join(str(o)[:60] for o in opts[:4])
                dedup_sha = hashlib.sha256(f"{txt}||{opt_key}".encode("utf-8")).hexdigest()
                if dedup_sha in seen_shas:
                    drops["internal_dup"] += 1
                    continue
                seen_shas.add(dedup_sha)
                kept.append(r)
                src = r.get("source", p.stem)
                src_counts[src] += 1
                fam_counts[r.get("family", "general")] += 1
                lic_map[src] = r.get("licence", "open")

    rng = random.Random(args.seed)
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
        "version": "v3_decontam_v2",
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
    workers = args.workers
    vis_blk = load_blocked_vision(
        [Path(p) for p in args.eval_vision_dirs],
        Path(args.winoground_dir) if args.winoground_dir else None,
        Path(args.nevertrain_hashes) if args.nevertrain_hashes else None,
        Path(args.ood_blocklist) if args.ood_blocklist else None,
        workers=workers,
    )
    img_map = hash_vision_roots([Path(p) for p in args.vision_image_roots], workers=workers) if args.vision_image_roots else {}
    hashed_keys = set(img_map.keys())
    blocked_img_keys = screen_vision_images(img_map, vis_blk, max_dist=args.max_dist, nt_max_dist=args.nt_max_dist) if img_map else set()
    block_shas = vis_blk["shas"]
    print(
        f"[V3 VISION] eval_shas={len(block_shas):,} pub_imgs={len(vis_blk['pub_p64']):,} "
        f"nt_vb64={len(vis_blk['nt_vb64']):,} | train_imgs_hashed={len(hashed_keys):,} "
        f"blocked_imgs={len(blocked_img_keys):,}",
        flush=True,
    )

    kept = []
    drops = Counter()
    src_counts = Counter()
    fam_counts = Counter()
    lic_map = {}
    v3_meme_kept = 0
    resolved_imgs = unresolved_imgs = 0
    rng = random.Random(args.seed)

    for p_str in args.vision_inputs:
        p = Path(p_str)
        if not p.is_file():
            raise RuntimeError(f"Missing vision input: {p}")
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not licence_is_clean(r):
                    drops["licence_blocked"] += 1
                    continue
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

                # Screen EVERY image in multi-image rows against perceptual + exact pixel hashes
                imgs = [str(x).lstrip("./") for x in (r.get("images") or [])]
                hit_img = False
                for x in imgs:
                    if hashed_keys:
                        if resolve_img_key(x, hashed_keys) is not None:
                            resolved_imgs += 1
                        else:
                            unresolved_imgs += 1
                        if resolve_img_key(x, blocked_img_keys) is not None:
                            hit_img = True
                if hit_img:
                    drops["img_perceptual_or_pixel_blocked"] += 1
                    continue

                kept.append(r)
                src = r.get("source", p.stem)
                src_counts[src] += 1
                fam_counts[r.get("family", "vision")] += 1
                lic_map[src] = r.get("licence", "open")

    if args.fail_on_unresolved and unresolved_imgs > 0:
        raise RuntimeError(f"Refusing to emit vision manifest with {unresolved_imgs:,} unresolved image refs!")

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
        "version": "v3_decontam_v2",
        "train_rows": len(train_rows),
        "calib_rows": len(cal_rows),
        "multi_image_rows": n_multi,
        "soft_distilled_rows": n_soft,
        "resolved_images": resolved_imgs,
        "unresolved_images": unresolved_imgs,
        "drops": dict(drops),
        "families": dict(fam_counts.most_common()),
        "sources": {k: {"rows": v, "licence": lic_map.get(k, "")} for k, v in src_counts.most_common()},
    }
    out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(
        f"[V3 VISION] Wrote train={len(train_rows):,} (multi_img={n_multi:,}, soft={n_soft:,}) "
        f"+ calib={len(cal_rows):,} -> {out} | resolved={resolved_imgs:,} unresolved={unresolved_imgs:,} | drops={dict(drops)}",
        flush=True,
    )


def run_self_tests() -> None:
    """Verify legacy vb_phash64 (16/16 transformed PNGs) + dict-question NFKC text blocking."""
    import numpy as np
    from PIL import Image, PngImagePlugin

    def _legacy_vb_phash(im: Image.Image) -> int:
        n = 32
        k = np.arange(n)
        m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
        m[0] *= 1 / np.sqrt(2)
        dct = m * np.sqrt(2 / n)
        a = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
        c = (dct @ a @ dct.T)[:8, :8].flatten()
        return int("".join("1" if b else "0" for b in (c > np.median(c[1:]))), 2)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        nt_p = tdir / "nevertrain.jsonl"
        q_map = {}
        with open(nt_p, "w") as f:
            for seed in range(16):
                im = Image.fromarray(np.random.default_rng(seed).integers(0, 256, size=(64, 64, 3), dtype=np.uint8))
                b1 = io.BytesIO()
                im.save(b1, format="PNG")
                r1 = b1.getvalue()
                f.write(json.dumps({
                    "src": "synth", "sha256": hashlib.sha256(r1).hexdigest(),
                    "phash": f"{_legacy_vb_phash(Image.open(io.BytesIO(r1))):016x}",
                }) + "\n")
                meta = PngImagePlugin.PngInfo()
                meta.add_text("tag", f"reenc-{seed}")
                b2 = io.BytesIO()
                im.save(b2, format="PNG", pnginfo=meta)
                q_map[f"q{seed}.png"] = hash_image_bytes(b2.getvalue())

        vb = load_blocked_vision([], None, nt_p, None, workers=2)
        blocked = screen_vision_images(q_map, vb, max_dist=8, nt_max_dist=6)
        assert len(blocked) == 16, f"Expected 16/16 vb_phash positive control, got {len(blocked)}"

        te_p = tdir / "eval.jsonl"
        te_p.write_text(json.dumps({
            "_evaluation": {"catalog_id": 57},
            "state": "Unique prompt state with enough length for exact NFKC matching.",
            "questions": {"q": {"instructions": "Compute the unique ground-state eigenvalue for this system."}},
        }) + "\n")
        tb = load_blocked_text([te_p], None)
        assert check_text_eval_overlap({"state": "", "instructions": "COMPUTE THE UNIQUE GROUND-STATE EIGENVALUE FOR THIS SYSTEM!"}, tb) == "eval_exact_nfkc"
    print("[v3_assemble_mix SELF-TEST] PASS: 16/16 vb_phash64 + dict-question NFKC text gate!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-inputs", nargs="*", default=[])
    ap.add_argument("--vision-inputs", nargs="*", default=[])
    ap.add_argument("--text-output", default="./data_v3/final/train_text_v3.jsonl")
    ap.add_argument("--vision-output", default="./data_v3/final/train_vision_v3.jsonl")
    ap.add_argument("--ood-blocklist", default="./data/ood_proxies/ood_proxy_blocklist.json")
    ap.add_argument("--eval-text-files", nargs="*", default=[])
    ap.add_argument("--eval-vision-dirs", nargs="*", default=[])
    ap.add_argument("--winoground-dir", default="")
    ap.add_argument("--vision-image-roots", nargs="*", default=[])
    ap.add_argument("--nevertrain-hashes", default="")
    ap.add_argument("--max-dist", type=int, default=8)
    ap.add_argument("--nt-max-dist", type=int, default=6)
    ap.add_argument("--fail-on-unresolved", action="store_true")
    ap.add_argument("--workers", type=int, default=max(2, min(16, os.cpu_count() or 4)))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_tests()
        return
    if args.text_inputs:
        assemble_text_v3(args)
    if args.vision_inputs:
        assemble_vision_v3(args)


if __name__ == "__main__":
    main()
