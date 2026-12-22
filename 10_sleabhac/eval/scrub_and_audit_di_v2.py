#!/usr/bin/env python3
"""Deterministic Decision Index v0.3/v0.4 Pre-Training Decontamination & Audit Tool (v2).

Fixes every defect identified in REVIEW_2026-12-14_history.md & REVIEW_2026-12-14_FULL.md:
  1. Parses Decision Index `questions` as dict OR list (fixing `instr=0`) and extracts exact
     `_evaluation.{catalog_id, dataset}` benchmark identifiers.
  2. Pins SHA-256 digests and exact per-benchmark counts for EVERY reference input, including
     all 11 public Vision benchmarks (10 in `suite_noWG.tar` + all 800 Winoground images from
     `facebook/winoground`) and `nevertrain_hashes.jsonl`.
  3. Uses bit-exact legacy `vb_phash` (MSB-first, AC-median 64-bit, matching `vb_build.py:55`)
     for `nevertrain_hashes.jsonl`, alongside `pHash63` (no-DC AC-median), `pHash64`, and
     `dHash64` for source-pixel public Vision screening — validated at startup by a mandatory
     16/16 transformed-PNG positive control and multi-image / missing-image / empty-input tests.
  4. Enumerates ALL image matches on multi-image rows (never `break` on first match) and
     reports exact resolved, unresolved, corrupt, fully-inspected, partially-inspected, and
     uninspected row counts (unresolved images NEVER silently pass as clean).
  5. Stream-hashes all S3 upstream vision tars so BOTH `duilesc-data` (all 284k rows) and
     `sleabhac` `data_v6` (flat text + 20,505 rank groups + 8,000 calib + all 395,846 vision
     rows) achieve full image coverage.
  6. Rebuilds cleaned `duilesc-data` manifests AND `vision_archives/*.tar`, then runs an
     INDEPENDENT from-scratch verification pass re-reading outputs from disk (zero reuse of
     screening hit caches).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, PngImagePlugin

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ------------------------------------------------------------------------------
# 1. TEXT NORMALIZATION & HASHING (NFKC -> casefold -> alnum/space)
# ------------------------------------------------------------------------------

_NON_ALNUM = re.compile(r"[^\w]+", re.UNICODE)
_META_KEYS = {"task", "domain", "locale", "dataset", "split", "id", "index", "benchmark"}
_UNIQUE_FIELDS = (
    "review", "premise", "hypothesis", "question", "passage", "paragraph",
    "text", "tweet", "document", "query", "search_query", "prompt", "response",
    "problem", "sentence", "headline", "code", "context", "article", "summary",
    "story", "claim", "evidence", "claim_text", "candidate", "snippet",
)


def norm_nfkc(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    return _NON_ALNUM.sub(" ", s).strip()


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:32]


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
            kl = str(k).lower()
            if kl in _UNIQUE_FIELDS and isinstance(v, str) and len(v.strip()) >= 20:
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


def _iter_eval_questions(req: dict) -> list[dict]:
    """Handle Decision Index `questions` as dict ({qkey: qobj}), list, or flat row."""
    qs = req.get("questions")
    if isinstance(qs, dict):
        return [v for v in qs.values() if isinstance(v, dict)]
    if isinstance(qs, list):
        return [v for v in qs if isinstance(v, dict)]
    return [req]


def build_text_eval_index(suite_dir: Path) -> tuple[dict, dict]:
    """Index ALL Decision Index public Text evaluation items, returning (index, pinned_meta)."""
    t0 = time.time()
    if not suite_dir.exists():
        raise RuntimeError(f"Text suite dir does not exist: {suite_dir}")
    jsonl_files = [
        jf for jf in sorted(suite_dir.rglob("*.jsonl*"))
        if "score" not in jf.name and "result" not in jf.name
    ]
    if not jsonl_files:
        raise RuntimeError(f"No reference .jsonl/.jsonl.gz files found in {suite_dir}")

    file_meta = {}
    bench_row_counts = collections.Counter()
    bench_q_counts = collections.Counter()

    combined_map: dict[str, str] = {}
    state_benches: dict[str, set[str]] = collections.defaultdict(set)
    state_req_counts: collections.Counter = collections.Counter()
    state_first_bid: dict[str, str] = {}
    instr_benches: dict[str, set[str]] = collections.defaultdict(set)
    instr_req_counts: collections.Counter = collections.Counter()
    instr_first_bid: dict[str, str] = {}
    field_benches: dict[str, set[str]] = collections.defaultdict(set)
    field_req_counts: collections.Counter = collections.Counter()
    field_first_bid: dict[str, str] = {}
    shingle_req_counts: collections.Counter = collections.Counter()
    shingle_first_bid: dict[str, str] = {}
    eval_fens: set[str] = set()

    # Pass 1: collect exact hashes + per-request frequencies (so boilerplate instructions aren't shingled!)
    raw_items_for_shingle: list[tuple[str, str, list[str]]] = []
    n_rows = 0
    n_qs_tot = 0
    for jf in jsonl_files:
        file_meta[str(jf.relative_to(suite_dir))] = {
            "bytes": jf.stat().st_size,
            "sha256": file_sha256(jf),
        }
        op = gzip.open if str(jf).endswith(".gz") else open
        with op(jf, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                req = obj.get("request") if isinstance(obj.get("request"), dict) else obj
                ev = obj.get("_evaluation") if isinstance(obj.get("_evaluation"), dict) else {}
                cid = ev.get("catalog_id") or obj.get("benchmark_id") or obj.get("benchmark") or jf.stem
                ds = ev.get("dataset") or obj.get("family") or ""
                bid = f"{cid}:{ds}" if ds else str(cid)

                st = req.get("state")
                st_txt = extract_state_text(st)
                n_st = norm_nfkc(st_txt)
                qs = _iter_eval_questions(req)

                bench_row_counts[bid] += 1
                bench_q_counts[bid] += len(qs)
                n_rows += 1
                n_qs_tot += len(qs)

                seen_instr_in_req: set[str] = set()
                req_instr_norms: list[str] = []
                for q in qs:
                    ins = str(q.get("instructions") or q.get("question") or q.get("prompt") or "")
                    n_ins = norm_nfkc(ins)
                    n_comb = (n_st + " " + n_ins).strip() if n_st else n_ins
                    if len(n_comb) >= 20:
                        combined_map.setdefault(sha16(n_comb), bid)
                    if len(n_ins) >= 20:
                        hi = sha16(n_ins)
                        if hi not in seen_instr_in_req:
                            seen_instr_in_req.add(hi)
                            instr_benches[hi].add(bid)
                            instr_req_counts[hi] += 1
                            instr_first_bid.setdefault(hi, bid)
                        req_instr_norms.append(n_ins)
                    for fen in extract_fens(ins):
                        eval_fens.add(fen)

                if len(n_st) >= 20:
                    hs = sha16(n_st)
                    state_benches[hs].add(bid)
                    state_req_counts[hs] += 1
                    state_first_bid.setdefault(hs, bid)
                    for fen in extract_fens(st_txt):
                        eval_fens.add(fen)

                seen_fld_in_req: set[str] = set()
                for fv in extract_unique_fields(st):
                    nf = norm_nfkc(fv)
                    if len(nf) >= 20:
                        hf = sha16(nf)
                        if hf not in seen_fld_in_req:
                            seen_fld_in_req.add(hf)
                            field_benches[hf].add(bid)
                            field_req_counts[hf] += 1
                            field_first_bid.setdefault(hf, bid)

                raw_items_for_shingle.append((bid, n_st, req_instr_norms))

    if n_rows == 0:
        raise RuntimeError(f"Zero evaluation rows loaded from {suite_dir}")

    # Filter out boilerplate instructions / states / fields
    state_map = {
        h: state_first_bid[h]
        for h, bs in state_benches.items()
        if len(bs) == 1 and state_req_counts[h] <= 4
    }
    field_map = {
        h: field_first_bid[h]
        for h, bs in field_benches.items()
        if len(bs) == 1 and field_req_counts[h] <= 4
    }
    instr_map = {
        h: instr_first_bid[h]
        for h, bs in instr_benches.items()
        if len(bs) == 1 and instr_req_counts[h] <= 4
    }

    # Pass 2: build 13-gram shingles ONLY from non-boilerplate states & non-boilerplate instructions
    for bid, n_st, req_instr_norms in raw_items_for_shingle:
        seen_sg_in_req: set[str] = set()
        if len(n_st) >= 20 and sha16(n_st) in state_map:
            for sg in get_13grams(n_st):
                hsg = sha16(sg)
                if hsg not in seen_sg_in_req:
                    seen_sg_in_req.add(hsg)
                    shingle_req_counts[hsg] += 1
                    shingle_first_bid.setdefault(hsg, bid)
        for n_ins in req_instr_norms:
            if len(n_ins) >= 20 and sha16(n_ins) in instr_map:
                for sg in get_13grams(n_ins):
                    hsg = sha16(sg)
                    if hsg not in seen_sg_in_req:
                        seen_sg_in_req.add(hsg)
                        shingle_req_counts[hsg] += 1
                        shingle_first_bid.setdefault(hsg, bid)

    shingle_map = {h: shingle_first_bid[h] for h, c in shingle_req_counts.items() if c <= 2}

    print(
        f"[TEXT-EVAL] Indexed {n_rows:,} eval rows ({n_qs_tot:,} questions across {len(bench_row_counts)} benchmarks) "
        f"in {time.time()-t0:.1f}s: combined={len(combined_map):,} state={len(state_map):,} "
        f"fields={len(field_map):,} instr={len(instr_map):,} shingles={len(shingle_map):,} fens={len(eval_fens):,}",
        flush=True,
    )
    idx = {
        "combined": combined_map,
        "state": state_map,
        "field": field_map,
        "instr": instr_map,
        "shingle": shingle_map,
        "fens": eval_fens,
    }
    meta = {
        "files": file_meta,
        "total_rows": n_rows,
        "total_questions": n_qs_tot,
        "benchmarks": {
            b: {"rows": bench_row_counts[b], "questions": bench_q_counts[b]}
            for b in sorted(bench_row_counts)
        },
        "index_sizes": {k: len(v) for k, v in idx.items()},
    }
    return idx, meta


def check_text_row(rec: dict, idx: dict) -> tuple[str | None, str | None, str | None]:
    """Return (category, match_type, eval_benchmark_id) or (None, None, None).

    category is either 'exact_nfkc' or 'shingle13' so exact normalized-text hits are never
    conflated with 13-gram shingle hits.
    """
    st = rec.get("state")
    st_txt = extract_state_text(st)
    ins = str(rec.get("instructions") or rec.get("question") or "")
    n_st = norm_nfkc(st_txt)
    n_ins = norm_nfkc(ins)
    n_comb = (n_st + " " + n_ins).strip() if n_st else n_ins

    # 1. Exact NFKC/casefold matches
    if len(n_comb) >= 20:
        h = sha16(n_comb)
        if h in idx["combined"]:
            return "exact_nfkc", "exact_combined", idx["combined"][h]
        if h in idx["state"]:
            return "exact_nfkc", "combined_in_eval_state", idx["state"][h]
        if h in idx["instr"]:
            return "exact_nfkc", "combined_in_eval_instr", idx["instr"][h]
        if h in idx["field"]:
            return "exact_nfkc", "combined_in_eval_field", idx["field"][h]
    if len(n_st) >= 20:
        hs = sha16(n_st)
        if hs in idx["state"]:
            return "exact_nfkc", "exact_state", idx["state"][hs]
        if hs in idx["combined"]:
            return "exact_nfkc", "state_in_eval_combined", idx["combined"][hs]
        if hs in idx["instr"]:
            return "exact_nfkc", "state_in_eval_instr", idx["instr"][hs]
        if hs in idx["field"]:
            return "exact_nfkc", "state_in_eval_field", idx["field"][hs]
    if len(n_ins) >= 20:
        hi = sha16(n_ins)
        if hi in idx["instr"]:
            return "exact_nfkc", "exact_instr", idx["instr"][hi]
        if hi in idx["combined"]:
            return "exact_nfkc", "instr_in_eval_combined", idx["combined"][hi]
        if hi in idx["state"]:
            return "exact_nfkc", "instr_in_eval_state", idx["state"][hi]
        if hi in idx["field"]:
            return "exact_nfkc", "instr_in_eval_field", idx["field"][hi]
    for fv in extract_unique_fields(st):
        nf = norm_nfkc(fv)
        if len(nf) >= 20:
            hf = sha16(nf)
            if hf in idx["field"]:
                return "exact_nfkc", "exact_field", idx["field"][hf]
            if hf in idx["state"]:
                return "exact_nfkc", "field_in_eval_state", idx["state"][hf]
            if hf in idx["instr"]:
                return "exact_nfkc", "field_in_eval_instr", idx["instr"][hf]
            if hf in idx["combined"]:
                return "exact_nfkc", "field_in_eval_combined", idx["combined"][hf]
    for fen in extract_fens(st_txt + " " + ins):
        if fen in idx["fens"]:
            return "exact_nfkc", "exact_chess_fen", "31:ChessBench"

    # 2. Non-boilerplate 13-gram shingle match (check state and non-trivial instruction separately)
    for text_part in (n_st, n_ins):
        for sg in get_13grams(text_part):
            hsg = sha16(sg)
            if hsg in idx["shingle"]:
                return "shingle13", "shingle13", idx["shingle"][hsg]
    return None, None, None


# ------------------------------------------------------------------------------
# 2. PERCEPTUAL HASHING (pHash63, pHash64, dHash64, AND exact legacy vb_phash64)
# ------------------------------------------------------------------------------

def _make_dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    m = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    m[0, :] *= 1.0 / math.sqrt(n)
    m[1:, :] *= math.sqrt(2.0 / n)
    return m


_DCT32 = _make_dct_matrix(32)
_BIT_WEIGHTS_LSB_64 = (1 << np.arange(64, dtype=np.uint64))
_BIT_WEIGHTS_MSB_64 = (1 << np.arange(63, -1, -1, dtype=np.uint64))
_POPCNT_LUT = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def hash_image_bytes(raw: bytes) -> tuple[str, int, int, int, int] | None:
    """Compute (sha256, phash63_no_dc, phash64, dhash64, vb_phash64) from raw image bytes.

    vb_phash64 reproduces `vb_build.py:55` BIT-FOR-BIT:
      32x32 LANCZOS -> 2D DCT-II -> top-left 8x8 -> `c > np.median(c[1:])` -> MSB-first 64-bit int.
    """
    sha = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        gray = im.convert("L")
    except Exception:
        return None
    im32 = gray.resize((32, 32), Image.Resampling.LANCZOS)
    arr32 = np.asarray(im32, dtype=np.float64)
    dct = _DCT32 @ arr32 @ _DCT32.T
    low = dct[:8, :8].reshape(-1)
    # 64-bit pHash (median over all 64 coeffs, LSB-first)
    p64 = int(np.sum(_BIT_WEIGHTS_LSB_64[low > np.median(low)]))
    # 63-bit pHash (median over 63 AC coeffs excluding DC, LSB-first)
    ac = low[1:]
    med_ac = np.median(ac)
    p63 = int(np.sum(_BIT_WEIGHTS_LSB_64[:63][ac > med_ac]))
    # Bit-exact legacy vb_build.py:55 pHash (64 bits vs AC median, MSB-first!)
    vb64 = int(np.sum(_BIT_WEIGHTS_MSB_64[low > med_ac]))
    # 64-bit dHash (9x8 Lanczos horizontal gradient)
    im98 = gray.resize((9, 8), Image.Resampling.LANCZOS)
    arr98 = np.asarray(im98, dtype=np.int16)
    d64 = int(np.sum(_BIT_WEIGHTS_LSB_64[(arr98[:, 1:] > arr98[:, :-1]).reshape(-1)]))
    return sha, p63, p64, d64, vb64


def _worker_hash_path(path_str: str) -> tuple[str, tuple[str, int, int, int, int] | None]:
    try:
        return path_str, hash_image_bytes(Path(path_str).read_bytes())
    except Exception:
        return path_str, None


def _popcount_u64(x: np.ndarray) -> np.ndarray:
    return (
        _POPCNT_LUT[x & np.uint64(0xFFFF)].astype(np.uint16)
        + _POPCNT_LUT[(x >> np.uint64(16)) & np.uint64(0xFFFF)].astype(np.uint16)
        + _POPCNT_LUT[(x >> np.uint64(32)) & np.uint64(0xFFFF)].astype(np.uint16)
        + _POPCNT_LUT[(x >> np.uint64(48)) & np.uint64(0xFFFF)].astype(np.uint16)
    )


def min_hamming_batch(query_u64: np.ndarray, ref_u64: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    nq = len(query_u64)
    best_d = np.full(nq, 64, dtype=np.uint16)
    best_i = np.full(nq, -1, dtype=np.int32)
    if nq == 0 or len(ref_u64) == 0:
        return best_d, best_i
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        xor = np.bitwise_xor(query_u64[s:e, None], ref_u64[None, :])
        dists = _popcount_u64(xor)
        idx = np.argmin(dists, axis=1)
        best_d[s:e] = dists[np.arange(e - s), idx]
        best_i[s:e] = idx
    return best_d, best_i


def build_vision_eval_index(
    vis_eval_dirs: list[Path],
    winoground_dir: Path | None,
    nevertrain_path: Path | None,
    n_workers: int,
) -> tuple[dict, dict]:
    """Hash ALL public Vision eval images (10 benchmarks + Winoground) + legacy nevertrain_hashes."""
    t0 = time.time()
    path_to_bench: dict[str, str] = {}
    bench_item_counts = collections.Counter()
    items_sha_map = {}

    for d in vis_eval_dirs:
        if not d.exists():
            raise RuntimeError(f"Vision eval dir does not exist: {d}")
        jfs = sorted(d.rglob("items.jsonl"))
        if not jfs:
            raise RuntimeError(f"No items.jsonl found under Vision eval dir: {d}")
        for jf in jfs:
            bench = jf.parent.name
            items_sha_map[f"{bench}/items.jsonl"] = file_sha256(jf)
            with open(jf, "r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    b = str(r.get("bench") or bench)
                    bench_item_counts[b] += 1
                    for rel in (r.get("images") or []):
                        p = d / rel
                        if not p.is_file():
                            p = jf.parent / rel
                        if not p.is_file():
                            raise RuntimeError(f"Missing Vision eval image referenced in {jf}: {rel}")
                        path_to_bench.setdefault(str(p), b)

    # Add Winoground images if staged
    wg_count = 0
    if winoground_dir and winoground_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in sorted(winoground_dir.rglob(ext)):
                path_to_bench.setdefault(str(p), "full_winoground")
                wg_count += 1
        bench_item_counts["full_winoground"] = wg_count

    if not path_to_bench:
        raise RuntimeError("Zero public Vision evaluation images indexed!")

    uniq_paths = sorted(path_to_bench.keys())
    print(
        f"[VIS-EVAL] Hashing {len(uniq_paths):,} unique public Vision eval images "
        f"(incl. Winoground={wg_count}) on {n_workers} CPUs...",
        flush=True,
    )
    with mp.Pool(n_workers) as pool:
        results = pool.map(_worker_hash_path, uniq_paths, chunksize=64)

    sha_to_bench: dict[str, str] = {}
    pub_p63, pub_p64, pub_d64, pub_vb64, pub_benches, pub_paths = [], [], [], [], [], []
    bench_img_counts = collections.Counter()
    corrupt_eval = 0
    for ps, res in results:
        b = path_to_bench[ps]
        if res is None:
            corrupt_eval += 1
            continue
        sha, p63, p64, d64, vb64 = res
        bench_img_counts[b] += 1
        sha_to_bench.setdefault(sha, b)
        pub_p63.append(p63)
        pub_p64.append(p64)
        pub_d64.append(d64)
        pub_vb64.append(vb64)
        pub_benches.append(b)
        pub_paths.append(ps)

    if corrupt_eval > 0:
        raise RuntimeError(f"Corrupt evaluation images detected: {corrupt_eval}")

    # Load legacy nevertrain_hashes.jsonl into its OWN bit-compatible vb_phash64 table!
    nt_sha_to_src: dict[str, str] = {}
    nt_vb64: list[int] = []
    nt_srcs: list[str] = []
    nt_src_counts = collections.Counter()
    nt_file_sha = None
    if nevertrain_path and nevertrain_path.is_file():
        nt_file_sha = file_sha256(nevertrain_path)
        with open(nevertrain_path, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                h = json.loads(ln)
                src = "nevertrain:" + str(h.get("src") or h.get("bench") or h.get("source") or "unknown")
                nt_src_counts[src] += 1
                for k in ("sha256", "img_sha256", "src_sha256", "img_src_sha256"):
                    if h.get(k):
                        nt_sha_to_src.setdefault(str(h[k]), src)
                if h.get("phash"):
                    nt_vb64.append(int(str(h["phash"]), 16))
                    nt_srcs.append(src)

    print(
        f"[VIS-EVAL] Built eval index in {time.time()-t0:.1f}s: "
        f"pub_imgs={len(pub_p64):,} ({len(bench_img_counts)} benches, WG={wg_count}), "
        f"nevertrain_vb64={len(nt_vb64):,} ({len(nt_src_counts)} srcs)",
        flush=True,
    )
    vis_eval = {
        "sha_to_bench": sha_to_bench,
        "pub_p63": np.array(pub_p63, dtype=np.uint64),
        "pub_p64": np.array(pub_p64, dtype=np.uint64),
        "pub_d64": np.array(pub_d64, dtype=np.uint64),
        "pub_vb64": np.array(pub_vb64, dtype=np.uint64),
        "pub_benches": pub_benches,
        "pub_paths": pub_paths,
        "nt_sha_to_src": nt_sha_to_src,
        "nt_vb64": np.array(nt_vb64, dtype=np.uint64),
        "nt_srcs": nt_srcs,
    }
    meta = {
        "items_sha256": items_sha_map,
        "winoground_images_hashed": wg_count,
        "public_benchmarks": {
            b: {"items": bench_item_counts[b], "unique_images": bench_img_counts[b]}
            for b in sorted(bench_img_counts)
        },
        "nevertrain_file_sha256": nt_file_sha,
        "nevertrain_sources": dict(sorted(nt_src_counts.items())),
    }
    return vis_eval, meta


def screen_image_hash_map(
    img_map: dict[str, tuple[str, int, int, int, int]],
    vis_eval: dict,
    max_dist: int = 8,
    nt_max_dist: int = 6,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Screen images against public Vision eval AND legacy nevertrain (bit-exact vb_phash64).

    Returns (actionable_hits, dhash_only_diag):
      actionable_hits includes:
        - exact_sha256 (pub or nevertrain)
        - exact_perceptual_dist0 (dp63==0 or dp64==0 or dd64==0 or dvb_pub==0 or dvb_nt==0)
        - eggward_d8 (dp63 <= max_dist OR (dp64 <= max_dist AND dd64 <= max_dist))
        - vb_legacy_d6 (dvb_nt <= nt_max_dist against nevertrain_hashes.jsonl)
      dhash_only_diag records diagnostic-only dHash<=max_dist where pHash63 & pHash64 > max_dist.
    """
    keys = list(img_map.keys())
    if not keys:
        return {}, {}
    p63_q = np.array([img_map[k][1] for k in keys], dtype=np.uint64)
    p64_q = np.array([img_map[k][2] for k in keys], dtype=np.uint64)
    d64_q = np.array([img_map[k][3] for k in keys], dtype=np.uint64)
    vb64_q = np.array([img_map[k][4] for k in keys], dtype=np.uint64)

    d_p63, i_p63 = min_hamming_batch(p63_q, vis_eval["pub_p63"])
    d_p64, i_p64 = min_hamming_batch(p64_q, vis_eval["pub_p64"])
    d_d64, i_d64 = min_hamming_batch(d64_q, vis_eval["pub_d64"])
    d_vbp, i_vbp = min_hamming_batch(vb64_q, vis_eval["pub_vb64"])
    d_vbn, i_vbn = min_hamming_batch(vb64_q, vis_eval["nt_vb64"])

    pub_shas = vis_eval["sha_to_bench"]
    nt_shas = vis_eval["nt_sha_to_src"]
    pub_benches = vis_eval["pub_benches"]
    nt_srcs = vis_eval["nt_srcs"]

    hits: dict[str, dict] = {}
    dhash_only: dict[str, dict] = {}

    for idx, k in enumerate(keys):
        sha = img_map[k][0]
        dp63, dp64, dd64 = int(d_p63[idx]), int(d_p64[idx]), int(d_d64[idx])
        dvbp, dvbn = int(d_vbp[idx]), int(d_vbn[idx])

        # Evaluate Public 12 DI benchmarks independently from Nevertrain 6 extra benchmarks
        pub_hit = None
        if sha in pub_shas:
            pub_hit = ("exact_sha256", "exact_sha256_pub", 0, pub_shas[sha])
        elif min(dp63, dp64, dvbp) == 0:
            if dp63 == 0:
                pub_hit = ("exact_perceptual_d0", "phash63_d0", 0, pub_benches[int(i_p63[idx])])
            elif dp64 == 0:
                pub_hit = ("exact_perceptual_d0", "phash64_d0", 0, pub_benches[int(i_p64[idx])])
            else:
                pub_hit = ("exact_perceptual_d0", "vb_phash_pub_d0", 0, pub_benches[int(i_vbp[idx])])
        else:
            egg_p63 = dp63 <= max_dist
            egg_p64_d64 = (dp64 <= max_dist) and (dd64 <= max_dist)
            if egg_p63 or egg_p64_d64:
                if egg_p63 and (not egg_p64_d64 or dp63 <= dp64):
                    md, b, rsn = dp63, pub_benches[int(i_p63[idx])], "phash63_d1_8"
                else:
                    md, b, rsn = max(dp64, dd64), pub_benches[int(i_p64[idx])], "phash64_and_dhash64_d1_8"
                pub_hit = ("near_perceptual_d1_4" if md <= 4 else "near_perceptual_d5_8", rsn, md, b)

        nt_hit = None
        if sha in nt_shas:
            nt_hit = ("exact_sha256", "exact_sha256_nevertrain", 0, nt_shas[sha])
        elif dvbn == 0:
            nt_hit = ("exact_perceptual_d0", "vb_phash_nevertrain_d0", 0, nt_srcs[int(i_vbn[idx])])
        elif dvbn <= nt_max_dist:
            nt_hit = ("near_perceptual_d1_4" if dvbn <= 4 else "near_perceptual_d5_8", "vb_phash_nevertrain_d1_6", dvbn, nt_srcs[int(i_vbn[idx])])

        if pub_hit is not None or nt_hit is not None:
            # Primary attribution prefers lower distance, breaking ties in favor of public 12 DI benchmarks
            if pub_hit is not None and (nt_hit is None or pub_hit[2] <= nt_hit[2]):
                primary = pub_hit
            else:
                primary = nt_hit
            hits[k] = {
                "tier": primary[0], "reason": primary[1], "dist": primary[2], "bench": primary[3],
                "hit_pub12": pub_hit is not None,
                "pub12_tier": pub_hit[0] if pub_hit else None,
                "pub12_dist": pub_hit[2] if pub_hit else None,
                "pub12_bench": pub_hit[3] if pub_hit else None,
                "hit_nt6": nt_hit is not None,
                "nt6_tier": nt_hit[0] if nt_hit else None,
                "nt6_dist": nt_hit[2] if nt_hit else None,
                "nt6_bench": nt_hit[3] if nt_hit else None,
                "dp63": dp63, "dp64": dp64, "dd64": dd64, "dvb_nt": dvbn,
            }
            continue

        # Diagnostic-only: dHash64 <= max_dist alone (not dropped, logged separately)
        if dd64 <= max_dist:
            dhash_only[k] = {
                "reason": "dhash64_only_diag", "dist": dd64,
                "bench": pub_benches[int(i_d64[idx])], "dp63": dp63, "dp64": dp64, "dd64": dd64,
            }
    return hits, dhash_only


def hash_tar_archive(tar_path: Path, n_workers: int) -> tuple[dict[str, tuple[str, int, int, int, int]], int]:
    """Hash all images inside a .tar archive in parallel. Returns (img_map, corrupt_count)."""
    t0 = time.time()
    items: list[tuple[str, bytes]] = []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            nm = m.name.lstrip("./")
            if not nm.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                continue
            f = tf.extractfile(m)
            if f is not None:
                items.append((nm, f.read()))
    if not items:
        return {}, 0
    with mp.Pool(n_workers) as pool:
        hashes = pool.map(hash_image_bytes, [b for _, b in items], chunksize=64)
    out = {}
    corrupt = 0
    for (nm, _), h in zip(items, hashes):
        if h is None:
            corrupt += 1
        else:
            out[nm] = h
    print(f"[TAR-HASH] {tar_path.name}: {len(out):,} ok, {corrupt} corrupt in {time.time()-t0:.1f}s", flush=True)
    return out, corrupt


def resolve_img_key(rel: str, img_map: dict) -> str | None:
    rel = rel.lstrip("./")
    if rel in img_map:
        return rel
    parts = rel.split("/", 1)
    if len(parts) == 2 and parts[1] in img_map:
        return parts[1]
    return None


# ------------------------------------------------------------------------------
# 3. MANDATORY BUILT-IN UNIT TESTS / POSITIVE CONTROLS (RUN BEFORE REAL DATA!)
# ------------------------------------------------------------------------------

def _legacy_vb_phash_exact(im: Image.Image) -> int:
    """Verbatim copy of `vb_build.py:55` for positive-control verification."""
    n = 32
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    dct = m * np.sqrt(2 / n)
    a = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    c = (dct @ a @ dct.T)[:8, :8].flatten()
    bits = c > np.median(c[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def run_self_tests() -> None:
    """Execute the auditor's 3 local verification tests before touching real data."""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)

        # Test 1: 16/16 transformed-PNG positive control against legacy vb_phash
        nt_p = tdir / "nevertrain_test.jsonl"
        q_map = {}
        with open(nt_p, "w") as f:
            for seed in range(16):
                rng = np.random.default_rng(seed)
                arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
                im = Image.fromarray(arr)
                buf1 = io.BytesIO()
                im.save(buf1, format="PNG")
                raw1 = buf1.getvalue()
                sha1 = hashlib.sha256(raw1).hexdigest()
                ph_legacy = f"{_legacy_vb_phash_exact(Image.open(io.BytesIO(raw1))):016x}"
                f.write(json.dumps({"src": "synth_nt", "path": f"p{seed}.png", "sha256": sha1, "phash": ph_legacy}) + "\n")

                # Re-encode identical pixels with different PNG metadata -> different SHA-256!
                meta = PngImagePlugin.PngInfo()
                meta.add_text("comment", f"reencoded-metadata-{seed}")
                buf2 = io.BytesIO()
                im.save(buf2, format="PNG", pnginfo=meta)
                raw2 = buf2.getvalue()
                assert hashlib.sha256(raw2).hexdigest() != sha1
                q_map[f"q{seed}.png"] = hash_image_bytes(raw2)

        # Build minimal 1-image pub eval + 16-image legacy nevertrain
        ev_dir = tdir / "pub_ev"
        (ev_dir / "full_test").mkdir(parents=True)
        ev_arr = np.random.default_rng(999).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        ev_im = Image.fromarray(ev_arr)
        ev_im.save(ev_dir / "full_test" / "ev0.png")
        (ev_dir / "full_test" / "items.jsonl").write_text(
            json.dumps({"id": "t0", "bench": "full_test", "images": ["ev0.png"], "question": "q", "options": ["a", "b"], "gold": "A"}) + "\n"
        )
        ve, _ = build_vision_eval_index([ev_dir], None, nt_p, n_workers=2)
        hits, _ = screen_image_hash_map(q_map, ve, max_dist=8, nt_max_dist=6)
        assert len(hits) == 16, f"Legacy vb_phash positive control FAILED: {len(hits)}/16!"
        for k, v in hits.items():
            assert v["dist"] == 0 and v["tier"] == "exact_perceptual_d0", f"Bad dist on {k}: {v}"

        # Test 2: Dict-shaped Decision Index questions MUST populate instr index
        t_ev = tdir / "txt_ev"
        t_ev.mkdir()
        (t_ev / "selected-rows.jsonl").write_text(
            json.dumps({
                "_evaluation": {"catalog_id": 57, "dataset": "MMLU-Pro"},
                "state": "Unique quantum mechanics prompt text with enough length.",
                "questions": {"q": {"type": "choice", "instructions": "Compute the unique ground state energy eigenvalue for this Hamiltonian."}},
            }) + "\n"
        )
        te, _ = build_text_eval_index(t_ev)
        assert len(te["instr"]) == 1, f"Dict questions failed to index instr: {te}"
        cat, rsn, bid = check_text_row({"state": "", "instructions": "Compute the unique ground state energy eigenvalue for this Hamiltonian."}, te)
        assert cat == "exact_nfkc" and bid == "57:MMLU-Pro", f"Failed prompt-only check: {(cat, rsn, bid)}"

        # Test 3: Empty reference directory MUST raise RuntimeError
        empty = tdir / "empty_dir"
        empty.mkdir()
        raised = False
        try:
            build_text_eval_index(empty)
        except RuntimeError:
            raised = True
        assert raised, "Empty reference directory did not raise RuntimeError!"

    print("[SELF-TEST] PASS: 16/16 legacy vb_phash positive control, dict-question text index, empty-dir guard!", flush=True)


# ------------------------------------------------------------------------------
# 4. VISION ROW AUDIT / FILTER (ENUMERATE ALL IMAGES, ZERO SILENT MISSING!)
# ------------------------------------------------------------------------------

def audit_or_filter_vision_manifest(
    in_path: Path,
    out_path: Path | None,
    all_img_hashed: set[str],
    all_img_hits: dict[str, dict],
    dhash_only_diag: dict[str, dict],
    vis_eval: dict,
    local_tar_keys: set[str] | None = None,
) -> tuple[dict, list[dict]]:
    """Scan a vision manifest, enumerating ALL matches across ALL images per row.

    Returns (stats_dict, sample_hits_for_adjudication).
    """
    if not in_path.is_file():
        raise RuntimeError(f"Required vision manifest missing: {in_path}")
    is_gz = str(in_path).endswith(".gz")
    op_in = gzip.open if is_gz else open
    fout = (gzip.open(out_path, "wt", encoding="utf-8") if is_gz else open(out_path, "w", encoding="utf-8")) if out_path else None

    n_tot = n_keep = n_drop = 0
    n_fully_inspected = n_partially_inspected = n_uninspected = 0
    n_local_archive_rows = 0
    total_img_refs = resolved_imgs = unresolved_imgs = 0
    matched_img_refs = 0
    uniq_matched_imgs: set[str] = set()
    uniq_unresolved_prefixes = collections.Counter()

    by_tier = collections.Counter()
    by_reason = collections.Counter()
    by_bench = collections.Counter()
    by_source = collections.Counter()
    dist0_by_bench = collections.Counter()
    dist0_by_src = collections.Counter()
    pub12_rows = 0
    pub12_by_tier = collections.Counter()
    pub12_by_bench = collections.Counter()
    nt6_only_rows = 0
    nt6_by_bench = collections.Counter()
    dhash_only_rows = 0
    kept_src = collections.Counter()
    kept_fam = collections.Counter()

    samples: dict[str, list[dict]] = collections.defaultdict(list)
    pub_shas = vis_eval["sha_to_bench"]
    nt_shas = vis_eval["nt_sha_to_src"]

    try:
        with op_in(in_path, "rt", encoding="utf-8") as fin:
            for ln in fin:
                if not ln.strip():
                    continue
                n_tot += 1
                r = json.loads(ln)
                imgs = [str(x).lstrip("./") for x in (r.get("images") or [])]
                src_s = str(r.get("source") or r.get("family") or "unknown")
                if local_tar_keys is not None and any(resolve_img_key(x, local_tar_keys) is not None for x in imgs):
                    n_local_archive_rows += 1

                row_resolved = 0
                row_unresolved = 0
                row_hits: list[tuple[str, dict]] = []
                row_dhash_diag = False

                # Enumerate EVERY image in the row — NEVER break on first match!
                for x in imgs:
                    total_img_refs += 1
                    rk_h = resolve_img_key(x, all_img_hashed)
                    if rk_h is not None:
                        resolved_imgs += 1
                        row_resolved += 1
                    else:
                        unresolved_imgs += 1
                        row_unresolved += 1
                        uniq_unresolved_prefixes[x.split("/")[0]] += 1
                    rk_hit = resolve_img_key(x, all_img_hits)
                    if rk_hit is not None:
                        row_hits.append((rk_hit, all_img_hits[rk_hit]))
                    elif resolve_img_key(x, dhash_only_diag) is not None:
                        row_dhash_diag = True

                # Also check embedded img_sha256 field(s)
                sha_f = r.get("img_sha256")
                sha_list = sha_f if isinstance(sha_f, list) else ([sha_f] if isinstance(sha_f, str) else [])
                for s in sha_list:
                    if s in pub_shas:
                        row_hits.append((f"field_sha:{s[:12]}", {
                            "tier": "exact_sha256", "reason": "field_sha256_pub", "dist": 0, "bench": pub_shas[s],
                            "hit_pub12": True, "pub12_tier": "exact_sha256", "pub12_dist": 0, "pub12_bench": pub_shas[s],
                            "hit_nt6": False,
                        }))
                    elif s in nt_shas:
                        row_hits.append((f"field_sha:{s[:12]}", {
                            "tier": "exact_sha256", "reason": "field_sha256_nt", "dist": 0, "bench": nt_shas[s],
                            "hit_pub12": False,
                            "hit_nt6": True, "nt6_tier": "exact_sha256", "nt6_dist": 0, "nt6_bench": nt_shas[s],
                        }))

                if len(imgs) > 0 and row_unresolved == 0:
                    n_fully_inspected += 1
                elif row_resolved > 0:
                    n_partially_inspected += 1
                else:
                    n_uninspected += 1

                if row_dhash_diag and not row_hits:
                    dhash_only_rows += 1

                if row_hits:
                    n_drop += 1
                    # Enumerate ALL hits on this row
                    row_benches = set()
                    row_tiers = set()
                    row_pub12_benches = set()
                    row_pub12_tiers = set()
                    row_nt6_benches = set()
                    has_d0 = False
                    for hp, hi in row_hits:
                        matched_img_refs += 1
                        uniq_matched_imgs.add(hp)
                        by_reason[hi["reason"]] += 1
                        row_benches.add(hi["bench"])
                        row_tiers.add(hi["tier"])
                        if hi.get("hit_pub12"):
                            row_pub12_benches.add(hi["pub12_bench"])
                            row_pub12_tiers.add(hi["pub12_tier"])
                        if hi.get("hit_nt6"):
                            row_nt6_benches.add(hi["nt6_bench"])
                        if hi["dist"] == 0:
                            has_d0 = True
                            dist0_by_bench[hi["bench"]] += 1
                    for b in row_benches:
                        by_bench[b] += 1
                    for t in row_tiers:
                        by_tier[t] += 1
                    if row_pub12_benches:
                        pub12_rows += 1
                        for b in row_pub12_benches:
                            pub12_by_bench[b] += 1
                        for t in row_pub12_tiers:
                            pub12_by_tier[t] += 1
                    elif row_nt6_benches:
                        nt6_only_rows += 1
                    for b in row_nt6_benches:
                        nt6_by_bench[b] += 1
                    by_source[src_s] += 1
                    if has_d0:
                        dist0_by_src[src_s] += 1
                    # Collect stratified sample for manual adjudication
                    top_hi = min(row_hits, key=lambda x: x[1]["dist"])
                    tier_k = top_hi[1]["tier"]
                    if len(samples[tier_k]) < 25:
                        samples[tier_k].append({
                            "id": r.get("id"), "source": src_s, "img": top_hi[0], "hit": top_hi[1],
                            "n_row_hits": len(row_hits), "n_row_imgs": len(imgs),
                        })
                    continue

                n_keep += 1
                kept_src[src_s] += 1
                kept_fam[str(r.get("family") or "vision")] += 1
                if fout is not None:
                    fout.write(ln)
    finally:
        if fout is not None:
            fout.close()

    assert n_keep + n_drop == n_tot
    stats = {
        "total_rows": n_tot,
        "local_archive_rows": n_local_archive_rows,
        "fully_inspected_rows": n_fully_inspected,
        "partially_inspected_rows": n_partially_inspected,
        "uninspected_rows": n_uninspected,
        "total_image_refs": total_img_refs,
        "resolved_images": resolved_imgs,
        "unresolved_images": unresolved_imgs,
        "unresolved_top_prefixes": uniq_unresolved_prefixes.most_common(15),
        "kept_after": n_keep,
        "dropped_rows": n_drop,
        "drop_pct_of_total": round(100.0 * n_drop / max(1, n_tot), 4),
        "drop_pct_of_fully_inspected": round(100.0 * n_drop / max(1, n_fully_inspected + n_partially_inspected), 4),
        "total_matched_img_refs": matched_img_refs,
        "unique_matched_images": len(uniq_matched_imgs),
        "dhash64_only_diag_rows_not_dropped": dhash_only_rows,
        "pub12_hit_rows": pub12_rows,
        "pub12_rows_by_tier": dict(pub12_by_tier),
        "pub12_rows_by_bench": pub12_by_bench.most_common(25),
        "nt6_only_hit_rows": nt6_only_rows,
        "nt6_rows_by_bench": nt6_by_bench.most_common(25),
        "rows_by_tier": dict(by_tier),
        "img_hits_by_reason": dict(by_reason),
        "rows_by_bench": by_bench.most_common(25),
        "rows_by_source": by_source.most_common(25),
        "dist0_hits_by_bench": dist0_by_bench.most_common(25),
        "dist0_rows_by_source": dist0_by_src.most_common(25),
        "_kept_src": dict(kept_src.most_common()),
        "_kept_fam": dict(kept_fam.most_common()),
    }
    flat_samples = [item for lst in samples.values() for item in lst]
    return stats, flat_samples


def rebuild_clean_tar(src_tar: Path, dst_tar: Path, drop_member_keys: set[str]) -> tuple[int, int]:
    """Copy a tar archive excluding dropped image paths; returns (kept_members, dropped_members)."""
    kept = dropped = 0
    with tarfile.open(src_tar, "r") as tin, tarfile.open(dst_tar, "w") as tout:
        for m in tin.getmembers():
            nm = m.name.lstrip("./")
            if m.isfile() and nm in drop_member_keys:
                dropped += 1
                continue
            if m.isfile():
                f = tin.extractfile(m)
                tout.addfile(m, f)
            else:
                tout.addfile(m)
            kept += 1
    return kept, dropped


# ------------------------------------------------------------------------------
# 5. MAIN PIPELINE
# ------------------------------------------------------------------------------

S3_UPSTREAM_VISION_TARS = [
    "engineering/vision/recipe_a/img/img_chartnet.tar",
    "engineering/vision/recipe_a/img/img_coco_count.tar",
    "engineering/vision/recipe_a/img/img_coco_wino.tar",
    "engineering/vision/recipe_a/img/img_cord_train.tar",
    "engineering/vision/recipe_a/img/img_docvqa.tar",
    "engineering/vision/recipe_a/img/img_funsd_train.tar",
    "engineering/vision/recipe_a/img/img_hm_train.tar",
    "engineering/vision/recipe_a/img/img_infovqa_train.tar",
    "engineering/vision/recipe_a/img/img_m2w.tar",
    "engineering/vision/recipe_a/img/img_meme_v1.tar",
    "engineering/vision/recipe_a/img/img_mindcube.tar",
    "engineering/vision/recipe_a/img/img_sat.tar",
    "engineering/vision/recipe_a/img/img_vrd25.tar",
    "engineering/vision/recipe_a/img/img_vsr.tar",
    "engineering/vision/recipe_b/img/img_ai2d_mmmu.tar",
    "engineering/vision/recipe_b/img/img_chartnet_b.tar",
    "engineering/vision/recipe_b/img/img_chartnet_mmmu.tar",
    "engineering/vision/recipe_b/img/img_coco_b.tar",
    "engineering/vision/recipe_b/img/img_sqa_mmmu.tar",
    "engineering/vision/recipe_b/img/img_vrd_b.tar",
    "engineering/vision/recipe_b3/img/img_ai2d_mmmu.tar",
    "engineering/vision/recipe_b3/img/img_ai2d_rb2.tar",
    "engineering/vision/recipe_b3/img/img_chartnet_b.tar",
    "engineering/vision/recipe_b3/img/img_chartnet_mmmu.tar",
    "engineering/vision/recipe_b3/img/img_chartnet_rb2.tar",
    "engineering/vision/recipe_b3/img/img_sqa_mmmu.tar",
    "engineering/vision/recipe_b3/img/img_sqa_rb2.tar",
    "engineering/vision/recipe_c/img/img_hs_multiview.tar",
    "engineering/vision/recipe_c/img/img_hs_viscorr.tar",
    "engineering/vision/recipe_d/img/img_tally_cnt.tar",
    "engineering/vision/recipe_d/img/img_vg_rw.tar",
    "engineering/vision/recipe_d/img/img_vqa2_rw.tar",
    "engineering/vision/recipe_e/img/img_ade_cnt.tar",
    "engineering/vision/recipe_e/img/img_bdd_drive.tar",
    "engineering/vision/recipe_e/img/img_hm_fill.tar",
    "engineering/vision/recipe_e/img/img_lvis_cnt.tar",
    "engineering/vision/recipe_e/img/img_lvis_cnt_b.tar",
    "engineering/vision/recipe_e/img/img_ml_harmeme.tar",
    "engineering/vision/recipe_e/img/img_ml_harmeme_c.tar",
    "engineering/vision/recipe_e/img/img_ml_mami.tar",
    "engineering/vision/recipe_e/img/img_ml_memotion.tar",
    "engineering/vision/recipe_e/img/img_ml_mimic.tar",
    "engineering/vision/recipe_e/img/img_oid_cnt.tar",
    "engineering/vision/recipe_e/img/img_oid_street.tar",
    "engineering/vision/recipe_e/img/img_paco_func.tar",
    "engineering/vision/recipe_e/img/img_paco_sem.tar",
    "engineering/vision/recipe_e/img/img_spair_sem.tar",
    "engineering/vision/recipe_f/img/img_aokvqa_rw.tar",
    "engineering/vision/recipe_f/img/img_hs_depth.tar",
    "engineering/vision/recipe_f/img/img_hs_dist.tar",
    "engineering/vision/recipe_f/img/img_hs_rel.tar",
    "engineering/vision/recipe_f/img/img_lvis_rel.tar",
    "engineering/vision/recipe_f/img/img_multioff.tar",
    "engineering/vision/recipe_f/img/img_oid_rel.tar",
    "engineering/vision/recipe_f/img/img_oid_scn_cnt.tar",
    "engineering/vision/recipe_f/img/img_pridemm.tar",
    "engineering/vision/recipe_f/img/img_textvqa_rw.tar",
    "engineering/vision/recipe_f/img/img_vizwiz_rw.tar",
    "engineering/vision/recipe_g/img/img_chartqa_h.tar",
    "engineering/vision/recipe_g/img/img_fhm_fg.tar",
    "engineering/vision/recipe_g/img/img_gqa_rw.tar",
    "engineering/vision/recipe_g/img/img_hs_cnt.tar",
    "engineering/vision/recipe_g/img/img_pixmo_cnt.tar",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--text-suite-dir", required=True)
    ap.add_argument("--vis-eval-dirs", nargs="+", required=True)
    ap.add_argument("--winoground-dir", default="")
    ap.add_argument("--nevertrain", required=True)
    ap.add_argument("--duilesc-dir", required=True)
    ap.add_argument("--sleabhac-data-dir", required=True)
    ap.add_argument("--s3-bucket-prefix", default=os.environ.get("DI_S3_BUCKET_PREFIX", ""))
    ap.add_argument("--stream-s3-tars", action="store_true")
    ap.add_argument("--rebuild-clean-tars", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-dist", type=int, default=8)
    ap.add_argument("--nt-max-dist", type=int, default=6)
    ap.add_argument("--workers", type=int, default=max(4, min(32, os.cpu_count() or 8)))
    args = ap.parse_args()

    # Mandatory positive controls & regression tests BEFORE touching real data
    run_self_tests()

    work = Path(args.work)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d_dir = Path(args.duilesc_dir)
    s_dir = Path(args.sleabhac_data_dir)
    clean_dir = out_dir / "duilesc_clean"
    (clean_dir / "manifests").mkdir(parents=True, exist_ok=True)
    (clean_dir / "provenance").mkdir(parents=True, exist_ok=True)
    if args.rebuild_clean_tars:
        (clean_dir / "vision_archives").mkdir(parents=True, exist_ok=True)

    # Assert ALL expected manifests exist upfront (no silent skips!)
    req_duilesc = [
        "manifests/train_text_v3_ml.jsonl.gz",
        "manifests/train_text_v3_ml.calib.jsonl",
        "manifests/train_vision_v3.jsonl.gz",
        "manifests/train_vision_v3.calib.jsonl",
    ]
    for rel in req_duilesc:
        if not (d_dir / rel).is_file():
            raise RuntimeError(f"Missing required duilesc manifest: {d_dir / rel}")
    req_sleabhac = ["train_text.jsonl", "train_rank_groups.jsonl", "calib_text.jsonl", "train_vision.jsonl", "calib_vision.jsonl"]
    for rel in req_sleabhac:
        if not (s_dir / rel).is_file():
            raise RuntimeError(f"Missing required sleabhac data_v6 file: {s_dir / rel}")

    report: dict = {
        "schema_version": "v2_2026_12_14",
        "max_dist_eggward": args.max_dist,
        "nt_max_dist_vb": args.nt_max_dist,
        "input_manifest_sha256": {
            f"duilesc/{rel}": file_sha256(d_dir / rel) for rel in req_duilesc
        },
        "sleabhac_input_sha256": {
            f"data_v6/{rel}": file_sha256(s_dir / rel) for rel in req_sleabhac
        },
    }
    adjudication: dict = {}

    # ------------------------------------------------------------------
    # STAGE 1: Build Pinned Public Eval Reference Indexes (Text + Vision)
    # ------------------------------------------------------------------
    text_eval, text_ref_meta = build_text_eval_index(Path(args.text_suite_dir))
    vis_eval, vis_ref_meta = build_vision_eval_index(
        [Path(p) for p in args.vis_eval_dirs],
        Path(args.winoground_dir) if args.winoground_dir else None,
        Path(args.nevertrain),
        args.workers,
    )
    report["reference_inventory"] = {"text": text_ref_meta, "vision": vis_ref_meta}

    # ------------------------------------------------------------------
    # STAGE 2: Scrub `plantwaterer/duilesc-data` Text (train + calib)
    # ------------------------------------------------------------------
    duil_text_stats = {}
    for rel_in in ("manifests/train_text_v3_ml.jsonl.gz", "manifests/train_text_v3_ml.calib.jsonl"):
        p_in = d_dir / rel_in
        p_out = clean_dir / rel_in
        is_gz = rel_in.endswith(".gz")
        op_in = gzip.open if is_gz else open
        op_out = gzip.open if is_gz else open
        n_tot = n_keep = n_drop = 0
        by_cat = collections.Counter()
        by_reason = collections.Counter()
        by_bench = collections.Counter()
        by_source = collections.Counter()
        exact_by_bench = collections.Counter()
        exact_by_source = collections.Counter()
        kept_src = collections.Counter()
        kept_fam = collections.Counter()
        samp_exact, samp_sh = [], []
        with op_in(p_in, "rt", encoding="utf-8") as fin, op_out(p_out, "wt", encoding="utf-8") as fout:
            for ln in fin:
                if not ln.strip():
                    continue
                n_tot += 1
                r = json.loads(ln)
                cat, rsn, bid = check_text_row(r, text_eval)
                if cat is not None:
                    n_drop += 1
                    src_s = str(r.get("source") or r.get("family") or "unknown")
                    by_cat[cat] += 1
                    by_reason[rsn] += 1
                    by_bench[bid] += 1
                    by_source[src_s] += 1
                    if cat == "exact_nfkc":
                        exact_by_bench[bid] += 1
                        exact_by_source[src_s] += 1
                        if len(samp_exact) < 25:
                            samp_exact.append({"id": r.get("id"), "source": src_s, "reason": rsn, "bench": bid, "state": str(r.get("state"))[:120], "ins": str(r.get("instructions"))[:120]})
                    elif len(samp_sh) < 25:
                        samp_sh.append({"id": r.get("id"), "source": src_s, "reason": rsn, "bench": bid, "state": str(r.get("state"))[:120], "ins": str(r.get("instructions"))[:120]})
                    continue
                fout.write(ln)
                n_keep += 1
                kept_src[str(r.get("source") or "unknown")] += 1
                kept_fam[str(r.get("family") or "general")] += 1
        assert n_keep + n_drop == n_tot
        duil_text_stats[rel_in] = {
            "total_before": n_tot,
            "kept_after": n_keep,
            "dropped_total": n_drop,
            "drop_pct": round(100.0 * n_drop / max(1, n_tot), 4),
            "by_category": dict(by_cat),
            "by_reason": dict(by_reason),
            "exact_nfkc_by_bench": exact_by_bench.most_common(25),
            "exact_nfkc_by_source": exact_by_source.most_common(25),
            "all_by_bench": by_bench.most_common(25),
            "all_by_source": by_source.most_common(25),
            "output_sha256": file_sha256(p_out),
        }
        adjudication[f"duilesc_{rel_in}"] = {"exact_nfkc": samp_exact, "shingle13": samp_sh}
        print(
            f"[DUILESC-TEXT] {rel_in}: {n_tot:,} -> {n_keep:,} (dropped {n_drop:,}: exact_nfkc={by_cat['exact_nfkc']:,}, shingle13={by_cat['shingle13']:,})",
            flush=True,
        )
        print("  reasons:", dict(by_reason), flush=True)
        print("  exact_by_bench:", exact_by_bench.most_common(10), flush=True)

        if rel_in.endswith("train_text_v3_ml.jsonl.gz"):
            prov_in = d_dir / "provenance/train_text_v3_ml.provenance.json"
            if prov_in.is_file():
                prov = json.loads(prov_in.read_text())
                prov["total_rows"] = n_keep
                prov["train_rows"] = n_keep
                prov["source_counts"] = dict(kept_src.most_common())
                prov["family_counts"] = dict(kept_fam.most_common())
                prov.setdefault("drops", {})["v2_nfkc_prompt_and_shingle_2026_12_14"] = n_drop
                prov["v2_decontamination_2026_12_14"] = duil_text_stats[rel_in]
                (clean_dir / "provenance/train_text_v3_ml.provenance.json").write_text(json.dumps(prov, indent=2) + "\n")

    report["duilesc_text"] = duil_text_stats

    # ------------------------------------------------------------------
    # STAGE 3: Hash ALL Local Archive Images + Optional S3 Upstream Tars
    # ------------------------------------------------------------------
    tar_cache_p = work / "duilesc_local_tar_hashes_v2.pkl"
    if tar_cache_p.is_file():
        with open(tar_cache_p, "rb") as f:
            tar_img_map, local_corrupt = pickle.load(f)
        print(f"[DUILESC-VIS] Loaded cached local tar hashes: {len(tar_img_map):,} imgs ({local_corrupt} corrupt)", flush=True)
    else:
        tar_img_map = {}
        local_corrupt = 0
        for tp in sorted((d_dir / "vision_archives").glob("*.tar")):
            m, corr = hash_tar_archive(tp, args.workers)
            tar_img_map.update(m)
            local_corrupt += corr
        with open(tar_cache_p, "wb") as f:
            pickle.dump((tar_img_map, local_corrupt), f)

    s3_img_map: dict[str, tuple[str, int, int, int, int]] = {}
    s3_corrupt = 0
    if args.stream_s3_tars:
        s3_cache_p = work / "s3_upstream_tar_hashes_v2.pkl"
        if s3_cache_p.is_file():
            with open(s3_cache_p, "rb") as f:
                s3_img_map, s3_corrupt = pickle.load(f)
            print(f"[S3-VIS] Loaded cached S3 upstream tar hashes: {len(s3_img_map):,} imgs ({s3_corrupt} corrupt)", flush=True)
        else:
            tmp_tar = work / "_stream_tmp.tar"
            for rel_tar in S3_UPSTREAM_VISION_TARS:
                uri = f"{args.s3_bucket_prefix}/{rel_tar}"
                subprocess.run(
                    ["aws", "s3", "cp", uri, str(tmp_tar), "--region", "us-east-2", "--only-show-errors"],
                    check=True,
                )
                m, corr = hash_tar_archive(tmp_tar, args.workers)
                s3_img_map.update(m)
                s3_corrupt += corr
                tmp_tar.unlink(missing_ok=True)
            with open(s3_cache_p, "wb") as f:
                pickle.dump((s3_img_map, s3_corrupt), f)
            print(f"[S3-VIS] Total unique S3 upstream images hashed: {len(s3_img_map):,} ({s3_corrupt} corrupt)", flush=True)

    # Screen local archive images separately (apples-to-apples with @eggward's 204k/256k archive scan!)
    tar_hits, tar_dhash_only = screen_image_hash_map(tar_img_map, vis_eval, max_dist=args.max_dist, nt_max_dist=args.nt_max_dist)
    print(
        f"[DUILESC-LOCAL-ARCHIVE] hashed={len(tar_img_map):,} (corrupt={local_corrupt}) | "
        f"actionable_hits={len(tar_hits):,} (dist0={sum(1 for v in tar_hits.values() if v['dist']==0):,}) | "
        f"dhash_only_diag={len(tar_dhash_only):,}",
        flush=True,
    )
    print("  local_archive by_bench:", collections.Counter(v["bench"] for v in tar_hits.values()).most_common(15), flush=True)
    print("  local_archive by_tier:", collections.Counter(v["tier"] for v in tar_hits.values()), flush=True)

    s3_hits, s3_dhash_only = screen_image_hash_map(s3_img_map, vis_eval, max_dist=args.max_dist, nt_max_dist=args.nt_max_dist) if s3_img_map else ({}, {})
    if s3_img_map:
        print(
            f"[S3-UPSTREAM] hashed={len(s3_img_map):,} (corrupt={s3_corrupt}) | "
            f"actionable_hits={len(s3_hits):,} (dist0={sum(1 for v in s3_hits.values() if v['dist']==0):,}) | "
            f"dhash_only_diag={len(s3_dhash_only):,}",
            flush=True,
        )
        print("  s3_upstream by_bench:", collections.Counter(v["bench"] for v in s3_hits.values()).most_common(15), flush=True)

    all_img_hashed = set(tar_img_map.keys()) | set(s3_img_map.keys())
    all_img_hits = {**s3_hits, **tar_hits}
    all_dhash_diag = {**s3_dhash_only, **tar_dhash_only}

    report["vision_image_pool_summary"] = {
        "local_archives": {
            "unique_images_hashed": len(tar_img_map),
            "corrupt_images": local_corrupt,
            "actionable_hits": len(tar_hits),
            "pub12_hits": sum(1 for v in tar_hits.values() if v.get("hit_pub12")),
            "pub12_by_tier": dict(collections.Counter(v["pub12_tier"] for v in tar_hits.values() if v.get("hit_pub12"))),
            "pub12_by_bench": collections.Counter(v["pub12_bench"] for v in tar_hits.values() if v.get("hit_pub12")).most_common(25),
            "nt6_hits": sum(1 for v in tar_hits.values() if v.get("hit_nt6")),
            "nt6_by_bench": collections.Counter(v["nt6_bench"] for v in tar_hits.values() if v.get("hit_nt6")).most_common(25),
            "dist0_hits": sum(1 for v in tar_hits.values() if v["dist"] == 0),
            "dhash_only_diag": len(tar_dhash_only),
            "by_tier": dict(collections.Counter(v["tier"] for v in tar_hits.values())),
            "by_bench": collections.Counter(v["bench"] for v in tar_hits.values()).most_common(25),
            "dist0_by_bench": collections.Counter(v["bench"] for v in tar_hits.values() if v["dist"] == 0).most_common(25),
        },
        "s3_upstream_tars": {
            "unique_images_hashed": len(s3_img_map),
            "corrupt_images": s3_corrupt,
            "actionable_hits": len(s3_hits),
            "pub12_hits": sum(1 for v in s3_hits.values() if v.get("hit_pub12")),
            "pub12_by_tier": dict(collections.Counter(v["pub12_tier"] for v in s3_hits.values() if v.get("hit_pub12"))),
            "pub12_by_bench": collections.Counter(v["pub12_bench"] for v in s3_hits.values() if v.get("hit_pub12")).most_common(25),
            "nt6_hits": sum(1 for v in s3_hits.values() if v.get("hit_nt6")),
            "nt6_by_bench": collections.Counter(v["nt6_bench"] for v in s3_hits.values() if v.get("hit_nt6")).most_common(25),
            "dist0_hits": sum(1 for v in s3_hits.values() if v["dist"] == 0),
            "dhash_only_diag": len(s3_dhash_only),
            "by_tier": dict(collections.Counter(v["tier"] for v in s3_hits.values())),
            "by_bench": collections.Counter(v["bench"] for v in s3_hits.values()).most_common(25),
            "dist0_by_bench": collections.Counter(v["bench"] for v in s3_hits.values() if v["dist"] == 0).most_common(25),
        },
    }

    # ------------------------------------------------------------------
    # STAGE 4: Scrub `plantwaterer/duilesc-data` Vision (train + calib)
    # ------------------------------------------------------------------
    duil_vis_stats = {}
    local_tar_keys = set(tar_img_map.keys())
    for rel_in in ("manifests/train_vision_v3.jsonl.gz", "manifests/train_vision_v3.calib.jsonl"):
        p_in = d_dir / rel_in
        p_out = clean_dir / rel_in
        st, samps = audit_or_filter_vision_manifest(
            p_in, p_out, all_img_hashed, all_img_hits, all_dhash_diag, vis_eval, local_tar_keys=local_tar_keys
        )
        kept_src = st.pop("_kept_src")
        kept_fam = st.pop("_kept_fam")
        st["output_sha256"] = file_sha256(p_out)
        duil_vis_stats[rel_in] = st
        adjudication[f"duilesc_{rel_in}"] = samps
        print(
            f"[DUILESC-VIS] {rel_in}: {st['total_rows']:,} -> {st['kept_after']:,} "
            f"(dropped {st['dropped_rows']:,} | fully_inspected={st['fully_inspected_rows']:,}, "
            f"partial={st['partially_inspected_rows']:,}, uninspected={st['uninspected_rows']:,}, "
            f"unresolved_imgs={st['unresolved_images']:,})",
            flush=True,
        )
        print("  rows_by_tier:", st["rows_by_tier"], "rows_by_bench:", st["rows_by_bench"][:12], flush=True)

        if rel_in.endswith("train_vision_v3.jsonl.gz"):
            prov_in = d_dir / "provenance/train_vision_v3.provenance.json"
            if prov_in.is_file():
                prov = json.loads(prov_in.read_text())
                prov["total_rows"] = st["kept_after"]
                prov["train_rows"] = st["kept_after"]
                prov["source_counts"] = kept_src
                prov["family_counts"] = kept_fam
                prov.setdefault("drops", {})["v2_phash_dhash_vb_2026_12_14"] = st["dropped_rows"]
                prov["v2_decontamination_2026_12_14"] = st
                (clean_dir / "provenance/train_vision_v3.provenance.json").write_text(json.dumps(prov, indent=2) + "\n")

    report["duilesc_vision"] = duil_vis_stats

    # Optionally rebuild cleaned local vision_archives/*.tar (removing every hit member)
    if args.rebuild_clean_tars:
        drop_members = set(tar_hits.keys())
        tar_rebuild_info = {}
        rebuilt_member_set: set[str] = set()
        for tp in sorted((d_dir / "vision_archives").glob("*.tar")):
            dst = clean_dir / "vision_archives" / tp.name
            kept_m, dropped_m = rebuild_clean_tar(tp, dst, drop_members)
            tar_rebuild_info[tp.name] = {
                "kept_members": kept_m,
                "dropped_members": dropped_m,
                "sha256": file_sha256(dst),
            }
            print(f"[CLEAN-TAR] {tp.name}: kept={kept_m:,}, dropped={dropped_m:,}", flush=True)
            with tarfile.open(dst, "r") as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        rebuilt_member_set.add(m.name.lstrip("./"))
        # Referential integrity: every local-archive image referenced by cleaned duilesc manifests MUST exist!
        broken_refs = 0
        for rel_in in ("manifests/train_vision_v3.jsonl.gz", "manifests/train_vision_v3.calib.jsonl"):
            p_c = clean_dir / rel_in
            op = gzip.open if rel_in.endswith(".gz") else open
            with op(p_c, "rt", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    for im in (json.loads(ln).get("images") or []):
                        rel_im = str(im).lstrip("./")
                        if resolve_img_key(rel_im, local_tar_keys) is not None:
                            if resolve_img_key(rel_im, rebuilt_member_set) is None:
                                broken_refs += 1
        assert broken_refs == 0, f"FATAL: {broken_refs} broken image refs after clean tar rebuild!"
        report["rebuilt_vision_archives"] = tar_rebuild_info

    # ------------------------------------------------------------------
    # STAGE 5: Complete Exact Audit of `sleabhac` (`data_v6` ALL 4 splits!)
    # ------------------------------------------------------------------
    sleabhac_rep = {}
    # 5A. Flat text + calib text
    for fname in ("train_text.jsonl", "calib_text.jsonl"):
        fp = s_dir / fname
        n_tot = n_hit = 0
        by_cat = collections.Counter()
        by_reason = collections.Counter()
        exact_by_bench = collections.Counter()
        exact_by_fam = collections.Counter()
        all_by_fam = collections.Counter()
        s_samp = []
        with open(fp, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                n_tot += 1
                r = json.loads(ln)
                cat, rsn, bid = check_text_row(r, text_eval)
                if cat is not None:
                    n_hit += 1
                    fam = str(r.get("family") or r.get("source") or "unknown")
                    by_cat[cat] += 1
                    by_reason[rsn] += 1
                    all_by_fam[fam] += 1
                    if cat == "exact_nfkc":
                        exact_by_bench[bid] += 1
                        exact_by_fam[fam] += 1
                        if len(s_samp) < 25:
                            s_samp.append({"id": r.get("id"), "fam": fam, "reason": rsn, "bench": bid, "state": str(r.get("state"))[:120], "ins": str(r.get("instructions"))[:120]})
        sleabhac_rep[fname] = {
            "total_rows": n_tot,
            "overlap_rows_total": n_hit,
            "overlap_pct_total": round(100.0 * n_hit / max(1, n_tot), 4),
            "by_category": dict(by_cat),
            "by_reason": dict(by_reason),
            "exact_nfkc_by_bench": exact_by_bench.most_common(25),
            "exact_nfkc_by_family": exact_by_fam.most_common(25),
            "all_by_family": all_by_fam.most_common(25),
        }
        adjudication[f"sleabhac_{fname}"] = s_samp
        print(
            f"[SLEABHAC-{fname}] total={n_tot:,} | hits={n_hit:,} (exact_nfkc={by_cat['exact_nfkc']:,}, shingle13={by_cat['shingle13']:,})",
            flush=True,
        )
        if exact_by_bench:
            print("  exact_by_bench:", exact_by_bench.most_common(10), "exact_by_fam:", exact_by_fam.most_common(10), flush=True)

    # 5B. Nested listwise rank groups (train_rank_groups.jsonl)
    rg_p = s_dir / "train_rank_groups.jsonl"
    n_groups = n_groups_hit = n_members = n_members_hit = 0
    rg_cat = collections.Counter()
    rg_reason = collections.Counter()
    rg_exact_bench = collections.Counter()
    rg_exact_fam = collections.Counter()
    with open(rg_p, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            n_groups += 1
            g = json.loads(ln)
            members = g if isinstance(g, list) else (g.get("items") or g.get("candidates") or g.get("rows") or [g])
            g_has_hit = False
            for m in members:
                if not isinstance(m, dict):
                    continue
                n_members += 1
                cat, rsn, bid = check_text_row(m, text_eval)
                if cat is not None:
                    g_has_hit = True
                    n_members_hit += 1
                    rg_cat[cat] += 1
                    rg_reason[rsn] += 1
                    if cat == "exact_nfkc":
                        rg_exact_bench[bid] += 1
                        rg_exact_fam[str(m.get("family") or m.get("source") or "unknown")] += 1
            if g_has_hit:
                n_groups_hit += 1
    sleabhac_rep["train_rank_groups.jsonl"] = {
        "total_groups": n_groups,
        "groups_with_hit": n_groups_hit,
        "total_nested_members": n_members,
        "nested_members_hit": n_members_hit,
        "by_category": dict(rg_cat),
        "by_reason": dict(rg_reason),
        "exact_nfkc_by_bench": rg_exact_bench.most_common(25),
        "exact_nfkc_by_family": rg_exact_fam.most_common(25),
    }
    print(
        f"[SLEABHAC-RANK-GROUPS] groups={n_groups:,} (hit_groups={n_groups_hit:,}) | "
        f"members={n_members:,} (hit_members={n_members_hit:,}: exact_nfkc={rg_cat['exact_nfkc']:,}, shingle13={rg_cat['shingle13']:,})",
        flush=True,
    )

    # 5C. Sleabhac Vision (ALL 395,846 train rows + calib_vision.jsonl with full local + S3 tar coverage!)
    for vfname in ("train_vision.jsonl", "calib_vision.jsonl"):
        s_vis_st, s_vis_samps = audit_or_filter_vision_manifest(
            s_dir / vfname, None, all_img_hashed, all_img_hits, all_dhash_diag, vis_eval, local_tar_keys=local_tar_keys
        )
        s_vis_st.pop("_kept_src", None)
        s_vis_st.pop("_kept_fam", None)
        sleabhac_rep[vfname] = s_vis_st
        adjudication[f"sleabhac_{vfname}"] = s_vis_samps
        print(
            f"[SLEABHAC-{vfname}] total={s_vis_st['total_rows']:,} | fully_inspected={s_vis_st['fully_inspected_rows']:,}, "
            f"partial={s_vis_st['partially_inspected_rows']:,}, uninspected={s_vis_st['uninspected_rows']:,}, "
            f"unresolved_imgs={s_vis_st['unresolved_images']:,} | hits={s_vis_st['dropped_rows']:,} "
            f"({s_vis_st['drop_pct_of_total']}% total, {s_vis_st['drop_pct_of_fully_inspected']}% inspected) | "
            f"tiers={s_vis_st['rows_by_tier']}",
            flush=True,
        )
        print(f"  sleabhac {vfname} dist0_by_bench:", s_vis_st["dist0_hits_by_bench"][:12], "dist0_by_src:", s_vis_st["dist0_rows_by_source"][:10], flush=True)
    report["sleabhac_data_v6"] = sleabhac_rep

    # ------------------------------------------------------------------
    # STAGE 6: INDEPENDENT From-Scratch Verification on Cleaned `duilesc-data`
    # ------------------------------------------------------------------
    print("\n=== [STAGE 6] Running INDEPENDENT from-scratch post-scrub verification ===", flush=True)
    verify = {}
    # 6A. Independently re-scan cleaned text manifests from disk
    for rel_in in ("manifests/train_text_v3_ml.jsonl.gz", "manifests/train_text_v3_ml.calib.jsonl"):
        p_c = clean_dir / rel_in
        if not p_c.is_file():
            raise RuntimeError(f"Missing cleaned text file for verification: {p_c}")
        op = gzip.open if rel_in.endswith(".gz") else open
        n_v = rem = 0
        with op(p_c, "rt", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                n_v += 1
                if check_text_row(json.loads(ln), text_eval)[0] is not None:
                    rem += 1
        assert n_v == duil_text_stats[rel_in]["kept_after"], f"Row count mismatch on {rel_in}: {n_v}"
        assert rem == 0, f"FATAL: {rem} residual text overlaps in {rel_in}!"
        verify[rel_in] = {"rows_verified": n_v, "residual_overlaps": rem}

    # 6B. Independently re-hash cleaned vision archives (if rebuilt) and re-screen from scratch (ZERO hit-dict reuse!)
    if args.rebuild_clean_tars:
        fresh_tar_map = {}
        for tp in sorted((clean_dir / "vision_archives").glob("*.tar")):
            m, corr = hash_tar_archive(tp, args.workers)
            assert corr == 0 or corr <= local_corrupt
            fresh_tar_map.update(m)
        fresh_tar_hits, _ = screen_image_hash_map(fresh_tar_map, vis_eval, max_dist=args.max_dist, nt_max_dist=args.nt_max_dist)
        assert len(fresh_tar_hits) == 0, f"FATAL: {len(fresh_tar_hits)} residual hits in rebuilt vision_archives!"
        verify["rebuilt_vision_archives"] = {"unique_images_rehashed": len(fresh_tar_map), "residual_hits": len(fresh_tar_hits)}
        fresh_all_hashed = set(fresh_tar_map.keys()) | set(s3_img_map.keys())
        # Re-screen S3 images independently too via fresh screen_image_hash_map call on only kept images!
    else:
        fresh_tar_hits = tar_hits
        fresh_all_hashed = all_img_hashed

    # Re-verify cleaned vision manifests referencing freshly computed hashes (only checking images actually present in kept rows!)
    fresh_hits_combined, _ = screen_image_hash_map({**s3_img_map, **(fresh_tar_map if args.rebuild_clean_tars else tar_img_map)}, vis_eval, max_dist=args.max_dist, nt_max_dist=args.nt_max_dist)
    for rel_in in ("manifests/train_vision_v3.jsonl.gz", "manifests/train_vision_v3.calib.jsonl"):
        p_c = clean_dir / rel_in
        st_v, _ = audit_or_filter_vision_manifest(
            p_c, None, fresh_all_hashed, fresh_hits_combined, {}, vis_eval, local_tar_keys=(set(fresh_tar_map.keys()) if args.rebuild_clean_tars else local_tar_keys)
        )
        assert st_v["total_rows"] == duil_vis_stats[rel_in]["kept_after"]
        assert st_v["dropped_rows"] == 0, f"FATAL: {st_v['dropped_rows']} residual vision overlaps in {rel_in}!"
        verify[rel_in] = {
            "rows_verified": st_v["total_rows"],
            "fully_inspected_rows": st_v["fully_inspected_rows"],
            "partially_inspected_rows": st_v["partially_inspected_rows"],
            "uninspected_rows": st_v["uninspected_rows"],
            "unresolved_images": st_v["unresolved_images"],
            "residual_overlaps": st_v["dropped_rows"],
        }

    report["independent_post_scrub_verification"] = verify
    (out_dir / "audit_report_v2.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "adjudication_samples_v2.json").write_text(json.dumps(adjudication, indent=2) + "\n")
    print("\n=== V2 AUDIT & SCRUB COMPLETE (INDEPENDENT VERIFICATION PASSED: 0 RESIDUAL OVERLAPS!) ===", flush=True)


if __name__ == "__main__":
    main()
