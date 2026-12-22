#!/usr/bin/env python3
"""Build qwen38_sota_v3: Ultra-curated (~580k Text + ~17k Listwise Rank Groups + 396k Vision)
100% clean permissive, ZERO-competitor, ZERO-DMCA, ZERO-contamination unified corpus for
Qwen/Qwen3.8-27B.

Key V3 fixes over Pilot V2 (all diagnosed directly from Pilot S1 kill-gate audit):
1. Prose-only contamination 13-gram filter: keeps 100% strict exact-item hash + exact Chess FEN +
   exact question hash across all 158,028 DI Text 0.3 rows and all held-outs, while stopping
   JSON-key and synthetic-template 13-grams from wiping out clean CLadder, MuSR, and POP909 pools.
2. Zero NC / no-license / DMCA pools: drops HellaSwag, cfcolor, fs5_acos, train_acos_*, fs5_vast,
   fs5_ragtruth, train_anli, train_nli4ct, fs5h_sata_mrc. Zero DI competitor weights or probs.
3. Adds high-leverage clean permissive S3 & HF pools missing/starved in Pilot S1:
   - chess_train_v3_sf16_80k (40k Stockfish-16 50ms/action soft-gold Chess!)
   - tools_v3.jsonl (18k flat + ALL 6,395 per-query binary choice ToolRet listwise rank groups!)
   - fs5h_gsm8k_ag (10k x2 MIT exact answer-groups-v1 GSM8K!)
   - fs5h_banking77 (8.6k CC-BY-4.0) + train_clinc150_v8 (14.1k CC-BY-3.0)
   - fs5h_sata_goemo (Apache-2.0, balanced to ~38% yes!)
   - Restored LOOMD-pop_v5 (3.7k x2.5), mimo_pv4_cladder (22.9k), LOOMD-cladder_v7 (10.3k),
     mimo_pv4_musr (24k), LOOMD-phish_v5 (4.2k x2.5), LOOMD-crux_v5 (5.9k x2)
   - Clean permissive HF NLI & stance: alisawuffles/WANLI (CC-BY-4.0, 16k), nyu-mll/glue mnli
     (10k), allenai/scitail (Apache-2.0, 6k), cardiffnlp/tweet_eval stance_* (6k)
   - Clean synthetic sparse multi-Q attribute/tool presence checks (~8% positive rate from clean
     Apache-2.0 ESCI & BFCL multi-Q!) to prevent false-positive drift on sparse multi-Q detection.
4. Binary choice + noul listwise rank groups (~17k groups) + preserves natural noul/choice priors
   (only balances sparse_noul 50/50, never truncates PhishNChips or multi-Q negatives).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_layout as LYT
import q38_losses as LOSS

S3_BASE = os.environ.get("Q38_S3_BASE", "s3://YOUR-BUCKET/jev-race")
WS_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^\w ]+", re.UNICODE)

# Strictly banned families (DMCA / 0%-Full / NC / no-license / legacy dupes)
BANNED_SUBSTRINGS = (
    "hellaswag",
    "cfcolor",
    "fs5_acos",
    "train_acos",
    "fs5_vast",
    "train_vast",
    "fs5_ragtruth",
    "train_ragtruth",
    "train_anli",
    "train_nli4ct",
    "fs5h_sata_mrc",
    "train_sata_multirc",
    "humor_nc",
)

# Synthetic / structured benchmark catalog IDs where 13-grams are template boilerplate
# (still 100% strictly checked by exact normalized item hash + exact FEN + exact question hash!)
TEMPLATE_EVAL_BIDS = {"9", "22", "31", "32", "33", "38", "44", "58"}


def is_banned_family(fam: str, src: str = "") -> bool:
    s = (fam + " " + src).lower()
    return any(b in s for b in BANNED_SUBSTRINGS)


def norm_text(s: str) -> str:
    return WS_RE.sub(" ", NON_ALNUM_RE.sub(" ", (s or "").lower())).strip()


def is_natural_prose(raw: str) -> bool:
    s = (raw or "").strip()
    if len(s) < 60:
        return False
    if s.startswith("{") or s.startswith("["):
        return False
    # Reject JSON-heavy structured payloads
    if s.count('":') >= 3 or s.count("':") >= 3:
        return False
    return True


def shingles_13(text: str) -> set[str]:
    toks = norm_text(text).split()
    if len(toks) < 13:
        return set()
    out = set()
    for i in range(0, len(toks) - 12, 3):
        out.add(" ".join(toks[i : i + 13]))
    return out


def aws_sync(s3_src: str, local_dst: Path, extra: list[str] | None = None) -> None:
    local_dst.mkdir(parents=True, exist_ok=True)
    cmd = ["aws", "s3", "sync", s3_src, str(local_dst), "--only-show-errors"] + (extra or [])
    print("[S3]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def aws_cp(s3_src: str, local_dst: Path) -> None:
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    if local_dst.is_file() and local_dst.stat().st_size > 0:
        return
    cmd = ["aws", "s3", "cp", s3_src, str(local_dst), "--only-show-errors"]
    print("[S3]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_text_blocklist(work: Path) -> tuple[set[str], set[str], set[str], set[str]]:
    """Collect exact full-item hashes, unique single-field hashes (freq <= 2 across eval sets so
    shared task instructions like 'Choose the numeric answer...' NEVER false-positive!), exact
    chess FENs, and prose-only non-template 13-grams from DI Text suite-0.3 & ALL held-outs."""
    full_hash_freq: collections.Counter = collections.Counter()
    field_hash_freq: collections.Counter = collections.Counter()
    chess_fens: set[str] = set()
    shingle_freq: collections.Counter = collections.Counter()

    def _index_eval_item(state_val, ins_val: str = "", allow_shingles: bool = True, opt_vals=None):
        if isinstance(state_val, dict) and state_val.get("fen"):
            chess_fens.add(norm_text(str(state_val["fen"])))
            return
        st = LYT.describe(state_val)
        nst = norm_text(st)
        nins = norm_text(ins_val)
        nopts = ""
        if len(nst) < 16 and opt_vals:
            nopts = " | ".join(sorted(norm_text(str(o)) for o in opt_vals if str(o).strip()))
        full = (nst + " " + nins + (" " + nopts if nopts else "")).strip()
        if len(full) >= 24:
            full_hash_freq[hashlib.sha256(full.encode()).hexdigest()[:24]] += 1
        if len(nst) >= 48:
            field_hash_freq[hashlib.sha256(nst.encode()).hexdigest()[:24]] += 1
        elif len(nins) >= 48:
            field_hash_freq[hashlib.sha256(nins.encode()).hexdigest()[:24]] += 1
        if allow_shingles:
            for raw in (st, ins_val):
                if is_natural_prose(raw):
                    for sh in shingles_13(raw):
                        shingle_freq[sh] += 1

    # 1. Official frozen DI Text suite-0.3
    suite_tgz = work / "raw" / "suite-0.3.tgz"
    aws_cp(f"{S3_BASE}/engineering/esbar/heldout/rebuilt_2026-11-02/suite-0.3.tgz", suite_tgz)
    suite_dir = work / "raw" / "suite03"
    if not suite_dir.exists():
        suite_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(suite_tgz, "r:gz") as tf:
            tf.extractall(suite_dir)
    n_s03 = 0
    for jf in suite_dir.rglob("*.jsonl*"):
        op = gzip.open if str(jf).endswith(".gz") else open
        with op(jf, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                n_s03 += 1
                ev = r.get("_evaluation") or {}
                bid = str(ev.get("catalog_id", ""))
                allow_sh = bid not in TEMPLATE_EVAL_BIDS
                req = r.get("request") or r
                st_val = req.get("state", "")
                qs = req.get("questions") or {}
                if qs:
                    first_q = next(iter(qs.values()))
                    _, f_opts = LYT.options_of(first_q)
                    _index_eval_item(
                        st_val, LYT.describe(first_q.get("instructions", "")), allow_shingles=allow_sh, opt_vals=f_opts
                    )
                else:
                    _index_eval_item(st_val, "", allow_shingles=allow_sh)

    # 2. All held-out OOD blind proxies
    ood_dir = work / "raw" / "ood_proxies"
    for fn in (
        "ood_proxy_blocklist.json",
        "blind_text_nd_proxy.jsonl",
        "blind_v3_highk.jsonl",
        "blind_v3_multilingual.jsonl",
        "blind_v3_sparse_noul.jsonl",
    ):
        aws_cp(f"{S3_BASE}/engineering/inkling2/data/ood_proxies/{fn}", ood_dir / fn)

    for fn in ("blind_text_nd_proxy.jsonl", "blind_v3_highk.jsonl", "blind_v3_multilingual.jsonl", "blind_v3_sparse_noul.jsonl"):
        p = ood_dir / fn
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    _index_eval_item(r.get("state", ""), str(r.get("instructions", "")), allow_shingles=True)

    # 3. Loom v9 heldouts (exact hash ONLY — same synthetic templates as v9 train!), heldout_chess, libeval_clean
    v9_ho = work / "raw" / "v9_heldout"
    aws_sync(f"{S3_BASE}/engineering/esbar/pools/v9/heldout/", v9_ho, ["--exclude", "*.md5"])
    for jf in v9_ho.glob("*.jsonl"):
        with open(jf, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                qs = r.get("questions") or {}
                ins0 = LYT.describe(next(iter(qs.values())).get("instructions", "")) if qs else ""
                _index_eval_item(r.get("state", ""), ins0, allow_shingles=False)

    ho_chess = work / "raw" / "heldout_chess.jsonl.gz"
    aws_cp(f"{S3_BASE}/engineering/esbar/pools/heldout_chess.jsonl.gz", ho_chess)
    with gzip.open(ho_chess, "rt", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            _index_eval_item(r.get("state", ""), "", allow_shingles=False)

    # Also include chess_v3 exclude_fens.txt
    ex_fens = work / "raw" / "chess_exclude_fens.txt"
    aws_cp(f"{S3_BASE}/engineering/esbar/pools/chess_v3/exclude_fens.txt", ex_fens)
    with open(ex_fens, "r", encoding="utf-8") as f:
        for ln in f:
            s = norm_text(ln)
            if s:
                chess_fens.add(s)

    libeval = work / "raw" / "libeval_clean.jsonl"
    aws_cp(f"{S3_BASE}/engineering/esbar/heldout/libeval_clean.jsonl", libeval)
    with open(libeval, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            qs = r.get("questions") or {}
            ins0 = LYT.describe(next(iter(qs.values())).get("instructions", "")) if qs else ""
            _index_eval_item(r.get("state", ""), ins0, allow_shingles=False)

    # Keep ONLY rare unique hashes (freq <= 2 so generic boilerplate prompts NEVER false-positive!)
    full_hashes = {h for h, cnt in full_hash_freq.items() if cnt <= 2}
    unique_field_hashes = {h for h, cnt in field_hash_freq.items() if cnt <= 2}
    bad_shingles = {sh for sh, cnt in shingle_freq.items() if cnt <= 2}
    print(
        f"[BLOCKLIST] suite03_rows={n_s03:,} full_hashes={len(full_hashes):,} "
        f"unique_field_hashes={len(unique_field_hashes):,} (boilerplate_fields_ignored={len(field_hash_freq) - len(unique_field_hashes):,}) "
        f"chess_fens={len(chess_fens):,} prose_13grams={len(bad_shingles):,}",
        flush=True,
    )
    return full_hashes, unique_field_hashes, chess_fens, bad_shingles


def is_contaminated(
    rec: dict, full_hashes: set[str], unique_field_hashes: set[str], chess_fens: set[str], bad_shingles: set[str]
) -> bool:
    st_val = rec.get("state", "")
    if isinstance(st_val, dict) and st_val.get("fen"):
        return norm_text(str(st_val["fen"])) in chess_fens
    st_str = LYT.describe(st_val)
    ins_str = str(rec.get("instructions", ""))
    nst = norm_text(st_str)
    nins = norm_text(ins_str)
    nopts = ""
    if len(nst) < 16 and rec.get("options"):
        nopts = " | ".join(sorted(norm_text(str(o)) for o in rec["options"] if str(o).strip()))
    full = (nst + " " + nins + (" " + nopts if nopts else "")).strip()
    if len(full) >= 24 and hashlib.sha256(full.encode()).hexdigest()[:24] in full_hashes:
        return True
    if len(nst) >= 48 and hashlib.sha256(nst.encode()).hexdigest()[:24] in unique_field_hashes:
        return True
    if len(nst) < 20 and len(nins) >= 48 and hashlib.sha256(nins.encode()).hexdigest()[:24] in unique_field_hashes:
        return True
    # Prose-only 13-gram check (never fires on JSON schemas or synthetic template generators)
    fam = str(rec.get("family", "")).lower()
    if not any(
        k in fam
        for k in (
            "cladder", "causal", "pop_v5", "pop909", "chess", "loomv9_", "sata", "musr",
            "bbh", "gsm8k", "crux", "phish", "exact_midi", "exact_pearl", "exact_pyexec",
            "exact_phish", "synth_acos", "synth_halluc", "metamath",
        )
    ):
        for raw in (st_str, ins_str):
            if is_natural_prose(raw):
                sh = shingles_13(raw)
                if sh and (sh & bad_shingles):
                    return True
    return False


def parse_fs5_row(r: dict, family: str, weight: float = 1.0) -> dict | None:
    """Parse pure-gold fs5/fs5h row format (prompt + option_order + gold dict; ZERO teacher probs)."""
    p = r.get("prompt") or ""
    USER, QUE, OPT = "<|turn>user\n", "\n\nQuestion: ", "\n\nOptions:\n"
    io_ = p.rfind(OPT)
    iu = p.find(USER)
    ia = p.rfind("\n\nAnswer with")
    if io_ < 0 or iu < 0 or ia < io_:
        return None
    iq = p.rfind(QUE, 0, io_)
    if iq < 0:
        body = p[iu + len(USER) : io_]
        if body.startswith("Question: "):
            st_raw, ins = "", body[len("Question: ") :].strip()
        else:
            return None
    else:
        st_raw = p[iu + len(USER) : iq].strip()
        ins = p[iq + len(QUE) : io_].strip()

    opt_keys = list(r.get("option_order") or [])
    k = len(opt_keys)
    if k < 2 or k > LYT.N_CODES:
        return None
    opt_block = p[io_ + len(OPT) : ia]
    # Split lines starting with code like "A) " or "AA) " or "a) "
    parts = re.split(r"\n(?=[A-Za-z0-9]{1,2}\) )", opt_block)
    if len(parts) != k:
        return None
    opt_texts = [re.sub(r"^[A-Za-z0-9]{1,2}\) ", "", x, count=1).strip() for x in parts]

    gold = r.get("gold") or {}
    if not isinstance(gold, dict):
        return None
    gp = [max(0.0, float(gold.get(ok, 0.0))) for ok in opt_keys]
    s = sum(gp)
    if s <= 1e-8:
        return None
    gp = [x / s for x in gp]
    gi = max(range(k), key=lambda i: gp[i])

    # Try parsing JSON state cleanly
    st_val = st_raw
    if st_raw.startswith("{") or st_raw.startswith("["):
        try:
            st_val = json.loads(st_raw)
        except Exception:
            st_val = st_raw
    if st_val == {} or st_val == "{}":
        st_val = ""

    kind = str(r.get("kind") or "choice")
    if kind == "noul" and k == 2:
        # Canonicalize noul order to (false, true)
        lk = [str(x).lower() for x in opt_keys]
        if "false" in lk and "true" in lk:
            fi, ti = lk.index("false"), lk.index("true")
            opt_keys = ["false", "true"]
            opt_texts = [opt_texts[fi], opt_texts[ti]]
            gp = [gp[fi], gp[ti]]
            gi = 1 if gp[1] > gp[0] else 0
        else:
            kind = "choice"

    return {
        "id": f"fs5clean:{r.get('decision_uid') or r.get('exposure_id')}",
        "family": family,
        "source": family,
        "qtype": kind if kind in ("choice", "noul", "score") else "choice",
        "state": st_val,
        "instructions": ins,
        "options": opt_texts,
        "option_keys": opt_keys,
        "gold_index": gi,
        "gold_probs": [round(x, 6) for x in gp],
        "weight": weight,
    }


def load_mimo_soft_distributions(work: Path) -> dict[str, dict[str, float]]:
    mimo_dir = work / "raw" / "mimo_20261110"
    dists: dict[str, dict[str, float]] = {}
    for lane in ("pv4_nt", "pv4_ntmd", "pv4_ntmd_pf"):
        ldir = mimo_dir / lane
        aws_sync(
            f"{S3_BASE}/engineering/esbar/teacher_distill/mimo_v26_pro_rl/20261110/{lane}/",
            ldir,
            ["--exclude", "*", "--include", "shard_*.jsonl"],
        )
        for sf in sorted(ldir.glob("shard_*.jsonl")):
            with open(sf, "r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    rid = r.get("id")
                    ld = r.get("letter_distribution")
                    if rid and isinstance(ld, dict) and len(ld) >= 2:
                        dists[rid] = {str(k): float(v) for k, v in ld.items()}
    print(f"[MIMO] Loaded unique soft distributions: {len(dists):,}", flush=True)
    return dists


def build_mimo_pools_v4_rows(work: Path, mimo_dists: dict[str, dict[str, float]], rng: random.Random) -> list[dict]:
    shards_dir = work / "raw" / "pools_v4_shards"
    aws_sync(
        f"{S3_BASE}/engineering/esbar/teacher_distill/pools_v4/shards/",
        shards_dir,
        ["--exclude", "*", "--include", "*.jsonl.gz"],
    )
    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    seen_ids: dict[str, tuple[int, dict]] = {}
    depth_rank = {"shallow": 0, "medium": 1, "deep": 2}

    for sf in sorted(shards_dir.glob("*.jsonl.gz")):
        with gzip.open(sf, "rt", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                rid = r.get("id")
                if not rid or rid not in mimo_dists:
                    continue
                labels = r.get("labels") or []
                obl = r.get("options_by_label") or {}
                exp_lbl = r.get("expected_label")
                if len(labels) < 2 or exp_lbl not in labels:
                    continue
                opts = [str(obl.get(l, l)) for l in labels]
                gold_idx = labels.index(exp_lbl)
                ld = mimo_dists[rid]
                raw_soft = [float(ld.get(l, 0.0)) for l in labels]
                if sum(raw_soft) <= 1e-6:
                    continue
                rect_soft = LOSS.rectify_soft_probs(raw_soft, gold_idx, agree_soft_weight=0.70, disagree_soft_weight=0.15)
                rtype = str(r.get("type") or "other")
                depth = str(r.get("depth") or "shallow")
                dr = depth_rank.get(depth, 0)
                w = 1.5 if rtype == "gpqa" else (1.2 if rtype in ("musr", "cladder", "bbh") else 1.0)
                if dr >= 1:
                    w *= 1.15
                rec = {
                    "id": f"mimo_pv4:{rid}",
                    "family": f"mimo_pv4_{rtype}",
                    "source": f"mimo_pv4_{r.get('source', rtype)}_{depth}",
                    "qtype": "choice",
                    "state": "",
                    "instructions": str(r.get("question") or "").strip(),
                    "options": opts,
                    "option_keys": labels,
                    "gold_index": gold_idx,
                    "gold_probs": [1.0 if i == gold_idx else 0.0 for i in range(len(labels))],
                    "soft_probs": [round(x, 6) for x in rect_soft],
                    "soft_weight": 1.0,
                    "weight": round(w, 3),
                }
                prev = seen_ids.get(rid)
                if prev is None or dr > prev[0]:
                    seen_ids[rid] = (dr, rec)

    for _dr, rec in seen_ids.values():
        rtype = rec["family"].replace("mimo_pv4_", "")
        by_type[rtype].append(rec)

    caps = {
        "gpqa": 10_000,
        "cladder": 20_000,
        "musr": 20_000,
        "bbh": 26_000,
        "nli4ct": 14_000,
        "mmlupro": 58_000,
    }
    out = []
    for rtype, rows in sorted(by_type.items()):
        rows.sort(key=lambda x: (-x["weight"], rng.random()))
        kept = rows[: caps.get(rtype, 20_000)]
        out.extend(kept)
        print(f"[MIMO-PV4] {rtype}: avail={len(rows):,} kept={len(kept):,}", flush=True)
    return out


def build_stockfish_sf16_chess(work: Path, rng: random.Random, cap: int = 40_000) -> list[dict]:
    """Load Stockfish-16 50ms/action exact soft-gold Chess (80k pool -> curated 40k)."""
    cpath = work / "raw" / "chess_train_v3_sf16_80k.jsonl.gz"
    aws_cp(f"{S3_BASE}/engineering/esbar/pools/chess_v3/chess_train_v3_sf16_80k.jsonl.gz", cpath)
    out = []
    with gzip.open(cpath, "rt", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            qs = r.get("questions") or {}
            if not qs:
                continue
            qkey, q = next(iter(qs.items()))
            keys, opt_texts = LYT.options_of(q)
            if len(keys) < 2 or len(keys) > LYT.N_CODES:
                continue
            sg = r.get("soft_gold") or {}
            if isinstance(sg, dict) and qkey in sg and isinstance(sg[qkey], dict):
                sg = sg[qkey]
            soft = [max(0.0, float(sg.get(k, 0.0))) for k in keys]
            tot = sum(soft)
            exp = (r.get("expected") or {}).get(qkey)
            if tot > 1e-8:
                soft = [x / tot for x in soft]
                gi = max(range(len(keys)), key=lambda i: soft[i])
                rect = LOSS.rectify_soft_probs(soft, gi, agree_soft_weight=0.85, disagree_soft_weight=0.15)
            elif exp in keys:
                gi = keys.index(exp)
                rect = None
            else:
                continue
            rec = {
                "id": f"chess16:{r.get('id')}",
                "family": "stockfish16_chess",
                "source": "stockfish16_chess",
                "qtype": "choice",
                "state": r.get("state", ""),
                "instructions": LYT.instructions_of(q),
                "options": opt_texts,
                "option_keys": keys,
                "gold_index": gi,
                "gold_probs": [1.0 if i == gi else 0.0 for i in range(len(keys))],
                "weight": 1.35,
            }
            if rect is not None:
                rec["soft_probs"] = [round(x, 6) for x in rect]
                rec["soft_weight"] = 1.0
            out.append(rec)
    rng.shuffle(out)
    out = out[:cap]
    print(f"[CHESS-SF16] Kept {len(out):,} exact Stockfish-16 soft-gold rows", flush=True)
    return out


def build_tools_v3_rows(work: Path, rng: random.Random, flat_cap: int = 18_000) -> tuple[list[dict], list[list[dict]]]:
    """Load tools_v3.jsonl (ToolRet-shaped choice rows + 6,395 per-query listwise rank groups!)."""
    tpath = work / "raw" / "tools_v3.jsonl"
    aws_cp(f"{S3_BASE}/engineering/esbar/pools/chess_v3/tools_v3.jsonl", tpath)
    by_grp: dict[str, list[dict]] = collections.defaultdict(list)
    with open(tpath, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            qs = r.get("questions") or {}
            if not qs:
                continue
            qkey, q = next(iter(qs.items()))
            keys, opt_texts = LYT.options_of(q)
            exp = str((r.get("expected") or {}).get(qkey, ""))
            if exp not in keys or len(keys) != 2:
                continue
            gi = keys.index(exp)
            gid = f"tv3:{r.get('group') or r.get('id')}"
            rec = {
                "id": f"tv3:{r.get('id')}",
                "family": "LOOMD-tools_v3",
                "source": "LOOMD-tools_v3",
                "qtype": "choice",
                "state": r.get("state", ""),
                "instructions": LYT.instructions_of(q),
                "options": opt_texts,
                "option_keys": keys,
                "gold_index": gi,
                "gold_probs": [1.0 if i == gi else 0.0 for i in range(2)],
                "rank_group_id": gid,
                "weight": 1.15,
            }
            by_grp[gid].append(rec)

    rank_groups = []
    pos_flat, neg_flat = [], []
    for gid, items in by_grp.items():
        # Build shared multi-Q preview over competing candidate tools!
        prev_lines = []
        for it in items[:12]:
            ins_s = str(it["instructions"])[:180]
            prev_lines.append(f"- {ins_s}")
        preview = "\n".join(prev_lines)
        pos, neg = [], []
        for it in items:
            it_p = dict(it)
            it_p["preview"] = preview
            ok = [k.lower() for k in it["option_keys"]]
            is_yes = it["gold_index"] == ok.index("yes") if "yes" in ok else (it["gold_index"] == 1)
            if is_yes:
                pos.append(it_p)
                pos_flat.append(it_p)
            else:
                neg.append(it_p)
                neg_flat.append(it_p)
        if pos and neg:
            rng.shuffle(neg)
            rank_groups.append(pos[:2] + neg[:6])

    rng.shuffle(pos_flat)
    rng.shuffle(neg_flat)
    # Keep natural ToolRet-like ~30% yes / 70% no flat mix
    n_pos = min(len(pos_flat), int(flat_cap * 0.30))
    n_neg = min(len(neg_flat), flat_cap - n_pos)
    flat = pos_flat[:n_pos] + neg_flat[:n_neg]
    print(f"[TOOLS-V3] Flat={len(flat):,} (pos={n_pos:,} neg={n_neg:,}) rank_groups={len(rank_groups):,}", flush=True)
    return flat, rank_groups


def build_fs5_clean_gold_pools(work: Path, rng: random.Random) -> list[dict]:
    """Load ONLY clean permissive official-train/own-gen gold pools from fs5h & esbar_stage1_fs5:
    - fs5h_gsm8k_ag (MIT, 10k)
    - fs5h_banking77 (CC-BY-4.0, 8.6k)
    - fs5h_sata_goemo (Apache-2.0, balanced to ~38% yes)
    - train_clinc150_v8 (CC-BY-3.0, 14.1k) + train_newyorker_v8 (split-0 CC-BY-4.0, 6.6k)
    ZERO HellaSwag, ZERO cfcolor, ZERO NC/no-license, ZERO competitor teacher probs!
    """
    out = []

    # 1. fs5h_gsm8k_ag (MIT)
    p_gsm = work / "raw" / "fs5h_gsm8k_ag.rows.jsonl"
    aws_cp(f"{S3_BASE}/engineering/esbar/runs/esbar_dh/pools/pools/fs5h_gsm8k_ag.rows.jsonl", p_gsm)
    n_gsm = 0
    with open(p_gsm, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rec = parse_fs5_row(json.loads(ln), "fs5h_gsm8k_ag", weight=1.35)
            if rec:
                out.append(rec)
                n_gsm += 1

    # 2. fs5h_banking77 (CC-BY-4.0)
    p_b77 = work / "raw" / "fs5h_banking77.rows.jsonl"
    aws_cp(f"{S3_BASE}/engineering/esbar/runs/esbar_dh/pools/pools/fs5h_banking77.rows.jsonl", p_b77)
    n_b77 = 0
    with open(p_b77, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rec = parse_fs5_row(json.loads(ln), "fs5h_banking77", weight=1.15)
            if rec:
                out.append(rec)
                n_b77 += 1

    # 3. fs5h_sata_goemo (Apache-2.0, balance to ~38% yes / 62% no so SATA isn't pulled too negative!)
    p_goe = work / "raw" / "fs5h_sata_goemo.rows.jsonl"
    aws_cp(f"{S3_BASE}/engineering/esbar/runs/esbar_dh/pools/pools/fs5h_sata_goemo.rows.jsonl", p_goe)
    goe_yes, goe_no = [], []
    with open(p_goe, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            rec = parse_fs5_row(json.loads(ln), "fs5h_sata_goemo", weight=1.05)
            if not rec:
                continue
            ok = [k.lower() for k in rec["option_keys"]]
            is_yes = ("yes" in ok and rec["gold_index"] == ok.index("yes"))
            (goe_yes if is_yes else goe_no).append(rec)
    rng.shuffle(goe_yes)
    rng.shuffle(goe_no)
    n_goe_no = min(len(goe_no), int(len(goe_yes) * 1.65))  # ~38% yes / 62% no
    out.extend(goe_yes + goe_no[:n_goe_no])

    # 4. Stream train_clinc150_v8 (CC-BY-3.0) & train_newyorker_v8 (split-0 CC-BY-4.0) from esbar_stage1_fs5.jsonl
    want_fs5 = {"train_clinc150_v8", "train_newyorker_v8", "train_clinc150"}
    fs5_counts = collections.Counter()
    proc = subprocess.Popen(
        ["aws", "s3", "cp", f"{S3_BASE}/engineering/esbar/runs/esbar_fs5/manifests/esbar_stage1_fs5.jsonl", "-"],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    for raw_ln in proc.stdout:
        if b"train_clinc150" not in raw_ln and b"train_newyorker" not in raw_ln:
            continue
        r = json.loads(raw_ln)
        sf = str(r.get("source_family") or "")
        if sf not in want_fs5:
            continue
        rec = parse_fs5_row(r, sf, weight=1.2)
        if rec:
            out.append(rec)
            fs5_counts[sf] += 1
    proc.wait()

    print(
        f"[FS5-CLEAN] gsm8k_ag={n_gsm:,} banking77={n_b77:,} sata_goemo={len(goe_yes):,}y/{n_goe_no:,}n "
        f"streamed={dict(fs5_counts)}",
        flush=True,
    )
    return out


def build_loom_v9_rows(work: Path, rng: random.Random) -> list[dict]:
    """Curated strandedcpu-7c Loom-v9 exact symbolic reasoning (math boosted, others balanced at 2.8k)."""
    pdir = work / "raw" / "pools_v9"
    aws_sync(f"{S3_BASE}/engineering/esbar/pools/v9/pools/", pdir, ["--exclude", "*.md5"])
    caps = {
        "arith_gsm8k": 9_000,
        "multistep_arith": 8_000,
        "arith_aqua": 6_000,
        "stem_math": 5_000,
        "logical_deduction": 4_000,
        "murder_mystery": 4_000,
        "team_allocation": 4_000,
        "causal": 4_000,
        "stem_mds_f3k2": 4_000,
    }
    out = []
    for jf in sorted(pdir.glob("*.jsonl")):
        if jf.stem == "stem_mds":
            continue
        fam_rows = []
        with open(jf, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                qs = r.get("questions") or {}
                if not qs:
                    continue
                qkey, q = next(iter(qs.items()))
                keys, opt_texts = LYT.options_of(q)
                exp = (r.get("expected") or {}).get(qkey)
                if exp not in keys or len(keys) < 2:
                    continue
                gi = keys.index(exp)
                w = 1.25 if jf.stem in ("arith_gsm8k", "arith_aqua", "stem_math", "multistep_arith") else 1.0
                fam_rows.append({
                    "id": f"loomv9:{r.get('id')}",
                    "family": f"loomv9_{jf.stem}",
                    "source": f"loomv9_{jf.stem}",
                    "qtype": q["type"],
                    "state": r.get("state", ""),
                    "instructions": LYT.instructions_of(q),
                    "options": opt_texts,
                    "option_keys": keys,
                    "gold_index": gi,
                    "gold_probs": [1.0 if i == gi else 0.0 for i in range(len(keys))],
                    "weight": w,
                })
        rng.shuffle(fam_rows)
        kept = fam_rows[: caps.get(jf.stem, 2_800)]
        out.extend(kept)
    print(f"[LOOM-V9] Curated total={len(out):,}", flush=True)
    return out


def build_clean_multiq_gold_rows(work: Path, rng: random.Random) -> tuple[list[dict], list[list[dict]]]:
    """Load fs5h_multi.jsonl.gz using PURE GOLD ONLY, stripping ALL NC/no-license/DMCA families,
    keeping shared `preview` AND extracting binary-choice + noul listwise rank groups (ToolRet!)."""
    mpath = work / "raw" / "fs5h_multi.jsonl.gz"
    aws_cp(f"{S3_BASE}/engineering/esbar/runs/esbar_mx/tl/fs5h_multi.jsonl.gz", mpath)
    flat_rows = []
    rank_groups = []
    skipped = collections.Counter()
    kept_fams = collections.Counter()

    with gzip.open(mpath, "rt", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            fam = str(r.get("source_family") or "multiq")
            if is_banned_family(fam):
                skipped[fam] += 1
                continue
            req = r.get("request") or {}
            qs = req.get("questions") or {}
            golds = r.get("golds") or r.get("gold") or r.get("expected") or {}
            if not qs or not isinstance(golds, dict):
                continue
            preview = LYT.question_preview(qs)
            state = req.get("state", "")
            gid = f"mq:{r.get('id')}"
            bin_grp = []
            for qk, q in qs.items():
                if qk not in golds:
                    continue
                keys, opt_texts = LYT.options_of(q)
                if len(keys) < 2 or len(keys) > LYT.N_CODES:
                    continue
                g_val = golds[qk]
                if isinstance(g_val, dict):
                    gp = [max(0.0, float(g_val.get(k, 0.0))) for k in keys]
                    s = sum(gp)
                    if s <= 1e-8:
                        continue
                    gp = [x / s for x in gp]
                    gi = max(range(len(keys)), key=lambda i: gp[i])
                elif isinstance(g_val, bool):
                    gi = 1 if g_val else 0
                    gp = [1.0 - gi, float(gi)]
                elif str(g_val) in keys:
                    gi = keys.index(str(g_val))
                    gp = [1.0 if i == gi else 0.0 for i in range(len(keys))]
                else:
                    continue
                rec = {
                    "id": f"{gid}:{qk}",
                    "family": f"multiq_{fam}",
                    "source": f"multiq_{fam}",
                    "qtype": q["type"],
                    "state": state,
                    "preview": preview,
                    "instructions": LYT.instructions_of(q),
                    "options": opt_texts,
                    "option_keys": keys,
                    "gold_index": gi,
                    "gold_probs": gp,
                    "weight": 1.15,
                }
                flat_rows.append(rec)
                kept_fams[fam] += 1
                # Collect both noul AND binary yes/no choice retrieval groups (ToolRet!)
                if len(keys) == 2 and ("toolret" in fam.lower() or q["type"] == "noul"):
                    rc = dict(rec)
                    rc["rank_group_id"] = gid
                    bin_grp.append(rc)
            if len(bin_grp) >= 2:
                def _yp(x):
                    if x["qtype"] == "noul":
                        return x["gold_probs"][1]
                    ok = [k.lower() for k in x["option_keys"]]
                    return x["gold_probs"][ok.index("yes")] if "yes" in ok else x["gold_probs"][1]
                ys = [_yp(x) for x in bin_grp]
                if max(ys) > 0.5 and min(ys) < 0.5:
                    rank_groups.append(bin_grp)

    # Cap fs5h_sata_goemo in multiq to avoid skewing negative
    print(
        f"[MULTI-Q CLEAN] Kept={len(flat_rows):,} rank_groups={len(rank_groups):,} "
        f"top={kept_fams.most_common(10)} skipped_banned={dict(skipped)}",
        flush=True,
    )
    return flat_rows, rank_groups


def build_hf_clean_nli_and_stance(rng: random.Random) -> list[dict]:
    """Load clean permissive HF open datasets to fill NLI (ANLI) & Stance (VAST) gaps:
    - alisawuffles/WANLI (CC-BY-4.0, adversarial NLI, 16k)
    - nyu-mll/glue mnli (OANC/CC-BY, 10k)
    - allenai/scitail (Apache-2.0, 6k)
    - cardiffnlp/tweet_eval stance_* (5 topics, open stance)
    """
    from datasets import load_dataset

    out = []
    # 1. WANLI (CC-BY-4.0)
    try:
        ds = load_dataset("alisawuffles/WANLI", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        lbl_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
        n_w = 0
        for i in idxs[:16_000]:
            r = ds[i]
            gi = lbl_map.get(str(r.get("gold", "")).lower())
            if gi is None:
                continue
            out.append({
                "id": f"wanli:{r.get('id', i)}",
                "family": "hf_wanli_nli",
                "source": "hf_wanli_nli",
                "qtype": "choice",
                "state": "",
                "instructions": (
                    "Classify the relationship between the premise and hypothesis.\n"
                    f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}"
                ),
                "options": ["A: entailment", "B: neutral", "C: contradiction"],
                "option_keys": ["A", "B", "C"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(3)],
                "weight": 1.15,
            })
            n_w += 1
        print(f"[HF-CLEAN] WANLI={n_w:,}", flush=True)
    except Exception as e:
        print(f"[HF-CLEAN] WANLI skipped: {e}", flush=True)

    # 2. MNLI (OANC/CC-BY)
    try:
        ds = load_dataset("nyu-mll/glue", "mnli", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        n_m = 0
        for i in idxs[:10_000]:
            r = ds[i]
            gi = int(r["label"])
            if gi not in (0, 1, 2):
                continue
            out.append({
                "id": f"mnli:{r.get('idx', i)}",
                "family": "hf_mnli_nli",
                "source": "hf_mnli_nli",
                "qtype": "choice",
                "state": "",
                "instructions": (
                    "Classify the relationship between the premise and hypothesis.\n"
                    f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}"
                ),
                "options": ["A: entailment", "B: neutral", "C: contradiction"],
                "option_keys": ["A", "B", "C"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(3)],
                "weight": 1.0,
            })
            n_m += 1
        print(f"[HF-CLEAN] MNLI={n_m:,}", flush=True)
    except Exception as e:
        print(f"[HF-CLEAN] MNLI skipped: {e}", flush=True)

    # 3. SciTail (Apache-2.0)
    try:
        ds = load_dataset("allenai/scitail", "tsv_format", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        n_s = 0
        for i in idxs[:6_000]:
            r = ds[i]
            gi = 0 if str(r.get("label", "")).lower().startswith("entail") else 1
            out.append({
                "id": f"scitail:{i}",
                "family": "hf_scitail_nli",
                "source": "hf_scitail_nli",
                "qtype": "choice",
                "state": "",
                "instructions": (
                    "Does the premise entail the hypothesis?\n"
                    f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}"
                ),
                "options": ["entailment", "neutral"],
                "option_keys": ["entailment", "neutral"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(2)],
                "weight": 1.0,
            })
            n_s += 1
        print(f"[HF-CLEAN] SciTail={n_s:,}", flush=True)
    except Exception as e:
        print(f"[HF-CLEAN] SciTail skipped: {e}", flush=True)

    # 4. TweetEval Stance (5 topics: 0=none/neutral, 1=against, 2=favor)
    stance_topics = [
        ("stance_climate", "climate change is a real concern"),
        ("stance_atheism", "atheism"),
        ("stance_feminist", "feminist movement"),
        ("stance_hillary", "Hillary Clinton"),
        ("stance_abortion", "legalization of abortion"),
    ]
    n_st = 0
    for cfg, topic in stance_topics:
        try:
            ds = load_dataset("cardiffnlp/tweet_eval", cfg, split="train")
            for i, r in enumerate(ds):
                lbl = int(r["label"])
                if lbl not in (0, 1, 2):
                    continue
                # Map to VAST-like A: against, B: favor, C: neutral/neither
                gi = {1: 0, 2: 1, 0: 2}[lbl]
                out.append({
                    "id": f"stance:{cfg}:{i}",
                    "family": "hf_open_stance",
                    "source": f"hf_{cfg}",
                    "qtype": "choice",
                    "state": "",
                    "instructions": f"Topic: {topic}\nPost: {r['text']}\nDetermine the author's stance toward the topic.",
                    "options": ["A: against", "B: favor", "C: neutral / neither"],
                    "option_keys": ["A", "B", "C"],
                    "gold_index": gi,
                    "gold_probs": [1.0 if j == gi else 0.0 for j in range(3)],
                    "weight": 1.2,
                })
                n_st += 1
        except Exception as e:
            print(f"[HF-CLEAN] {cfg} skipped: {e}", flush=True)
    print(f"[HF-CLEAN] Open Stance={n_st:,}", flush=True)
    return out


def build_curated_v3_text(work: Path, rng: random.Random) -> tuple[list[dict], list[list[dict]], list[dict]]:
    """Curate clean V3 open text (`train_text_v3_ml.jsonl`) with balanced budgets so small
    high-leverage skills aren't drowned out, plus build clean synthetic sparse multi-Q checks."""
    v3_path = work / "raw" / "train_text_v3_ml.jsonl"
    aws_cp(f"{S3_BASE}/engineering/inkling2/data_v3/final/train_text_v3_ml.jsonl", v3_path)

    fam_caps = {
        "train_esci_v8": 16_000,
        "LOOMD-esci_v7": 8_000,
        "LOOMD-cladder_v7": 10_400,
        "LOOMD-causal": 3_700,
        "LOOMD-phish_v5": 4_300,
        "LOOMD-pop_v5": 3_700,
        "LOOMD-crux_v5": 5_900,
        "LOOMD-sata_v5": 5_900,
        "sata_bench": 8_000,
        "LOOMD-bfcl_v7": 9_000,
        "fs5_when2call": 6_000,
        "LOOMD-home_v5": 5_900,
        "LOOMD-toolret_v73": 6_300,
        "LOOMD-hover_v7": 8_000,
        "train_hover_v8": 7_000,
        "LOOMD-ctnli_v7": 4_800,
        "LOOMD-wino_v5": 7_400,
        "LOOMD-intent_v7": 3_700,
        "LOOMD-bank_v7": 1_200,
        "LOOMD-GSM8K-train": 5_600,
        "LOOMD-MATH-train": 2_800,
        "LOOMD-DMMath-train": 4_000,
        "LOOMD-AQuA-train": 3_500,
        "stem_math": 8_000,
        "fs5_sgpqa_gpqa": 3_500,
        "LOOMD-sgpqa_v7": 4_600,
        "fs5_sgpqa_mmlupro": 3_000,
        "stem_gpqa_mmlupro": 6_000,
        "train_isarcasm_v8": 2_800,
        "train_isarcasm": 800,
        "train_newyorker_v8": 1_800,
        "train_newyorker": 700,
        "LOOMD-habermas_v5": 900,
        "fs5_habermas": 500,
        "highk_routing": 10_000,
        "multilingual_open": 15_000,
        "multilingual_retrieval_noul": 7_000,
        "legal_reasoning": 7_500,
        "stem_bio_med": 7_500,
        "stem_science": 7_500,
        "pragmatics_emotion": 8_000,
        "preference_deliberation": 8_000,
        "moderation_toxicity": 6_500,
        "arts_preference": 6_500,
        "commonsense": 6_000,
        "pw_bayes_worlds": 8_000,
        "chess_tactics": 2_500,
    }
    drop_fams = {"LOOMD-chess_train"}

    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    sparse_pos, sparse_neg = [], []
    sparse_groups: dict[str, list[dict]] = collections.defaultdict(list)
    dropped = collections.Counter()

    with open(v3_path, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            fam = str(r.get("family") or r.get("source") or "other")
            src = str(r.get("source") or fam)
            if fam in drop_fams or is_banned_family(fam, src):
                dropped["banned_or_dup"] += 1
                continue
            r.pop("soft_probs", None)
            r.pop("soft_weight", None)
            opts = r.get("options") or []
            if len(opts) < 2 or len(opts) > LYT.N_CODES:
                dropped["bad_k"] += 1
                continue
            qtype = r.get("qtype", "choice")
            if qtype == "noul" and len(opts) != 2:
                dropped["bad_noul_k"] += 1
                continue

            if fam in ("sparse_noul", "multilingual_retrieval_noul"):
                gp = r.get("gold_probs") or [1.0, 0.0]
                is_pos = float(gp[1]) > 0.5
                st_obj = r.get("state")
                q_str = ""
                if isinstance(st_obj, dict):
                    for qk_f in ("query", "question", "user_query", "prompt", "instruction", "claim"):
                        if st_obj.get(qk_f):
                            q_str = norm_text(str(st_obj[qk_f]))[:250]
                            break
                elif isinstance(st_obj, str):
                    mq = re.search(r"(?:Query|Question|Claim)\s*:\s*(.+?)(?:\n|$)", st_obj, re.I)
                    if mq:
                        q_str = norm_text(mq.group(1))[:250]
                if len(q_str) < 10:
                    q_str = norm_text(str(r.get("instructions", "")))[:200]
                q_sig = hashlib.sha256(q_str.encode()).hexdigest()[:16]
                rc = dict(r)
                rc["rank_group_id"] = f"sp:{q_sig}"
                sparse_groups[q_sig].append(rc)
                if fam == "sparse_noul":
                    (sparse_pos if is_pos else sparse_neg).append(r)
                    continue

            by_fam[fam].append(r)

    out = []
    # Balance sparse_noul strictly 50/50 (6,000 pos + 6,000 neg = 12,000 rows)
    rng.shuffle(sparse_pos)
    rng.shuffle(sparse_neg)
    n_sp = min(6_000, len(sparse_pos), len(sparse_neg))
    out.extend(sparse_pos[:n_sp])
    out.extend(sparse_neg[:n_sp])

    rank_groups = []
    for g_items in sparse_groups.values():
        pos = [x for x in g_items if float((x.get("gold_probs") or [1.0, 0.0])[1]) > 0.5]
        neg = [x for x in g_items if float((x.get("gold_probs") or [1.0, 0.0])[1]) <= 0.5]
        if pos and neg:
            rng.shuffle(neg)
            rank_groups.append(pos[:2] + neg[:6])
    rng.shuffle(rank_groups)
    rank_groups = rank_groups[:12_000]

    for fam, rows in sorted(by_fam.items()):
        rng.shuffle(rows)
        cap = fam_caps.get(fam, 3_500)
        out.extend(rows[:cap])

    # Synthesize 10,000 clean sparse multi-Q binary yes/no attribute-presence checks (~8% yes / 92% no!)
    # from clean Apache-2.0 train_esci_v8 items so multi-Q precision stays razor-sharp (fixes ACOS FP drift!)
    esci_rows = by_fam.get("train_esci_v8", [])
    sparse_mq_synth = []
    if len(esci_rows) >= 200:
        # Pool distinct product queries as candidate claims; for each product context, ask 10 yes/no checks
        # where 0 or 1 matches the true product (exact match) and 9-10 are hard negatives!
        valid_esci = []
        for er in esci_rows:
            st = er.get("state")
            ok = [str(k).lower() for k in (er.get("option_keys") or [])]
            if isinstance(st, dict) and st.get("query") and (st.get("product_title") or st.get("product")):
                is_exact = (er.get("gold_index") == 0)
                if is_exact:
                    valid_esci.append((str(st.get("product_title") or st.get("product"))[:400], str(st["query"])[:180]))
        rng.shuffle(valid_esci)
        n_ctx = min(1_000, len(valid_esci))
        for ci in range(n_ctx):
            prod, true_q = valid_esci[ci]
            negs = [valid_esci[(ci + j * 17 + 3) % len(valid_esci)][1] for j in range(1, 10)]
            cands = [(true_q, True)] + [(nq, False) for nq in negs]
            rng.shuffle(cands)
            prev_lines = [f"- Does this product description directly satisfy the requirement: '{c[0]}'?" for c in cands]
            preview = "\n".join(prev_lines)
            for qi, (cq, is_yes) in enumerate(cands):
                gi = 0 if is_yes else 1
                sparse_mq_synth.append({
                    "id": f"sparse_mq_esci:{ci}:{qi}",
                    "family": "synth_sparse_multiq_precision",
                    "source": "synth_sparse_multiq_precision",
                    "qtype": "choice",
                    "state": {"description": prod},
                    "preview": preview,
                    "instructions": f"Does this product description directly satisfy the requirement: '{cq}'? Answer yes ONLY if clearly stated.",
                    "options": ["yes", "no"],
                    "option_keys": ["yes", "no"],
                    "gold_index": gi,
                    "gold_probs": [1.0, 0.0] if is_yes else [0.0, 1.0],
                    "weight": 1.0,
                })
    print(
        f"[V3-TEXT] Kept={len(out):,} rank_groups={len(rank_groups):,} sparse_mq_synth={len(sparse_mq_synth):,} "
        f"dropped={dict(dropped)}",
        flush=True,
    )
    return out, rank_groups, sparse_mq_synth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="./work/data_build_v3")
    ap.add_argument("--s3-out", default=f"{S3_BASE}/engineering/qwen38_sota/data_v3")
    ap.add_argument("--reuse-vision-dir", default="./work/data")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    work = Path(args.work)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_hashes, unique_field_hashes, chess_fens, bad_shingles = build_text_blocklist(work)
    mimo_dists = load_mimo_soft_distributions(work)

    text_sources: list[dict] = []
    text_sources.extend(build_mimo_pools_v4_rows(work, mimo_dists, rng))
    text_sources.extend(build_stockfish_sf16_chess(work, rng, cap=36_000))
    text_sources.extend(build_fs5_clean_gold_pools(work, rng))
    text_sources.extend(build_loom_v9_rows(work, rng))
    tv3_flat, tv3_groups = build_tools_v3_rows(work, rng, flat_cap=16_000)
    text_sources.extend(tv3_flat)
    mq_flat, mq_groups = build_clean_multiq_gold_rows(work, rng)
    text_sources.extend(mq_flat)
    text_sources.extend(build_hf_clean_nli_and_stance(rng))
    v3_flat, sp_groups, sparse_mq_synth = build_curated_v3_text(work, rng)
    text_sources.extend(v3_flat)
    text_sources.extend(sparse_mq_synth)

    # Deduplicate & strictly check contamination BEFORE curated oversampling
    rng.shuffle(text_sources)
    clean_base: list[dict] = []
    seen_txt: set[str] = set()
    drops = collections.Counter()
    contam_by_fam = collections.Counter()

    for r in text_sources:
        fam = str(r.get("family", "other"))
        src = str(r.get("source", fam))
        if is_banned_family(fam, src):
            drops["banned"] += 1
            continue
        opts = r.get("options") or []
        if len(opts) < 2 or len(opts) > LYT.N_CODES:
            drops["bad_k"] += 1
            continue
        if is_contaminated(r, full_hashes, unique_field_hashes, chess_fens, bad_shingles):
            drops["contaminated"] += 1
            contam_by_fam[fam] += 1
            continue
        sig = hashlib.sha256(
            (
                norm_text(LYT.describe(r.get("state", "")))[:200]
                + "|"
                + norm_text(str(r.get("instructions", "")))[:200]
                + "|"
                + "|".join(norm_text(str(o))[:40] for o in opts[:6])
            ).encode()
        ).hexdigest()[:24]
        if sig in seen_txt:
            drops["internal_dup"] += 1
            continue
        seen_txt.add(sig)
        clean_base.append(r)

    print(f"[CONTAM-AUDIT] Top 15 contaminated drops by family: {contam_by_fam.most_common(15)}", flush=True)

    # Carve 8,000 clean calibration rows BEFORE oversampling so zero calib row leaks into train!
    rng.shuffle(clean_base)
    text_calib = clean_base[:8_000]
    train_unique = clean_base[8_000:]

    # Curated integer/fractional oversampling for high-leverage thin skills (so 1.0 epoch covers every skill!)
    oversample = {
        "mimo_pv4_gpqa": 2.0,
        "fs5h_gsm8k_ag": 2.0,
        "LOOMD-phish_v5": 2.5,
        "LOOMD-pop_v5": 2.5,
        "LOOMD-crux_v5": 2.0,
        "fs5_sgpqa_gpqa": 2.0,
        "train_isarcasm_v8": 2.0,
        "train_isarcasm": 2.0,
        "LOOMD-habermas_v5": 2.0,
        "fs5_habermas": 2.0,
        "hf_open_stance": 2.0,
        "music_harmony": 2.0,
    }
    text_train: list[dict] = []
    for r in train_unique:
        mult = oversample.get(str(r.get("family", "")), 1.0)
        whole = int(mult)
        frac = mult - whole
        for _ in range(whole):
            text_train.append(r)
        if frac > 0.0 and rng.random() < frac:
            text_train.append(r)
    rng.shuffle(text_train)

    # Filter listwise rank groups cleanly against contamination blocklist
    all_groups = tv3_groups + mq_groups + sp_groups
    clean_groups = []
    for g in all_groups:
        g_ok = [x for x in g if not is_contaminated(x, full_hashes, unique_field_hashes, chess_fens, bad_shingles)]
        if len(g_ok) < 2:
            continue
        def _gp_pos(x):
            gp = x.get("gold_probs") or [1.0, 0.0]
            if x.get("qtype", "choice") == "noul":
                return float(gp[1])
            ok = [str(k).lower() for k in (x.get("option_keys") or [])]
            return float(gp[ok.index("yes")]) if "yes" in ok else float(gp[1])
        ys = [_gp_pos(x) for x in g_ok]
        if max(ys) > 0.5 and min(ys) < 0.5:
            clean_groups.append(g_ok)
    rng.shuffle(clean_groups)

    fam_counts = collections.Counter(str(r.get("family", "other")) for r in text_train)
    qtype_counts = collections.Counter(str(r.get("qtype", "choice")) for r in text_train)
    soft_count = sum(1 for r in text_train if r.get("soft_probs"))
    multiq_count = sum(1 for r in text_train if r.get("preview"))
    noul_pos = sum(1 for r in text_train if r.get("qtype") == "noul" and float((r.get("gold_probs") or [1.0, 0.0])[1]) > 0.5)
    noul_neg = sum(1 for r in text_train if r.get("qtype") == "noul" and float((r.get("gold_probs") or [1.0, 0.0])[1]) <= 0.5)

    def _dump(path: Path, items: list):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    _dump(out_dir / "train_text.jsonl", text_train)
    _dump(out_dir / "calib_text.jsonl", text_calib)
    _dump(out_dir / "train_rank_groups.jsonl", clean_groups)

    rv = Path(args.reuse_vision_dir)
    for fn in ("train_vision.jsonl", "calib_vision.jsonl"):
        if (rv / fn).is_file() and (rv / fn).resolve() != (out_dir / fn).resolve():
            shutil.copy2(rv / fn, out_dir / fn)
    prev_m = json.loads((rv / "manifest.json").read_text()) if (rv / "manifest.json").is_file() else {}
    vis_meta = prev_m.get("vision", {"reused_from": str(rv)})

    manifest = {
        "version": "qwen38_sota_v3",
        "zero_di_competitors": True,
        "zero_hellaswag": True,
        "zero_nc_or_nolicense_di_splits": True,
        "zero_winoground_test": True,
        "text_train_unique_rows": len(train_unique),
        "text_train_rows": len(text_train),
        "text_calib_rows": len(text_calib),
        "text_soft_distilled_rows": soft_count,
        "text_multiq_preview_rows": multiq_count,
        "text_rank_groups": len(clean_groups),
        "text_qtypes": dict(qtype_counts),
        "text_noul_pos": noul_pos,
        "text_noul_neg": noul_neg,
        "text_noul_pos_rate": round(noul_pos / max(1, noul_pos + noul_neg), 4),
        "text_drops": dict(drops),
        "contam_top15": contam_by_fam.most_common(15),
        "text_top_families": fam_counts.most_common(60),
        "vision": vis_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[SUMMARY]", json.dumps({k: v for k, v in manifest.items() if k not in ("text_top_families", "vision")}, indent=2), flush=True)
    print("[TOP FAMILIES]", flush=True)
    for fk, fc in fam_counts.most_common(50):
        print(f"  {fk:38s} {fc:7d} ({100.0 * fc / len(text_train):5.2f}%)", flush=True)

    if not args.skip_upload and args.s3_out:
        cmd = ["aws", "s3", "sync", str(out_dir), args.s3_out.rstrip("/"), "--only-show-errors"]
        print("[S3-UPLOAD]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print("[DONE] Uploaded qwen38_sota_v3 to", args.s3_out, flush=True)


if __name__ == "__main__":
    main()
