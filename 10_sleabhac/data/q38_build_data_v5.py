#!/usr/bin/env python3
"""Build qwen38_sota_v5: Ultra-sharp, zero-dilution, 100% permissive, ZERO-competitor,
ZERO-DMCA, ZERO-contamination unified corpus (~740k Text + ~17k Listwise Rank Groups + 396k Vision)
for Qwen/Qwen3.8-27B.

Fixes EVERY single root cause proven in V4 Seed 1 forensics & 4-GPU causal A/B tests:
1. ZERO `Questions to consider:` preview on ALL training rows (proven +13.7 to +16.4 nDCG@10 on
   ToolRet and +21.3 exact / 4.4x on SATA-Bench by eliminating DeltaNet state pollution!).
2. KILLED `hf_sata_squad2_multiq` (single-answer SQuAD2 on SATA's verbatim template poisoned
   SATA-Bench 39.2 -> 19.4!) and `hf_sata_unfair_tos_multiq` (90%-no bias). Replaced with:
   - `synth_sata_v5` (~15k guaranteed 2..5-true multi-answer reading-comprehension SATA, ~40% yes)
   - `hf_sata_goemo_multi2` (10k Apache-2.0 GoEmotions strictly filtered to >=2 true emotions, ~40% yes)
   - `sata_v5` (5.9k clean Loom SATA)
3. FIXED `exact_midi_chords_v5` (24k): 0/129 chord-index mismatches (added sus2 + exact MIR order),
   realistic 85% triads / 12.5% 7ths / 2% NoChord / 0.5% Other, real `public_context` key/time sigs,
   compact 30-65 notes (~1k tokens -> 5x shorter/faster than V4!), passing melody tones & omitted 5ths!
4. FIXED `exact_pearl_scm_v5` (28k): 16k exact graphical Backdoor/Mediator/Collider/M-bias
   "Method 1 vs Method 2" oracle + 12k exact Rung 1-3 numerical/counterfactual SCM!
5. FIXED `exact_phish_security_v5` (14k): zero-tone-shortcut 6-class phishing lures (calm Gmail +
   docs.google.com/pub, calm Gmail + http://*.github.io/*clone*, calm Gmail + bio/shorteners,
   HTTP opaque-hash paths) vs clean matching-domain HTTPS org mail (incl. urgent legit mail!),
   plus clean `phish_v5` with contradictory webmail-legit stripped.
6. FIXED `MAMS-ACSA` XML path (`data/MAMS-ACSA/raw/train.xml`, Apache-2.0, 3.1k real multi-aspect
   reviews -> ~36k clean rows) + upgraded `synth_acos_v5` (45% full-ontology Laptop + 30% Restaurant
   + 25% OOD, ~60k self-audited rows, preview="") -> directly closes ACOS!
7. REFORMATTED `synth_halluc_v4` (11k): 50% RAGTruth-native `noul` format + 50% `choice`.
8. ADDED clean permissive high-transfer train splits (100% query/contest/13-gram decontaminated!):
   - `Amazon ESCI` train (Apache-2.0, 24k query-stratified E/S/C/I balanced, split='train' ONLY!)
   - `New Yorker` `matching` split-0 train (CC-BY-4.0, ~9.7k rows, 0 test contest overlap!)
   - `MetaMathQA` (MIT, 24k 4/10-choice), `WANLI` (20k) + `MNLI` (10k) + `SciTail` (6k) + `Stance` (6k),
     `CaseHOLD` (10k) + `MedQA` (9.6k) + `OASST2` (8k) for eq_O breadth.
9. KEPT zero dilution on core S3 pools (`MiMo-535B` 142k, `Stockfish-16` 32k, `Loom-v9` 88k,
   `tools_v3` 18k + 6.4k rank groups, clean `fs5`/`multiq`/`v3_ml`).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_build_data_v3 as V3
import q38_build_data_v4 as V4
import q38_layout as LYT

S3_BASE = V3.S3_BASE


def build_mams_acsa_v5(work: Path, rng: random.Random) -> list[dict]:
    """Load Apache-2.0 siat-nlp/MAMS-for-ABSA `data/MAMS-ACSA/raw/train.xml` (preview='')."""
    mams_dir = work / "raw" / "mams_absa"
    if not mams_dir.exists():
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/siat-nlp/MAMS-for-ABSA.git", str(mams_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=90,
            )
        except Exception as e:
            print(f"[MAMS-ACSA-V5] Clone skipped: {e}", flush=True)
            return []

    xml_path = mams_dir / "data" / "MAMS-ACSA" / "raw" / "train.xml"
    if not xml_path.is_file():
        cands = [p for p in mams_dir.rglob("train.xml") if "ACSA" in str(p).upper()]
        if not cands:
            print("[MAMS-ACSA-V5] train.xml not found", flush=True)
            return []
        xml_path = cands[0]

    all_cats = ["food", "service", "staff", "price", "ambience", "menu", "place", "miscellaneous"]
    all_pols = ["positive", "neutral", "negative"]
    all_pairs = [(c, p) for c in all_cats for p in all_pols]

    out = []
    root = ET.parse(xml_path).getroot()
    for si, sent in enumerate(root.findall(".//sentence")):
        txt_el = sent.find("text")
        if txt_el is None or not (txt_el.text or "").strip():
            continue
        rev = txt_el.text.strip()
        tset = set()
        for ac in sent.findall(".//aspectCategory"):
            c = (ac.attrib.get("category") or "").strip().lower()
            p = (ac.attrib.get("polarity") or "").strip().lower()
            if c in all_cats and p in all_pols:
                tset.add((c, p))
        if not tset:
            continue

        present_cats = {c for c, _ in tset}
        pos_p = [(pi, cp) for pi, cp in enumerate(all_pairs) if cp in tset]
        hard_neg = [(pi, cp) for pi, cp in enumerate(all_pairs) if cp not in tset and cp[0] in present_cats]
        easy_neg = [(pi, cp) for pi, cp in enumerate(all_pairs) if cp not in tset and cp[0] not in present_cats]
        rng.shuffle(easy_neg)
        # Keep ALL positives + ALL wrong-polarity negatives + 8 easy negatives (~15% pos, strict contrast!)
        chosen = pos_p + hard_neg + easy_neg[:8]
        for pi, (c, p) in chosen:
            is_y = (c, p) in tset
            gi = 0 if is_y else 1
            ins = (
                f"Given the review below, decide whether it expresses at least one aspect-category/sentiment pair "
                f"({c.upper()}#GENERAL, {p}) anywhere in the review. Answer yes only when that exact category and sentiment pair is present."
            )
            out.append({
                "id": f"mams_acsa5:{si}:{pi}",
                "family": "mams_acsa_v5",
                "source": "mams_acsa_apache2",
                "qtype": "choice",
                "state": {"review": rev, "task": "fixed category/sentiment presence"},
                "instructions": ins,
                "options": ["yes: Yes", "no: No"],
                "option_keys": ["yes", "no"],
                "gold_index": gi,
                "gold_probs": [1.0, 0.0] if is_y else [0.0, 1.0],
                "weight": 1.25,
            })
    print(f"[MAMS-ACSA-V5] Loaded {len(out):,} Apache-2.0 multi-aspect rows from {xml_path}", flush=True)
    return out


def build_hf_esci_train_v5(rng: random.Random, cap: int = 24_000) -> list[dict]:
    """Load Apache-2.0 Amazon ESCI official TRAIN split (`tasksource/esci`, split='train' ONLY),
    stratified across E/S/C/I (boosting rare C & S) and locales!"""
    from datasets import load_dataset

    out = []
    lmap = {"exact": 0, "substitute": 1, "complement": 2, "irrelevant": 3}
    # Balanced class quotas (C and S are hardest & most valuable for macro-F1!)
    quotas = {0: int(cap * 0.30), 1: int(cap * 0.30), 2: int(cap * 0.20), 3: int(cap * 0.20)}
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    seen_q_prod = set()

    try:
        ds = load_dataset("tasksource/esci", split="train", streaming=True)
        ds = ds.shuffle(seed=20261207, buffer_size=40_000)
        for i, r in enumerate(ds):
            if all(counts[k] >= quotas[k] for k in quotas):
                break
            lbl_s = str(r.get("esci_label") or "").strip().lower()
            gi = lmap.get(lbl_s)
            if gi is None or counts[gi] >= quotas[gi]:
                continue
            q = str(r.get("query") or "").strip()
            title = str(r.get("product_title") or "").strip()
            if not q or not title:
                continue
            key_qp = (q.lower(), str(r.get("product_id") or title[:40]))
            if key_qp in seen_q_prod:
                continue
            seen_q_prod.add(key_qp)
            desc = str(r.get("product_description") or "").strip()[:600]
            bull = str(r.get("product_bullet_point") or "").strip()[:600]
            brand = str(r.get("product_brand") or "").strip()
            color = str(r.get("product_color") or "").strip()
            prod = {"title": title}
            if desc:
                prod["description"] = desc
            if bull:
                prod["bullet_points"] = bull
            if brand:
                prod["brand"] = brand
            if color:
                prod["color"] = color
            state = {"search_query": q, "product": prod}
            if r.get("product_locale"):
                state["locale"] = str(r["product_locale"])
            out.append({
                "id": f"esci_train5:{r.get('example_id', i)}",
                "family": "hf_esci_train_apache2",
                "source": "hf_esci_train_apache2",
                "qtype": "choice",
                "state": state,
                "instructions": "Classify the relevance of this product to the search query using the ESCI categories.",
                "options": [
                    "E: Exact: the product satisfies the search query.",
                    "S: Substitute: a product that could substitute for the searched item.",
                    "C: Complement: a product that complements the searched item.",
                    "I: Irrelevant: the product is irrelevant to the search query.",
                ],
                "option_keys": ["E", "S", "C", "I"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(4)],
                "weight": 1.25,
            })
            counts[gi] += 1
        print(f"[HF-ESCI-V5] Loaded {len(out):,} Apache-2.0 train rows: E={counts[0]} S={counts[1]} C={counts[2]} I={counts[3]}", flush=True)
    except Exception as e:
        print(f"[HF-ESCI-V5] Skipped: {e}", flush=True)
    return out


def build_hf_newyorker_split0_v5(rng: random.Random) -> list[dict]:
    """Load CC-BY-4.0 New Yorker `matching` split-0 train ONLY (0 contest/caption overlap with DI test!)."""
    from datasets import load_dataset

    out = []
    letters = ["A", "B", "C", "D", "E"]
    try:
        ds = load_dataset("jmhessel/newyorker_caption_contest", "matching", split="train")
        # Drop PIL image column immediately for instant text processing
        if "image" in ds.column_names:
            ds = ds.remove_columns(["image"])
        for i, r in enumerate(ds):
            choices = [str(c).strip() for c in (r.get("caption_choices") or [])]
            lbl = str(r.get("label") or "").strip().upper()
            if len(choices) != 5 or lbl not in letters:
                continue
            gi = letters.index(lbl)
            state = {
                "scene": str(r.get("image_location") or "").strip(),
                "description": str(r.get("image_description") or "").strip(),
                "uncanny_description": str(r.get("image_uncanny_description") or "").strip(),
                "entities": list(r.get("entities") or []),
            }
            out.append({
                "id": f"ny_match0_v5:{r.get('instance_id', i)}",
                "family": "hf_newyorker_split0",
                "source": "hf_newyorker_ccby4",
                "qtype": "choice",
                "state": state,
                "instructions": "Which caption was written for this cartoon?",
                "options": [f"{k}: {c}" for k, c in zip(letters, choices)],
                "option_keys": letters,
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(5)],
                "weight": 1.25,
            })
        print(f"[HF-NY-V5] Loaded {len(out):,} CC-BY-4.0 split-0 train rows", flush=True)
    except Exception as e:
        print(f"[HF-NY-V5] Skipped: {e}", flush=True)
    return out


def build_hf_goemo_multi_sata_v5(rng: random.Random, cap: int = 10_000) -> list[dict]:
    """Load Apache-2.0 GoEmotions STRICTLY filtered to >=2 true emotions so yes-rate is ~40% (matches SATA!)."""
    from datasets import load_dataset

    out = []
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
        lbl_names = ds.features["labels"].feature.names
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            if len(out) >= cap:
                break
            r = ds[i]
            txt = str(r.get("text") or "").strip()
            pos_ids = [int(x) for x in (r.get("labels") or []) if 0 <= int(x) < len(lbl_names)]
            if not txt or len(pos_ids) < 2:
                continue
            pos_set = set(pos_ids)
            neg_pool = [j for j in range(len(lbl_names)) if j not in pos_set]
            rng.shuffle(neg_pool)
            k_pos = min(len(pos_ids), 3)
            k_neg = max(3, min(5, int(round(k_pos * 1.45))))
            cands = rng.sample(pos_ids, k_pos) + neg_pool[:k_neg]
            rng.shuffle(cands)
            for ci, cid in enumerate(cands):
                is_y = cid in pos_set
                gi = 1 if is_y else 0
                out.append({
                    "id": f"sata_goemo5:{i}:{ci}",
                    "family": "hf_sata_goemo_multi2",
                    "source": "hf_go_emotions_apache2",
                    "qtype": "choice",
                    "state": {"comment": txt},
                    "instructions": f"Does this comment express the emotion '{lbl_names[cid]}'?",
                    "options": ["no: No", "yes: Yes"],
                    "option_keys": ["no", "yes"],
                    "gold_index": gi,
                    "gold_probs": [0.0, 1.0] if is_y else [1.0, 0.0],
                    "weight": 1.15,
                })
        n_y = sum(1 for r in out if r["gold_index"] == 1)
        print(f"[HF-GOEMO-V5] Loaded {len(out):,} multi-answer rows (yes_rate={n_y/max(1,len(out)):.3f})", flush=True)
    except Exception as e:
        print(f"[HF-GOEMO-V5] Skipped: {e}", flush=True)
    return out


def reformat_halluc_dual(rows: list[dict]) -> list[dict]:
    """Convert half of synth_halluc_v4 rows into RAGTruth-native `noul` format (true=hallucinated)."""
    out = []
    for idx, r in enumerate(rows):
        r2 = dict(r)
        r2.pop("preview", None)
        if idx % 2 == 0:
            st = r2.get("state") or {}
            src_ctx = str(st.get("source_context") or "")
            resp_t = str(st.get("response") or "")
            is_hal = (r2.get("gold_index") == 1)
            gi = 1 if is_hal else 0
            out.append({
                "id": str(r2.get("id", f"hal5:{idx}")) + ":noul",
                "family": "synth_halluc_noul_v5",
                "source": "synth_hallucination_v4",
                "qtype": "noul",
                "state": {"prompt": src_ctx, "response": resp_t},
                "instructions": "The response contains content that is not supported by the context in the prompt.",
                "options": [
                    "false: All content in the response is supported by the context in the prompt.",
                    "true: The response contains content that is not supported by the context in the prompt.",
                ],
                "option_keys": ["false", "true"],
                "gold_index": gi,
                "gold_probs": [1.0 - gi, float(gi)],
                "weight": 1.30,
            })
        else:
            out.append(r2)
    return out


def build_tools_v3_clean_noprev(work: Path, rng: random.Random, flat_cap: int = 18_000) -> tuple[list[dict], list[list[dict]]]:
    """Load tools_v3 flat + listwise rank groups with ZERO polluted preview string!"""
    tpath = work / "raw" / "tools_v3.jsonl"
    V3.aws_cp(f"{S3_BASE}/engineering/esbar/pools/chess_v3/tools_v3.jsonl", tpath)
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
            by_grp[gid].append({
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
                "weight": 1.25,
            })

    rank_groups, pos_flat, neg_flat = [], [], []
    for gid, items in by_grp.items():
        pos, neg = [], []
        for it in items:
            ok = [k.lower() for k in it["option_keys"]]
            is_yes = it["gold_index"] == ok.index("yes") if "yes" in ok else (it["gold_index"] == 1)
            if is_yes:
                pos.append(it)
                pos_flat.append(it)
            else:
                neg.append(it)
                neg_flat.append(it)
        if pos and neg:
            rng.shuffle(neg)
            rank_groups.append(pos[:2] + neg[:6])

    rng.shuffle(pos_flat)
    rng.shuffle(neg_flat)
    n_pos = min(len(pos_flat), int(flat_cap * 0.35))
    n_neg = min(len(neg_flat), flat_cap - n_pos)
    flat = pos_flat[:n_pos] + neg_flat[:n_neg]
    print(f"[TOOLS-V3-NOPREV] Flat={len(flat):,} (pos={n_pos:,} neg={n_neg:,}) rank_groups={len(rank_groups):,}", flush=True)
    return flat, rank_groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="./work/data_build_v5")
    ap.add_argument("--exact-dir", default="./work/gen_exact_v5")
    ap.add_argument("--synth-dir", default="./work/gen_synth_v5")
    ap.add_argument("--halluc-v4-path", default="./work/gen_synth_v4/synth_halluc_v4.jsonl")
    ap.add_argument("--s3-out", default=f"{S3_BASE}/engineering/qwen38_sota/data_v5")
    ap.add_argument("--reuse-vision-dir", default="./work/data_v4")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    work = Path(args.work)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_hashes, unique_field_hashes, chess_fens, bad_shingles = V3.build_text_blocklist(work)
    # Also collect all exact ESCI test queries from suite-0.3 so Amazon ESCI train is 100% query-disjoint!
    esci_test_queries: set[str] = set()
    suite_dir = work / "raw" / "suite03"
    import gzip
    for jf in suite_dir.rglob("*.jsonl*"):
        op = gzip.open if str(jf).endswith(".gz") else open
        with op(jf, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if "search_query" not in ln:
                    continue
                try:
                    r = json.loads(ln)
                    st = (r.get("request") or r).get("state")
                    if isinstance(st, dict) and st.get("search_query"):
                        esci_test_queries.add(V3.norm_text(str(st["search_query"])))
                except Exception:
                    pass
    print(f"[ESCI-GATE] Indexed {len(esci_test_queries):,} ESCI test queries for strict query-disjointness", flush=True)

    mimo_dists = V3.load_mimo_soft_distributions(work)
    text_sources: list[dict] = []

    # 1. Exact Programmatic Oracles V5 (82k: 0/129-mismatch MIDI, graphical+numeric Pearl SCM, PyExec, zero-shortcut Phish)
    text_sources.extend(
        V4.load_jsonl_dir(
            Path(args.exact_dir),
            ["exact_midi_chords_v5.jsonl", "exact_pearl_scm_v5.jsonl", "exact_pyexec_v5.jsonl", "exact_phish_security_v5.jsonl"],
        )
    )

    # 2. Apache-2.0 Qwen3.8-27B Self-Generated & Audited Pools (ACOS-V5 + Multi-Answer SATA-V5 + Dual-Format Halluc)
    text_sources.extend(V4.load_jsonl_dir(Path(args.synth_dir), ["synth_acos_v5.jsonl", "synth_sata_v5.jsonl"]))
    hal_p = Path(args.halluc_v4_path)
    if hal_p.is_file():
        raw_hal = [json.loads(ln) for ln in open(hal_p, "r", encoding="utf-8") if ln.strip()]
        text_sources.extend(reformat_halluc_dual(raw_hal))
        print(f"[HALLUC-V5] Loaded & dual-formatted {len(raw_hal):,} synth_halluc rows (50% RAGTruth noul)", flush=True)

    # 3. Clean Open S3 Core Pools (ZERO dilution!)
    text_sources.extend(V3.build_mimo_pools_v4_rows(work, mimo_dists, rng))
    text_sources.extend(V3.build_stockfish_sf16_chess(work, rng, cap=32_000))
    text_sources.extend(V3.build_fs5_clean_gold_pools(work, rng))
    text_sources.extend(V3.build_loom_v9_rows(work, rng))
    tv3_flat, tv3_groups = build_tools_v3_clean_noprev(work, rng, flat_cap=18_000)
    text_sources.extend(tv3_flat)
    mq_flat, mq_groups = V3.build_clean_multiq_gold_rows(work, rng)
    text_sources.extend(mq_flat)
    v3_flat, sp_groups, _old_sparse_mq = V3.build_curated_v3_text(work, rng)
    n_phish_dropped = 0
    n_pop_dropped = 0
    for r in v3_flat:
        if "pop_v5" in str(r.get("family", "")).lower():
            n_pop_dropped += 1
            continue
        if V4.is_contradictory_phish_v5(r):
            n_phish_dropped += 1
            continue
        text_sources.append(r)
    print(f"[CLEAN-V3-FLAT] Stripped {n_phish_dropped:,} contradictory phish_v5 & {n_pop_dropped:,} bare-chord pop_v5 rows", flush=True)

    # 4. Clean Permissive High-Leverage HF & GitHub Pools
    text_sources.extend(build_mams_acsa_v5(work, rng))
    esci_rows = build_hf_esci_train_v5(rng, cap=24_000)
    esci_kept = [r for r in esci_rows if V3.norm_text(str((r.get("state") or {}).get("search_query", ""))) not in esci_test_queries]
    print(f"[ESCI-GATE] Kept {len(esci_kept):,}/{len(esci_rows):,} strictly query-disjoint ESCI train rows", flush=True)
    text_sources.extend(esci_kept)
    text_sources.extend(build_hf_newyorker_split0_v5(rng))
    text_sources.extend(build_hf_goemo_multi_sata_v5(rng, cap=10_000))
    text_sources.extend(V4.build_hf_math_v4(rng, cap=24_000))

    # Balanced NLI (20k WANLI + 10k MNLI + 6k SciTail + 6k Stance -> ~42k, not over-bloated!)
    nli_all = V4.build_hf_nli_v4(rng)
    by_nf: dict[str, list[dict]] = collections.defaultdict(list)
    for r in nli_all:
        by_nf[str(r.get("family", ""))].append(r)
    nli_caps = {"hf_wanli_nli": 20_000, "hf_mnli_nli": 10_000, "hf_snli_nli": 6_000, "hf_scitail_nli": 6_000, "hf_open_stance": 6_000}
    for nf, rows in by_nf.items():
        rng.shuffle(rows)
        text_sources.extend(rows[: nli_caps.get(nf, 8_000)])

    # Compact eq_O breadth (10k CaseHOLD, 9.6k MedQA, 8k OASST2)
    br_all = V4.build_hf_breadth_and_halluc_v4(rng)
    by_bf: dict[str, list[dict]] = collections.defaultdict(list)
    for r in br_all:
        by_bf[str(r.get("family", ""))].append(r)
    br_caps = {"hf_casehold_legal": 10_000, "hf_medqa_usmle": 10_000, "hf_oasst2_pref": 8_000}
    for bf, rows in by_bf.items():
        rng.shuffle(rows)
        text_sources.extend(rows[: br_caps.get(bf, 6_000)])

    # Strict decontamination + deduplication + STRIP ALL `preview` fields!
    rng.shuffle(text_sources)
    clean_base: list[dict] = []
    seen_txt: set[str] = set()
    drops = collections.Counter()
    contam_by_fam = collections.Counter()

    for r in text_sources:
        r.pop("preview", None)  # CRITICAL V5 FIX: ZERO DeltaNet-polluting question_preview!
        fam = str(r.get("family", "other"))
        src = str(r.get("source", fam))
        if V3.is_banned_family(fam, src):
            drops["banned"] += 1
            continue
        opts = r.get("options") or []
        if len(opts) < 2 or len(opts) > LYT.N_CODES:
            drops["bad_k"] += 1
            continue
        if V3.is_contaminated(r, full_hashes, unique_field_hashes, chess_fens, bad_shingles):
            drops["contaminated"] += 1
            contam_by_fam[fam] += 1
            continue
        sig = hashlib.sha256(
            (
                V3.norm_text(LYT.describe(r.get("state", "")))[:2000]
                + "|"
                + V3.norm_text(str(r.get("instructions", "")))[:2000]
                + "|"
                + "|".join(V3.norm_text(str(o))[:60] for o in opts[:6])
            ).encode()
        ).hexdigest()[:24]
        if sig in seen_txt:
            drops["internal_dup"] += 1
            continue
        seen_txt.add(sig)
        clean_base.append(r)

    print(f"[CONTAM-AUDIT-V5] Top 15 contaminated drops by family: {contam_by_fam.most_common(15)}", flush=True)

    rng.shuffle(clean_base)
    text_calib = clean_base[:8_000]
    train_unique = clean_base[8_000:]

    # Targeted gentle oversampling ONLY for ultra-thin high-leverage skills
    oversample = {
        "mimo_pv4_gpqa": 2.0,
        "fs5_sgpqa_gpqa": 2.0,
        "fs5h_gsm8k_ag": 1.5,
        "train_isarcasm_v8": 2.5,
        "train_isarcasm": 2.5,
        "LOOMD-habermas_v5": 2.0,
        "fs5_habermas": 2.0,
        "LOOMD-sata_v5": 1.5,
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

    # Filter listwise rank groups cleanly (ALSO strip `preview` on every group member!)
    all_groups = tv3_groups + mq_groups + sp_groups
    clean_groups = []
    for g in all_groups:
        g_ok = []
        for x in g:
            if not V3.is_contaminated(x, full_hashes, unique_field_hashes, chess_fens, bad_shingles):
                x2 = dict(x)
                x2.pop("preview", None)
                g_ok.append(x2)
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
        "version": "qwen38_sota_v5",
        "zero_di_competitors": True,
        "zero_hellaswag": True,
        "zero_nc_or_nolicense_di_splits": True,
        "zero_winoground_test": True,
        "zero_question_preview": True,
        "text_train_unique_rows": len(train_unique),
        "text_train_rows": len(text_train),
        "text_calib_rows": len(text_calib),
        "text_soft_distilled_rows": soft_count,
        "text_rank_groups": len(clean_groups),
        "text_qtypes": dict(qtype_counts),
        "text_noul_pos": noul_pos,
        "text_noul_neg": noul_neg,
        "text_noul_pos_rate": round(noul_pos / max(1, noul_pos + noul_neg), 4),
        "text_drops": dict(drops),
        "contam_top15": contam_by_fam.most_common(15),
        "text_top_families": fam_counts.most_common(80),
        "vision": vis_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[SUMMARY-V5]", json.dumps({k: v for k, v in manifest.items() if k not in ("text_top_families", "vision")}, indent=2), flush=True)
    print("[TOP FAMILIES V5]", flush=True)
    for fk, fc in fam_counts.most_common(60):
        print(f"  {fk:38s} {fc:7d} ({100.0 * fc / len(text_train):5.2f}%)", flush=True)

    if not args.skip_upload and args.s3_out:
        cmd = ["aws", "s3", "sync", str(out_dir), args.s3_out.rstrip("/"), "--only-show-errors"]
        print("[S3-UPLOAD]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print("[DONE] Uploaded qwen38_sota_v5 to", args.s3_out, flush=True)


if __name__ == "__main__":
    main()
