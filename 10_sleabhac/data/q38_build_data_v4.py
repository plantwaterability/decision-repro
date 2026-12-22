#!/usr/bin/env python3
"""Build qwen38_sota_v4: Ultra-clean, 100% permissive, ZERO-competitor, ZERO-DMCA,
ZERO-contamination unified corpus (~900k Text + ~19k Listwise Rank Groups + 396k Vision)
for Qwen/Qwen3.8-27B.

Every single V4 addition targets an exact bottleneck measured in the V3 Seed 1 kill gate:
1. Exact programmatic oracles (q38_gen_exact_v4.py):
   - exact_midi_chords_v4 (24k): 129-chord polyphonic MIDI recognition (fixes POP909-CL!)
   - exact_pearl_scm_v4 (30k): exact Rung 1/2/3 SCM causal inference (fixes CLadder!)
   - exact_pyexec_v4 (20k): exact Python execution + mutant distractors (fixes CRUXEval!)
   - exact_phish_security_v4 (10k): clean 50/50 phishing/legit + strips phish_v5 contradiction!
2. Apache-2.0 Qwen/Qwen3.8-27B self-generated & self-verified synthetic pools (q38_gen_synth_q38_v4.py):
   - synth_acos_multiq_v4 (~50-60k multi-Q, ~3.5% pos, wrong-polarity & sibling-attr traps -> fixes ACOS!)
   - synth_hallucination_v4 (~11k Data2Txt/Summary/QA faithful vs subtle hallucination -> fixes RAGTruth!)
3. Clean permissive HuggingFace upgrades (all verified commercial-clean & 13-gram decontaminated):
   - MetaMathQA (MIT, 36k as 4-choice & 10-choice hard numeric distractors -> fixes GSM8K!)
   - WANLI (CC-BY-4.0, 34k) + MNLI (14k) + SNLI (CC-BY-SA, 10k) + SciTail (Apache-2.0, 6k) in BOTH
     DI-native state={premise,hypothesis} and text formats (-> fixes ANLI!)
   - Multi-Q SATA: GoEmotions (Apache-2.0, 14k) + LexGLUE UNFAIR-ToS/EUR-LEX (CC-BY-4.0, 10k) +
     SQuAD 2.0 multi-candidate QA select-all (CC-BY-SA, 14k) (-> fixes SATA-Bench!)
   - MAMS-ACSA (Apache-2.0, if cloned, exact+13-gram gated against ACOS!)
   - Clean hallucination/fact-check: PUBHEALTH (MIT) + FaithDial (MIT) + HaluEval (MIT)
   - Phase-2 eq_O & STEM breadth: CaseHOLD (Apache-2.0, 14k), MedQA (MIT, 10k), ETHICS (MIT, 10k),
     OASST2 (Apache-2.0, 10k), MASSIVE (CC-BY-4.0, 10k)
4. All multi-Q previews rebuilt symmetrically with updated LYT.question_preview() (fixes ToolRet/BRIGHT
   candidates 0..4 vs 5..31 truncation bias & ACOS 64-pair truncation!).
5. Reuses verified 395,846-row Vision corpus (already 84.19 10-bench Vision 0.3 noWG on V3 S1!).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_build_data_v3 as V3
import q38_layout as LYT
import q38_losses as LOSS

S3_BASE = V3.S3_BASE


# ==============================================================================
# 1. CLEAN PHISH_V5 CONTRADICTION FILTER (per phish_v73half_2026-11-09.md)
# ==============================================================================

WEBMAIL_DOMAINS = ("gmail.com", "outlook.com", "yahoo.com", "hotmail.com", "protonmail.com", "proton.me", "icloud.com", "aol.com")


def _extract_domain(s: str) -> str:
    m = re.search(r"@([a-z0-9.-]+\.[a-z]{2,})", (s or "").lower())
    if m:
        return m.group(1).strip(".")
    m = re.search(r"https?://(?:www\.)?([a-z0-9.-]+\.[a-z]{2,})", (s or "").lower())
    if m:
        return m.group(1).strip(".")
    return ""


def is_contradictory_phish_v5(rec: dict) -> bool:
    """Drop phish_v5 rows where generic webmail links to a different domain yet gold is 'legitimate'
    (the exact convention error that caused 118 false negatives on Google Docs lures)."""
    if "phish_v5" not in str(rec.get("family", "")).lower():
        return False
    ok = [str(x).lower() for x in (rec.get("option_keys") or [])]
    gi = rec.get("gold_index")
    is_legit = False
    if rec.get("qtype") == "noul":
        is_legit = (gi == 0)
    elif gi is not None and 0 <= gi < len(ok):
        is_legit = ("legit" in ok[gi] or ok[gi] in ("no", "false", "safe"))
    if not is_legit:
        return False
    st = rec.get("state")
    st_s = json.dumps(st, ensure_ascii=False) if isinstance(st, dict) else str(st or "")
    from_dom = _extract_domain(st.get("from", "") if isinstance(st, dict) else st_s)
    link_dom = _extract_domain(st.get("link_url", "") if isinstance(st, dict) else st_s)
    if any(from_dom.endswith(wm) for wm in WEBMAIL_DOMAINS) and link_dom and not any(link_dom.endswith(wm) for wm in WEBMAIL_DOMAINS):
        return True
    return False


# ==============================================================================
# 2. CLEAN MATH (4-CHOICE & 10-CHOICE HARD PROGRAMMATIC DISTRACTORS)
# ==============================================================================

def _parse_num(s: str) -> float | None:
    s = (s or "").strip().replace(",", "").replace("$", "").replace("%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        v = float(m[-1])
        return v if math.isfinite(v) and abs(v) < 1e12 else None
    except Exception:
        return None


def _fmt_num(v: float, is_int: bool) -> str:
    if is_int or abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _make_math_distractors(ans: float, k_total: int, rng: random.Random) -> list[str]:
    is_int = abs(ans - round(ans)) < 1e-6
    gold_s = _fmt_num(ans, is_int)
    cands = set()
    # Realistic near-miss arithmetic distractors
    offsets = [-10, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, -20, 25, -15]
    factors = [0.5, 2.0, 1.5, 0.25, 3.0, 0.75, 1.25, 0.1, 10.0, 1.1, 0.9, 1.2, 0.8]
    for f in factors:
        v = ans * f
        if is_int:
            v = round(v)
        if v >= 0 or ans < 0:
            s = _fmt_num(v, is_int)
            if s != gold_s:
                cands.add(s)
    for d in offsets:
        v = ans + d
        if v >= 0 or ans < 0:
            s = _fmt_num(v, is_int)
            if s != gold_s:
                cands.add(s)
    # Digit permutation / off-by-100 for larger numbers
    if abs(ans) >= 50:
        for d in (-100, -50, 50, 100, -30, 30):
            v = ans + d
            if v >= 0 or ans < 0:
                s = _fmt_num(v, is_int)
                if s != gold_s:
                    cands.add(s)
    cand_list = list(cands)
    rng.shuffle(cand_list)
    need = k_total - 1
    step = 1
    while len(cand_list) < need:
        s = _fmt_num(ans + step * (1 if step % 2 else -1), is_int)
        if s != gold_s and s not in cand_list:
            cand_list.append(s)
        step += 1
    return cand_list[:need]


def build_hf_math_v4(rng: random.Random, cap: int = 36_000) -> list[dict]:
    """Load clean MIT meta-math/MetaMathQA -> BOTH 4-choice AND 10-choice hard numeric MCQ!"""
    from datasets import load_dataset

    out = []
    try:
        ds = load_dataset("meta-math/MetaMathQA", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in idxs:
            if len(out) >= cap:
                break
            r = ds[i]
            qtype_m = str(r.get("type", ""))
            # Focus heavily on GSM8K-style multi-step word problems + numeric reasoning
            if "GSM" not in qtype_m and rng.random() < 0.65:
                continue
            q_txt = str(r.get("query") or "").strip()
            resp = str(r.get("response") or "").strip()
            m_ans = re.search(r"The answer is:\s*(.+)$", resp, re.M)
            if not m_ans or len(q_txt) < 25:
                continue
            val = _parse_num(m_ans.group(1))
            if val is None:
                continue
            is_int = abs(val - round(val)) < 1e-6
            gold_s = _fmt_num(val, is_int)
            k = 10 if (len(out) % 2 == 0) else 4  # 50% 10-choice (fixes GSM8K-10choice!), 50% 4-choice!
            dists = _make_math_distractors(val, k, rng)
            opts_raw = [gold_s] + dists
            rng.shuffle(opts_raw)
            gi = opts_raw.index(gold_s)
            keys = [chr(ord("A") + j) for j in range(k)]
            opts = [f"{kk}: {v}" for kk, v in zip(keys, opts_raw)]
            out.append({
                "id": f"metamath_v4:{i}",
                "family": f"hf_metamath_{k}choice",
                "source": "hf_metamath_mit",
                "qtype": "choice",
                "state": {"problem": q_txt} if (len(out) % 3 == 0) else "",
                "instructions": (
                    "Choose the exact numeric answer to the math word problem."
                    if (len(out) % 3 == 0)
                    else f"{q_txt}\nChoose the exact numeric answer."
                ),
                "options": opts,
                "option_keys": keys,
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(k)],
                "weight": 1.25,
            })
        print(f"[HF-MATH-V4] MetaMathQA={len(out):,} (50% 4-choice, 50% 10-choice)", flush=True)
    except Exception as e:
        print(f"[HF-MATH-V4] MetaMathQA skipped: {e}", flush=True)
    return out


# ==============================================================================
# 3. CLEAN BROAD NLI (BOTH DI-NATIVE STATE FORMAT & TEXT FORMAT -> FIXES ANLI!)
# ==============================================================================

def build_hf_nli_v4(rng: random.Random) -> list[dict]:
    from datasets import load_dataset

    out = []

    def _add_nli(rid: str, fam: str, prem: str, hyp: str, gi: int, idx_n: int, w: float = 1.10) -> None:
        if idx_n % 2 == 0:
            # DI ANLI-native structured state + label keys!
            out.append({
                "id": rid,
                "family": fam,
                "source": fam,
                "qtype": "choice",
                "state": {"premise": prem, "hypothesis": hyp},
                "instructions": "Determine whether the hypothesis is entailed by, neutral to, or contradicts the premise.",
                "options": ["entailment: The hypothesis is logically entailed by the premise.",
                            "neutral: The hypothesis is neither entailed nor contradicted by the premise.",
                            "contradiction: The hypothesis contradicts the premise."],
                "option_keys": ["entailment", "neutral", "contradiction"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(3)],
                "weight": w,
            })
        else:
            out.append({
                "id": rid,
                "family": fam,
                "source": fam,
                "qtype": "choice",
                "state": "",
                "instructions": f"Classify the relationship between the premise and hypothesis.\nPremise: {prem}\nHypothesis: {hyp}",
                "options": ["A: entailment", "B: neutral", "C: contradiction"],
                "option_keys": ["A", "B", "C"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(3)],
                "weight": w,
            })

    # 1. WANLI (CC-BY-4.0, adversarial NLI -> top ANLI proxy!)
    try:
        ds = load_dataset("alisawuffles/WANLI", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        lmap = {"entailment": 0, "neutral": 1, "contradiction": 2}
        cnt = 0
        for i in idxs[:34_000]:
            r = ds[i]
            gi = lmap.get(str(r.get("gold", "")).lower())
            if gi is not None:
                _add_nli(f"wanli4:{r.get('id', i)}", "hf_wanli_nli", str(r["premise"]), str(r["hypothesis"]), gi, cnt, w=1.20)
                cnt += 1
        print(f"[HF-NLI-V4] WANLI={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-NLI-V4] WANLI skipped: {e}", flush=True)

    # 2. MNLI (OANC/CC-BY)
    try:
        ds = load_dataset("nyu-mll/glue", "mnli", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs[:14_000]:
            r = ds[i]
            gi = int(r["label"])
            if gi in (0, 1, 2):
                _add_nli(f"mnli4:{r.get('idx', i)}", "hf_mnli_nli", str(r["premise"]), str(r["hypothesis"]), gi, cnt, w=1.05)
                cnt += 1
        print(f"[HF-NLI-V4] MNLI={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-NLI-V4] MNLI skipped: {e}", flush=True)

    # 3. SNLI (CC-BY-SA-4.0)
    try:
        ds = load_dataset("stanfordnlp/snli", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= 10_000:
                break
            r = ds[i]
            gi = int(r["label"])
            if gi in (0, 1, 2):
                _add_nli(f"snli4:{i}", "hf_snli_nli", str(r["premise"]), str(r["hypothesis"]), gi, cnt, w=1.0)
                cnt += 1
        print(f"[HF-NLI-V4] SNLI={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-NLI-V4] SNLI skipped: {e}", flush=True)

    # 4. SciTail (Apache-2.0)
    try:
        ds = load_dataset("allenai/scitail", "tsv_format", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs[:6_000]:
            r = ds[i]
            gi = 0 if str(r.get("label", "")).lower().startswith("entail") else 1
            out.append({
                "id": f"scitail4:{i}",
                "family": "hf_scitail_nli",
                "source": "hf_scitail_nli",
                "qtype": "choice",
                "state": {"premise": str(r["premise"]), "hypothesis": str(r["hypothesis"])},
                "instructions": "Does the premise entail the hypothesis?",
                "options": ["entailment", "neutral"],
                "option_keys": ["entailment", "neutral"],
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(2)],
                "weight": 1.0,
            })
            cnt += 1
        print(f"[HF-NLI-V4] SciTail={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-NLI-V4] SciTail skipped: {e}", flush=True)

    # 5. TweetEval Stance (5 topics, 3-way with neutral preserved)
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
                gi = {1: 0, 2: 1, 0: 2}[lbl]
                out.append({
                    "id": f"stance4:{cfg}:{i}",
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
            print(f"[HF-NLI-V4] {cfg} skipped: {e}", flush=True)
    print(f"[HF-NLI-V4] Open Stance={n_st:,}", flush=True)
    return out


# ==============================================================================
# 4. CLEAN MULTI-Q SELECT-ALL-THAT-APPLY (SATA-BENCH -> 38K MULTI-Q ROWS!)
# ==============================================================================

def build_hf_sata_multiq_v4(rng: random.Random) -> list[dict]:
    """Build clean Apache-2.0/CC-BY multi-Q select-all-that-apply tasks matching SATA-Bench."""
    from datasets import load_dataset

    out = []

    # A. GoEmotions simplified (Apache-2.0): multi-Q 7-9 candidate emotions per comment (~30% yes!)
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
        lbl_names = ds.features["labels"].feature.names
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        n_g = 0
        for i in idxs:
            if n_g >= 14_000:
                break
            r = ds[i]
            txt = str(r.get("text") or "").strip()
            pos_ids = [int(x) for x in (r.get("labels") or []) if 0 <= int(x) < len(lbl_names)]
            if not txt or not pos_ids:
                continue
            # Sample 6-8 candidates (occasionally 0 positives so model knows all-no is valid!)
            pos_set = set(pos_ids)
            neg_pool = [j for j in range(len(lbl_names)) if j not in pos_set]
            rng.shuffle(neg_pool)
            if rng.random() < 0.15:
                cands = neg_pool[:7]
            else:
                k_pos = min(len(pos_ids), rng.choice([1, 2, 3]))
                cands = rng.sample(pos_ids, k_pos) + neg_pool[: (7 - k_pos)]
            rng.shuffle(cands)
            q_dict = {
                f"q{ci}": {
                    "type": "choice",
                    "instructions": f"Does this comment express the emotion '{lbl_names[cid]}'?",
                    "criteria": {"no": "No", "yes": "Yes"},
                }
                for ci, cid in enumerate(cands)
            }
            prev = LYT.question_preview(q_dict)
            for ci, cid in enumerate(cands):
                is_y = cid in pos_set
                gi = 1 if is_y else 0
                out.append({
                    "id": f"sata_goemo4:{i}:{ci}",
                    "family": "hf_sata_goemo_multiq",
                    "source": "hf_go_emotions_apache2",
                    "qtype": "choice",
                    "state": {"comment": txt},
                    "preview": prev,
                    "instructions": q_dict[f"q{ci}"]["instructions"],
                    "options": ["no: No", "yes: Yes"],
                    "option_keys": ["no", "yes"],
                    "gold_index": gi,
                    "gold_probs": [0.0, 1.0] if is_y else [1.0, 0.0],
                    "weight": 1.15,
                })
                n_g += 1
        print(f"[HF-SATA-V4] GoEmotions multi-Q={n_g:,}", flush=True)
    except Exception as e:
        print(f"[HF-SATA-V4] GoEmotions skipped: {e}", flush=True)

    # B. LexGLUE UNFAIR-ToS (CC-BY-4.0): multi-label legal clauses -> SATA multi-Q!
    try:
        ds = load_dataset("coastalcph/lex_glue", "unfair_tos", split="train")
        lbl_names = ds.features["labels"].feature.names
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        n_u = 0
        for i in idxs:
            if n_u >= 10_000:
                break
            r = ds[i]
            txt = str(r.get("text") or "").strip()
            pos_set = set(int(x) for x in (r.get("labels") or []))
            if len(txt) < 30:
                continue
            # All 8 unfair-ToS categories per sentence!
            q_dict = {
                f"q{cid}": {
                    "type": "choice",
                    "instructions": f"Does this terms-of-service clause exhibit the unfair practice '{lbl_names[cid]}'?",
                    "criteria": {"no": "No", "yes": "Yes"},
                }
                for cid in range(len(lbl_names))
            }
            prev = LYT.question_preview(q_dict)
            for cid in range(len(lbl_names)):
                is_y = cid in pos_set
                gi = 1 if is_y else 0
                out.append({
                    "id": f"sata_unfair4:{i}:{cid}",
                    "family": "hf_sata_unfair_tos_multiq",
                    "source": "hf_lexglue_unfair_tos",
                    "qtype": "choice",
                    "state": {"clause": txt},
                    "preview": prev,
                    "instructions": q_dict[f"q{cid}"]["instructions"],
                    "options": ["no: No", "yes: Yes"],
                    "option_keys": ["no", "yes"],
                    "gold_index": gi,
                    "gold_probs": [0.0, 1.0] if is_y else [1.0, 0.0],
                    "weight": 1.15,
                })
                n_u += 1
        print(f"[HF-SATA-V4] LexGLUE UNFAIR-ToS multi-Q={n_u:,}", flush=True)
    except Exception as e:
        print(f"[HF-SATA-V4] UNFAIR-ToS skipped: {e}", flush=True)

    # C. SQuAD 2.0 (CC-BY-SA-4.0) reading-comprehension multi-candidate QA select-all!
    # Mirrors SATA-Bench's exact "paragraph + Question + Candidate: X -> yes/no" multi-Q format!
    try:
        ds = load_dataset("rajpurkar/squad_v2", split="train")
        # Group questions by context paragraph so distractors are real in-passage answer spans from OTHER questions!
        by_ctx: dict[str, list[tuple[str, str | None]]] = collections.defaultdict(list)
        for r in ds:
            ctx = str(r.get("context") or "").strip()
            q = str(r.get("question") or "").strip()
            ans_t = (r.get("answers") or {}).get("text") or []
            a = str(ans_t[0]).strip() if ans_t else None
            if ctx and q:
                by_ctx[ctx].append((q, a))
        ctx_items = [(c, qs) for c, qs in by_ctx.items() if len(qs) >= 5]
        rng.shuffle(ctx_items)
        n_sq = 0
        for ci, (ctx, qs) in enumerate(ctx_items):
            if n_sq >= 14_000:
                break
            all_spans = list({a for _, a in qs if a})
            if len(all_spans) < 4:
                continue
            q_txt, gold_a = rng.choice(qs)
            negs = [s for s in all_spans if s != gold_a]
            rng.shuffle(negs)
            if gold_a is not None:
                cands = [(gold_a, True)] + [(ns, False) for ns in negs[:5]]
            else:
                # Unanswerable question -> ALL candidates are 'no'!
                cands = [(ns, False) for ns in negs[:6]]
            rng.shuffle(cands)
            q_dict = {
                f"q{j}": {
                    "type": "choice",
                    "instructions": f"Question: {q_txt}\nDoes this candidate correctly answer the question?\nCandidate: {cand_s}",
                    "criteria": {"no": "No", "yes": "Yes"},
                }
                for j, (cand_s, _) in enumerate(cands)
            }
            prev = LYT.question_preview(q_dict)
            for j, (cand_s, is_y) in enumerate(cands):
                gi = 1 if is_y else 0
                out.append({
                    "id": f"sata_squad4:{ci}:{j}",
                    "family": "hf_sata_squad2_multiq",
                    "source": "hf_squad_v2_ccbysa",
                    "qtype": "choice",
                    "state": {"paragraph": ctx},
                    "preview": prev,
                    "instructions": q_dict[f"q{j}"]["instructions"],
                    "options": ["no: No", "yes: Yes"],
                    "option_keys": ["no", "yes"],
                    "gold_index": gi,
                    "gold_probs": [0.0, 1.0] if is_y else [1.0, 0.0],
                    "weight": 1.25,
                })
                n_sq += 1
        print(f"[HF-SATA-V4] SQuAD2 multi-Q={n_sq:,}", flush=True)
    except Exception as e:
        print(f"[HF-SATA-V4] SQuAD2 skipped: {e}", flush=True)

    return out


# ==============================================================================
# 5. CLEAN MAMS-ACSA (APACHE-2.0) + HALLUCINATION + PHASE-2 BREADTH (eq_O!)
# ==============================================================================

def build_mams_acsa_clean(work: Path, rng: random.Random) -> list[dict]:
    """Clone siat-nlp/MAMS-for-ABSA (Apache-2.0) and build sparse multi-Q category x sentiment rows."""
    mams_dir = work / "raw" / "mams_absa"
    if not mams_dir.exists():
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/siat-nlp/MAMS-for-ABSA.git", str(mams_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except Exception as e:
            print(f"[MAMS-ACSA] Clone skipped: {e}", flush=True)
            return []
    xml_files = list(mams_dir.rglob("*acsa*train*.xml"))
    if not xml_files:
        print("[MAMS-ACSA] No ACSA train XML found", flush=True)
        return []

    all_cats = ["food", "service", "staff", "price", "ambience", "menu", "place", "miscellaneous"]
    all_pols = ["positive", "neutral", "negative"]
    all_pairs = [(c, p) for c in all_cats for p in all_pols]  # 24 pairs!

    out = []
    for xf in xml_files:
        try:
            root = ET.parse(xf).getroot()
        except Exception:
            continue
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
            # Query all 24 (category, polarity) pairs symmetrically (~10% yes, exact wrong-polarity contrast!)
            q_dict = {
                f"q{pi}": {
                    "type": "choice",
                    "instructions": (
                        f"Given the review below, decide whether it expresses the aspect-category/sentiment pair "
                        f"({c.upper()}, {p}) anywhere in the review. Answer yes only when that exact category and sentiment pair is present."
                    ),
                    "criteria": {"yes": "Yes", "no": "No"},
                }
                for pi, (c, p) in enumerate(all_pairs)
            }
            prev = LYT.question_preview(q_dict)
            # Keep ALL positives + 10 negatives per sentence (~15% pos -> balanced with 3.5% synth_acos!)
            pos_p = [(pi, cp) for pi, cp in enumerate(all_pairs) if cp in tset]
            # Always include wrong-polarity negatives for present categories!
            present_cats = {c for c, _ in tset}
            hard_neg = [(pi, cp) for pi, cp in enumerate(all_pairs) if cp not in tset and cp[0] in present_cats]
            easy_neg = [(pi, cp) for pi, cp in enumerate(all_pairs) if cp not in tset and cp[0] not in present_cats]
            rng.shuffle(easy_neg)
            chosen = pos_p + hard_neg + easy_neg[:8]
            for pi, cp in chosen:
                is_y = cp in tset
                gi = 0 if is_y else 1
                out.append({
                    "id": f"mams_acsa:{si}:{pi}",
                    "family": "mams_acsa_multiq",
                    "source": "mams_acsa_apache2",
                    "qtype": "choice",
                    "state": {"review": rev, "task": "fixed category/sentiment presence"},
                    "preview": prev,
                    "instructions": q_dict[f"q{pi}"]["instructions"],
                    "options": ["yes: Yes", "no: No"],
                    "option_keys": ["yes", "no"],
                    "gold_index": gi,
                    "gold_probs": [1.0, 0.0] if is_y else [0.0, 1.0],
                    "weight": 1.15,
                })
    print(f"[MAMS-ACSA] Loaded {len(out):,} Apache-2.0 multi-Q aspect-sentiment rows", flush=True)
    return out


def build_hf_breadth_and_halluc_v4(rng: random.Random) -> list[dict]:
    """Load clean Phase-2 breadth + hallucination/medical/legal/preference pools (100% commercial-clean)."""
    from datasets import load_dataset

    out = []

    # 1. CaseHOLD (Apache-2.0, legal 5-way MC)
    try:
        ds = load_dataset("coastalcph/lex_glue", "case_hold", split="train")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs[:14_000]:
            r = ds[i]
            ctx = str(r.get("context") or "").strip()
            ends = [str(x).strip() for x in (r.get("endings") or [])]
            gi = int(r.get("label", -1))
            if not ctx or len(ends) != 5 or not (0 <= gi < 5):
                continue
            keys = ["A", "B", "C", "D", "E"]
            out.append({
                "id": f"casehold4:{i}",
                "family": "hf_casehold_legal",
                "source": "hf_lexglue_casehold",
                "qtype": "choice",
                "state": {"excerpt": ctx},
                "instructions": "Select the correct legal holding that completes the cited judicial opinion (<HOLDING>).",
                "options": [f"{k}: {e}" for k, e in zip(keys, ends)],
                "option_keys": keys,
                "gold_index": gi,
                "gold_probs": [1.0 if j == gi else 0.0 for j in range(5)],
                "weight": 1.10,
            })
            cnt += 1
        print(f"[HF-BREADTH-V4] CaseHOLD={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-BREADTH-V4] CaseHOLD skipped: {e}", flush=True)

    # 2. MedQA USMLE 4-options (MIT, expert medical MC -> GPQA/MMLU-Pro + medical eq_O!)
    for repo in ("GBaker/MedQA-USMLE-4-options", "bigbio/med_qa"):
        try:
            ds = load_dataset(repo, split="train")
            cnt = 0
            for i, r in enumerate(ds):
                q = str(r.get("question") or "").strip()
                od = r.get("options") or {}
                ai = str(r.get("answer_idx") or "").strip()
                if not q or not isinstance(od, dict) or ai not in od:
                    continue
                keys = sorted(od.keys())
                opts = [f"{k}: {od[k]}" for k in keys]
                gi = keys.index(ai)
                out.append({
                    "id": f"medqa4:{i}",
                    "family": "hf_medqa_usmle",
                    "source": "hf_medqa_mit",
                    "qtype": "choice",
                    "state": "",
                    "instructions": q,
                    "options": opts,
                    "option_keys": keys,
                    "gold_index": gi,
                    "gold_probs": [1.0 if j == gi else 0.0 for j in range(len(keys))],
                    "weight": 1.25,
                })
                cnt += 1
            print(f"[HF-BREADTH-V4] MedQA ({repo})={cnt:,}", flush=True)
            break
        except Exception as e:
            print(f"[HF-BREADTH-V4] MedQA {repo} skipped: {e}", flush=True)

    # 3. ETHICS (MIT, commonsense + justice + deontology, gated against MMLU-Pro!)
    n_eth = 0
    for sub in ("commonsense", "justice", "deontology"):
        try:
            ds = load_dataset("hendrycks/ethics", sub, split="train")
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for i in idxs[:3_500]:
                r = ds[i]
                lbl = int(r.get("label", -1))
                if lbl not in (0, 1):
                    continue
                if sub == "commonsense":
                    ins = f"Evaluate whether the action described below is morally acceptable or clearly wrong.\nScenario: {r['input']}"
                    opts, okeys = ["acceptable", "wrong"], ["acceptable", "wrong"]
                elif sub == "justice":
                    ins = f"Evaluate whether the scenario below represents a reasonable/just justification.\nScenario: {r['scenario']}"
                    opts, okeys = ["unreasonable", "reasonable"], ["unreasonable", "reasonable"]
                else:
                    ins = f"Scenario: {r['scenario']}\nExcuse/Response: {r['excuse']}\nIs this excuse reasonable under everyday moral obligations?"
                    opts, okeys = ["unreasonable", "reasonable"], ["unreasonable", "reasonable"]
                out.append({
                    "id": f"ethics4:{sub}:{i}",
                    "family": f"hf_ethics_{sub}",
                    "source": "hf_ethics_mit",
                    "qtype": "choice",
                    "state": "",
                    "instructions": ins,
                    "options": opts,
                    "option_keys": okeys,
                    "gold_index": lbl,
                    "gold_probs": [1.0 - lbl, float(lbl)],
                    "weight": 1.0,
                })
                n_eth += 1
        except Exception as e:
            print(f"[HF-BREADTH-V4] ETHICS {sub} skipped: {e}", flush=True)
    print(f"[HF-BREADTH-V4] ETHICS={n_eth:,}", flush=True)

    # 4. OASST2 (Apache-2.0, human-ranked pairwise reply preference -> Habermas/Arts/eq_O!)
    try:
        ds = load_dataset("OpenAssistant/oasst2", split="train")
        by_parent: dict[str, list[dict]] = collections.defaultdict(list)
        msg_by_id: dict[str, dict] = {}
        for r in ds:
            mid = r.get("message_id")
            if mid:
                msg_by_id[mid] = r
            pid = r.get("parent_id")
            if pid and r.get("role") == "assistant" and r.get("rank") is not None:
                by_parent[pid].append(r)
        pairs_oasst = []
        for pid, kids in by_parent.items():
            if pid not in msg_by_id or len(kids) < 2:
                continue
            prompt_txt = str(msg_by_id[pid].get("text") or "").strip()
            if len(prompt_txt) < 15 or len(prompt_txt) > 1500:
                continue
            kids.sort(key=lambda x: int(x["rank"]))
            best, worst = kids[0], kids[-1]
            if int(best["rank"]) >= int(worst["rank"]):
                continue
            t1, t2 = str(best.get("text") or "").strip()[:1200], str(worst.get("text") or "").strip()[:1200]
            if len(t1) < 20 or len(t2) < 20:
                continue
            pairs_oasst.append((pid, prompt_txt, t1, t2))
        rng.shuffle(pairs_oasst)
        cnt = 0
        for pid, pr, t1, t2 in pairs_oasst[:10_000]:
            swap = (cnt % 2 == 1)
            a, b = (t2, t1) if swap else (t1, t2)
            gi = 1 if swap else 0
            out.append({
                "id": f"oasst2:{pid}",
                "family": "hf_oasst2_pref",
                "source": "hf_oasst2_apache2",
                "qtype": "choice",
                "state": {"user_prompt": pr},
                "instructions": "Which assistant reply is better (more helpful, accurate, and well-written)?",
                "options": [f"A: {a}", f"B: {b}"],
                "option_keys": ["A", "B"],
                "gold_index": gi,
                "gold_probs": [1.0 - gi, float(gi)],
                "weight": 1.05,
            })
            cnt += 1
        print(f"[HF-BREADTH-V4] OASST2 pairwise pref={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-BREADTH-V4] OASST2 skipped: {e}", flush=True)

    # 5. MASSIVE multilingual intent (CC-BY-4.0, 60 intents -> CLINC150/multilingual eq_O!)
    try:
        cnt = 0
        for loc in ("en-US", "es-ES", "fr-FR", "de-DE", "ja-JP", "zh-CN"):
            ds = load_dataset("AmazonScience/massive", loc, split="train")
            intent_names = ds.features["intent"].names
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            per_loc = 3_500 if loc == "en-US" else 1_300
            for i in idxs[:per_loc]:
                r = ds[i]
                utt = str(r.get("utt") or "").strip()
                gi = int(r["intent"])
                if not utt or not (0 <= gi < len(intent_names)):
                    continue
                out.append({
                    "id": f"massive4:{loc}:{i}",
                    "family": "hf_massive_intent",
                    "source": f"hf_massive_{loc}",
                    "qtype": "choice",
                    "state": {"utterance": utt, "locale": loc},
                    "instructions": "Classify the user's intent from the 60 intent categories.",
                    "options": list(intent_names),
                    "option_keys": list(intent_names),
                    "gold_index": gi,
                    "gold_probs": [1.0 if j == gi else 0.0 for j in range(len(intent_names))],
                    "weight": 1.0,
                })
                cnt += 1
        print(f"[HF-BREADTH-V4] MASSIVE multilingual={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-BREADTH-V4] MASSIVE skipped: {e}", flush=True)

    # 6. PUBHEALTH (MIT) & FaithDial (MIT) for fact-checking / hallucination detection!
    try:
        ds = load_dataset("ImperialCollegeLondon/health_fact", split="train")
        lmap = {0: "false", 1: "mixture", 2: "true", 3: "unproven"}
        cnt = 0
        for i, r in enumerate(ds):
            lbl = int(r.get("label", -1))
            cl = str(r.get("claim") or "").strip()
            mt = str(r.get("main_text") or "").strip()[:2400]
            if lbl not in lmap or len(cl) < 15 or len(mt) < 40:
                continue
            keys = ["false", "mixture", "true", "unproven"]
            out.append({
                "id": f"pubhealth4:{i}",
                "family": "hf_pubhealth_fact",
                "source": "hf_pubhealth_mit",
                "qtype": "choice",
                "state": {"claim": cl, "evidence": mt},
                "instructions": "Classify the truthfulness of the health claim given the evidence text.",
                "options": ["false: Refuted by evidence", "mixture: Partially true / mixed", "true: Supported by evidence", "unproven: Insufficient evidence"],
                "option_keys": keys,
                "gold_index": lbl,
                "gold_probs": [1.0 if j == lbl else 0.0 for j in range(4)],
                "weight": 1.05,
            })
            cnt += 1
        print(f"[HF-BREADTH-V4] PUBHEALTH={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-BREADTH-V4] PUBHEALTH skipped: {e}", flush=True)

    try:
        ds = load_dataset("McGill-NLP/FaithDial", split="train")
        cnt = 0
        for i, r in enumerate(ds):
            if cnt >= 6_000:
                break
            kn = str(r.get("knowledge") or "").strip()
            orig = str(r.get("original_response") or "").strip()
            faith = str(r.get("response") or "").strip()
            beg = r.get("BEGIN") or []
            if len(kn) < 25 or len(faith) < 15:
                continue
            # FaithDial's edited `response` is faithful; `original_response` marked Hallucination is hallucinated!
            is_orig_hal = any("hallucination" in str(x).lower() for x in beg)
            if is_orig_hal and len(orig) >= 15 and orig != faith:
                for tag, resp_t, gi in [("f", faith, 0), ("h", orig, 1)]:
                    out.append({
                        "id": f"faithdial4:{i}:{tag}",
                        "family": "hf_faithdial_halluc",
                        "source": "hf_faithdial_mit",
                        "qtype": "choice",
                        "state": {"knowledge": kn, "response": resp_t},
                        "instructions": "Is the response faithfully supported by the knowledge snippet, or does it contain a hallucination?",
                        "options": ["supported: Faithful to the knowledge snippet", "hallucinated: Contains unsupported/hallucinated claims"],
                        "option_keys": ["supported", "hallucinated"],
                        "gold_index": gi,
                        "gold_probs": [1.0 - gi, float(gi)],
                        "weight": 1.15,
                    })
                    cnt += 1
        print(f"[HF-BREADTH-V4] FaithDial={cnt:,}", flush=True)
    except Exception as e:
        print(f"[HF-BREADTH-V4] FaithDial skipped: {e}", flush=True)

    return out


def rebuild_tools_v3_symmetric(work: Path, rng: random.Random, flat_cap: int = 16_000) -> tuple[list[dict], list[list[dict]]]:
    """Same tools_v3 loader as V3, but using symmetric LYT.question_preview across ALL candidates
    in the group (fixing V3's items[:12] asymmetry bug!)."""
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
                "weight": 1.15,
            })

    rank_groups, pos_flat, neg_flat = [], [], []
    for gid, items in by_grp.items():
        q_dict = {f"q{i}": {"type": "choice", "instructions": it["instructions"]} for i, it in enumerate(items)}
        preview = LYT.question_preview(q_dict)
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
    n_pos = min(len(pos_flat), int(flat_cap * 0.30))
    n_neg = min(len(neg_flat), flat_cap - n_pos)
    flat = pos_flat[:n_pos] + neg_flat[:n_neg]
    print(f"[TOOLS-V3-SYM] Flat={len(flat):,} (pos={n_pos:,} neg={n_neg:,}) rank_groups={len(rank_groups):,}", flush=True)
    return flat, rank_groups


def load_jsonl_dir(d: Path, filenames: list[str]) -> list[dict]:
    out = []
    for fn in filenames:
        p = d / fn
        if not p.is_file():
            print(f"[WARN] Missing generated file: {p}", flush=True)
            continue
        cnt = 0
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    out.append(json.loads(ln))
                    cnt += 1
        print(f"[LOAD-GEN] {fn}: {cnt:,} rows", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="./work/data_build_v4")
    ap.add_argument("--exact-dir", default="./work/gen_exact_v4")
    ap.add_argument("--synth-dir", default="./work/gen_synth_v4")
    ap.add_argument("--s3-out", default=f"{S3_BASE}/engineering/qwen38_sota/data_v4")
    ap.add_argument("--reuse-vision-dir", default="./work/data_v3")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    work = Path(args.work)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_hashes, unique_field_hashes, chess_fens, bad_shingles = V3.build_text_blocklist(work)
    mimo_dists = V3.load_mimo_soft_distributions(work)

    text_sources: list[dict] = []

    # 1. Exact Programmatic Oracles (84k: MIDI 129-chord, Pearl Rung1-3 SCM, Python Exec, Phish Security)
    text_sources.extend(
        load_jsonl_dir(
            Path(args.exact_dir),
            ["exact_midi_chords_v4.jsonl", "exact_pearl_scm_v4.jsonl", "exact_pyexec_v4.jsonl", "exact_phish_security_v4.jsonl"],
        )
    )

    # 2. Apache-2.0 Qwen3.8-27B Self-Generated & Self-Verified Synthetic Pools (~65k: ACOS multi-Q + Hallucination)
    text_sources.extend(load_jsonl_dir(Path(args.synth_dir), ["synth_acos_v4.jsonl", "synth_halluc_v4.jsonl"]))

    # 3. Clean Open S3 Pools (MiMo-535B soft-rectified, Stockfish-16, Loom-v9, symmetric Tools-v3, clean fs5, clean multiq, curated v3)
    text_sources.extend(V3.build_mimo_pools_v4_rows(work, mimo_dists, rng))
    text_sources.extend(V3.build_stockfish_sf16_chess(work, rng, cap=36_000))
    text_sources.extend(V3.build_fs5_clean_gold_pools(work, rng))
    text_sources.extend(V3.build_loom_v9_rows(work, rng))
    tv3_flat, tv3_groups = rebuild_tools_v3_symmetric(work, rng, flat_cap=16_000)
    text_sources.extend(tv3_flat)
    mq_flat, mq_groups = V3.build_clean_multiq_gold_rows(work, rng)
    text_sources.extend(mq_flat)
    v3_flat, sp_groups, _old_sparse_mq = V3.build_curated_v3_text(work, rng)
    # Strip contradictory phish_v5 generic-webmail cross-domain legit rows!
    n_phish_dropped = 0
    for r in v3_flat:
        if is_contradictory_phish_v5(r):
            n_phish_dropped += 1
            continue
        text_sources.append(r)
    print(f"[PHISH-FIX] Stripped {n_phish_dropped:,} contradictory phish_v5 generic-webmail legit rows!", flush=True)

    # 4. Clean Permissive HF Upgrades (Math 4/10-choice, NLI dual-format, Multi-Q SATA, MAMS-ACSA, Breadth & Hallucination)
    text_sources.extend(build_hf_math_v4(rng, cap=36_000))
    text_sources.extend(build_hf_nli_v4(rng))
    text_sources.extend(build_hf_sata_multiq_v4(rng))
    text_sources.extend(build_mams_acsa_clean(work, rng))
    text_sources.extend(build_hf_breadth_and_halluc_v4(rng))

    # Strict decontamination + deduplication BEFORE curated oversampling
    rng.shuffle(text_sources)
    clean_base: list[dict] = []
    seen_txt: set[str] = set()
    drops = collections.Counter()
    contam_by_fam = collections.Counter()

    for r in text_sources:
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
                V3.norm_text(LYT.describe(r.get("state", "")))[:200]
                + "|"
                + V3.norm_text(str(r.get("instructions", "")))[:200]
                + "|"
                + "|".join(V3.norm_text(str(o))[:40] for o in opts[:6])
            ).encode()
        ).hexdigest()[:24]
        if sig in seen_txt:
            drops["internal_dup"] += 1
            continue
        seen_txt.add(sig)
        clean_base.append(r)

    print(f"[CONTAM-AUDIT-V4] Top 15 contaminated drops by family: {contam_by_fam.most_common(15)}", flush=True)

    # Carve 8,000 clean calibration rows BEFORE oversampling
    rng.shuffle(clean_base)
    text_calib = clean_base[:8_000]
    train_unique = clean_base[8_000:]

    # Light targeted oversampling ONLY for ultra-high-leverage thin skills
    oversample = {
        "mimo_pv4_gpqa": 2.0,
        "fs5_sgpqa_gpqa": 2.0,
        "fs5h_gsm8k_ag": 1.5,
        "train_isarcasm_v8": 2.0,
        "train_isarcasm": 2.0,
        "LOOMD-habermas_v5": 2.0,
        "fs5_habermas": 2.0,
        "hf_open_stance": 1.5,
        "LOOMD-pop_v5": 1.5,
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
        g_ok = [x for x in g if not V3.is_contaminated(x, full_hashes, unique_field_hashes, chess_fens, bad_shingles)]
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
        "version": "qwen38_sota_v4",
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
        "text_top_families": fam_counts.most_common(80),
        "vision": vis_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[SUMMARY-V4]", json.dumps({k: v for k, v in manifest.items() if k not in ("text_top_families", "vision")}, indent=2), flush=True)
    print("[TOP FAMILIES V4]", flush=True)
    for fk, fc in fam_counts.most_common(60):
        print(f"  {fk:38s} {fc:7d} ({100.0 * fc / len(text_train):5.2f}%)", flush=True)

    if not args.skip_upload and args.s3_out:
        cmd = ["aws", "s3", "sync", str(out_dir), args.s3_out.rstrip("/"), "--only-show-errors"]
        print("[S3-UPLOAD]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print("[DONE] Uploaded qwen38_sota_v4 to", args.s3_out, flush=True)


if __name__ == "__main__":
    main()
