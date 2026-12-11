#!/usr/bin/env python3
"""8x H200 Data-Parallel Self-Generation & Self-Audit with Apache-2.0 Qwen/Qwen3.8-27B (V6).

Generates 5 ultra-targeted, 100% Apache-2.0, zero-competitor synthetic decision corpora (~30m on 8x H200):
1. `synth_acos_v6` (~55k rows, `is_multiq=True`):
   - FIXES V5's -29-pt ACOS bug: ZERO `FOOD#GENERAL` positives! Explicitly injects `FOOD#GENERAL`
     as a HARD NEGATIVE on restaurant reviews so the model cleanly predicts `FOOD#QUALITY`,
     `FOOD#STYLE_OPTIONS`, and `FOOD#PRICES` instead of `FOOD#GENERAL`.
   - Realistic polarity distribution (52% positive, 5% neutral, 43% negative vs V5's 22% neutral!).
   - 45% Restaurant, 40% Laptop (full fine-grained ontology), 15% OOD domains.
   - Exact ACOS options (`yes: The exact category/sentiment pair is present.`, `no: ... absent.`).
2. `synth_sata_v6` (~18k rows, `is_multiq=True`):
   - Multi-answer select-all-that-apply (2..5 TRUE out of 7..9, ~45% yes), self-audited.
3. `synth_humicroedit_v6` (~6k pairs, 50/50 balanced):
   - Subtle 1-word news-headline humor edits (`Which edited news headline is funnier?`),
     verified by bidirectional order-swapped self-audit (keeps ONLY high-agreement pairs!).
4. `synth_bright_v6` + `synth_bright_groups_v6` (~14k 50/50 flat rows + ~2k listwise rank groups, `is_multiq=True`):
   - Reasoning-support document retrieval across 12 technical/scientific domains: each query gets
     2 genuinely relevant background-principle/theorem/mechanism docs + 4 keyword-overlapping
     irrelevant distractor docs (teaches exact BRIGHT reasoning relevance at 50/50 balance!).
5. `synth_halluc_v6` (~5k RAGTruth-native `noul` rows, 50/50 balanced):
   - Targets Data2txt (JSON/table subtle numeric/attribute fabrications), QA (legitimate synthesis
     vs unsupported claims), and Summary tracks!
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_gen_synth_q38_v5 as S5
import q38_layout as LYT

# CRITICAL V6 FIX: NO `FOOD#GENERAL` in positive restaurant taxonomy!
# Restaurant food opinions belong strictly to QUALITY, PRICES, or STYLE_OPTIONS.
RESTAURANT_CATS_V6 = [
    "FOOD#QUALITY", "FOOD#PRICES", "FOOD#STYLE_OPTIONS",
    "DRINKS#QUALITY", "DRINKS#PRICES", "DRINKS#STYLE_OPTIONS",
    "SERVICE#GENERAL", "AMBIENCE#GENERAL",
    "RESTAURANT#GENERAL", "RESTAURANT#PRICES", "RESTAURANT#MISCELLANEOUS",
    "LOCATION#GENERAL",
]

LAPTOP_CATS_V6 = S5.LAPTOP_CATS
OOD_TAXONOMIES_V6 = S5.OOD_TAXONOMIES
POLARITIES = ("positive", "neutral", "negative")

ATTR_RUBRIC_V6 = (
    "Attribute guide: "
    "FOOD#QUALITY=taste, freshness, cooking, flavor of food (NEVER FOOD#GENERAL); "
    "FOOD#STYLE_OPTIONS=portion size, menu variety, selection, options, presentation of food (NEVER FOOD#GENERAL); "
    "FOOD#PRICES=cost/value of food; "
    "RESTAURANT#GENERAL=overall dining experience/recommendation of the restaurant; "
    "SERVICE#GENERAL=staff/waiter/delivery speed/friendliness; AMBIENCE#GENERAL=decor, noise, vibe, seating; "
    "LOCATION#GENERAL=neighborhood, view, parking, accessibility; "
    "OPERATION_PERFORMANCE=speed, battery life, crashing, lagging, booting, cooling, reliability; "
    "DESIGN_FEATURES=specs, size, weight, layout, SSD vs eMMC, screen resolution, style; "
    "USABILITY=ease of use, ergonomics; QUALITY=build/material/taste/visual/audio quality; "
    "PRICE/PRICES=cost/value; GENERAL=overall opinion of an entity (used for LAPTOP, SERVICE, AMBIENCE, RESTAURANT, SUPPORT, SOFTWARE  -  NEVER FOOD#GENERAL!). "
    "Use neutral ONLY when the review states a purely lukewarm/mixed/factual opinion without praise or complaint."
)


def sample_acos_spec_v6(rng: random.Random, idx: int) -> dict:
    u_dom = rng.random()
    if u_dom < 0.45:
        dom, cats = "restaurant", RESTAURANT_CATS_V6
    elif u_dom < 0.85:
        dom, cats = "laptop", LAPTOP_CATS_V6
    else:
        dom = rng.choice(list(OOD_TAXONOMIES_V6.keys()))
        cats = OOD_TAXONOMIES_V6[dom]

    u = rng.random()
    if u < 0.10:
        n_pos = 0
    elif u < 0.52:
        n_pos = 1
    elif u < 0.86:
        n_pos = 2
    else:
        n_pos = 3

    chosen_cats = rng.sample(cats, n_pos) if n_pos > 0 else []
    target_pairs = []
    for c in chosen_cats:
        # Realistic ACOS polarity balance: 52% positive, 5% neutral, 43% negative!
        pol = rng.choices(POLARITIES, weights=[0.52, 0.05, 0.43], k=1)[0]
        target_pairs.append((c, pol))

    cand_set: list[tuple[str, str]] = list(target_pairs)
    seen = set(cand_set)

    # Opposite polarities on same category
    for c, pol in target_pairs:
        for p2 in POLARITIES:
            if (c, p2) not in seen:
                seen.add((c, p2))
                cand_set.append((c, p2))

    # CRITICAL V6 HARD NEGATIVES: On restaurant reviews, ALWAYS inject FOOD#GENERAL negatives!
    if dom == "restaurant":
        for p2 in ("positive", "negative", "neutral"):
            if ("FOOD#GENERAL", p2) not in seen:
                seen.add(("FOOD#GENERAL", p2))
                cand_set.append(("FOOD#GENERAL", p2))

    target_ents = {c.split("#")[0] for c, _ in target_pairs}
    siblings = [c for c in cats if c.split("#")[0] in target_ents and c not in chosen_cats]
    rng.shuffle(siblings)
    for sc in siblings[:6]:
        for p2 in ("positive", "negative"):
            if (sc, p2) not in seen and len(cand_set) < 18:
                seen.add((sc, p2))
                cand_set.append((sc, p2))

    all_dom_pairs = [(c, p) for c in cats for p in ("positive", "negative") if (c, p) not in seen]
    rng.shuffle(all_dom_pairs)
    target_m = rng.choice([12, 14, 16])  # ~12-18% positive rate (less extreme negative prior!)
    for cp in all_dom_pairs:
        if len(cand_set) >= target_m:
            break
        seen.add(cp)
        cand_set.append(cp)

    rng.shuffle(cand_set)
    style = rng.choice([
        "short blunt 1-sentence customer review in casual lowercase",
        "concise 1-to-2-sentence online buyer review with realistic implicit phrasing",
        "natural 2-sentence consumer review",
        "terse 1-sentence diner/buyer review like an informal forum post",
    ])
    return {
        "spec_id": f"sacos6:{idx}",
        "domain": dom,
        "target_pairs": target_pairs,
        "candidates": cand_set,
        "style": style,
    }


def make_acos_gen_prompt_v6(tok, spec: dict) -> str:
    dom = spec["domain"]
    pairs = spec["target_pairs"]
    if not pairs:
        excl = sorted({c.split("#")[0] for c, _ in spec["candidates"][:8]})
        user_msg = (
            f"Write a {spec['style']} about a {dom} that states ONLY a brief incidental factual remark "
            f"(e.g., went there on Tuesday, ordered last week, picked it up at noon) "
            f"WITHOUT praising or criticizing any feature ({', '.join(excl[:5])}).\n"
            f"Output ONLY the review text (1 sentence), no quotes or commentary."
        )
    else:
        pair_lines = "\n".join(f"- ({c}, {p})" for c, p in pairs)
        user_msg = (
            f"Write a {spec['style']} about a {dom} that expresses ONLY the following exact aspect-category/sentiment pair(s):\n"
            f"{pair_lines}\n\n"
            f"{ATTR_RUBRIC_V6}\n"
            f"STRICT RULES:\n"
            f"1. Match the exact ENTITY, ATTRIBUTE, and sentiment clearly (e.g. FOOD#QUALITY = taste/flavor, FOOD#STYLE_OPTIONS = portions/menu variety, FOOD#PRICES = food cost).\n"
            f"2. Do NOT mention or imply opinions about any other entity/attribute not listed above.\n"
            f"3. Do NOT write tag names or meta-text. Output ONLY the review text (1-2 sentences)."
        )
    msgs = [
        {"role": "system", "content": "You write realistic, concise customer reviews strictly matching aspect-category/sentiment specifications."},
        {"role": "user", "content": user_msg},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


HUMOR_TOPICS = [
    "US politics and Congress", "tech billionaires and Silicon Valley startups",
    "Wall Street, inflation, and the Federal Reserve", "sports, Olympics, and coaches",
    "celebrities, Hollywood awards, and streaming", "weather, travel delays, and airlines",
    "science discoveries, space missions, and AI", "universities, exams, and academia",
    "international diplomacy and summits", "food trends, restaurants, and diets",
    "real estate, rent prices, and city transit", "smartphones, social media, and influencers",
]


def make_humor_gen_prompt(tok, idx: int, rng: random.Random) -> str:
    topic = HUMOR_TOPICS[idx % len(HUMOR_TOPICS)]
    user_msg = (
        f"Create ONE news-headline humor-edit comparison pair about {topic} in strict minified JSON with keys:\n"
        f"- `funny_headline`: a realistic news headline where ONE single noun or verb was playfully swapped to create sharp, absurd, witty satire (like Reddit/Humicroedit style, e.g. replacing 'Aides' with 'Barbers' or 'Economy' with 'Hamster').\n"
        f"- `flat_headline`: the EXACT SAME base news headline, but with ONE different single-word edit that is mundane, awkward, literal, or noticeably LESS funny.\n"
        f"Both headlines must differ from the same base headline by just 1 word and be similar in length (8-18 words).\n"
        f"Output ONLY valid minified JSON with keys `funny_headline` and `flat_headline`."
    )
    msgs = [
        {"role": "system", "content": "You create sharp satirical single-word news-headline humor edit pairs in strict JSON."},
        {"role": "user", "content": user_msg},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


BRIGHT_DOMAINS = [
    ("biology", "evolutionary biology, cell signaling, immunology, or ecology"),
    ("earth_science", "geology, plate tectonics, meteorology, oceanography, or atmospheric chemistry"),
    ("economics", "microeconomics, game theory, monetary policy, market failures, or auction design"),
    ("psychology", "cognitive biases, developmental psychology, behavioral conditioning, or memory"),
    ("robotics", "kinematics, SLAM, control theory, sensor fusion, or path planning"),
    ("stackoverflow", "systems debugging, concurrency bugs, database indexing, networking, or compiler behavior"),
    ("sustainable_living", "building thermodynamics, solar efficiency, composting chemistry, or water conservation"),
    ("leetcode", "dynamic programming, graph algorithms, segment trees, greedy proofs, or sliding windows"),
    ("theoremqa", "number theory, linear algebra, probability distributions, or real analysis theorems"),
    ("physics", "thermodynamics, electromagnetism, fluid dynamics, or quantum mechanics"),
    ("chemistry", "organic reaction mechanisms, electrochemistry, acid-base equilibria, or spectroscopy"),
    ("computer_architecture", "CPU cache coherence, branch prediction, virtual memory, or SIMD pipelines"),
]


def make_bright_gen_prompt(tok, idx: int) -> tuple[str, str]:
    dom, desc = BRIGHT_DOMAINS[idx % len(BRIGHT_DOMAINS)]
    user_msg = (
        f"Create ONE reasoning-intensive document retrieval case in {dom} ({desc}) in strict minified JSON:\n"
        f"- `query`: a realistic, specific multi-sentence question or problem (2-4 sentences) whose solution requires applying an underlying scientific principle, theorem, or technical mechanism  -  NOT a simple keyword lookup.\n"
        f"- `relevant_docs`: a JSON list of EXACTLY 2 short explanatory paragraphs (3-5 sentences each) explaining the underlying theorem, mechanism, or concept needed to reason out the answer to `query` (do NOT directly restate the final answer; provide the reasoning foundation!).\n"
        f"- `hard_negative_docs`: a JSON list of EXACTLY 2 short paragraphs (3-5 sentences each) that share surface keywords or entities with `query` (lexical distractors!) but discuss an UNRELATED concept/phenomenon that does NOT help solve `query`.\n"
        f"Output ONLY valid minified JSON with keys `query`, `relevant_docs`, `hard_negative_docs`."
    )
    msgs = [
        {"role": "system", "content": "You create high-difficulty reasoning-support document retrieval datasets in strict JSON."},
        {"role": "user", "content": user_msg},
    ]
    return dom, tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


HALLUC_TRACKS = [
    ("Data2txt", "a structured JSON record (business listing, hotel, restaurant, sports box score, or product spec table with 8-12 exact numeric/boolean/string fields) and a 3-5 sentence natural-language overview paragraph"),
    ("Data2txt", "a structured JSON financial/clinical/weather table with exact dates, counts, prices, and ratings, and a 3-5 sentence summary paragraph"),
    ("QA", "a 6-8 sentence factual passage + specific user question, and a 2-4 sentence answer"),
    ("Summary", "a 7-10 sentence news article or technical report + 'Summarize the following text', and a 3-4 sentence summary"),
]


def make_halluc_gen_prompt(tok, idx: int, want_halluc: bool) -> tuple[str, str]:
    track, desc = HALLUC_TRACKS[idx % len(HALLUC_TRACKS)]
    if want_halluc:
        instr = (
            "Write a response that sounds fluent and plausible BUT sneaks in 1-2 subtle factual hallucinations "
            "(e.g., wrong number/date/rating, invented amenity/attribute not in the JSON/passage, flipped negation, or fabricated cause) "
            "that are NOT supported by `prompt`."
        )
    else:
        instr = (
            "Write a response that is 100% factually faithful to `prompt`  -  it may legitimately paraphrase, combine, or synthesize "
            "facts stated in `prompt`, with ZERO invented details, ZERO wrong numbers, and ZERO unsupported claims."
        )
    user_msg = (
        f"Create ONE response-faithfulness verification item ({track}: {desc}) in strict minified JSON:\n"
        f"- `prompt`: the full source context + user instruction (e.g. JSON data or passage + task).\n"
        f"- `response`: {instr}\n"
        f"Output ONLY valid minified JSON with keys `prompt` and `response`."
    )
    msgs = [
        {"role": "system", "content": "You create high-precision hallucination detection datasets in strict JSON."},
        {"role": "user", "content": user_msg},
    ]
    return track, tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-acos-reviews", type=int, default=6400)
    ap.add_argument("--n-sata-cases", type=int, default=2800)
    ap.add_argument("--n-humor-pairs", type=int, default=7200)
    ap.add_argument("--n-bright-queries", type=int, default=2400)
    ap.add_argument("--n-halluc-cases", type=int, default=3600)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    use_dist = "LOCAL_RANK" in os.environ
    if use_dist:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    rng = random.Random(args.seed + rank * 131)
    torch.manual_seed(args.seed + rank)

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).to(device).eval()
    if rank == 0:
        print(f"[SYNTH-V6] Loaded {args.model} across {world} GPUs in {time.time() - t0:.1f}s", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # PART 1: ACOS-V6 (ZERO FOOD#GENERAL positives + explicit hard negatives + 5% neutral!)
    # ==========================================================================
    my_specs = [sample_acos_spec_v6(rng, idx) for idx in range(args.n_acos_reviews) if idx % world == rank]
    acos_prompts = [make_acos_gen_prompt_v6(tok, sp) for sp in my_specs]
    t1 = time.time()
    reviews = S5.batched_generate(model, tok, acos_prompts, batch_size=args.batch_size, max_new_tokens=96, temperature=0.85)

    verify_prompts, valid_idxs = [], []
    for si, (sp, rev) in enumerate(zip(my_specs, reviews)):
        rev = rev.strip().strip('"').strip("'").strip()
        if len(rev) < 14 or len(rev) > 420 or "\n-" in rev or "#" in rev:
            continue
        sp["review"] = rev
        target_str = ", ".join(f"({c}, {p})" for c, p in sp["target_pairs"]) if sp["target_pairs"] else "NONE"
        cand_sample = ", ".join(f"({c}, {p})" for c, p in sp["candidates"][:14])
        vmsg = (
            f"{ATTR_RUBRIC_V6}\n"
            f"Review: {rev}\n"
            f"Intended expressed pairs: {target_str}\n"
            f"Candidate pool: {cand_sample}\n"
            f"Does the review accurately express EVERY intended pair (exact entity, attribute, and polarity) "
            f"WITHOUT clearly expressing any other non-FOOD#GENERAL pair from the candidate pool? Answer ONLY 'PASS' or 'FAIL'."
        )
        msgs = [{"role": "system", "content": "You are a strict dataset quality auditor."}, {"role": "user", "content": vmsg}]
        verify_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        valid_idxs.append(si)

    verdicts = S5.batched_generate(model, tok, verify_prompts, batch_size=args.batch_size * 2, max_new_tokens=5, temperature=0.0)
    acos_rows, n_pass = [], 0
    for si, vd in zip(valid_idxs, verdicts):
        if not vd.upper().startswith("PASS"):
            continue
        n_pass += 1
        sp = my_specs[si]
        rev = sp["review"]
        tset = set(sp["target_pairs"])
        state = (
            {"review": rev, "task": "ACOS fixed category/sentiment presence"}
            if sp["domain"] in ("laptop", "restaurant")
            else {"review": rev, "domain": sp["domain"], "task": "fixed category/sentiment presence"}
        )
        for ci, (cat, pol) in enumerate(sp["candidates"]):
            is_yes = (cat, pol) in tset
            gi = 0 if is_yes else 1
            ins = (
                f"Given the review below, decide whether it expresses at least one aspect-category/sentiment pair "
                f"({cat}, {pol}) anywhere in the review. Answer yes only when that exact category and sentiment pair is present; "
                f"answer no otherwise. Multiple opposite sentiments are separate valid questions."
            )
            acos_rows.append({
                "id": f"{sp['spec_id']}:q{ci}",
                "family": "synth_acos_v6",
                "source": f"synth_acos6_{sp['domain']}",
                "qtype": "choice",
                "is_multiq": True,
                "state": state,
                "instructions": ins,
                "options": [
                    "yes: The exact category/sentiment pair is present.",
                    "no: The exact category/sentiment pair is absent.",
                ],
                "option_keys": ["yes", "no"],
                "gold_index": gi,
                "gold_probs": [1.0, 0.0] if is_yes else [0.0, 1.0],
                "weight": 1.35,
            })

    with open(out_dir / f"synth_acos_v6_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in acos_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V6][rank{rank}] ACOS passed={n_pass}/{len(valid_idxs)} -> {len(acos_rows):,} rows ({time.time() - t1:.1f}s)", flush=True)

    # ==========================================================================
    # PART 2: MULTI-ANSWER SATA-V6 (2..5 TRUE / 7..9, ~45% YES, is_multiq=True)
    # ==========================================================================
    my_sata_idxs = [idx for idx in range(args.n_sata_cases) if idx % world == rank]
    sata_prompts, sata_meta = [], []
    for idx in my_sata_idxs:
        nt, nf, pr = S5.make_sata_gen_prompt(tok, idx, rng)
        sata_meta.append((idx, nt, nf))
        sata_prompts.append(pr)

    t2 = time.time()
    sata_raw = S5.batched_generate(model, tok, sata_prompts, batch_size=max(16, args.batch_size // 2), max_new_tokens=480, temperature=0.80)
    sata_parsed, sata_v_prompts = [], []
    for (idx, nt, nf), raw in zip(sata_meta, sata_raw):
        obj = S5.parse_json_loose(raw)
        if not obj:
            continue
        para = str(obj.get("paragraph") or "").strip()
        qtxt = str(obj.get("question") or "").strip()
        trues = [str(x).strip() for x in (obj.get("true_candidates") or []) if str(x).strip()]
        falses = [str(x).strip() for x in (obj.get("false_candidates") or []) if str(x).strip()]
        t_uniq = list(dict.fromkeys(trues))
        t_low = {x.lower() for x in t_uniq}
        f_uniq = [x for x in dict.fromkeys(falses) if x.lower() not in t_low]
        if len(para) < 120 or len(qtxt) < 12 or len(t_uniq) < 2 or len(f_uniq) < 3:
            continue
        sata_parsed.append((idx, para, qtxt, t_uniq, f_uniq))
        vmsg = (
            f"Paragraph: {para}\nQuestion: {qtxt}\n"
            f"Claimed TRUE answers: {json.dumps(t_uniq)}\n"
            f"Claimed FALSE distractors: {json.dumps(f_uniq)}\n"
            f"Are EVERY one of the claimed TRUE answers undeniably supported by the paragraph, AND EVERY one of the "
            f"claimed FALSE distractors clearly NOT a correct answer? Answer ONLY 'PASS' or 'FAIL'."
        )
        msgs = [{"role": "system", "content": "You are a strict reading-comprehension QA auditor."}, {"role": "user", "content": vmsg}]
        sata_v_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))

    sata_verdicts = S5.batched_generate(model, tok, sata_v_prompts, batch_size=args.batch_size, max_new_tokens=5, temperature=0.0)
    sata_rows, n_spass = [], 0
    for (idx, para, qtxt, t_uniq, f_uniq), vd in zip(sata_parsed, sata_verdicts):
        if not vd.upper().startswith("PASS"):
            continue
        n_spass += 1
        cands = [(c, True) for c in t_uniq] + [(c, False) for c in f_uniq]
        rng.shuffle(cands)
        for ci, (cand_s, is_y) in enumerate(cands):
            gi = 1 if is_y else 0
            ins = f"Question: {qtxt}\nDoes this candidate correctly answer the question?\nCandidate: {cand_s}"
            sata_rows.append({
                "id": f"synth_sata6:{idx}:q{ci}",
                "family": "synth_sata_v6",
                "source": "synth_sata_v6",
                "qtype": "choice",
                "is_multiq": True,
                "state": {"paragraph": para},
                "instructions": ins,
                "options": ["no: No", "yes: Yes"],
                "option_keys": ["no", "yes"],
                "gold_index": gi,
                "gold_probs": [0.0, 1.0] if is_y else [1.0, 0.0],
                "weight": 1.40,
            })

    with open(out_dir / f"synth_sata_v6_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in sata_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V6][rank{rank}] SATA passed={n_spass}/{len(sata_parsed)} -> {len(sata_rows):,} rows ({time.time() - t2:.1f}s)", flush=True)

    # ==========================================================================
    # PART 3: HUMICROEDIT-V6 (Bidirectional Order-Consistent Humor Edit Pairs!)
    # ==========================================================================
    my_h_idxs = [idx for idx in range(args.n_humor_pairs) if idx % world == rank]
    h_prompts = [make_humor_gen_prompt(tok, idx, rng) for idx in my_h_idxs]
    t3 = time.time()
    h_raw = S5.batched_generate(model, tok, h_prompts, batch_size=args.batch_size, max_new_tokens=120, temperature=0.90)
    h_parsed, hv1_prompts, hv2_prompts = [], [], []
    for idx, raw in zip(my_h_idxs, h_raw):
        obj = S5.parse_json_loose(raw)
        if not obj:
            continue
        h_fun = str(obj.get("funny_headline") or "").strip().strip('"')
        h_flt = str(obj.get("flat_headline") or "").strip().strip('"')
        if len(h_fun) < 18 or len(h_flt) < 18 or h_fun.lower() == h_flt.lower():
            continue
        h_parsed.append((idx, h_fun, h_flt))
        # Bidirectional self-audit: judge MUST pick h_fun in BOTH orders (1st AND 2nd)!
        for a_txt, b_txt, dst in ((h_fun, h_flt, hv1_prompts), (h_flt, h_fun, hv2_prompts)):
            vm = (
                f"Which edited news headline is funnier?\n"
                f"A: {a_txt}\nB: {b_txt}\n"
                f"Answer ONLY 'A' or 'B'."
            )
            dst.append(tok.apply_chat_template([{"role": "user", "content": vm}], tokenize=False, add_generation_prompt=True, enable_thinking=False))

    hv1 = S5.batched_generate(model, tok, hv1_prompts, batch_size=args.batch_size * 2, max_new_tokens=3, temperature=0.0)
    hv2 = S5.batched_generate(model, tok, hv2_prompts, batch_size=args.batch_size * 2, max_new_tokens=3, temperature=0.0)
    humor_rows = []
    for (idx, h_fun, h_flt), v1, v2 in zip(h_parsed, hv1, hv2):
        # Must pick 'A' when funny is first AND 'B' when funny is second!
        if not (v1.upper().startswith("A") and v2.upper().startswith("B")):
            continue
        flip = (idx % 2 == 1)
        if flip:
            opts = [f"headline_1: {h_flt}", f"headline_2: {h_fun}"]
            gi = 1
        else:
            opts = [f"headline_1: {h_fun}", f"headline_2: {h_flt}"]
            gi = 0
        humor_rows.append({
            "id": f"synth_humor6:{idx}",
            "family": "synth_humicroedit_v6",
            "source": "synth_humicroedit_v6",
            "qtype": "choice",
            "state": "",
            "instructions": "Which edited news headline is funnier?",
            "options": opts,
            "option_keys": ["headline_1", "headline_2"],
            "gold_index": gi,
            "gold_probs": [1.0, 0.0] if gi == 0 else [0.0, 1.0],
            "weight": 1.35,
        })

    with open(out_dir / f"synth_humicroedit_v6_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in humor_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V6][rank{rank}] HUMOR bidir-verified={len(humor_rows)}/{len(h_parsed)} ({time.time() - t3:.1f}s)", flush=True)

    # ==========================================================================
    # PART 4: BRIGHT-V6 REASONING-SUPPORT RETRIEVAL (50/50 flat + Rank Groups!)
    # ==========================================================================
    my_b_idxs = [idx for idx in range(args.n_bright_queries) if idx % world == rank]
    b_meta, b_prompts = [], []
    for idx in my_b_idxs:
        dom, pr = make_bright_gen_prompt(tok, idx)
        b_meta.append((idx, dom))
        b_prompts.append(pr)

    t4 = time.time()
    b_raw = S5.batched_generate(model, tok, b_prompts, batch_size=max(12, args.batch_size // 3), max_new_tokens=640, temperature=0.80)
    bright_flat, bright_groups = [], []
    for (idx, dom), raw in zip(b_meta, b_raw):
        obj = S5.parse_json_loose(raw)
        if not obj:
            continue
        q_txt = str(obj.get("query") or "").strip()
        rels = [str(x).strip() for x in (obj.get("relevant_docs") or []) if len(str(x).strip()) >= 60]
        negs = [str(x).strip() for x in (obj.get("hard_negative_docs") or []) if len(str(x).strip()) >= 60]
        if len(q_txt) < 40 or len(rels) < 2 or len(negs) < 2:
            continue
        gid = f"sbright6:{idx}"
        grp = []
        # Exact 50/50 balance (2 positives + 2 hard lexical negatives) -> zero negative-prior collapse!
        cands = [(d, True) for d in rels[:2]] + [(d, False) for d in negs[:2]]
        rng.shuffle(cands)
        for ci, (doc_txt, is_rel) in enumerate(cands):
            gi = 1 if is_rel else 0
            rec = {
                "id": f"{gid}:d{ci}",
                "family": "synth_bright_v6",
                "source": f"synth_bright6_{dom}",
                "qtype": "choice",
                "is_multiq": True,
                "rank_group_id": gid,
                "state": {"query": q_txt},
                "instructions": LYT.describe({
                    "candidate": doc_txt,
                    "task": "Assess whether this candidate is relevant/useful to the query. Use the full text below; return the probability of relevance.",
                }),
                "options": [
                    "no: Not relevant/useful to the query.",
                    "yes: Relevant/useful to the query.",
                ],
                "option_keys": ["no", "yes"],
                "gold_index": gi,
                "gold_probs": [0.0, 1.0] if is_rel else [1.0, 0.0],
                "weight": 1.35,
            }
            bright_flat.append(rec)
            grp.append(rec)
        if len(grp) >= 4:
            bright_groups.append(grp)

    with open(out_dir / f"synth_bright_v6_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in bright_flat:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / f"synth_bright_groups_v6_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for g in bright_groups:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V6][rank{rank}] BRIGHT flat={len(bright_flat):,} groups={len(bright_groups):,} ({time.time() - t4:.1f}s)", flush=True)

    # ==========================================================================
    # PART 5: HALLUC-V6 (RAGTruth-native `noul`: Data2txt + QA + Summary, 50/50)
    # ==========================================================================
    my_hal_idxs = [idx for idx in range(args.n_halluc_cases) if idx % world == rank]
    hal_meta, hal_prompts = [], []
    for idx in my_hal_idxs:
        want_hal = (idx % 2 == 0)
        tr, pr = make_halluc_gen_prompt(tok, idx, want_hal)
        hal_meta.append((idx, tr, want_hal))
        hal_prompts.append(pr)

    t5 = time.time()
    hal_raw = S5.batched_generate(model, tok, hal_prompts, batch_size=max(16, args.batch_size // 2), max_new_tokens=420, temperature=0.80)
    hal_parsed, hal_v_prompts = [], []
    for (idx, tr, want_hal), raw in zip(hal_meta, hal_raw):
        obj = S5.parse_json_loose(raw)
        if not obj:
            continue
        p_txt = str(obj.get("prompt") or "").strip()
        r_txt = str(obj.get("response") or "").strip()
        if len(p_txt) < 80 or len(r_txt) < 35:
            continue
        hal_parsed.append((idx, tr, want_hal, p_txt, r_txt))
        vm = (
            f"Prompt/Context:\n{p_txt}\n\nResponse:\n{r_txt}\n\n"
            f"Does the response contain ANY factual claim, number, date, or attribute NOT supported by the prompt/context? "
            f"Answer ONLY 'HALLUCINATED' or 'SUPPORTED'."
        )
        hal_v_prompts.append(tok.apply_chat_template([{"role": "user", "content": vm}], tokenize=False, add_generation_prompt=True, enable_thinking=False))

    hal_vd = S5.batched_generate(model, tok, hal_v_prompts, batch_size=args.batch_size, max_new_tokens=5, temperature=0.0)
    halluc_rows = []
    for (idx, tr, want_hal, p_txt, r_txt), vd in zip(hal_parsed, hal_vd):
        vu = vd.upper()
        if want_hal and not vu.startswith("HALLUC"):
            continue
        if (not want_hal) and not vu.startswith("SUPPORT"):
            continue
        gi = 1 if want_hal else 0
        halluc_rows.append({
            "id": f"synth_halluc6:{idx}",
            "family": "synth_halluc_v6",
            "source": f"synth_halluc6_{tr}",
            "qtype": "noul",
            "state": {"prompt": p_txt, "response": r_txt},
            "instructions": "The response contains content that is not supported by the context in the prompt.",
            "options": [
                "false: All content of the response is supported by the context in the prompt.",
                "true: The response contains content that is not supported by the context in the prompt.",
            ],
            "option_keys": ["false", "true"],
            "gold_index": gi,
            "gold_probs": [1.0 - gi, float(gi)],
            "weight": 1.35,
        })

    with open(out_dir / f"synth_halluc_v6_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in halluc_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V6][rank{rank}] HALLUC verified={len(halluc_rows)}/{len(hal_parsed)} ({time.time() - t5:.1f}s)", flush=True)

    if use_dist:
        dist.barrier()
        if rank == 0:
            for stem in ("synth_acos_v6", "synth_sata_v6", "synth_humicroedit_v6", "synth_bright_v6", "synth_bright_groups_v6", "synth_halluc_v6"):
                merged = out_dir / f"{stem}.jsonl"
                tot = 0
                with open(merged, "w", encoding="utf-8") as fout:
                    for rk in range(world):
                        sp = out_dir / f"{stem}_rank{rk}.jsonl"
                        if sp.is_file():
                            with open(sp, "r", encoding="utf-8") as fin:
                                for ln in fin:
                                    fout.write(ln)
                                    tot += 1
                            sp.unlink()
                print(f"[SYNTH-V6] Merged {tot:,} rows -> {merged}", flush=True)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
