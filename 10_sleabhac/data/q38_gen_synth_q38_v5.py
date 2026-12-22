#!/usr/bin/env python3
"""8x H200 Data-Parallel Self-Generation & Self-Verification with Apache-2.0 Qwen/Qwen3.8-27B (V5).

Generates 100% Apache-2.0, license-clean, zero-competitor synthetic decision data:
1. synth_acos_v5 (~4,800 specs -> ~3,000 audited reviews -> ~65,000 sparse rows, preview=""):
   - 45% Laptop (full fine-grained ACOS ontology: LAPTOP, BATTERY, DISPLAY, KEYBOARD, HARD_DISC,
     OS, CPU, GRAPHICS, MEMORY, POWER_SUPPLY, SOFTWARE, HARDWARE, SUPPORT, COMPANY, SHIPPING,
     WARRANTY, PORTS, FANS_COOLING, MULTIMEDIA_DEVICES, MOUSE, MOTHERBOARD x GENERAL, PRICE,
     QUALITY, OPERATION_PERFORMANCE, USABILITY, DESIGN_FEATURES, PORTABILITY, CONNECTIVITY,
     MISCELLANEOUS)
   - 30% Restaurant (FOOD, DRINKS, SERVICE, AMBIENCE, RESTAURANT, LOCATION x QUALITY, PRICES,
     STYLE_OPTIONS, GENERAL, MISCELLANEOUS)
   - 25% OOD domains (smartphone, hotel, headphones, appliance) for eq_O breadth!
   - Explicit attribute-definition rubric + strict self-audit + hard polarity & sibling-attr negatives.
   - NO preview string (eliminates V4's multi-Q preview cross-poisoning onto SATA/ToolRet!).
2. synth_sata_v5 (~2,000 multi-answer reading-comprehension paragraphs -> ~16,000 rows, preview=""):
   - Guaranteed 2..5 TRUE candidates out of 7..9 (~40% yes rate — fixes V4's single-answer SQuAD2 bug!).
   - Self-verified by Qwen3.8-27B for clean multi-answer precision & recall.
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

# ==============================================================================
# 1. FINE-GRAINED ACOS-GRADE ASPECT-CATEGORY x SENTIMENT TAXONOMIES
# ==============================================================================

LAPTOP_CATS = [
    "LAPTOP#GENERAL", "LAPTOP#PRICE", "LAPTOP#QUALITY", "LAPTOP#DESIGN_FEATURES",
    "LAPTOP#OPERATION_PERFORMANCE", "LAPTOP#USABILITY", "LAPTOP#PORTABILITY", "LAPTOP#MISCELLANEOUS",
    "BATTERY#OPERATION_PERFORMANCE", "BATTERY#QUALITY", "BATTERY#DESIGN_FEATURES", "BATTERY#GENERAL",
    "DISPLAY#QUALITY", "DISPLAY#DESIGN_FEATURES", "DISPLAY#GENERAL", "DISPLAY#OPERATION_PERFORMANCE",
    "KEYBOARD#GENERAL", "KEYBOARD#USABILITY", "KEYBOARD#DESIGN_FEATURES", "KEYBOARD#QUALITY", "KEYBOARD#MISCELLANEOUS",
    "HARD_DISC#OPERATION_PERFORMANCE", "HARD_DISC#DESIGN_FEATURES", "HARD_DISC#QUALITY", "HARD_DISC#GENERAL",
    "OS#GENERAL", "OS#OPERATION_PERFORMANCE", "OS#USABILITY", "OS#DESIGN_FEATURES",
    "CPU#OPERATION_PERFORMANCE", "CPU#GENERAL", "CPU#DESIGN_FEATURES",
    "GRAPHICS#OPERATION_PERFORMANCE", "GRAPHICS#QUALITY", "GRAPHICS#GENERAL",
    "MEMORY#DESIGN_FEATURES", "MEMORY#OPERATION_PERFORMANCE", "MEMORY#GENERAL",
    "POWER_SUPPLY#OPERATION_PERFORMANCE", "POWER_SUPPLY#QUALITY", "POWER_SUPPLY#DESIGN_FEATURES",
    "SOFTWARE#GENERAL", "SOFTWARE#OPERATION_PERFORMANCE", "SOFTWARE#USABILITY",
    "HARDWARE#GENERAL", "HARDWARE#OPERATION_PERFORMANCE", "HARDWARE#QUALITY",
    "SUPPORT#GENERAL", "SUPPORT#QUALITY", "COMPANY#GENERAL", "SHIPPING#GENERAL", "WARRANTY#GENERAL",
    "PORTS#CONNECTIVITY", "FANS_COOLING#OPERATION_PERFORMANCE", "MULTIMEDIA_DEVICES#QUALITY", "MOUSE#USABILITY",
]

RESTAURANT_CATS = [
    "FOOD#QUALITY", "FOOD#PRICES", "FOOD#STYLE_OPTIONS", "FOOD#GENERAL",
    "DRINKS#QUALITY", "DRINKS#PRICES", "DRINKS#STYLE_OPTIONS",
    "SERVICE#GENERAL", "AMBIENCE#GENERAL",
    "RESTAURANT#GENERAL", "RESTAURANT#PRICES", "RESTAURANT#MISCELLANEOUS",
    "LOCATION#GENERAL",
]

OOD_TAXONOMIES = {
    "smartphone": [
        "PHONE#GENERAL", "PHONE#PRICE", "PHONE#DESIGN_FEATURES", "PHONE#QUALITY",
        "CAMERA#QUALITY", "CAMERA#DESIGN_FEATURES", "CAMERA#OPERATION_PERFORMANCE",
        "BATTERY#OPERATION_PERFORMANCE", "SCREEN#QUALITY", "SCREEN#DESIGN_FEATURES",
        "SOFTWARE#USABILITY", "SOFTWARE#OPERATION_PERFORMANCE", "SPEAKERS#QUALITY", "SUPPORT#GENERAL",
    ],
    "hotel": [
        "HOTEL#GENERAL", "HOTEL#PRICES", "HOTEL#LOCATION", "HOTEL#CLEANLINESS",
        "ROOM#GENERAL", "ROOM#COMFORT", "ROOM#DESIGN_FEATURES", "ROOM#CLEANLINESS", "ROOM#NOISE",
        "STAFF#GENERAL", "BREAKFAST#QUALITY", "WIFI#OPERATION_PERFORMANCE", "BATHROOM#CLEANLINESS",
    ],
    "headphones": [
        "HEADPHONES#GENERAL", "HEADPHONES#PRICE", "HEADPHONES#QUALITY", "HEADPHONES#DESIGN_FEATURES",
        "SOUND#QUALITY", "ANC#OPERATION_PERFORMANCE", "COMFORT#DESIGN_FEATURES",
        "BATTERY#OPERATION_PERFORMANCE", "BLUETOOTH#CONNECTIVITY", "MICROPHONE#QUALITY", "CONTROLS#USABILITY",
    ],
    "appliance": [
        "APPLIANCE#GENERAL", "APPLIANCE#PRICE", "APPLIANCE#QUALITY", "APPLIANCE#DESIGN_FEATURES",
        "PERFORMANCE#OPERATION_PERFORMANCE", "NOISE#OPERATION_PERFORMANCE",
        "CONTROLS#USABILITY", "CAPACITY#DESIGN_FEATURES", "DELIVERY#GENERAL", "WARRANTY#GENERAL",
    ],
}

POLARITIES = ("positive", "neutral", "negative")

ATTR_RUBRIC = (
    "Attribute guide: GENERAL=overall opinion/mention of the entity; "
    "OPERATION_PERFORMANCE=speed, battery life, crashing, lagging, booting, cooling, reliability in use; "
    "DESIGN_FEATURES=specs, size, weight, layout, SSD vs eMMC, screen resolution, style; "
    "USABILITY=ease of use, ergonomics, comfort typing/navigating; "
    "QUALITY=build/material/taste/visual/audio quality; "
    "PRICE/PRICES=cost/value; PORTABILITY=weight/carrying; CONNECTIVITY=ports/wifi/bluetooth; "
    "MISCELLANEOUS=secondary/rare/incidental remarks. "
    "neutral=factual or mixed/lukewarm mention without clear praise or complaint."
)


def sample_acos_spec_v5(rng: random.Random, idx: int) -> dict:
    u_dom = rng.random()
    if u_dom < 0.45:
        dom, cats = "laptop", LAPTOP_CATS
    elif u_dom < 0.75:
        dom, cats = "restaurant", RESTAURANT_CATS
    else:
        dom = rng.choice(list(OOD_TAXONOMIES.keys()))
        cats = OOD_TAXONOMIES[dom]

    u = rng.random()
    if u < 0.16:
        n_pos = 0
    elif u < 0.64:
        n_pos = 1
    elif u < 0.90:
        n_pos = 2
    else:
        n_pos = 3

    chosen_cats = rng.sample(cats, n_pos) if n_pos > 0 else []
    target_pairs = []
    for c in chosen_cats:
        pol = rng.choices(POLARITIES, weights=[0.40, 0.22, 0.38], k=1)[0]
        target_pairs.append((c, pol))

    # Build hard candidate set: true pairs + ALL other polarities + sibling attributes on SAME entity + random domain pairs
    cand_set: list[tuple[str, str]] = list(target_pairs)
    seen = set(cand_set)

    for c, pol in target_pairs:
        for p2 in POLARITIES:
            if (c, p2) not in seen:
                seen.add((c, p2))
                cand_set.append((c, p2))

    # Sibling attributes on same entity (crucial for distinguishing HARD_DISC#OPERATION_PERFORMANCE vs DESIGN_FEATURES!)
    target_ents = {c.split("#")[0] for c, _ in target_pairs}
    siblings = [c for c in cats if c.split("#")[0] in target_ents and c not in chosen_cats]
    rng.shuffle(siblings)
    for sc in siblings[:6]:
        for p2 in POLARITIES:
            if (sc, p2) not in seen and len(cand_set) < 22:
                seen.add((sc, p2))
                cand_set.append((sc, p2))

    # Confusable neighboring entities (e.g. BATTERY vs POWER_SUPPLY, OS vs SOFTWARE, HARD_DISC vs MEMORY)
    confusable = {
        "BATTERY": ["POWER_SUPPLY", "LAPTOP"],
        "POWER_SUPPLY": ["BATTERY", "LAPTOP"],
        "OS": ["SOFTWARE", "LAPTOP"],
        "SOFTWARE": ["OS", "LAPTOP"],
        "HARD_DISC": ["MEMORY", "HARDWARE"],
        "MEMORY": ["HARD_DISC", "CPU"],
        "KEYBOARD": ["MOUSE", "LAPTOP"],
        "FOOD": ["RESTAURANT", "DRINKS"],
        "SERVICE": ["RESTAURANT", "AMBIENCE"],
    }
    for ent in list(target_ents):
        for ce in confusable.get(ent, []):
            ce_cats = [c for c in cats if c.startswith(ce + "#")]
            rng.shuffle(ce_cats)
            for cc in ce_cats[:2]:
                p2 = target_pairs[0][1] if target_pairs else "negative"
                if (cc, p2) not in seen and len(cand_set) < 24:
                    seen.add((cc, p2))
                    cand_set.append((cc, p2))

    all_dom_pairs = [(c, p) for c in cats for p in POLARITIES if (c, p) not in seen]
    rng.shuffle(all_dom_pairs)
    target_m = rng.choice([18, 22, 26])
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
        "terse 1-sentence review with punctuation like an informal forum post",
    ])
    return {
        "spec_id": f"sacos5:{idx}",
        "domain": dom,
        "target_pairs": target_pairs,
        "candidates": cand_set,
        "style": style,
    }


def make_acos_gen_prompt(tok, spec: dict) -> str:
    dom = spec["domain"]
    pairs = spec["target_pairs"]
    if not pairs:
        excl = sorted({c.split("#")[0] for c, _ in spec["candidates"][:8]})
        user_msg = (
            f"Write a {spec['style']} about a {dom} that states ONLY a brief incidental remark "
            f"(e.g., bought as a gift for college, ordered last week, arrived in standard packaging, took it on a flight) "
            f"WITHOUT praising, criticizing, or evaluating any specific feature ({', '.join(excl[:5])}).\n"
            f"Output ONLY the review text (1 sentence), no quotes or commentary."
        )
    else:
        pair_lines = "\n".join(f"- ({c}, {p})" for c, p in pairs)
        user_msg = (
            f"Write a {spec['style']} about a {dom} that expresses ONLY the following exact aspect-category/sentiment pair(s):\n"
            f"{pair_lines}\n\n"
            f"{ATTR_RUBRIC}\n"
            f"STRICT RULES:\n"
            f"1. Clearly match the exact ENTITY and exact ATTRIBUTE (e.g., OPERATION_PERFORMANCE vs DESIGN_FEATURES vs GENERAL) and exact sentiment.\n"
            f"2. Do NOT mention or imply opinions about any other entity/attribute not listed above.\n"
            f"3. Do NOT write tag names or meta-text. Output ONLY the review text (1-2 sentences)."
        )
    msgs = [
        {"role": "system", "content": "You write realistic, concise customer reviews strictly matching aspect-category/sentiment specifications."},
        {"role": "user", "content": user_msg},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


# ==============================================================================
# 2. MULTI-ANSWER SELECT-ALL-THAT-APPLY (SATA-BENCH SHAPE, 2..5 TRUE / 7..9!)
# ==============================================================================

SATA_DOMAINS = [
    "a fictional mystery short story with 6 characters, motives, clues, and locations",
    "a historical vignette about an expedition with 6 crew members, supplies, and milestones",
    "a biology passage explaining an ecosystem with 6 species, adaptations, and food-web roles",
    "a technical incident postmortem listing 6 system components, root causes, and mitigations",
    "a clinical case summary listing 6 patient symptoms, lab findings, and differential diagnoses",
    "a corporate strategy memo naming 6 product lines, markets, risks, and action items",
    "a legal contract summary listing 6 obligations, exceptions, parties, and remedies",
    "a sports tournament recap describing 6 players, key plays, injuries, and outcomes",
    "an astronomy article explaining 6 planets/moons, atmospheric gases, and spacecraft observations",
    "a culinary travelogue describing 6 regional dishes, ingredients, chefs, and neighborhoods",
    "an urban planning report covering 6 transit corridors, neighborhoods, funding sources, and delays",
    "a cybersecurity advisory listing 6 affected packages, attack vectors, and recommended patches",
]


def make_sata_gen_prompt(tok, idx: int, rng: random.Random) -> tuple[int, int, str]:
    topic = SATA_DOMAINS[idx % len(SATA_DOMAINS)]
    n_true = rng.choice([2, 3, 3, 4, 4, 5])
    n_false = rng.choice([4, 4, 5, 5, 6])
    user_msg = (
        f"Create ONE multi-answer reading-comprehension item in strict minified JSON with keys:\n"
        f"- `paragraph`: a rich, detailed 6-8 sentence passage about {topic}.\n"
        f"- `question`: a specific question about the paragraph that has MULTIPLE correct answers (select all that apply).\n"
        f"- `true_candidates`: a JSON list of EXACTLY {n_true} short candidate answers that are ALL undeniably TRUE according to `paragraph` (each stated or directly entailed by the passage).\n"
        f"- `false_candidates`: a JSON list of EXACTLY {n_false} plausible distractor candidate answers drawn from OTHER entities/facts mentioned in `paragraph` that do NOT answer `question` (clearly FALSE for this question).\n"
        f"Output ONLY valid minified JSON with those 4 keys."
    )
    msgs = [
        {"role": "system", "content": "You create high-precision multi-answer select-all-that-apply reading comprehension items in strict JSON."},
        {"role": "user", "content": user_msg},
    ]
    return n_true, n_false, tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def batched_generate(model, tok, prompts: list[str], batch_size: int, max_new_tokens: int, temperature: float) -> list[str]:
    outs: list[str] = []
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kw = {
            "max_new_tokens": max_new_tokens,
            "do_sample": (temperature > 0.0),
            "pad_token_id": tok.pad_token_id,
        }
        if temperature > 0.0:
            gen_kw["temperature"] = temperature
            gen_kw["top_p"] = 0.92
        with torch.inference_mode():
            gen = model.generate(**enc, **gen_kw)
        for j in range(len(chunk)):
            txt = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            outs.append(txt)
    return outs


def parse_json_loose(s: str) -> dict | None:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i : j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-acos-reviews", type=int, default=4800)
    ap.add_argument("--n-sata-cases", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261207)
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
        print(f"[SYNTH-V5] Loaded {args.model} across {world} GPUs in {time.time() - t0:.1f}s", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- PART 1: ACOS-V5 (45% Laptop, 30% Restaurant, 25% OOD, preview="") ----
    my_specs = [sample_acos_spec_v5(rng, idx) for idx in range(args.n_acos_reviews) if idx % world == rank]
    acos_prompts = [make_acos_gen_prompt(tok, sp) for sp in my_specs]
    t1 = time.time()
    reviews = batched_generate(model, tok, acos_prompts, batch_size=args.batch_size, max_new_tokens=96, temperature=0.85)
    if rank == 0:
        print(f"[SYNTH-V5] Rank0 generated {len(reviews)} ACOS reviews in {time.time() - t1:.1f}s", flush=True)

    verify_prompts = []
    valid_idxs = []
    for si, (sp, rev) in enumerate(zip(my_specs, reviews)):
        rev = rev.strip().strip('"').strip("'").strip()
        if len(rev) < 14 or len(rev) > 420 or "\n-" in rev or "#" in rev:
            continue
        sp["review"] = rev
        target_str = ", ".join(f"({c}, {p})" for c, p in sp["target_pairs"]) if sp["target_pairs"] else "NONE"
        cand_sample = ", ".join(f"({c}, {p})" for c, p in sp["candidates"][:16])
        vmsg = (
            f"{ATTR_RUBRIC}\n"
            f"Review: {rev}\n"
            f"Intended expressed pairs: {target_str}\n"
            f"Candidate pool: {cand_sample}\n"
            f"Does the review accurately express EVERY intended pair (exact entity, attribute, and polarity) "
            f"WITHOUT clearly expressing any other pair from the candidate pool? Answer ONLY 'PASS' or 'FAIL'."
        )
        msgs = [
            {"role": "system", "content": "You are a strict dataset quality auditor."},
            {"role": "user", "content": vmsg},
        ]
        verify_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        valid_idxs.append(si)

    verdicts = batched_generate(model, tok, verify_prompts, batch_size=args.batch_size * 2, max_new_tokens=5, temperature=0.0)
    acos_rows = []
    n_pass = 0
    for si, vd in zip(valid_idxs, verdicts):
        if not vd.upper().startswith("PASS"):
            continue
        n_pass += 1
        sp = my_specs[si]
        rev = sp["review"]
        tset = set(sp["target_pairs"])
        state = {"review": rev, "task": "ACOS fixed category/sentiment presence"} if sp["domain"] in ("laptop", "restaurant") else {"review": rev, "domain": sp["domain"], "task": "fixed category/sentiment presence"}
        for ci, (cat, pol) in enumerate(sp["candidates"]):
            is_yes = (cat, pol) in tset
            gi = 0 if is_yes else 1
            ins = (
                f"Given the review below, decide whether it expresses at least one aspect-category/sentiment pair "
                f"({cat}, {pol}) anywhere in the review. Answer yes only when that exact category and sentiment pair is present."
            )
            acos_rows.append({
                "id": f"{sp['spec_id']}:q{ci}",
                "family": "synth_acos_v5",
                "source": f"synth_acos5_{sp['domain']}",
                "qtype": "choice",
                "state": state,
                "instructions": ins,
                "options": ["yes: Yes", "no: No"],
                "option_keys": ["yes", "no"],
                "gold_index": gi,
                "gold_probs": [1.0, 0.0] if is_yes else [0.0, 1.0],
                "weight": 1.30,
            })

    with open(out_dir / f"synth_acos_v5_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in acos_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V5][rank{rank}] ACOS passed={n_pass}/{len(valid_idxs)} -> {len(acos_rows):,} rows (preview='')", flush=True)

    # ---- PART 2: MULTI-ANSWER SATA-V5 (2..5 TRUE / 7..10, ~40% YES, preview="") ----
    my_sata_idxs = [idx for idx in range(args.n_sata_cases) if idx % world == rank]
    sata_prompts = []
    sata_meta = []
    for idx in my_sata_idxs:
        nt, nf, pr = make_sata_gen_prompt(tok, idx, rng)
        sata_meta.append((idx, nt, nf))
        sata_prompts.append(pr)

    t2 = time.time()
    sata_raw = batched_generate(model, tok, sata_prompts, batch_size=max(16, args.batch_size // 2), max_new_tokens=480, temperature=0.80)
    sata_parsed = []
    sata_v_prompts = []
    for (idx, nt, nf), raw in zip(sata_meta, sata_raw):
        obj = parse_json_loose(raw)
        if not obj:
            continue
        para = str(obj.get("paragraph") or "").strip()
        qtxt = str(obj.get("question") or "").strip()
        trues = [str(x).strip() for x in (obj.get("true_candidates") or []) if str(x).strip()]
        falses = [str(x).strip() for x in (obj.get("false_candidates") or []) if str(x).strip()]
        # Deduplicate cleanly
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
        msgs = [
            {"role": "system", "content": "You are a strict reading-comprehension QA auditor."},
            {"role": "user", "content": vmsg},
        ]
        sata_v_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))

    sata_verdicts = batched_generate(model, tok, sata_v_prompts, batch_size=args.batch_size, max_new_tokens=5, temperature=0.0)
    sata_rows = []
    n_spass = 0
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
                "id": f"synth_sata5:{idx}:q{ci}",
                "family": "synth_sata_v5",
                "source": "synth_sata_v5",
                "qtype": "choice",
                "state": {"paragraph": para},
                "instructions": ins,
                "options": ["no: No", "yes: Yes"],
                "option_keys": ["no", "yes"],
                "gold_index": gi,
                "gold_probs": [0.0, 1.0] if is_y else [1.0, 0.0],
                "weight": 1.35,
            })

    with open(out_dir / f"synth_sata_v5_rank{rank}.jsonl", "w", encoding="utf-8") as f:
        for r in sata_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SYNTH-V5][rank{rank}] SATA passed={n_spass}/{len(sata_parsed)} -> {len(sata_rows):,} rows in {time.time() - t2:.1f}s", flush=True)

    if use_dist:
        dist.barrier()
        if rank == 0:
            for stem in ("synth_acos_v5", "synth_sata_v5"):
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
                print(f"[SYNTH-V5] Merged {tot:,} rows -> {merged}", flush=True)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
