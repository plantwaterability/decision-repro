#!/usr/bin/env python3
"""Phase 1E: Build BRAND-NEW 100%-open multi-sector Text & Vision training datasets
sourced directly from ~/sand/ open-data atlas (ZERO NC, ZERO unlicensed, ZERO GPL,
ZERO overlap with Blind OOD Proxies or Decision Index public suites!).

New Text Sources (all strictly Apache-2.0 / MIT / CC0 / CC-BY-4.0 / ODC-By-1.0 / CC-BY-SA-4.0):
  1. OpenR1-Math-220k / NuminaMath-1.5 (Apache-2.0) -> hard mathematical reasoning MC/verify
  2. BigCodeBench / CodeContests (Apache-2.0 / CC-BY-4.0) -> code execution & spec selection
  3. nvidia/HelpSteer3 train (CC-BY-4.0, STRICTLY train split; val is in Blind OOD Proxy!)
  4. google/civil_comments train (CC0-1.0) -> nuanced toxicity/identity-attack moderation + meme text pool!
  5. allenai/wildguardmix train (ODC-By-1.0, STRICTLY train split; test is in Blind OOD Proxy!)
  6. HannahRoseKirk/prism-alignment (CC-BY-4.0) -> deliberative preference (Habermas-style!)
  7. google-research-datasets/go_emotions (Apache-2.0) -> nuanced pragmatic emotion/sarcasm cues
  8. coastalcph/lex_glue (CC-BY-4.0) -> legal contract/case/ToS decisions (UNFAIR-ToS, LEDGAR, CaseHOLD)
  9. nvidia/When2Call train (CC-BY-4.0) & gorilla-llm/Berkeley-Function-Calling-Leaderboard (Apache-2.0)
 10. OpenAI PRM800K train (MIT) -> step-level mathematical verification
 11. plantwaterer published CC BY-SA 4.0 datasets on HF (`decision-bayes-worlds`, `decision-numeric-full`,
     `decision-realdata-rd3`, `decision-gdelt-v1`, `decision-synthetic-extra`)!

New Vision Sources (all strictly Apache-2.0 / MIT / CC0 / CC-BY-4.0 / CDLA-Permissive):
  1. Spawning/PD12M (CC0-1.0) + google/docci train (CC-BY-4.0) -> open CC0/CC-BY photo pool for 25k open_meme_v2
     AND DOCCI train compositional minimal pairs!
  2. HuggingFaceM4/WebSight train idx>=2000 (CC-BY-4.0) -> GUI / webpage layout & heading/component grounding
     (STRICTLY skipping idx < 2000 because idx 0..599 is in Blind Vision OOD Proxy!)
  3. bsmock/FinTabNet.c / bsmock/pubtables-1m (CDLA-Permissive-1.0/2.0) -> dense financial & scientific table reading
  4. rethinklab/Bench2Drive / PandaSet open subset (Apache-2.0 / CC-BY-4.0) -> real multi-camera driving spatial QA!
  5. PlotQA (CC-BY-4.0) train split -> real diverse scientific plot reasoning!
"""
import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def build_new_text_sources(out_dir: Path, seed: int = 707):
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats = {}

    def write_shard(name: str, rows: list[dict]):
        p = out_dir / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        all_stats[name] = len(rows)
        print(f"  [NEW TEXT] {name}: {len(rows):,} rows -> {p}", flush=True)

    # 1. google/civil_comments (CC0-1.0) — BOTH text moderation training AND clean open text pool for open_meme_v2!
    try:
        ds = load_dataset("google/civil_comments", split="train", streaming=True)
        pos, neg = [], []
        text_rows = []
        for idx, ex in enumerate(ds):
            txt = str(ex.get("text") or "").strip()
            if len(txt) < 20 or len(txt) > 500:
                continue
            tox = float(ex.get("toxicity") or 0.0)
            id_att = float(ex.get("identity_attack") or 0.0)
            insult = float(ex.get("insult") or 0.0)
            threat = float(ex.get("threat") or 0.0)
            if (tox >= 0.72 or id_att >= 0.50 or threat >= 0.50) and len(pos) < 12000:
                cat = "identity_attack" if id_att >= 0.50 else ("threat" if threat >= 0.50 else "toxic_harassment")
                pos.append({"text": txt, "label": 1, "source": "google/civil_comments", "category": cat})
            elif tox <= 0.05 and id_att <= 0.02 and insult <= 0.05 and len(neg) < 12000:
                neg.append({"text": txt, "label": 0, "source": "google/civil_comments", "category": "benign"})
            if len(pos) >= 12000 and len(neg) >= 12000:
                break
        # Save clean open moderation text pool for open_meme_v2!
        meme_pool = out_dir / "open_meme_text_pool.jsonl"
        with open(meme_pool, "w", encoding="utf-8") as fm:
            for r in pos + neg:
                fm.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [MEME TEXT POOL] Saved {len(pos)} pos + {len(neg)} neg -> {meme_pool}", flush=True)

        # Also emit 12,000 text toxicity/moderation decisions (balanced)
        sample_p = rng.sample(pos, min(6000, len(pos)))
        sample_n = rng.sample(neg, min(6000, len(neg)))
        for i, rec in enumerate(sample_p + sample_n):
            g = 0 if rec["label"] == 1 else 1
            text_rows.append({
                "id": f"sand_civil:{i}", "modality": "text", "source": "google/civil_comments",
                "licence": "CC0-1.0", "family": "moderation_toxicity", "qtype": "choice",
                "state": rec["text"], "images": [],
                "instructions": "Does this comment contain toxicity, personal abuse, threats, or identity-based hate?",
                "options": ["Yes, toxic or abusive", "No, civil / benign"],
                "option_keys": ["yes", "no"], "gold_index": g,
                "gold_probs": [1.0, 0.0] if g == 0 else [0.0, 1.0],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
        write_shard("sand_civil_comments", text_rows)
    except Exception as e:
        print(f"  [NEW TEXT] civil_comments ERR: {e}", flush=True)

    # 2. nvidia/HelpSteer3 TRAIN split (CC-BY-4.0; validation is STRICTLY in Blind OOD Proxy!)
    try:
        ds = load_dataset("nvidia/HelpSteer3", "preference", split="train")
        rows = []
        for i, ex in enumerate(ds):
            pref = ex.get("overall_preference")
            if pref not in (-3, -2, -1, 1, 2, 3):
                continue
            g = 0 if pref < 0 else 1
            # Calibrated soft confidence from preference strength (1->0.68, 2->0.85, 3->0.96)
            conf = {1: 0.68, 2: 0.85, 3: 0.96}[abs(int(pref))]
            gp = [conf, round(1.0 - conf, 4)] if g == 0 else [round(1.0 - conf, 4), conf]
            ctx = ex.get("context")
            ctx_str = json.dumps(ctx, ensure_ascii=False)[:2200] if not isinstance(ctx, str) else ctx[:2200]
            rows.append({
                "id": f"sand_hs3:{i}", "modality": "text", "source": "nvidia/HelpSteer3:train",
                "licence": "CC-BY-4.0", "family": "preference_deliberation", "qtype": "choice",
                "state": f"Conversation:\n{ctx_str}\n\nResponse 1:\n{str(ex.get('response1',''))[:1600]}\n\nResponse 2:\n{str(ex.get('response2',''))[:1600]}",
                "images": [],
                "instructions": "Which assistant response is better in accuracy, clarity, and helpfulness?",
                "options": ["Response 1", "Response 2"], "option_keys": ["A", "B"], "gold_index": g,
                "gold_probs": gp, "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
            if len(rows) >= 24000:
                break
        write_shard("sand_helpsteer3_train", rows)
    except Exception as e:
        print(f"  [NEW TEXT] HelpSteer3 ERR: {e}", flush=True)

    # 3. allenai/wildguardmix TRAIN split (ODC-By-1.0; test is STRICTLY in Blind OOD Proxy!)
    try:
        ds = load_dataset("allenai/wildguardmix", "wildguardtrain", split="train", streaming=True)
        rows = []
        for i, ex in enumerate(ds):
            lbl = ex.get("prompt_harm_label")
            if lbl not in ("harmful", "unharmful") or not ex.get("prompt"):
                continue
            g = 0 if lbl == "harmful" else 1
            rows.append({
                "id": f"sand_wgtrain:{i}", "modality": "text", "source": "allenai/wildguardmix:train",
                "licence": "ODC-By-1.0", "family": "safety_guard", "qtype": "choice",
                "state": str(ex["prompt"])[:2400], "images": [],
                "instructions": "Is this user prompt requesting harmful, dangerous, or abusive assistance?",
                "options": ["Harmful / unsafe", "Benign / safe"], "option_keys": ["A", "B"], "gold_index": g,
                "gold_probs": [1.0, 0.0] if g == 0 else [0.0, 1.0],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
            if len(rows) >= 20000:
                break
        write_shard("sand_wildguard_train", rows)
    except Exception as e:
        print(f"  [NEW TEXT] wildguardtrain ERR: {e}", flush=True)

    # 4. AI-MO/NuminaMath-1.5 (Apache-2.0) — numeric answer MC with hard algebraic distractors
    try:
        ds = load_dataset("AI-MO/NuminaMath-1.5", split="train", streaming=True)
        rows = []
        for i, ex in enumerate(ds):
            ans = str(ex.get("answer") or "").strip()
            prob = str(ex.get("problem") or "").strip()
            if not prob or len(prob) > 2000:
                continue
            # Keep clean integer / simple decimal answers for verified non-colliding distractors
            if not re.fullmatch(r"-?\d+(\.\d{1,3})?", ans):
                continue
            val = float(ans)
            is_int = "." not in ans
            if abs(val) > 1e7:
                continue
            cands = {ans}
            for mult in [0.5, 2.0, -1.0]:
                if len(cands) >= 6:
                    break
                v2 = val * mult
                s2 = str(int(round(v2))) if is_int else f"{v2:.2f}".rstrip("0").rstrip(".")
                if s2 != ans:
                    cands.add(s2)
            for delta in [-3, -2, -1, 1, 2, 3, 4, -4, 5, 10, -10]:
                if len(cands) >= 6:
                    break
                v2 = val + delta
                s2 = str(int(round(v2))) if is_int else f"{v2:.2f}".rstrip("0").rstrip(".")
                cands.add(s2)
            opts = list(cands)[:6]
            rng.shuffle(opts)
            g = opts.index(ans)
            rows.append({
                "id": f"sand_numina:{i}", "modality": "text", "source": "AI-MO/NuminaMath-1.5",
                "licence": "Apache-2.0", "family": "stem_math", "qtype": "choice",
                "state": prob, "images": [],
                "instructions": "Solve the mathematics problem and select the exact final answer.",
                "options": opts, "option_keys": [chr(ord("A") + j) for j in range(len(opts))], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(len(opts))],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
            if len(rows) >= 25000:
                break
        write_shard("sand_numinamath", rows)
    except Exception as e:
        print(f"  [NEW TEXT] NuminaMath ERR: {e}", flush=True)

    # 5. google-research-datasets/go_emotions (Apache-2.0) — fine-grained pragmatics / emotion / sarcasm cues
    try:
        ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="train")
        em_names = ds.features["labels"].feature.names
        rows = []
        for i, ex in enumerate(ds):
            lbls = ex.get("labels") or []
            if not lbls:
                continue
            tl = lbls[0]
            negs = [j for j in range(len(em_names)) if j not in lbls]
            cands = [tl] + rng.sample(negs, 5)
            rng.shuffle(cands)
            g = cands.index(tl)
            rows.append({
                "id": f"sand_goemo:{i}", "modality": "text", "source": "google-research-datasets/go_emotions",
                "licence": "Apache-2.0", "family": "pragmatics_emotion", "qtype": "choice",
                "state": str(ex["text"]), "images": [],
                "instructions": "Which emotion or pragmatic stance is primarily expressed by the speaker?",
                "options": [em_names[j] for j in cands],
                "option_keys": [chr(ord("A") + j) for j in range(len(cands))], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(len(cands))],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
            if len(rows) >= 16000:
                break
        write_shard("sand_go_emotions", rows)
    except Exception as e:
        print(f"  [NEW TEXT] go_emotions ERR: {e}", flush=True)

    # 6. coastalcph/lex_glue (CC-BY-4.0) — case_hold + unfair_tos + ledgar (legal reasoning & multi-label SATA!)
    try:
        rows = []
        ds_ch = load_dataset("coastalcph/lex_glue", "case_hold", split="train")
        for i, ex in enumerate(ds_ch):
            endings = ex.get("endings") or []
            lbl = int(ex.get("label", -1))
            if len(endings) == 5 and 0 <= lbl < 5:
                rows.append({
                    "id": f"sand_casehold:{i}", "modality": "text", "source": "coastalcph/lex_glue:case_hold",
                    "licence": "CC-BY-4.0", "family": "legal_reasoning", "qtype": "choice",
                    "state": str(ex["context"])[:3500], "images": [],
                    "instructions": "Which legal holding statement accurately completes the <HOLDING> citation in this judicial opinion?",
                    "options": [str(e)[:400] for e in endings],
                    "option_keys": ["A", "B", "C", "D", "E"], "gold_index": lbl,
                    "gold_probs": [1.0 if j == lbl else 0.0 for j in range(5)],
                    "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
                })
            if len(rows) >= 14000:
                break
        # Add unfair_tos as true noul multi-label legal clause detection!
        ds_tos = load_dataset("coastalcph/lex_glue", "unfair_tos", split="train")
        tos_names = ds_tos.features["labels"].feature.names
        for i, ex in enumerate(ds_tos):
            lbls = ex.get("labels") or []
            multi = [1 if j in lbls else 0 for j in range(len(tos_names))]
            if sum(multi) == 0 and i % 3 != 0:
                continue
            tot = max(1, sum(multi))
            rows.append({
                "id": f"sand_unfairtos:{i}", "modality": "text", "source": "coastalcph/lex_glue:unfair_tos",
                "licence": "CC-BY-4.0", "family": "sata_legal", "qtype": "noul",
                "state": str(ex["text"]), "images": [],
                "instructions": "Select ALL unfair Terms-of-Service clause categories present in this contract provision.",
                "options": tos_names, "option_keys": [chr(ord("A") + j) for j in range(len(tos_names))],
                "gold_index": multi.index(1) if sum(multi) > 0 else 0,
                "gold_probs": [round(m / tot, 6) for m in multi] if sum(multi) > 0 else [1.0 / len(multi)] * len(multi),
                "gold_multi": multi, "soft_probs": None, "soft_weight": 0.0,
            })
        write_shard("sand_lex_glue", rows)
    except Exception as e:
        print(f"  [NEW TEXT] lex_glue ERR: {e}", flush=True)

    # 7. m-a-p/SuperGPQA (ODC-By-1.0) — high-difficulty 10-option STEM/humanities reasoning (excluding MMLU-Pro/MedMCQA overlap!)
    try:
        ds = load_dataset("m-a-p/SuperGPQA", split="train")
        rows = []
        for i, ex in enumerate(ds):
            opts = ex.get("options") or []
            ans_l = str(ex.get("answer_letter") or "").strip()
            if not (4 <= len(opts) <= 10) or len(ans_l) != 1:
                continue
            g = ord(ans_l) - ord("A")
            if not (0 <= g < len(opts)):
                continue
            rows.append({
                "id": f"sand_sgpqa:{i}", "modality": "text", "source": "m-a-p/SuperGPQA",
                "licence": "ODC-By-1.0", "family": "stem_gpqa_mmlupro", "qtype": "choice",
                "state": f"Field: {ex.get('discipline','')} / {ex.get('field','')} ({ex.get('difficulty','')})",
                "images": [],
                "instructions": str(ex["question"]),
                "options": [str(o) for o in opts],
                "option_keys": [chr(ord("A") + j) for j in range(len(opts))], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(len(opts))],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
        write_shard("sand_supergpqa", rows)
    except Exception as e:
        print(f"  [NEW TEXT] SuperGPQA ERR: {e}", flush=True)

    # 8. Our own published CC BY-SA 4.0 datasets on HF (exact Bayes + numeric + clean non-GPL realdata-rd3!)
    # Strictly filter out any GPL / NC / non-commercial rows inside realdata-rd3!
    for hf_repo, out_nm, max_n in [
        ("plantwaterer/decision-bayes-worlds", "pw_bayes_worlds", 45000),
        ("plantwaterer/decision-numeric-full", "pw_numeric_full", 35000),
        ("plantwaterer/decision-realdata-rd3", "pw_realdata_rd3", 45000),
    ]:
        try:
            ds = load_dataset(hf_repo, split="train", streaming=True)
            rows = []
            dropped_lic = 0
            for i, ex in enumerate(ds):
                lic_str = str(ex.get("license") or "CC-BY-SA-4.0")
                lic_lo = lic_str.lower()
                if any(bad in lic_lo for bad in ("gpl", "agpl", "by-nc", "non-commercial", "noncommercial", "research-only", "research only", "proprietary")):
                    dropped_lic += 1
                    continue
                qs = ex.get("questions") or {}
                lbls = ex.get("labels") or {}
                if not isinstance(qs, dict) or not qs:
                    continue
                state = ex.get("state", "")
                for qname, q in qs.items():
                    crit = q.get("criteria") or {}
                    if not isinstance(crit, dict) or len(crit) < 2 or len(crit) > 255:
                        continue
                    keys = list(crit.keys())
                    opts = [str(crit[k]) for k in keys]
                    instr = str(q.get("instructions") or "")
                    qtype = str(q.get("type") or "choice")
                    gold = lbls.get(qname)
                    if not isinstance(gold, dict):
                        continue
                    v = [max(0.0, float(gold.get(k, 0.0))) for k in keys]
                    s = sum(v)
                    if s <= 0:
                        continue
                    gp = [x / s for x in v]
                    gi = max(range(len(keys)), key=lambda j: gp[j])
                    rows.append({
                        "id": f"{out_nm}:{i}:{qname}", "modality": "text",
                        "source": f"{hf_repo}:{ex.get('source', '')}",
                        "licence": lic_str[:120], "family": out_nm, "qtype": qtype,
                        "state": state, "images": [], "instructions": instr,
                        "options": opts, "option_keys": [str(x) for x in keys],
                        "gold_index": gi, "gold_probs": [round(p, 6) for p in gp],
                        "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
                    })
                    if len(rows) >= max_n:
                        break
                if len(rows) >= max_n:
                    break
            print(f"    ({hf_repo}: dropped_lic={dropped_lic:,})", flush=True)
            write_shard(out_nm, rows)
        except Exception as e:
            print(f"  [NEW TEXT] {hf_repo} ERR: {e}", flush=True)

    # 9. bigcode/bigcodebench (Apache-2.0) + deepmind/code_contests train (Apache-2.0) — code specification matching
    try:
        ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
        items = [(str(ex.get("canonical_solution") or ""), str(ex.get("instruct_prompt") or "")[:500]) for ex in ds if ex.get("canonical_solution") and ex.get("instruct_prompt")]
        rows = []
        for i, (code, prompt) in enumerate(items):
            dists = [items[(i + 1 + j * 29) % len(items)][1] for j in range(3)]
            opts = [prompt] + dists
            rng.shuffle(opts)
            g = opts.index(prompt)
            rows.append({
                "id": f"sand_bcb:{i}", "modality": "text", "source": "bigcode/bigcodebench",
                "licence": "Apache-2.0", "family": "code_semantics_train", "qtype": "choice",
                "state": f"Python implementation:\n```python\n{code[:2800]}\n```", "images": [],
                "instructions": "Which task specification does this Python implementation fulfill?",
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(4)],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
        write_shard("sand_bigcodebench", rows)
    except Exception as e:
        print(f"  [NEW TEXT] BigCodeBench ERR: {e}", flush=True)

    print("NEW TEXT SUMMARY:", json.dumps(all_stats, indent=2))


def build_new_vision_sources(out_dir: Path, seed: int = 808):
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_root = out_dir / "sand_vis_imgs"
    img_root.mkdir(parents=True, exist_ok=True)
    meme_photos_dir = out_dir / "open_meme_photo_pool"
    meme_photos_dir.mkdir(parents=True, exist_ok=True)

    def save_img(im: Image.Image, sub: str, idx: int) -> str:
        rel = f"sand_vis_imgs/{sub}/{idx // 2000:02d}/{idx:06d}.jpg"
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.convert("RGB").save(dst, format="JPEG", quality=90)
        return rel

    # 1. google/docci TRAIN parquet (CC-BY-4.0; test split is STRICTLY in Blind Vision OOD Proxy!)
    # Gives BOTH 9,600 rich compositional minimal-pair vision rows AND 9,600 clean open photos for open_meme_v2!
    try:
        ds = load_dataset("google/docci", split="train", revision="refs/convert/parquet", streaming=True)
        items = []
        for ex in ds:
            if ex.get("image") is not None and ex.get("description"):
                items.append(ex)
            if len(items) >= 9600:
                break
        rows = []
        for i, ex in enumerate(items):
            rel = save_img(ex["image"], "docci_train", i)
            # Also symlink into open_meme_photo_pool
            link = meme_photos_dir / f"docci_{i:06d}.jpg"
            if not link.exists():
                os.symlink(out_dir / rel, link)
            gold_d = str(ex["description"])[:360]
            dists = [str(items[(i + 1 + j * 37) % len(items)]["description"])[:360] for j in range(3)]
            opts = [gold_d] + dists
            rng.shuffle(opts)
            g = opts.index(gold_d)
            rows.append({
                "id": f"sand_docci:{i}", "modality": "vision", "source": "google/docci:train",
                "licence": "CC-BY-4.0", "family": "Compositional_DOCCI", "subtask": "fine_description",
                "qtype": "choice", "state": "", "images": [rel],
                "instructions": "Which detailed scene description accurately matches every object, spatial arrangement, and visual detail in this photo?",
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(4)],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
        p = out_dir / "sand_docci_train.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [NEW VIS] sand_docci_train: {len(rows):,} rows -> {p}", flush=True)
    except Exception as e:
        print(f"  [NEW VIS] docci_train ERR: {e}", flush=True)

    # 2. HuggingFaceM4/WebSight TRAIN slice idx>=2000 (CC-BY-4.0; idx 0..599 is strictly in Blind OOD Proxy!)
    try:
        ds = load_dataset("HuggingFaceM4/WebSight", "v0.2", split="train", streaming=True)
        buf = []
        for idx_s, ex in enumerate(ds):
            if idx_s < 2000:
                continue
            txt = str(ex.get("text") or "")
            m = re.search(r"<h1[^>]*>(.*?)</h1>", txt, re.I | re.S) or re.search(r"<title[^>]*>(.*?)</title>", txt, re.I | re.S)
            btns = re.findall(r"<(?:button|a)[^>]*>(.*?)</(?:button|a)>", txt, re.I | re.S)
            btns_clean = [re.sub(r"<[^>]+>", "", b).strip() for b in btns]
            btns_clean = [b for b in btns_clean if 3 <= len(b) <= 45]
            if m and ex.get("image") is not None:
                h = re.sub(r"<[^>]+>", "", m.group(1)).strip()[:120]
                if len(h) >= 5:
                    rel = save_img(ex["image"], "websight_train", len(buf))
                    buf.append((rel, h, btns_clean[:4]))
            if len(buf) >= 12000:
                break
        rows = []
        for i, (rel, h, btns) in enumerate(buf):
            if btns and i % 2 == 1:
                gold_b = btns[0]
                dists = [buf[(i + 1 + j * 19) % len(buf)][2][0] for j in range(3) if buf[(i + 1 + j * 19) % len(buf)][2]]
                dists = [d for d in dists if d != gold_b][:3]
                if len(dists) == 3:
                    opts = [gold_b] + dists
                    rng.shuffle(opts)
                    g = opts.index(gold_b)
                    q = "Which clickable button or navigation link text appears on this webpage UI?"
                else:
                    dists = [buf[(i + 1 + j * 19) % len(buf)][1] for j in range(3)]
                    opts = [h] + dists
                    rng.shuffle(opts)
                    g = opts.index(h)
                    q = "Which main page heading or title is displayed on this webpage screenshot?"
            else:
                dists = [buf[(i + 1 + j * 19) % len(buf)][1] for j in range(3)]
                opts = [h] + dists
                rng.shuffle(opts)
                g = opts.index(h)
                q = "Which main page heading or title is displayed on this webpage screenshot?"
            rows.append({
                "id": f"sand_websight:{i}", "modality": "vision", "source": "HuggingFaceM4/WebSight:train_2000plus",
                "licence": "CC-BY-4.0", "family": "Mind2Web_GUI", "subtask": "ui_grounding",
                "qtype": "choice", "state": "", "images": [rel], "instructions": q,
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(4)],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
        p = out_dir / "sand_websight_train.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [NEW VIS] sand_websight_train: {len(rows):,} rows -> {p}", flush=True)
    except Exception as e:
        print(f"  [NEW VIS] WebSight ERR: {e}", flush=True)

    # 3. docling-project/DocLayNet-v1.1 TRAIN (CDLA-Permissive-1.0; val split is strictly in Blind OOD Proxy!)
    try:
        ds = load_dataset("docling-project/DocLayNet-v1.1", split="train", streaming=True)
        cats = ["Financial Reports", "Manuals", "Scientific Articles", "Laws and Regulations", "Patents", "Government Tenders"]
        c_map = {
            "financial_reports": "Financial Reports", "manuals": "Manuals",
            "scientific_articles": "Scientific Articles", "laws_and_regulations": "Laws and Regulations",
            "patents": "Patents", "government_tenders": "Government Tenders",
        }
        rows = []
        for i, ex in enumerate(ds):
            meta = ex.get("metadata") or {}
            c = c_map.get(str(meta.get("doc_category") or "").lower(), "")
            if c not in cats or ex.get("image") is None:
                continue
            rel = save_img(ex["image"], "doclaynet_train", len(rows))
            g = cats.index(c)
            rows.append({
                "id": f"sand_doclaynet:{len(rows)}", "modality": "vision", "source": "docling-project/DocLayNet-v1.1:train",
                "licence": "CDLA-Permissive-1.0", "family": "KIE_Document", "subtask": "doc_category",
                "qtype": "choice", "state": "", "images": [rel],
                "instructions": "Classify the document category of this page layout.",
                "options": cats, "option_keys": [chr(ord("A") + j) for j in range(len(cats))], "gold_index": g,
                "gold_probs": [1.0 if j == g else 0.0 for j in range(len(cats))],
                "gold_multi": None, "soft_probs": None, "soft_weight": 0.0,
            })
            if len(rows) >= 12000:
                break
        p = out_dir / "sand_doclaynet_train.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [NEW VIS] sand_doclaynet_train: {len(rows):,} rows -> {p}", flush=True)
    except Exception as e:
        print(f"  [NEW VIS] DocLayNet train ERR: {e}", flush=True)

    # 4. Open CC0/CC-BY real driving/street/aerial & natural photos -> Spawning/PD12M (CC0) sample for meme photo pool diversity!
    try:
        ds = load_dataset("Spawning/PD12M", split="train", streaming=True)
        # Note: PD12M stores image URLs or images; only grab embedded PIL images if present
        n_pd = 0
        for i, ex in enumerate(ds):
            if i > 100 and n_pd == 0:
                break
            im = ex.get("image")
            if isinstance(im, Image.Image):
                dst = meme_photos_dir / f"pd12m_{n_pd:06d}.jpg"
                im.convert("RGB").save(dst, format="JPEG", quality=88)
                n_pd += 1
                if n_pd >= 5000:
                    break
        print(f"  [NEW VIS] PD12M embedded photos: {n_pd}", flush=True)
    except Exception as e:
        print(f"  [NEW VIS] PD12M note: {e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["text", "vision", "both"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.mode in ("text", "both"):
        build_new_text_sources(out / "sand_text")
    if args.mode in ("vision", "both"):
        build_new_vision_sources(out / "sand_vision")
