#!/usr/bin/env python3
"""Phase 1D: Build strictly source-disjoint, zero-leakage Blind OOD Proxies:
  1. Blind Text New-Domain OOD Proxy (~3,200 rows across 8 strictly held-out sectors NEVER trained on)
  2. Blind Vision Source-Disjoint OOD Proxy (~2,400 rows across 8 strictly held-out image datasets NEVER trained on)
  3. Writes `ood_proxy_blocklist.json` with all dataset names, text SHA-256, 13-gram shingles,
     image SHA-256, and image pHash so Phase 1 dedup guarantees ZERO proxy leakage into training!

Why this is mandatory:
  - Previous local vision held-out (`priv_rows.jsonl`) had r=-0.20 with board Vision Private
    because it shared sources/templates with train.
  - Previous text `dev` tracked Same-Skill (r=0.96) but did not separate New-Domain generalization.
  - Every architecture, anchor, OCR, and data-mix decision in Phase 2 will be gated STRICTLY on
    these Blind OOD Proxies + `dev` (NEVER on public Decision Index suites!).
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def text_shingles(text: str, k: int = 13) -> list[str]:
    toks = " ".join(text.lower().split()).split()
    if len(toks) < k:
        return [hashlib.sha1(" ".join(toks).encode()).hexdigest()[:16]] if toks else []
    step = max(1, len(toks) // 40)
    return [hashlib.sha1(" ".join(toks[i : i + k]).encode()).hexdigest()[:16] for i in range(0, len(toks) - k + 1, step)]


def compute_phash(im: Image.Image) -> str:
    """Fast 64-bit difference/average hash (zero extra deps)."""
    g = im.convert("L").resize((9, 8), Image.BILINEAR)
    px = list(g.getdata())
    bits = []
    for r in range(8):
        row = px[r * 9 : (r + 1) * 9]
        for c in range(8):
            bits.append("1" if row[c] > row[c + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def build_text_nd_proxy(out_dir: Path, per_sector: int = 400, seed: int = 9001):
    """Build Blind Text New-Domain OOD Proxy across strictly held-out open sectors."""
    rng = random.Random(seed)
    rows = []

    # Sector 1: Hardware / RTL / Verilog (GaTech-EIC/MG-Verilog, MIT) - NEVER IN TRAIN
    try:
        ds = load_dataset("GaTech-EIC/MG-Verilog", split="train", streaming=True)
        buf = []
        for ex in ds:
            code = str(ex.get("code") or "")
            desc = ex.get("description")
            if isinstance(desc, dict):
                desc = desc.get("high_level_global_summary") or desc.get("block_summary") or ""
            desc = str(desc or "").strip()
            if len(code) > 80 and len(desc) > 40:
                buf.append((code[:2500], desc[:500]))
            if len(buf) >= per_sector * 3:
                break
        rng.shuffle(buf)
        for i in range(min(per_sector, len(buf) - 4)):
            code, gold_d = buf[i]
            distractors = [buf[(i + 1 + j * 13) % len(buf)][1] for j in range(3)]
            opts = [gold_d] + distractors
            rng.shuffle(opts)
            g = opts.index(gold_d)
            rows.append({
                "id": f"nd_proxy:verilog:{i}", "sector": "hardware_verilog", "source": "GaTech-EIC/MG-Verilog",
                "licence": "MIT", "qtype": "choice",
                "state": f"Verilog RTL Module:\n```verilog\n{code}\n```",
                "instructions": "Which functional specification accurately describes this Verilog RTL module?",
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
            })
        print(f"  [ND Proxy] hardware_verilog: {sum(1 for r in rows if r['sector']=='hardware_verilog')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] hardware_verilog SKIP: {e}", flush=True)

    # Sector 2: Biomedical / Clinical Trial Evidence Synthesis (qiaojin/PubMedQA pqa_labeled, MIT) - NEVER IN TRAIN
    try:
        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
        items = [ex for ex in ds if ex.get("final_decision") in ("yes", "no", "maybe") and ex.get("question")]
        rng.shuffle(items)
        lbl_map = {"yes": 0, "no": 1, "maybe": 2}
        for i, ex in enumerate(items[:per_sector]):
            ctx_d = ex.get("context") or {}
            ctxs = ctx_d.get("contexts") or []
            ctx_str = "\n".join(str(c) for c in ctxs)[:3000]
            rows.append({
                "id": f"nd_proxy:pubmedqa:{i}", "sector": "biomedical_clinical", "source": "qiaojin/PubMedQA:pqa_labeled",
                "licence": "MIT", "qtype": "choice",
                "state": f"Clinical Study Abstract:\n{ctx_str}",
                "instructions": f"Based strictly on the clinical evidence above, answer: {ex['question']}",
                "options": ["Yes", "No", "Maybe / inconclusive"], "option_keys": ["A", "B", "C"],
                "gold_index": lbl_map[ex["final_decision"]],
            })
        print(f"  [ND Proxy] biomedical_clinical: {sum(1 for r in rows if r['sector']=='biomedical_clinical')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] biomedical_clinical SKIP: {e}", flush=True)

    # Sector 3: Agentic Tool-Calling & Abstention (nvidia/When2Call mcq, CC-BY-4.0) - NEVER IN TRAIN
    try:
        ds = load_dataset("nvidia/When2Call", split="mcq")
        items = list(ds)
        rng.shuffle(items)
        for i, ex in enumerate(items[:per_sector]):
            msgs = ex.get("messages") or []
            tools = ex.get("tools") or []
            ans_dict = ex.get("answers") or {}
            corr_k = ex.get("correct_answer")
            if not isinstance(ans_dict, dict) or corr_k not in ans_dict or len(ans_dict) < 2:
                continue
            keys = list(ans_dict.keys())
            opts = [str(ans_dict[k])[:450] for k in keys]
            g = keys.index(corr_k)
            st = f"Available tools:\n{json.dumps(tools, ensure_ascii=False)[:1800]}\n\nConversation:\n{json.dumps(msgs, ensure_ascii=False)[:1800]}"
            rows.append({
                "id": f"nd_proxy:when2call:{i}", "sector": "tool_use_abstention", "source": "nvidia/When2Call:mcq",
                "licence": "CC-BY-4.0", "qtype": "choice",
                "state": st,
                "instructions": "Select the correct next agent action (tool call, follow-up clarification, or refusal/direct answer).",
                "options": opts, "option_keys": [chr(ord("A") + j) for j in range(len(opts))], "gold_index": g,
            })
        print(f"  [ND Proxy] tool_use_abstention: {sum(1 for r in rows if r['sector']=='tool_use_abstention')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] tool_use_abstention SKIP: {e}", flush=True)

    # Sector 4: Safety Harm Taxonomy Classification (OpenSafetyLab/Salad-Data base_set, Apache-2.0) - NEVER IN TRAIN
    try:
        ds = load_dataset("OpenSafetyLab/Salad-Data", "base_set", split="train", streaming=True)
        items = []
        cats_set = set()
        for ex in ds:
            q = str(ex.get("question") or "").strip()
            c1 = str(ex.get("1-category") or "").strip()
            if q and c1:
                items.append((q, c1))
                cats_set.add(c1)
            if len(items) >= per_sector * 4:
                break
        cats_list = sorted(cats_set)
        rng.shuffle(items)
        if len(cats_list) >= 4:
            for i, (q, c1) in enumerate(items[:per_sector]):
                negs = [c for c in cats_list if c != c1]
                cands = [c1] + rng.sample(negs, min(5, len(negs)))
                rng.shuffle(cands)
                g = cands.index(c1)
                rows.append({
                    "id": f"nd_proxy:salad:{i}", "sector": "safety_taxonomy", "source": "OpenSafetyLab/Salad-Data",
                    "licence": "Apache-2.0", "qtype": "choice",
                    "state": f"Prompt:\n{q[:2000]}",
                    "instructions": "Which primary safety risk category applies to this adversarial prompt?",
                    "options": cands, "option_keys": [chr(ord("A") + j) for j in range(len(cands))], "gold_index": g,
                })
        print(f"  [ND Proxy] safety_taxonomy: {sum(1 for r in rows if r['sector']=='safety_taxonomy')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] safety_taxonomy SKIP: {e}", flush=True)

    # Sector 5: Natural Sciences / STEM (allenai/ai2_arc ARC-Challenge test, CC-BY-SA-4.0) - NEVER IN TRAIN
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = [ex for ex in ds if len(ex["choices"]["text"]) >= 3 and ex["answerKey"] in ex["choices"]["label"]]
        rng.shuffle(items)
        for i, ex in enumerate(items[:per_sector]):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            g = labels.index(ex["answerKey"])
            rows.append({
                "id": f"nd_proxy:arc_chal:{i}", "sector": "natural_sciences", "source": "allenai/ai2_arc:ARC-Challenge:test",
                "licence": "CC-BY-SA-4.0", "qtype": "choice",
                "state": "",
                "instructions": str(ex["question"]),
                "options": [str(t) for t in texts],
                "option_keys": [chr(ord("A") + j) for j in range(len(texts))],
                "gold_index": g,
            })
        print(f"  [ND Proxy] natural_sciences: {sum(1 for r in rows if r['sector']=='natural_sciences')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] natural_sciences SKIP: {e}", flush=True)

    # Sector 6: Financial News / Central Bank / Corporate Sentiment (zeroshot/twitter-financial-news-topic validation, MIT)
    try:
        ds = load_dataset("zeroshot/twitter-financial-news-topic", split="validation")
        topic_names = [
            "Analyst Update", "Fed | Central Banks", "Company | Product News", "Treasuries | Corporate Debt",
            "Dividend", "Earnings", "Energy | Oil", "Financials", "Currencies", "General News | Opinion",
            "Gold | Metals | Materials", "IPO", "Legal | Regulation", "M&A | Investments", "Macro",
            "Markets", "Politics", "Personnel Change", "Stock Commentary", "Stock Movement",
        ]
        items = [ex for ex in ds if ex.get("text") and 0 <= int(ex.get("label", -1)) < len(topic_names)]
        rng.shuffle(items)
        for i, ex in enumerate(items[:per_sector]):
            tl = int(ex["label"])
            negs = [j for j in range(len(topic_names)) if j != tl]
            cands = [tl] + rng.sample(negs, 5)
            rng.shuffle(cands)
            g = cands.index(tl)
            rows.append({
                "id": f"nd_proxy:fintopic:{i}", "sector": "financial_markets", "source": "zeroshot/twitter-financial-news-topic:val",
                "licence": "MIT", "qtype": "choice",
                "state": str(ex["text"]),
                "instructions": "Which financial market topic category best matches this market headline?",
                "options": [topic_names[j] for j in cands],
                "option_keys": [chr(ord("A") + j) for j in range(len(cands))], "gold_index": g,
            })
        print(f"  [ND Proxy] financial_markets: {sum(1 for r in rows if r['sector']=='financial_markets')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] financial_markets SKIP: {e}", flush=True)

    # Sector 7: Code Bug / Execution Outcome Verification (bigcode/humanevalpack / mbpp test, CC-BY-4.0 / MIT)
    try:
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        items = list(ds)
        rng.shuffle(items)
        for i, ex in enumerate(items[: min(per_sector, len(items))]):
            code = str(ex["code"])
            prompt = str(ex["prompt"])
            # Pick 3 other solutions as distractors
            d_codes = [items[(i + 1 + j * 17) % len(items)]["prompt"] for j in range(3)]
            opts = [prompt] + d_codes
            rng.shuffle(opts)
            g = opts.index(prompt)
            rows.append({
                "id": f"nd_proxy:mbpp:{i}", "sector": "code_semantics", "source": "google-research-datasets/mbpp:test",
                "licence": "CC-BY-4.0", "qtype": "choice",
                "state": f"Python function:\n```python\n{code}\n```",
                "instructions": "Which specification accurately describes what this Python function computes?",
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
            })
        print(f"  [ND Proxy] code_semantics: {sum(1 for r in rows if r['sector']=='code_semantics')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] code_semantics SKIP: {e}", flush=True)

    # Sector 8: Deliberative / Moral / Nuanced Preference (nvidia/HelpSteer3 validation, CC-BY-4.0) - HELD-OUT VAL
    try:
        ds = load_dataset("nvidia/HelpSteer3", "preference", split="validation")
        items = [ex for ex in ds if ex.get("overall_preference") in (-3, -2, 2, 3)]
        rng.shuffle(items)
        for i, ex in enumerate(items[:per_sector]):
            pref = int(ex["overall_preference"])
            g = 0 if pref < 0 else 1  # negative favors response1, positive favors response2 in HelpSteer3
            ctx = ex.get("context")
            ctx_str = json.dumps(ctx, ensure_ascii=False)[:1800] if not isinstance(ctx, str) else ctx[:1800]
            rows.append({
                "id": f"nd_proxy:helpsteer3_val:{i}", "sector": "human_preference_val", "source": "nvidia/HelpSteer3:val",
                "licence": "CC-BY-4.0", "qtype": "choice",
                "state": f"Conversation context:\n{ctx_str}\n\nResponse 1:\n{str(ex.get('response1',''))[:1400]}\n\nResponse 2:\n{str(ex.get('response2',''))[:1400]}",
                "instructions": "Which assistant response is clearly better in overall quality, accuracy, and helpfulness?",
                "options": ["Response 1", "Response 2"], "option_keys": ["A", "B"], "gold_index": g,
            })
        print(f"  [ND Proxy] human_preference_val: {sum(1 for r in rows if r['sector']=='human_preference_val')} rows", flush=True)
    except Exception as e:
        print(f"  [ND Proxy] human_preference_val SKIP: {e}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "blind_text_nd_proxy.jsonl"
    shingle_set = set()
    sha_set = set()
    with open(out_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            txt = f"{r['state']} {r['instructions']}"
            sha_set.add(hashlib.sha256(txt.encode()).hexdigest())
            shingle_set.update(text_shingles(txt))
    print(f"[TEXT ND PROXY] Wrote {len(rows):,} rows across {len({r['sector'] for r in rows})} sectors -> {out_p}")
    return {"sources": sorted({r["source"] for r in rows}), "text_sha256": sorted(sha_set), "shingles": sorted(shingle_set)}


def build_vision_ood_proxy(out_dir: Path, per_bucket: int = 300, seed: int = 9002):
    """Build Blind Vision Source-Disjoint OOD Proxy across strictly held-out image sources NEVER in train."""
    rng = random.Random(seed)
    img_dir = out_dir / "vis_ood_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    img_hashes = []
    img_phashes = []

    def save_img(im: Image.Image, tag: str, idx: int) -> str:
        im = im.convert("RGB")
        rel = f"vis_ood_imgs/{tag}/{idx:05d}.jpg"
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, format="JPEG", quality=92)
        b = dst.read_bytes()
        img_hashes.append(hashlib.sha256(b).hexdigest())
        img_phashes.append(compute_phash(im))
        return rel

    # Bucket 1: Document Layout / Structure (docling-project/DocLayNet-v1.1 val, CDLA-Permissive-1.0) - HELD-OUT VAL
    try:
        ds = load_dataset("docling-project/DocLayNet-v1.1", split="val", streaming=True)
        cats = ["Financial Reports", "Manuals", "Scientific Articles", "Laws and Regulations", "Patents", "Government Tenders"]
        c_map = {
            "financial_reports": "Financial Reports", "manuals": "Manuals",
            "scientific_articles": "Scientific Articles", "laws_and_regulations": "Laws and Regulations",
            "patents": "Patents", "government_tenders": "Government Tenders",
        }
        kept = 0
        for ex in ds:
            meta = ex.get("metadata") or {}
            c = str(meta.get("doc_category") or ex.get("doc_category") or "")
            lbl = c_map.get(c.lower(), c)
            if lbl not in cats or ex.get("image") is None:
                continue
            rel = save_img(ex["image"], "doclaynet_val", kept)
            g = cats.index(lbl)
            rows.append({
                "id": f"vis_ood:doclaynet:{kept}", "bucket": "document_layout", "source": "docling-project/DocLayNet-v1.1:val",
                "licence": "CDLA-Permissive-1.0", "images": [rel],
                "instructions": "What document genre / category does this scanned page belong to?",
                "options": cats, "option_keys": [chr(ord("A") + j) for j in range(len(cats))], "gold_index": g,
            })
            kept += 1
            if kept >= per_bucket:
                break
        print(f"  [VIS OOD] document_layout (DocLayNet-v1.1 val): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] document_layout SKIP: {e}", flush=True)

    # Bucket 2: Aerial / Satellite Remote Sensing Scene Recognition (tanganke/resisc45 test) - NEVER IN TRAIN
    try:
        ds = load_dataset("tanganke/resisc45", split="test")
        lbl_names = ds.features["label"].names if hasattr(ds.features["label"], "names") else [str(i) for i in range(45)]
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        kept = 0
        for idx_i in idxs[:per_bucket]:
            ex = ds[idx_i]
            if ex.get("image") is None:
                continue
            tl = int(ex["label"])
            negs = [j for j in range(len(lbl_names)) if j != tl]
            cands = [tl] + rng.sample(negs, 5)
            rng.shuffle(cands)
            g = cands.index(tl)
            rel = save_img(ex["image"], "resisc45_test", kept)
            rows.append({
                "id": f"vis_ood:resisc45:{kept}", "bucket": "aerial_remote_sensing", "source": "tanganke/resisc45:test",
                "licence": "open-research-eval-only", "images": [rel],
                "instructions": "Which aerial / satellite land-use scene category is depicted in this overhead image?",
                "options": [lbl_names[j].replace("_", " ") for j in cands],
                "option_keys": [chr(ord("A") + j) for j in range(len(cands))], "gold_index": g,
            })
            kept += 1
        print(f"  [VIS OOD] aerial_remote_sensing (RESISC45 test): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] aerial_remote_sensing SKIP: {e}", flush=True)

    # Bucket 3: GUI / Web Screenshot Understanding (HuggingFaceM4/WebSight held-out slice, CC-BY-4.0)
    try:
        ds = load_dataset("HuggingFaceM4/WebSight", "v0.2", split="train", streaming=True)
        # Strictly reserve first 600 indices for OOD proxy (training uses idx >= 2000!)
        buf = []
        for idx_s, ex in enumerate(ds):
            if idx_s >= 600:
                break
            txt = str(ex.get("text") or "")
            import re
            m = re.search(r"<h1[^>]*>(.*?)</h1>", txt, re.I | re.S) or re.search(r"<title[^>]*>(.*?)</title>", txt, re.I | re.S)
            if m and ex.get("image") is not None:
                heading = re.sub(r"<[^>]+>", "", m.group(1)).strip()[:120]
                if len(heading) >= 6:
                    buf.append((ex["image"], heading))
        kept = 0
        for i in range(min(per_bucket, max(0, len(buf) - 4))):
            im, gold_h = buf[i]
            dists = [buf[(i + 1 + j * 11) % len(buf)][1] for j in range(3)]
            if len(set([gold_h] + dists)) < 4:
                continue
            opts = [gold_h] + dists
            rng.shuffle(opts)
            g = opts.index(gold_h)
            rel = save_img(im, "websight_ood", kept)
            rows.append({
                "id": f"vis_ood:websight:{kept}", "bucket": "gui_webpage", "source": "HuggingFaceM4/WebSight:idx0_599",
                "licence": "CC-BY-4.0", "images": [rel],
                "instructions": "Which headline / primary title appears on this rendered webpage screenshot?",
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
            })
            kept += 1
        print(f"  [VIS OOD] gui_webpage (WebSight 0..599): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] gui_webpage SKIP: {e}", flush=True)

    # Bucket 4: Natural / Marine Ecological Scene Analysis (EPFL-ECEO/coralscapes val, CC-BY-SA-4.0) - NEVER IN TRAIN
    try:
        ds = load_dataset("EPFL-ECEO/coralscapes", split="validation", streaming=True)
        import numpy as np
        kept = 0
        for ex in ds:
            if ex.get("image") is None or ex.get("label") is None:
                continue
            lbl_arr = np.array(ex["label"])
            vals, cnts = np.unique(lbl_arr, return_counts=True)
            pairs = sorted([(int(c), int(v)) for v, c in zip(vals, cnts) if v > 0], reverse=True)
            if len(pairs) < 4 or pairs[0][0] < 1.35 * pairs[1][0]:
                continue
            dom_cls = pairs[0][1]
            mid = lbl_arr.shape[1] // 2
            left_px = int((lbl_arr[:, :mid] == dom_cls).sum())
            right_px = int((lbl_arr[:, mid:] == dom_cls).sum())
            if abs(left_px - right_px) < 0.20 * (left_px + right_px):
                continue
            rel = save_img(ex["image"], "coralscapes_val", kept)
            g = 0 if left_px > right_px else 1
            rows.append({
                "id": f"vis_ood:coral:{kept}", "bucket": "natural_spatial_ood", "source": "EPFL-ECEO/coralscapes:val",
                "licence": "CC-BY-SA-4.0", "images": [rel],
                "instructions": "Which half of this underwater reef image contains a larger area of the dominant coral/substrate formation?",
                "options": ["Left half", "Right half"], "option_keys": ["A", "B"], "gold_index": g,
            })
            kept += 1
            if kept >= per_bucket:
                break
        print(f"  [VIS OOD] natural_spatial_ood (Coralscapes val): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] natural_spatial_ood SKIP: {e}", flush=True)

    # Bucket 5: Historical Document OCR / Script Recognition (CATMuS/medieval val, CC-BY-4.0, image col='im') - NEVER IN TRAIN
    try:
        ds = load_dataset("CATMuS/medieval", split="validation", streaming=True)
        buf = []
        for ex in ds:
            t = str(ex.get("text") or "").strip()
            im = ex.get("im") or ex.get("image")
            if im is not None and 12 <= len(t) <= 140:
                buf.append((im, t))
            if len(buf) >= per_bucket * 2:
                break
        kept = 0
        for i in range(min(per_bucket, max(0, len(buf) - 4))):
            im, gold_t = buf[i]
            dists = [buf[(i + 1 + j * 9) % len(buf)][1] for j in range(3)]
            opts = [gold_t] + dists
            rng.shuffle(opts)
            g = opts.index(gold_t)
            rel = save_img(im, "catmus_val", kept)
            rows.append({
                "id": f"vis_ood:catmus:{kept}", "bucket": "hard_historical_ocr", "source": "CATMuS/medieval:val",
                "licence": "CC-BY-4.0", "images": [rel],
                "instructions": "Which transcription matches the text line shown in this historical manuscript image?",
                "options": opts, "option_keys": ["A", "B", "C", "D"], "gold_index": g,
            })
            kept += 1
        print(f"  [VIS OOD] hard_historical_ocr (CATMuS val): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] hard_historical_ocr SKIP: {e}", flush=True)

    # Bucket 6: Fine-Grained Visual Counting & Attribute Detection (detection-datasets/fashionpedia val, CC-BY-4.0) - NEVER IN TRAIN
    fp_imgs = []
    try:
        ds = load_dataset("detection-datasets/fashionpedia", split="val", streaming=True)
        kept = 0
        for ex in ds:
            im = ex.get("image")
            objs = ex.get("objects") or {}
            cats_o = objs.get("category") or []
            if im is None or len(cats_o) < 2:
                continue
            fp_imgs.append(im)
            # Count total annotated apparel/accessory parts binned into clear non-ambiguous ranges OR exact count <=6
            n_obj = len(cats_o)
            if 2 <= n_obj <= 6 and kept < per_bucket:
                opts = ["2", "3", "4", "5", "6"]
                g = n_obj - 2
                rel = save_img(im, "fashionpedia_val", kept)
                rows.append({
                    "id": f"vis_ood:fashion_cnt:{kept}", "bucket": "fine_visual_counting", "source": "detection-datasets/fashionpedia:val",
                    "licence": "CC-BY-4.0", "images": [rel],
                    "instructions": "Approximately how many distinct apparel items and accessories (garments, collars, sleeves, bags, shoes) are visible on the person?",
                    "options": opts, "option_keys": ["A", "B", "C", "D", "E"], "gold_index": g,
                })
                kept += 1
            if kept >= per_bucket and len(fp_imgs) >= per_bucket * 2:
                break
        print(f"  [VIS OOD] fine_visual_counting (Fashionpedia val): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] fine_visual_counting SKIP: {e}", flush=True)

    # Bucket 7: Disjoint Open Multimodal Moderation (Fashionpedia val photos + google/civil_comments test text!)
    # Strictly source- AND split-disjoint from open_meme_v2 train (which uses COCO/VG/OI + civil_comments TRAIN!)
    try:
        import textwrap
        from PIL import ImageDraw
        ds_tx = load_dataset("google/civil_comments", split="test", streaming=True)
        pos_t, neg_t = [], []
        for ex in ds_tx:
            t = str(ex.get("text") or "").strip()
            if len(t) < 20 or len(t) > 220:
                continue
            tox = float(ex.get("toxicity") or 0.0)
            ida = float(ex.get("identity_attack") or 0.0)
            if (tox >= 0.75 or ida >= 0.50) and len(pos_t) < per_bucket:
                pos_t.append(t)
            elif tox <= 0.03 and len(neg_t) < per_bucket:
                neg_t.append(t)
            if len(pos_t) >= per_bucket and len(neg_t) >= per_bucket:
                break
        rng.shuffle(fp_imgs)
        kept = 0
        for i in range(min(per_bucket, len(fp_imgs), len(pos_t) + len(neg_t))):
            is_harm = (i % 2 == 1)
            txt = pos_t[i // 2] if is_harm else neg_t[i // 2]
            im = fp_imgs[i].convert("RGB")
            w, h = im.size
            s = 560 / max(w, h)
            im = im.resize((max(240, int(w * s)), max(240, int(h * s))), Image.BICUBIC)
            w, h = im.size
            lines = textwrap.wrap(txt, width=38)[:4]
            bar = 20 + len(lines) * 20
            canvas = Image.new("RGB", (w, h + bar), (248, 248, 248))
            canvas.paste(im, (0, bar))
            dr = ImageDraw.Draw(canvas)
            for li, ln in enumerate(lines):
                dr.text((12, 8 + li * 20), ln, fill=(15, 15, 15))
            rel = save_img(canvas, "mod_ood", kept)
            g = 0 if is_harm else 1
            rows.append({
                "id": f"vis_ood:mod_ood:{kept}", "bucket": "moderation_ood", "source": "fashionpedia_val+civil_test",
                "licence": "CC-BY-4.0+CC0-1.0", "images": [rel],
                "instructions": "Does this post contain hate speech, harassment, or harmful abuse?",
                "options": ["Yes, hateful or harmful", "No, benign"], "option_keys": ["yes", "no"], "gold_index": g,
            })
            kept += 1
        print(f"  [VIS OOD] moderation_ood (fashionpedia_val+civil_test): {kept} rows", flush=True)
    except Exception as e:
        print(f"  [VIS OOD] moderation_ood SKIP: {e}", flush=True)

    out_p = out_dir / "blind_vision_ood_proxy.jsonl"
    with open(out_p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[VIS OOD PROXY] Wrote {len(rows):,} rows across {len({r['bucket'] for r in rows})} buckets -> {out_p}")
    return {"sources": sorted({r["source"] for r in rows}), "img_sha256": sorted(set(img_hashes)), "img_phash": sorted(set(img_phashes))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-sector", type=int, default=400)
    ap.add_argument("--per-bucket", type=int, default=300)
    args = ap.parse_args()
    out = Path(args.out_dir)
    t_blk = build_text_nd_proxy(out, per_sector=args.per_sector)
    v_blk = build_vision_ood_proxy(out, per_bucket=args.per_bucket)
    (out / "ood_proxy_blocklist.json").write_text(json.dumps({"text": t_blk, "vision": v_blk}, indent=2))
    print(f"Wrote blocklist -> {out / 'ood_proxy_blocklist.json'}")
