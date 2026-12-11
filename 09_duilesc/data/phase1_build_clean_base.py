#!/usr/bin/env python3
"""Phase 1A: Filter existing S3 text (esbar_stage1_fs5.jsonl + companion open pools)
and vision (ug1_nc.jsonl) strictly to 100% open, commercially redistributable,
licence-verified sources, stripping ALL third-party/competitor teacher targets.

Outputs unified decision JSONL records:
{
  "id": str,
  "modality": "text" | "vision",
  "source": str,
  "licence": str,
  "family": str,
  "qtype": "choice" | "noul" | "score",
  "state": str | dict,
  "images": list[str],         # empty for text
  "instructions": str,
  "options": list[str],        # option descriptions/labels
  "option_keys": list[str],
  "gold_index": int | None,    # single gold index for choice
  "gold_probs": list[float],   # normalized target distribution (gold or exact Bayes)
  "gold_multi": list[int] | None, # for noul (multi-label 0/1 per option)
  "soft_probs": list[float] | None, # filled later ONLY by Thinking Machines Inkling-2-Small/Mini CoT
  "soft_weight": float,
}
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

# Explicitly EXCLUDED text source prefixes / names (NC, no-licence, GPL/AGPL, unresolved, or garas overlap risk)
TEXT_BLOCKLIST_EXACT = {
    # NC / research-only
    "train_anli",
    "train_ragtruth",
    "ragtruth",
    "xnli_americasnli",
    "bv1_amazon_counterfactual",
    "bv1_multilingual__x-stance",
    # No licence stated / unresolved
    "train_acos_laptop",
    "train_acos_rest16",
    "acos",
    "train_sata_multirc",
    "train_nli4ct",
    "train_vast",
    "vast",
    "bv1_disrpt",
    "bv1_multilingual__disrpt",
    # GPL / AGPL copyleft (exclude for clean Apache-2.0 / CC BY-SA 4.0 stack)
    "dynahate",
    "universal_joy",
    "ethos",
    "implicatures",
    "tomi_nli",
    "tweets_hate_speech_detection",
    "scientific_exaggeration_detection",
    "bv1_fever-evidence-related",
    # Drop early unverified garas tasksource_ff_v1 miscellaneous micro-replays (prevent overlap flags)
    "tasksource_ff_v1",
}

TEXT_BLOCKLIST_SUBSTR = (
    "anli",
    "ragtruth",
    "acos",
    "nli4ct",
    "vast",
    "multirc",
    "disrpt",
    "x-stance",
    "xstance",
    "amazon_counterfactual",
    "americasnli",
    "dynahate",
    "universal_joy",
    "ethos",
    "implicatures",
    "tomi_nli",
    "tweets_hate_speech",
    "scientific_exaggeration",
    "fever-evidence-related",
    "msmarco",
    "ms_marco",
)

# Strictly CLEAN open Vision sources from ug1_nc (ZERO NC, ZERO unlicensed, ZERO GPL, ZERO Winoground)
# Note: hs_* (Hypersim) and paco_* are tagged optional (--include-hypersim=False by default)
# because lineage analysis showed they overfit public BLINK (+25) and hurt private BLINK (-4)!
VISION_CLEAN_ALLOW = {
    "aokvqa_rw": "Apache-2.0 (A-OKVQA) / COCO CC-BY-4.0",
    "chartnet": "CDLA-Permissive-2.0 (ibm-granite/ChartNet)",
    "chartnet_b": "CDLA-Permissive-2.0 (ibm-granite/ChartNet)",
    "chartnet_mmmu": "CDLA-Permissive-2.0 (ibm-granite/ChartNet)",
    "chartnet_rb2": "CDLA-Permissive-2.0 (ibm-granite/ChartNet)",
    "coco_b": "OpenMDW-1.1 / COCO CC-BY-4.0",
    "coco_count": "OpenMDW-1.1 / COCO CC-BY-4.0",
    "coco_wino": "COCO CC-BY-4.0 (order-swapped captions, zero Winoground)",
    "cord_train": "CC-BY-4.0 (naver-clova-ix/cord-v2)",
    "docvqa": "MIT (DocVQA train, pixparse)",
    "gqa_rw": "CC-BY-4.0 (GQA / Visual Genome)",
    "lvis_cnt": "CC-BY-4.0 (LVIS v1 / COCO)",
    "lvis_cnt_b": "CC-BY-4.0 (LVIS v1 / COCO)",
    "lvis_rel": "CC-BY-4.0 (LVIS v1 / COCO)",
    "m2w": "CC-BY-4.0 (Multimodal-Mind2Web train)",
    "meme_v1": "CC-BY-4.0 (open text on DOCCI CC-BY-4.0 photos)",
    "mindcube": "MIT (MLL-Lab/MindCube train)",
    "oid_cnt": "CC-BY-4.0 (Open Images V6)",
    "oid_rel": "CC-BY-4.0 (Open Images V6)",
    "oid_scn_cnt": "CC-BY-4.0 (Open Images V6)",
    "oid_street": "CC-BY-4.0 (Open Images V6)",
    "sat": "OpenMDW-1.1 (SAT spatial QA)",
    "textvqa_rw": "CC-BY-4.0 (TextVQA train / Open Images)",
    "vg_rw": "CC-BY-4.0 (Visual Genome)",
    "vizwiz_rw": "CC-BY-4.0 (VizWiz-VQA train)",
    "vqa2_rw": "CC-BY-4.0 (VQAv2 train / COCO)",
    "vrd25": "CC-BY-4.0 (2.5VRD / Open Images)",
    "vrd_b": "CC-BY-4.0 (2.5VRD / Open Images)",
    "vsr": "CC-BY-4.0 (VSR / COCO)",
}

VISION_SYNTH_OPTIONAL = {
    "hs_depth": "CC-BY-SA-3.0 (Hypersim)",
    "hs_dist": "CC-BY-SA-3.0 (Hypersim)",
    "hs_multiview": "CC-BY-SA-3.0 (Hypersim)",
    "hs_rel": "CC-BY-SA-3.0 (Hypersim)",
    "hs_viscorr": "CC-BY-SA-3.0 (Hypersim)",
    "paco_func": "MIT (PACO-LVIS / COCO)",
    "paco_sem": "MIT (PACO-LVIS / COCO)",
}


def is_text_source_clean(source: str, manifest_prefix: str = "") -> bool:
    s = (source or "").lower().strip()
    mp = (manifest_prefix or "").lower().strip()
    if s in TEXT_BLOCKLIST_EXACT or mp in TEXT_BLOCKLIST_EXACT:
        return False
    for bad in TEXT_BLOCKLIST_SUBSTR:
        if bad in s or bad in mp:
            return False
    return True


def parse_gemma_fs5_prompt(prompt: str, option_order: list[str]) -> tuple[str, str, list[str]]:
    """Extract clean (state, instructions, options) from an fs5 rendered Gemma turn."""
    s = prompt
    if s.startswith("<bos>"):
        s = s[5:]
    if s.startswith("<|turn>user\n"):
        s = s[len("<|turn>user\n"):]
    cut = s.find("<turn|>")
    if cut != -1:
        s = s[:cut]
    s = s.strip()
    s = re.sub(r"\n+Answer with the letter of the single best option and nothing else\.?\s*$", "", s).strip()

    k = len(option_order)
    m_opt = re.search(r"\n\nOptions:\n", s)
    options = None
    body = s
    if m_opt:
        body = s[:m_opt.start()].strip()
        opt_blk = s[m_opt.end():].strip()
        parts = re.split(r"(?:^|\n)(?:[A-Z]{1,2}|\d{1,3})\)\s+", "\n" + opt_blk)
        parsed = [p.strip() for p in parts[1:] if p.strip()]
        if len(parsed) == k:
            options = parsed

    if options is None:
        options = [str(x) for x in option_order]

    q_pos = body.rfind("\n\nQuestion:")
    if q_pos != -1:
        state = body[:q_pos].strip()
        instr = body[q_pos + len("\n\nQuestion:"):].strip()
    else:
        state = body
        instr = "Select the best option based on the context."
    return state, instr, options


def normalize_text_fs5_row(raw: dict) -> dict | None:
    """Convert an fs5/sdv1-stage2-v1 row to unified clean gold schema, stripping ALL foreign teacher targets."""
    sf = str(raw.get("source_family") or raw.get("source") or "")
    uid_raw = str(raw.get("decision_uid") or raw.get("id") or "")
    prefix = str(raw.get("manifest") or raw.get("pool") or uid_raw.split("|")[0])
    if not sf:
        sf = prefix
    if not is_text_source_clean(sf, f"{prefix} {uid_raw}"):
        return None
    if "tasksource_ff_v1" in uid_raw.lower() or "garas_synth" in sf.lower():
        return None

    qtype = str(raw.get("kind") or raw.get("qtype") or "choice")
    opt_order = raw.get("option_order")
    gold_raw = raw.get("gold")
    prompt = raw.get("prompt")

    if prompt and isinstance(opt_order, list) and len(opt_order) >= 2 and isinstance(gold_raw, dict):
        keys = [str(x) for x in opt_order]
        state, instr, options = parse_gemma_fs5_prompt(str(prompt), keys)
    elif "request" in raw and isinstance(raw["request"], dict):
        req = raw["request"]
        state = req.get("state", "")
        qs = req.get("questions") or {}
        if not qs:
            return None
        qname = next(iter(qs.keys()))
        q = qs[qname]
        instr = q.get("instructions", "")
        crit = q.get("criteria") or {}
        keys = raw.get("keys") or list(crit.keys())
        options = [str(crit.get(k, k)) for k in keys]
        qtype = q.get("type", qtype)
    else:
        return None

    if not options or len(options) < 2 or len(options) > 255:
        return None
    k = len(options)

    gold_probs = None
    gold_idx = None
    gold_multi = None
    if isinstance(gold_raw, dict):
        vec = [max(0.0, float(gold_raw.get(key, 0.0))) for key in keys]
        s = sum(vec)
        if s > 0:
            if qtype == "noul":
                gold_multi = [1 if x > 0.5 else 0 for x in vec]
            gold_probs = [x / s for x in vec]
            gold_idx = max(range(k), key=lambda i: gold_probs[i])
    elif isinstance(gold_raw, int) and 0 <= gold_raw < k:
        gold_idx = gold_raw
        gold_probs = [1.0 if i == gold_idx else 0.0 for i in range(k)]

    if gold_probs is None:
        return None

    uid = uid_raw or hashlib.sha256(f"{sf}|{instr}|{options}".encode()).hexdigest()[:16]
    return {
        "id": f"fs5clean:{uid}",
        "modality": "text",
        "source": sf,
        "licence": str(raw.get("licence") or "open-verified-fs5"),
        "family": sf,
        "qtype": qtype,
        "state": state,
        "images": [],
        "instructions": instr,
        "options": [str(o) for o in options],
        "option_keys": [str(x) for x in keys],
        "gold_index": gold_idx,
        "gold_probs": [round(p, 6) for p in gold_probs],
        "gold_multi": gold_multi,
        "soft_probs": None,
        "soft_weight": 0.0,
    }


def filter_vision_ug1(in_path: Path, out_path: Path, include_hypersim: bool = False):
    allowed = dict(VISION_CLEAN_ALLOW)
    if include_hypersim:
        allowed.update(VISION_SYNTH_OPTIONAL)
    kept = Counter()
    dropped = Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fi, open(out_path, "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("manifest_header"):
                continue
            src = str(r.get("source") or "")
            if src not in allowed or r.get("line") == "nc":
                dropped[src] += 1
                continue
            options = r.get("options") or []
            if len(options) < 2 or len(options) > 255:
                dropped[f"{src}:bad_k"] += 1
                continue
            gold = r.get("gold")
            if isinstance(gold, int) and 0 <= gold < len(options):
                g_idx = gold
            elif isinstance(gold, str) and len(gold) == 1 and "A" <= gold <= "Z" and (ord(gold) - ord("A")) < len(options):
                g_idx = ord(gold) - ord("A")
            else:
                dropped[f"{src}:bad_gold"] += 1
                continue
            rec = {
                "id": f"ug1clean:{r.get('id')}",
                "modality": "vision",
                "source": src,
                "licence": allowed[src],
                "family": str(r.get("family") or src),
                "subtask": str(r.get("subtask") or ""),
                "qtype": "choice",
                "state": "",
                "images": r.get("images") or [],
                "img_sha256": r.get("img_sha256"),
                "img_phash": r.get("img_phash"),
                "instructions": str(r.get("question") or ""),
                "options": [str(o) for o in options],
                "option_keys": [chr(ord("A") + i) if i < 26 else str(i + 1) for i in range(len(options))],
                "gold_index": g_idx,
                "gold_probs": [1.0 if i == g_idx else 0.0 for i in range(len(options))],
                "gold_multi": None,
                "soft_probs": None,
                "soft_weight": 0.0,
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept[src] += 1
    print(f"[VISION CLEAN] Kept {sum(kept.values()):,} rows across {len(kept)} sources; dropped {sum(dropped.values()):,} non-clean/excluded rows.")
    for k, v in kept.most_common():
        print(f"  KEEP {k:20s}: {v:6d}")
    for k, v in dropped.most_common(25):
        print(f"  DROP {k:20s}: {v:6d}")


def filter_text_fs5(in_path: Path, out_path: Path):
    kept = Counter()
    dropped = Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fi, open(out_path, "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("manifest_header"):
                continue
            rec = normalize_text_fs5_row(r)
            if rec is None:
                dropped[str(r.get("source") or r.get("fam") or "unknown")] += 1
                continue
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept[rec["source"]] += 1
    print(f"[TEXT CLEAN] Kept {sum(kept.values()):,} rows across {len(kept)} sources; dropped {sum(dropped.values()):,} rows.")
    for k, v in dropped.most_common(30):
        print(f"  DROP {k:36s}: {v:6d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["text", "vision"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--include-hypersim", action="store_true")
    args = ap.parse_args()
    if args.mode == "text":
        filter_text_fs5(Path(args.input), Path(args.output))
    else:
        filter_vision_ug1(Path(args.input), Path(args.output), include_hypersim=args.include_hypersim)
