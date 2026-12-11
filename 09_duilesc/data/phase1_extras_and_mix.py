#!/usr/bin/env python3
"""Fetch plantwaterer open repos (via direct hf_hub_download JSONL, strictly non-GPL),
BigCodeBench, and DocLayNet-v1.1 train."""
import gzip
import json
import random
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download


def iter_hf_jsonl_repo(repo_id: str):
    api = HfApi()
    files = [
        f for f in api.list_repo_files(repo_id, repo_type="dataset")
        if (f.endswith(".jsonl") or f.endswith(".jsonl.gz")) and "val" not in f.lower() and "test" not in f.lower() and "eval" not in f.lower()
    ]
    for fn in sorted(files):
        p = hf_hub_download(repo_id, fn, repo_type="dataset")
        op = gzip.open if fn.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    yield json.loads(ln)


def main():
    out_t = Path("./data/sand/sand_text")
    out_v = Path("./data/sand/sand_vision")
    out_t.mkdir(parents=True, exist_ok=True)
    out_v.mkdir(parents=True, exist_ok=True)
    rng = random.Random(707)

    # 1. plantwaterer open CC BY-SA 4.0 datasets (strictly excluding any GPL/NC rows!)
    for hf_repo, out_nm, max_n in [
        ("plantwaterer/decision-bayes-worlds", "pw_bayes_worlds", 45000),
        ("plantwaterer/decision-numeric-full", "pw_numeric_full", 35000),
        ("plantwaterer/decision-realdata-rd3", "pw_realdata_rd3", 45000),
    ]:
        rows, dropped = [], 0
        try:
            for i, ex in enumerate(iter_hf_jsonl_repo(hf_repo)):
                lic_str = str(ex.get("license") or "CC-BY-SA-4.0")
                lic_lo = lic_str.lower()
                if any(
                    b in lic_lo
                    for b in ("gpl", "agpl", "by-nc", "non-commercial", "noncommercial", "research-only", "research only", "proprietary")
                ):
                    dropped += 1
                    continue
                qs = ex.get("questions") or {}
                lbls = ex.get("labels") or {}
                if not isinstance(qs, dict):
                    continue
                src_sub = str(ex.get("source") or "")
                for qname, q in qs.items():
                    crit = q.get("criteria") or {}
                    if not isinstance(crit, dict) or not (2 <= len(crit) <= 255):
                        continue
                    keys = list(crit.keys())
                    opts = [str(crit[k]) for k in keys]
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
                        "id": f"{out_nm}:{i}:{qname}",
                        "modality": "text",
                        "source": f"{hf_repo}:{src_sub}",
                        "licence": lic_str[:120],
                        "family": out_nm,
                        "qtype": str(q.get("type") or "choice"),
                        "state": ex.get("state", ""),
                        "images": [],
                        "instructions": str(q.get("instructions") or ""),
                        "options": opts,
                        "option_keys": [str(x) for x in keys],
                        "gold_index": gi,
                        "gold_probs": [round(p, 6) for p in gp],
                        "gold_multi": None,
                        "soft_probs": None,
                        "soft_weight": 0.0,
                    })
                    if len(rows) >= max_n:
                        break
                if len(rows) >= max_n:
                    break
        except Exception as e:
            print(f"  [PW] {hf_repo} ERR: {e}", flush=True)
        with open(out_t / f"{out_nm}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [PW] {out_nm}: {len(rows):,} rows (dropped_lic={dropped:,})", flush=True)

    # 2. bigcode/bigcodebench (Apache-2.0)
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    items = [
        (str(ex.get("canonical_solution") or ""), str(ex.get("instruct_prompt") or "")[:500])
        for ex in ds
        if ex.get("canonical_solution") and ex.get("instruct_prompt")
    ]
    rows = []
    for i, (code, prompt) in enumerate(items):
        dists = [items[(i + 1 + j * 29) % len(items)][1] for j in range(3)]
        opts = [prompt] + dists
        rng.shuffle(opts)
        g = opts.index(prompt)
        rows.append({
            "id": f"sand_bcb:{i}",
            "modality": "text",
            "source": "bigcode/bigcodebench",
            "licence": "Apache-2.0",
            "family": "code_semantics_train",
            "qtype": "choice",
            "state": f"Python implementation:\n```python\n{code[:2800]}\n```",
            "images": [],
            "instructions": "Which task specification does this Python implementation fulfill?",
            "options": opts,
            "option_keys": ["A", "B", "C", "D"],
            "gold_index": g,
            "gold_probs": [1.0 if j == g else 0.0 for j in range(4)],
            "gold_multi": None,
            "soft_probs": None,
            "soft_weight": 0.0,
        })
    with open(out_t / "sand_bigcodebench.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  [SAND] sand_bigcodebench: {len(rows):,} rows", flush=True)

    # 3. docling-project/DocLayNet-v1.1 train (12,000 rows, CDLA-Permissive-1.0)
    ds = load_dataset("docling-project/DocLayNet-v1.1", split="train", streaming=True)
    cats = [
        "Financial Reports", "Manuals", "Scientific Articles",
        "Laws and Regulations", "Patents", "Government Tenders",
    ]
    c_map = {c.lower().replace(" ", "_"): c for c in cats}
    vrows = []
    for ex in ds:
        meta = ex.get("metadata") or {}
        c = c_map.get(str(meta.get("doc_category") or "").lower(), "")
        if c not in cats or ex.get("image") is None:
            continue
        idx = len(vrows)
        rel = f"sand_vis_imgs/doclaynet_train/{idx // 2000:02d}/{idx:06d}.jpg"
        dst = out_v / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        ex["image"].convert("RGB").save(dst, format="JPEG", quality=90)
        g = cats.index(c)
        vrows.append({
            "id": f"sand_doclaynet:{idx}",
            "modality": "vision",
            "source": "docling-project/DocLayNet-v1.1:train",
            "licence": "CDLA-Permissive-1.0",
            "family": "KIE_Document",
            "subtask": "doc_category",
            "qtype": "choice",
            "state": "",
            "images": [rel],
            "instructions": "Classify the document category of this page layout.",
            "options": cats,
            "option_keys": [chr(ord("A") + j) for j in range(6)],
            "gold_index": g,
            "gold_probs": [1.0 if j == g else 0.0 for j in range(6)],
            "gold_multi": None,
            "soft_probs": None,
            "soft_weight": 0.0,
        })
        if len(vrows) >= 12000:
            break
    with open(out_v / "sand_doclaynet_train.jsonl", "w", encoding="utf-8") as f:
        for r in vrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  [SAND] sand_doclaynet_train: {len(vrows):,} rows", flush=True)


if __name__ == "__main__":
    main()
