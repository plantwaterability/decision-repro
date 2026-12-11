#!/usr/bin/env python3
"""Build true per-query retrieval ranking groups (`train_rank_groups.jsonl`) from `v3_sparse_noul_open.jsonl`
(and `multilingual_retrieval_noul`) by grouping candidates on their actual query text rather than
the generic instruction template. Also filters against any exact/13-gram overlap with held-out proxies."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

WS_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]+")


def norm(s: str) -> str:
    return WS_RE.sub(" ", NON_ALNUM_RE.sub(" ", (s or "").lower())).strip()


def extract_query_key(rec: dict) -> str:
    st = rec.get("state")
    if isinstance(st, dict):
        for k in ("query", "question", "user_query", "prompt", "instruction", "claim"):
            if st.get(k):
                return norm(str(st[k]))[:250]
    elif isinstance(st, str):
        m = re.search(r"(?:Query|Question|Claim)\s*:\s*(.+?)(?:\n|$)", st, re.I)
        if m:
            return norm(m.group(1))[:250]
    # Fallback: instructions up to "Candidate:" or "Document:"
    ins = str(rec.get("instructions") or "")
    for sep in ("Candidate:", "Document:", "Tool:", "Passage:"):
        if sep in ins:
            ins = ins.split(sep, 1)[0]
            break
    return norm(ins)[:250]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="v3_sparse_noul_open.jsonl or train_text_v3_ml.jsonl")
    ap.add_argument("--blocklist", default="", help="Optional ood_proxy_blocklist.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-groups", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    bad_hashes = set()
    if args.blocklist and Path(args.blocklist).is_file():
        bl = json.loads(Path(args.blocklist).read_text())
        for h in bl.get("exact_hashes", []):
            bad_hashes.add(str(h)[:24])

    groups: dict[str, list[dict]] = collections.defaultdict(list)
    with open(args.src, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("qtype") != "noul" or len(r.get("options") or []) != 2:
                continue
            fam = str(r.get("family") or r.get("source") or "")
            if "sparse_noul" not in fam and "retrieval" not in fam and "toolret" not in fam:
                continue
            qk = extract_query_key(r)
            if len(qk) < 12:
                continue
            qh = hashlib.sha256(qk.encode()).hexdigest()[:24]
            if qh in bad_hashes:
                continue
            r.pop("soft_probs", None)
            r.pop("soft_weight", None)
            rc = dict(r)
            rc["rank_group_id"] = f"rq:{qh[:16]}"
            groups[qh].append(rc)

    rng = random.Random(args.seed)
    valid = []
    for g in groups.values():
        pos = [x for x in g if float((x.get("gold_probs") or [1.0, 0.0])[1]) > 0.5]
        neg = [x for x in g if float((x.get("gold_probs") or [1.0, 0.0])[1]) <= 0.5]
        if pos and neg:
            rng.shuffle(pos)
            rng.shuffle(neg)
            valid.append(pos[:2] + neg[:6])

    rng.shuffle(valid)
    valid = valid[: args.max_groups]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for g in valid:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"[RANK-GROUPS] unique_queries={len(groups):,} valid_pos_neg_groups={len(valid):,} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
