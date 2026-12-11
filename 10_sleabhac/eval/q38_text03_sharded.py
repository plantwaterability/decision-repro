#!/usr/bin/env python3
"""Official Decision Index Text 0.3 (140,620 rows): 8-way round-robin sharding, merge, validation, and latency summary."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

from decision_index.runner import iter_rows
from decision_index.suite.io import Suite, read_jsonl


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def cmd_shard(argv: list[str]):
    suite_dir, out_dir, n_shards = Path(argv[0]), Path(argv[1]), int(argv[2])
    suite = Suite(suite_dir, "0.3")
    ver = suite.verify(strict=True)
    assert ver.get("match") and ver.get("uncompressed_match") and ver.get("added_match") and ver.get("gsm8k_match"), ver
    out_dir.mkdir(parents=True, exist_ok=True)
    fhs = [open(out_dir / f"shard_{i}.jsonl", "w", encoding="utf-8") for i in range(n_shards)]
    counts = [0] * n_shards
    total = 0
    for row in iter_rows(suite.row_paths, suite.in_edition):
        idx = total % n_shards
        fhs[idx].write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
        counts[idx] += 1
        total += 1
    for fh in fhs:
        fh.close()
    assert total == 140620, f"expected 140620 rows, got {total}"
    manifest = {
        "edition": "0.3",
        "total_rows": total,
        "n_shards": n_shards,
        "shard_counts": counts,
        "suite_verify": ver,
        "shard_sha256": {f"shard_{i}.jsonl": sha256_file(out_dir / f"shard_{i}.jsonl") for i in range(n_shards)},
    }
    (out_dir / "shard_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("SHARD_OK " + json.dumps({"total_rows": total, "shard_counts": counts}), flush=True)


def cmd_merge(argv: list[str]):
    suite_dir, shards_out_dir, n_shards, final_dir = Path(argv[0]), Path(argv[1]), int(argv[2]), Path(argv[3])
    suite = Suite(suite_dir, "0.3")
    want_ids = [r["_evaluation"]["run_id"] for r in iter_rows(suite.row_paths, suite.in_edition)]
    assert len(want_ids) == 140620, f"expected 140620, got {len(want_ids)}"

    by_id = {}
    dups = 0
    status_counts = collections.Counter()
    envs = []
    for i in range(n_shards):
        sd = shards_out_dir / f"shard_{i}"
        ep = sd / "environment.json"
        if ep.exists():
            e = json.loads(ep.read_text(encoding="utf-8"))
            e["rows_path"] = f"shard_{i}.jsonl"
            envs.append(e)
        rp = sd / "results.jsonl"
        for line in rp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r["run_id"]
            if rid in by_id:
                dups += 1
            by_id[rid] = (r, line)
            status_counts[r.get("status")] += 1

    missing = [rid for rid in want_ids if rid not in by_id]
    assert not missing and dups == 0, f"missing={len(missing)} dups={dups} status={dict(status_counts)}"
    assert status_counts["ok"] == 140620 and len(status_counts) == 1, dict(status_counts)

    e0 = envs[0]
    for e in envs[1:]:
        assert e.get("engine") == e0.get("engine") and e.get("torch") == e0.get("torch"), f"env mismatch: {e.get('engine')} vs {e0.get('engine')}"

    final_dir.mkdir(parents=True, exist_ok=True)
    res_path = final_dir / "results.jsonl"
    gz_path = final_dir / "results.jsonl.gz"
    wall_ms = []
    with open(res_path, "w", encoding="utf-8") as fh, gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=6) as gz:
        for rid in want_ids:
            r, raw_line = by_id[rid]
            fh.write(raw_line + "\n")
            gz.write(raw_line + "\n")
            if r.get("total_wall_ms") is not None:
                wall_ms.append(float(r["total_wall_ms"]))

    wall_sorted = sorted(wall_ms)
    n = len(wall_sorted)
    lat_summary = {
        "n": n,
        "mean_ms": round(statistics.mean(wall_sorted), 2),
        "p50_ms": round(wall_sorted[int(0.50 * n)], 2),
        "p90_ms": round(wall_sorted[int(0.90 * n)], 2),
        "p95_ms": round(wall_sorted[int(0.95 * n)], 2),
        "p99_ms": round(wall_sorted[int(0.99 * n)], 2),
        "max_ms": round(wall_sorted[-1], 2),
    }
    env_merged = dict(e0)
    env_merged["rows_path"] = "suite-0.3 (8 round-robin shards, 1 request at a time per GPU)"
    env_merged["n_shards"] = n_shards
    env_merged["latency_summary"] = lat_summary
    (final_dir / "environment.json").write_text(json.dumps(env_merged, indent=2) + "\n", encoding="utf-8")
    print("MERGE_OK " + json.dumps({"rows": len(want_ids), "status": dict(status_counts), "latency": lat_summary}), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "shard":
        cmd_shard(sys.argv[2:])
    elif mode == "merge":
        cmd_merge(sys.argv[2:])
    else:
        raise SystemExit(f"Unknown mode: {mode}")
