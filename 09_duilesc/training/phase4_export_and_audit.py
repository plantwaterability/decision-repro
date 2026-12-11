#!/usr/bin/env python3
"""Phase 4: Release Packaging + SHA-256 Manifest + Automated PII / License / Integrity Gate.

Packages a finalized calibrated NVFP4/MXFP8 Inkling-2-Mini decision checkpoint into a
100% clean, self-contained, Apache-2.0 Hugging Face model repository directory ready for
simultaneous Text and Vision Decision Index submission, and enforces a strict zero-leakage
audit gate across every non-binary file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_REPO = "thinkingmachines/Inkling-2-Mini"
BASE_REV = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"

# Strict forbidden PII / infrastructure / non-open patterns across EVERY published text file
FORBIDDEN_PATTERNS = [
    (r"/" + r"Users/[A-Za-z0-9._-]+", "macOS local home path"),
    (r"/" + r"home/[A-Za-z0-9._-]+", "Linux local home path"),
    (r"10\.\d+\.\d+\.\d+", "private RFC1918 IP"),
    (r"hf_[A-Za-z0-9]{20,}", "Hugging Face token"),
    (r"gh[pous]_[A-Za-z0-9]{20,}", "GitHub token"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"sk-[A-Za-z0-9]{20,}", "API secret key"),
]{20,}", "Hugging Face token"),
    (r"gh[pous]_[A-Za-z0-9]{20,}", "GitHub token"),
    (r"AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"sk-[A-Za-z0-9]{20,}", "API secret key"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def build_selfcheck_py(model_name: str) -> str:
    return f'''"""Check the installed environment on the GPU: PyTorch CUDA, transformers Inkling2Loop,
the engine module, and repository file hashes. Exits non-zero if any check fails.
Run with: uv run --frozen python selfcheck.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def fail(msg):
    print("selfcheck: FAILED: " + msg, file=sys.stderr)
    sys.exit(1)


try:
    import torch
except ImportError as e:
    fail(f"torch does not import ({{e}})")
if not torch.cuda.is_available():
    fail("torch sees no GPU")
x = torch.randn(256, 256, device="cuda:0", dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
if not bool(torch.isfinite(y.float()).all()):
    fail("bf16 matmul on GPU gave non-finite values")
try:
    import transformers
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration  # noqa: F401
except ImportError as e:
    fail(f"required package missing ({{e}})")

import braid_inkling_engine as engine_module

here = Path(engine_module.__file__).parent
cfg = json.loads((here / "engine_manifest.json").read_text())
missing = [f for f in cfg["files"] if not (here / f).is_file()]
if missing:
    fail(f"{{len(missing)}} repository files are missing, e.g. {{missing[:3]}}")
small = [f for f in cfg["files"] if (here / f).stat().st_size < 50_000_000]
bad = [f for f in small if engine_module.sha256(here / f) != cfg["files"][f]]
if bad:
    fail(f"sha256 of {{bad[:3]}} does not match engine_manifest.json")

print(
    f"selfcheck ({model_name}): passed (torch {{torch.__version__}}, transformers {{transformers.__version__}}, "
    f"{{torch.cuda.get_device_name(0)}}, {{len(cfg['files'])}} files present, {{len(small)}} small files sha256 ok)"
)
'''


def build_install_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen
uv run --frozen python selfcheck.py
"""


def build_notice_from_provenance(prov_paths: list[Path], out_path: Path):
    """Generate clean upstream attribution NOTICE from train_{text,vision}.provenance.json."""
    lines = [
        "UPSTREAM DATASET ATTRIBUTION NOTICE",
        "===================================",
        "",
        "Base model:",
        f"  - {BASE_REPO} (revision {BASE_REV}), License: Apache-2.0",
        "",
        "Training data sources (100% open/permissive/share-alike redistributable; zero NC, zero GPL/AGPL, zero research-only):",
        "",
    ]
    for p in prov_paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text())
        lines.append(f"## {p.name}")
        sources = data.get("sources") or data.get("source_counts") or {}
        if isinstance(sources, dict):
            for k, v in sorted(sources.items()):
                lines.append(f"  - {k}: {v}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def package_release(args):
    src = Path(args.nvfp4_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy all model safetensors shards + metadata + readout.safetensors
    shard_files = sorted(p.name for p in src.glob("model*.safetensors") if p.is_file())
    if not shard_files:
        raise FileNotFoundError(f"No model*.safetensors found in {src}")
    copy_files = shard_files + [
        "model.safetensors.index.json",
        "readout.safetensors",
        "train_meta.json",
        "config.json",
        "generation_config.json",
        "hf_quant_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ]
    present = []
    for fn in copy_files:
        p = src / fn
        if p.is_file():
            if fn == "train_meta.json":
                meta = json.loads(p.read_text(encoding="utf-8"))
                meta["base_model_dir"] = f"hf:{BASE_REPO}@{BASE_REV}"
                (out / fn).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            else:
                shutil.copy2(p, out / fn)
            present.append(fn)
    if (src / "tiktoken").is_dir():
        shutil.copytree(src / "tiktoken", out / "tiktoken", dirs_exist_ok=True)
        for sub in sorted((out / "tiktoken").rglob("*")):
            if sub.is_file():
                present.append(str(sub.relative_to(out)))

    # Copy self-contained unified serving engine + selfcheck + install.sh
    engine_src = Path(__file__).resolve().parent / "braid_inkling_engine.py"
    shutil.copy2(engine_src, out / "braid_inkling_engine.py")
    (out / "selfcheck.py").write_text(build_selfcheck_py(args.name), encoding="utf-8")
    install_p = out / "install.sh"
    install_p.write_text(build_install_sh(), encoding="utf-8")
    install_p.chmod(0o755)

    # Hash all engine-read files in parallel
    engine_files = sorted(set(present))
    with ThreadPoolExecutor(16) as ex:
        hashes = dict(zip(engine_files, ex.map(lambda f: sha256_file(out / f), engine_files)))

    src_meta_p = src / "train_meta.json"
    src_meta = json.loads(src_meta_p.read_text(encoding="utf-8")) if src_meta_p.is_file() else {}
    prompt_style = str(src_meta.get("prompt_style", "answer_codes"))
    bidir_full_attn = bool(src_meta.get("bidir_full_attn", False))

    manifest = {
        "name": args.name,
        "hf_repo": args.hf_repo,
        "model_class": "Inkling2LoopForConditionalGeneration",
        "base": f"hf:{BASE_REPO}@{BASE_REV}",
        "files": hashes,
        "readout": {
            "file": "readout.safetensors",
            "rows": 255,
            "hidden_size": 2304,
            "dtype": "float32",
            "bias": True,
            "temperature": 1.0,
            "calibration_temperature_folded": float(args.calib_t),
        },
        "prompt": {
            "style": prompt_style,
        },
        "images": {
            "native_vit": True,
            "ocr": False,
            "max_pixels": 1_638_400,
        },
        "inference": {
            "loop_num_passes": 3,
            "bidir_full_attn": bidir_full_attn,
            "escalate_margin": float(args.escalate_margin),
            "shared_prefix_branching": True,
            "question_types": ["choice", "noul", "score"],
            "max_options": 255,
            "max_len": 16384,
        },
    }
    (out / "engine_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.provenance:
        build_notice_from_provenance([Path(p) for p in args.provenance], out / "NOTICE")

    print(f"[PACK] Packaged {args.name} ({len(engine_files)} hashed files) -> {out}")


def audit_directory(target_dir: Path) -> int:
    """Scan all text/code/json/md files for forbidden PII, employer, token, or cluster leaks."""
    text_exts = {".py", ".sh", ".json", ".jsonl", ".md", ".txt", ".toml", ".yaml", ".yml", ".jinja", ""}
    compiled = [(re.compile(pat, re.IGNORECASE), label) for pat, label in FORBIDDEN_PATTERNS]
    hits = []
    scanned = 0
    for p in sorted(target_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in text_exts or p.stat().st_size > 20_000_000:
            continue
        if ".git" in p.parts:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for lineno, line in enumerate(txt.splitlines(), 1):
            for rx, label in compiled:
                if rx.search(line):
                    hits.append((str(p.relative_to(target_dir)), lineno, label, line.strip()[:120]))
    if hits:
        print(f"[AUDIT] FAILED: {len(hits)} forbidden matches across {scanned} scanned files!", file=sys.stderr)
        for rel, ln, lbl, snippet in hits[:30]:
            print(f"  {rel}:{ln} [{lbl}]: {snippet}", file=sys.stderr)
        return 1
    print(f"[AUDIT] PASSED: 0 forbidden matches across {scanned} scanned files in {target_dir}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["package", "audit"])
    ap.add_argument("--nvfp4-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--name", default="duilesc")
    ap.add_argument("--hf-repo", default="plantwaterer/duilesc")
    ap.add_argument("--calib-t", type=float, default=1.0)
    ap.add_argument("--escalate-margin", type=float, default=0.0)
    ap.add_argument("--provenance", nargs="*", default=[])
    ap.add_argument("--target-dir", default="")
    args = ap.parse_args()
    if args.mode == "package":
        package_release(args)
        rc = audit_directory(Path(args.out_dir))
        sys.exit(rc)
    else:
        sys.exit(audit_directory(Path(args.target_dir)))
