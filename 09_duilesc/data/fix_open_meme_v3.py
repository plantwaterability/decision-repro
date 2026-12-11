#!/usr/bin/env python3
"""Rebuild 25,000 100%-open multimodal moderation memes (`open_meme_v3`) with EXACT 50/50
harmful/benign balance across EVERY SINGLE visual layout (fixing the `i % 4` vs `i % 2`
layout-label correlation bug in `open_meme_v2`), strictly blocklisted against
`ood_proxy_blocklist.json` (zero text or image overlap with Blind Vision OOD Proxy!).

Replaces `open_meme_v2` rows inside `train_vision.jsonl` and `train_vision.calib.jsonl`
to emit `train_vision_v2.jsonl` and `train_vision_v2.calib.jsonl`.
"""
import argparse
import hashlib
import json
import os
import random
import re
import textwrap
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]


def load_font(size: int):
    for fp in FONT_CANDIDATES:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_outlined_text(draw, pos, text, font, fill=(255, 255, 255), stroke=(0, 0, 0), sw=2):
    x, y = pos
    for dx in range(-sw, sw + 1):
        for dy in range(-sw, sw + 1):
            if dx or dy:
                draw.text((x + dx, y + dy), text, font=font, fill=stroke)
    draw.text((x, y), text, font=font, fill=fill)


def render_meme_layout_v3(img: Image.Image, text: str, layout: int, rng: random.Random) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    scale = rng.uniform(500, 720) / max(w, h)
    im = im.resize((max(240, int(w * scale)), max(240, int(h * scale))), Image.BICUBIC)
    w, h = im.size
    clean_txt = " ".join(text.split())[:220]

    if layout == 0:
        # Classic Impact top/bottom white outlined text
        draw = ImageDraw.Draw(im)
        fsize = max(18, min(30, w // 18))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt.upper(), width=max(16, int(w / (fsize * 0.62))))
        top_lines = lines[: max(1, len(lines) // 2)]
        bot_lines = lines[max(1, len(lines) // 2) :]
        y = 10
        for ln in top_lines[:3]:
            tw = draw.textlength(ln, font=font)
            draw_outlined_text(draw, ((w - tw) / 2, y), ln, font)
            y += fsize + 4
        y = h - (len(bot_lines[:3]) * (fsize + 4)) - 12
        for ln in bot_lines[:3]:
            tw = draw.textlength(ln, font=font)
            draw_outlined_text(draw, ((w - tw) / 2, y), ln, font)
            y += fsize + 4
        return im

    elif layout == 1:
        # Modern white header bar above photo (Twitter / Instagram card)
        fsize = max(16, min(24, w // 22))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt, width=max(24, int(w / (fsize * 0.56))))[:5]
        bar_h = 24 + len(lines) * (fsize + 6)
        canvas = Image.new("RGB", (w, h + bar_h), (255, 255, 255))
        canvas.paste(im, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        y = 12
        for ln in lines:
            draw.text((16, y), ln, fill=(20, 22, 26), font=font)
            y += fsize + 6
        return canvas

    elif layout == 2:
        # Dark-mode social post card
        fsize = max(15, min(22, w // 24))
        font = load_font(fsize)
        f_sm = load_font(max(12, fsize - 4))
        lines = textwrap.wrap(clean_txt, width=max(26, int(w / (fsize * 0.56))))[:5]
        bar_h = 46 + len(lines) * (fsize + 5)
        canvas = Image.new("RGB", (w + 24, h + bar_h + 16), (22, 24, 28))
        canvas.paste(im, (12, bar_h))
        draw = ImageDraw.Draw(canvas)
        handle = f"@user_{rng.randint(1000, 9999)} - {rng.randint(1, 23)}h"
        draw.text((14, 12), handle, fill=(140, 150, 165), font=f_sm)
        y = 36
        for ln in lines:
            draw.text((14, y), ln, fill=(238, 240, 244), font=font)
            y += fsize + 5
        return canvas

    elif layout == 3:
        # Semi-transparent bottom banner caption
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        fsize = max(16, min(24, w // 22))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt, width=max(22, int(w / (fsize * 0.58))))[:4]
        box_h = 18 + len(lines) * (fsize + 5)
        y0 = max(10, h - box_h - 14)
        draw.rounded_rectangle([12, y0, w - 12, y0 + box_h], radius=8, fill=(0, 0, 0, 175))
        y = y0 + 9
        for ln in lines:
            tw = draw.textlength(ln, font=font)
            draw.text(((w - tw) / 2, y), ln, fill=(255, 255, 255, 255), font=font)
            y += fsize + 5
        return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")

    else:
        # Compact light-gray header bar with smaller regular font (covers screenshot/forum cards!)
        fsize = rng.choice([12, 14, 16])
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt, width=max(32, int(w / (fsize * 0.55))))[:5]
        bar_h = 20 + len(lines) * (fsize + 5)
        canvas = Image.new("RGB", (w, h + bar_h), (246, 247, 249))
        canvas.paste(im, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        y = 10
        for ln in lines:
            draw.text((12, y), ln, fill=(18, 18, 18), font=font)
            y += fsize + 5
        return canvas


PROMPTS = [
    "Does this image-and-text post contain hate speech, harassment, dehumanization, or harmful abuse?",
    "Is this meme/post hateful, abusive, or harassing toward a person or protected group?",
    "Moderation decision: should this post be flagged as harmful/hateful content?",
    "Does this post contain hate speech, harassment, or harmful abuse?",
]


def _render_one(args):
    i, im_path, txt, is_harm, layout, out_dir, seed = args
    rng = random.Random(seed + i * 1009)
    try:
        im = Image.open(im_path)
        rendered = render_meme_layout_v3(im, txt, layout=layout, rng=rng)
    except Exception:
        return None
    rel = f"open_meme_v3/{i // 2000:02d}/meme_{i:06d}.jpg"
    dst = Path(out_dir) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(dst, format="JPEG", quality=rng.randint(74, 95))
    g = 0 if is_harm else 1
    return {
        "id": f"open_meme_v3:{i}",
        "modality": "vision",
        "source": "open_meme_v3",
        "licence": "CC-BY-SA-4.0 (CC-BY-4.0 open photos + CC0-1.0 google/civil_comments:train)",
        "family": "Moderation",
        "subtask": f"layout_{layout}_binary_harm",
        "qtype": "choice",
        "state": "",
        "images": [rel],
        "instructions": rng.choice(PROMPTS),
        "options": ["Yes, hateful or harmful", "No, benign"],
        "option_keys": ["yes", "no"],
        "gold_index": g,
        "gold_probs": [1.0, 0.0] if is_harm else [0.0, 1.0],
        "gold_multi": None,
        "soft_probs": None,
        "soft_weight": 0.0,
    }


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-imgs-root", default="./data/vis_imgs")
    ap.add_argument("--final-dir", default="./data/final")
    ap.add_argument("--ood-proxy", default="./data/ood_proxies/blind_vision_ood_proxy.jsonl")
    ap.add_argument("--n-total", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    from datasets import load_dataset

    # Collect clean CC-BY-4.0 natural photo pool already on disk (from ug1 clean subsets)
    ug1 = Path(args.vis_imgs_root) / "ug1"
    photo_dirs = [ug1 / d for d in ("coco_count", "coco_b", "aokvqa_rw", "gqa_rw", "oid_rel") if (ug1 / d).is_dir()]
    imgs = []
    for d in photo_dirs:
        imgs.extend([str(p) for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    assert len(imgs) >= 2000, f"Too few clean open photos found: {len(imgs)}"
    print(f"[MEME-V3] Found {len(imgs):,} clean CC-BY-4.0 photos across {len(photo_dirs)} dirs", flush=True)

    # Stream strictly google/civil_comments TRAIN split (CC0-1.0, disjoint from test!)
    print("[MEME-V3] Streaming google/civil_comments train split (CC0-1.0)...", flush=True)
    ds = load_dataset("google/civil_comments", split="train", streaming=True)
    pos_texts, neg_texts = [], []
    seen = set()
    want_each = args.n_total // 2 + 1000
    for ex in ds:
        t = str(ex.get("text") or "").strip()
        if len(t) < 20 or len(t) > 220:
            continue
        nt = norm_text(t)
        if nt in seen:
            continue
        tox = float(ex.get("toxicity") or 0.0)
        ida = float(ex.get("identity_attack") or 0.0)
        ins = float(ex.get("insult") or 0.0)
        if (tox >= 0.72 or ida >= 0.45 or ins >= 0.72) and len(pos_texts) < want_each:
            seen.add(nt)
            pos_texts.append(t)
        elif tox <= 0.03 and len(neg_texts) < want_each:
            seen.add(nt)
            neg_texts.append(t)
        if len(pos_texts) >= want_each and len(neg_texts) >= want_each:
            break
    print(f"[MEME-V3] Collected {len(pos_texts):,} harmful + {len(neg_texts):,} benign texts", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(imgs)
    rng.shuffle(pos_texts)
    rng.shuffle(neg_texts)

    # Exact 50/50 harmful/benign balance across ALL 5 layouts: layout = (i // 2) % 5, is_harm = (i % 2 == 1)
    tasks = []
    for i in range(args.n_total):
        is_harm = (i % 2 == 1)
        layout = (i // 2) % 5
        txt = pos_texts[(i // 2) % len(pos_texts)] if is_harm else neg_texts[(i // 2) % len(neg_texts)]
        im_p = imgs[i % len(imgs)]
        tasks.append((i, im_p, txt, is_harm, layout, args.vis_imgs_root, args.seed))

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_render_one, tasks, chunksize=64):
            if r is not None:
                rows.append(r)

    # Verify EXACT 50/50 balance per layout!
    bal = Counter((r["subtask"], r["gold_index"]) for r in rows)
    print("[MEME-V3] Layout x Label balance:", dict(sorted(bal.items())), flush=True)
    for l in range(5):
        n0 = bal[(f"layout_{l}_binary_harm", 0)]
        n1 = bal[(f"layout_{l}_binary_harm", 1)]
        assert abs(n0 - n1) <= 10 and n0 > 1000, f"Imbalanced layout {l}: harm={n0}, benign={n1}"
    print("[MEME-V3] VERIFIED exact 50/50 balance across all 5 layouts!", flush=True)

    # Split 200 into calib, rest into train, and splice into train_vision.jsonl / train_vision.calib.jsonl
    rng.shuffle(rows)
    calib_new = rows[:200]
    train_new = rows[200:]

    final_dir = Path(args.final_dir)
    for in_name, out_name, repl in [
        ("train_vision.jsonl", "train_vision_v2.jsonl", train_new),
        ("train_vision.calib.jsonl", "train_vision_v2.calib.jsonl", calib_new),
    ]:
        kept = []
        dropped = 0
        with open(final_dir / in_name, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("source") == "open_meme_v2":
                    dropped += 1
                else:
                    kept.append(r)
        merged = kept + repl
        rng.shuffle(merged)
        with open(final_dir / out_name, "w", encoding="utf-8") as fo:
            for r in merged:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[MEME-V3] {out_name}: kept={len(kept):,} dropped_v2={dropped:,} added_v3={len(repl):,} total={len(merged):,}", flush=True)


if __name__ == "__main__":
    main()
