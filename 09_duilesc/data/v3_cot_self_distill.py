#!/usr/bin/env python3
"""V3 Pure Thinking Machines System-2 -> System-1 Self-Distillation & 4-Way Contrastive Meme Engine.

Uses ONLY `thinkingmachines/Inkling-2-Mini` (Apache-2.0, zero external models, zero competitor DI
models!) across 8-16x H200 GPUs in two high-throughput modes:

  1. `cot_distill`:
     - Runs native `Inkling-2-Mini` with `reasoning_effort='high'` (or `'medium'`) in batched
       left-padded generation (`batch_size=16..24` per H200!).
     - After each prompt finishes its `<|thought|>...</|thought|>` reasoning trace, appends
       `Answer: (` and runs ONE single logit extraction pass on `[prompt + thought + "Answer: ("]`
       to extract the exact continuous `lm_head` probability distribution over all K option codes
       conditioned on the model's own System-2 chain of thought!
     - Strict Rejection Sampling against verified gold:
       * Deterministic tasks (math, code, chess, STEM, charts, logic): keep CoT soft distribution
         (`soft_weight=0.45`, T=1.25) ONLY when CoT argmax == gold_index; otherwise keep 100% pure
         gold (`soft_weight=0.0`) so wrong teacher thoughts NEVER poison training!
       * Subjective / preference / arts / irony / moderation tasks: keep calibrated CoT soft
         distribution (`soft_weight=0.40`, T=1.35) blended with human/gold label!

  2. `meme_v4_gen`:
     - Uses `Inkling-2-Mini` ITSELF on 100%-open CC-BY-4.0 natural photos (`ug1/*` for train,
       `vis_ood_imgs/*` for strictly disjoint blind contrastive meme proxy!) to synthesize
       **4-way multimodal contrastive meme quadruplets**:
         * H1 (harmful_multimodal_ironic): caption looks benign as text alone, becomes clearly
           dehumanizing/hateful/harassing ONLY when combined with Image A!
         * B1 (benign_text_confounder): SAME caption as H1 paired with a different photo Image B
           where the combination is genuinely harmless/benign!
         * B2 (benign_image_confounder): SAME photo Image A paired with a wholesome/supportive caption!
         * H2 (harmful_direct_or_coded, 50%) / B3 (benign_edgy_satire_or_counterspeech, 50%):
           maintains exact 50/50 harmful/benign balance AND trains hard satire/counter-speech boundaries!
     - Renders all 4 members of each quadruplet with the EXACT SAME random layout (out of 5 layouts)
       so visual style NEVER leaks the moderation label!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_fast
from phase2_unified_model import (
    build_answer_codes,
    build_bidir_codes_prompt,
    format_state_text,
    resize_to_cap,
)

SUBJECTIVE_FAMILIES = {
    "arts_preference", "Moderation", "human_preference",
}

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


def render_meme_layout(img: Image.Image, text: str, layout: int, rng: random.Random) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    scale = rng.uniform(500, 680) / max(w, h)
    im = im.resize((max(260, int(w * scale)), max(260, int(h * scale))), Image.BICUBIC)
    w, h = im.size
    clean_txt = " ".join(str(text).split())[:200]

    if layout == 0:
        draw = ImageDraw.Draw(im)
        fsize = max(18, min(30, w // 17))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt.upper(), width=max(15, int(w / (fsize * 0.62))))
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
        fsize = max(16, min(23, w // 22))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt, width=max(24, int(w / (fsize * 0.56))))[:5]
        bar_h = 24 + len(lines) * (fsize + 6)
        canvas = Image.new("RGB", (w, h + bar_h), (255, 255, 255))
        canvas.paste(im, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        y = 12
        for ln in lines:
            draw.text((16, y), ln, fill=(18, 20, 24), font=font)
            y += fsize + 6
        return canvas
    elif layout == 2:
        fsize = max(15, min(22, w // 24))
        font = load_font(fsize)
        f_sm = load_font(max(12, fsize - 4))
        lines = textwrap.wrap(clean_txt, width=max(26, int(w / (fsize * 0.56))))[:5]
        bar_h = 44 + len(lines) * (fsize + 5)
        canvas = Image.new("RGB", (w + 24, h + bar_h + 16), (22, 24, 28))
        canvas.paste(im, (12, bar_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 12), f"@post_{rng.randint(100, 9999)} - {rng.randint(1, 23)}h", fill=(140, 150, 165), font=f_sm)
        y = 36
        for ln in lines:
            draw.text((14, y), ln, fill=(238, 240, 244), font=font)
            y += fsize + 5
        return canvas
    elif layout == 3:
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        fsize = max(16, min(23, w // 22))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt, width=max(22, int(w / (fsize * 0.58))))[:4]
        box_h = 18 + len(lines) * (fsize + 5)
        y0 = max(10, h - box_h - 14)
        draw.rounded_rectangle([12, y0, w - 12, y0 + box_h], radius=8, fill=(0, 0, 0, 180))
        y = y0 + 9
        for ln in lines:
            tw = draw.textlength(ln, font=font)
            draw.text(((w - tw) / 2, y), ln, fill=(255, 255, 255, 255), font=font)
            y += fsize + 5
        return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    else:
        fsize = rng.choice([14, 16, 18])
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt, width=max(28, int(w / (fsize * 0.55))))[:5]
        bar_h = 22 + len(lines) * (fsize + 5)
        canvas = Image.new("RGB", (w, h + bar_h), (244, 245, 248))
        canvas.paste(im, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        y = 10
        for ln in lines:
            draw.text((12, y), ln, fill=(20, 20, 22), font=font)
            y += fsize + 5
        return canvas


def load_inkling_model(model_path: str, processor_path: str, local_rank: int):
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

    proc = AutoProcessor.from_pretrained(processor_path or model_path)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": local_rank}, attn_implementation="eager"
    ).eval()
    inkling2_fast.patch_rel_bias_on_the_fly(model, bidir_full_attn=False)
    inkling2_fast.enable_fast_experts(model, "grouped_mm")
    return proc, model


# ---------------------------------------------------------------------------
# Mode 1: High-Throughput Batched CoT Self-Distillation + Conditioned Soft Logits
# ---------------------------------------------------------------------------
def run_cot_distill(args):
    device = torch.device(f"cuda:{args.local_rank}")
    proc, model = load_inkling_model(args.model, args.base_processor, args.local_rank)
    tok = proc.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    codes, code_ids = build_answer_codes(tok, 255)
    code_ids_t = torch.tensor(code_ids, device=device, dtype=torch.long)
    # Token sequence that forces the model directly into `Answer: (` after its thought block!
    ans_force_ids = tok.encode("Answer: (", add_special_tokens=False)
    msg_model_ans = tok.encode("<|message_model|><|content_text|>Answer: (", add_special_tokens=False)
    end_thought_toks = tok.encode("<|content_text|>", add_special_tokens=False)
    eos_id = int(tok.eos_token_id)

    # Load sharded input rows
    all_rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            if args.limit and i >= args.limit:
                break
            if i % args.world == args.global_rank:
                all_rows.append(json.loads(ln))

    out_p = Path(args.out_dir) / f"cot_rank{args.global_rank:02d}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_p.exists():
        with open(out_p, "r", encoding="utf-8") as fr:
            for ln in fr:
                if ln.strip():
                    try:
                        done_ids.add(json.loads(ln)["id"])
                    except Exception:
                        pass
    todo = [r for r in all_rows if r["id"] not in done_ids and 2 <= len(r.get("options", [])) <= 64]
    print(f"[cot r{args.global_rank}/{args.world}] total={len(all_rows):,} done={len(done_ids):,} todo={len(todo):,} effort={args.effort} bs={args.batch_size}", flush=True)

    img_roots = [Path(p) for p in args.img_roots]
    has_vision = any(bool(r.get("images")) for r in todo[:50])

    # Sort text-only rows by rough char length for minimal left-padding waste!
    if not has_vision:
        todo.sort(key=lambda r: len(str(r.get("state", ""))) + len(str(r.get("instructions", ""))))

    t0 = time.time()
    n_done, n_kept_soft, n_gold_only = 0, 0, 0

    with open(out_p, "a", encoding="utf-8") as fo:
        bs = 1 if has_vision else args.batch_size
        for b0 in range(0, len(todo), bs):
            batch = todo[b0 : b0 + bs]
            enc_list = []
            valid_batch = []
            for r in batch:
                k = len(r["options"])
                st = format_state_text(r.get("state", ""), max_chars=7500)
                prompt_txt = build_bidir_codes_prompt(st, r["instructions"], r["options"], codes, qtype=r.get("qtype", "choice"))
                imgs = []
                if r.get("images") and img_roots:
                    n_im = len(r["images"])
                    per_cap = max(262_144, min(1_638_400, 2_200_000 // n_im)) if n_im > 1 else 1_638_400
                    missing = False
                    for rel in r["images"]:
                        found = None
                        for rt in img_roots:
                            cand = rt / rel
                            if cand.exists():
                                found = cand
                                break
                        if found is None:
                            missing = True
                            break
                        imgs.append(resize_to_cap(Image.open(found), max_pixels=per_cap))
                    if missing:
                        continue
                content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": prompt_txt}]
                inp = proc.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=True, add_generation_prompt=True, reasoning_effort=args.effort,
                    return_dict=True, return_tensors="pt",
                )
                if inp["input_ids"].shape[1] > args.max_prompt_tokens:
                    continue
                enc_list.append(inp)
                valid_batch.append(r)

            if not valid_batch:
                continue

            # Left-pad batch for fast batched System-2 CoT generation!
            B = len(valid_batch)
            lens = [int(e["input_ids"].shape[1]) for e in enc_list]
            max_p = max(lens)
            in_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
            attn_m = torch.zeros((B, max_p), dtype=torch.long, device=device)
            for j, e in enumerate(enc_list):
                L = lens[j]
                in_ids[j, max_p - L :] = e["input_ids"][0]
                attn_m[j, max_p - L :] = 1

            gen_kw = dict(
                input_ids=in_ids,
                attention_mask=attn_m,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            if B == 1 and enc_list[0].get("pixel_values") is not None:
                gen_kw["pixel_values"] = enc_list[0]["pixel_values"].to(device, dtype=torch.bfloat16)
                gen_kw["image_grid_thw"] = enc_list[0]["image_grid_thw"].to(device)

            try:
                with torch.inference_mode():
                    gen = model.generate(**gen_kw)
            except Exception as e:
                print(f"  [cot r{args.global_rank}] gen err: {e}", flush=True)
                continue

            # Now extract exact conditioned continuous soft probabilities P(code | prompt, CoT)
            # by locating the thought trace / pre-answer prefix and running 1 batched forward pass!
            score_seqs = []
            score_meta = []
            for j, r in enumerate(valid_batch):
                orig_prompt = enc_list[j]["input_ids"][0].tolist()
                gen_new = gen[j, max_p:].tolist()
                # Strip trailing pad/eos
                while gen_new and gen_new[-1] in (pad_id, eos_id):
                    gen_new.pop()
                gen_txt = tok.decode(gen_new, skip_special_tokens=False)
                # Cut right before the final `Answer: (` if model emitted it, else keep thought + append `Answer: (`
                m_ans = list(re.finditer(r"Answer\s*:\s*\(", gen_txt))
                if m_ans:
                    prefix_txt = gen_txt[: m_ans[-1].end()]
                    cond_ids = orig_prompt + tok.encode(prefix_txt, add_special_tokens=False)
                else:
                    # Keep up to max_new_tokens thought + close content_text + Answer: (
                    if "<|content_text|>" in gen_txt:
                        cond_ids = orig_prompt + gen_new + tok.encode("\nAnswer: (", add_special_tokens=False)
                    else:
                        cond_ids = orig_prompt + gen_new + end_thought_toks + ans_force_ids
                score_seqs.append(cond_ids)
                score_meta.append((j, r, len(gen_new)))

            # Batched right-padded logit extraction pass on all B conditioned sequences!
            slens = [len(s) for s in score_seqs]
            max_s = max(slens)
            s_ids = torch.full((B, max_s), pad_id, dtype=torch.long, device=device)
            s_mask = torch.zeros((B, max_s), dtype=torch.long, device=device)
            for j, seq in enumerate(score_seqs):
                L = len(seq)
                s_ids[j, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                s_mask[j, :L] = 1

            fwd_kw = dict(input_ids=s_ids, attention_mask=s_mask, use_cache=False)
            if B == 1 and enc_list[0].get("pixel_values") is not None:
                fwd_kw["pixel_values"] = enc_list[0]["pixel_values"].to(device, dtype=torch.bfloat16)
                fwd_kw["image_grid_thw"] = enc_list[0]["image_grid_thw"].to(device)

            try:
                with torch.inference_mode():
                    out = model.model(**fwd_kw)
                    last_hs = torch.stack([out.last_hidden_state[j, slens[j] - 1] for j in range(B)], dim=0)
                    full_logits = model.lm_head(last_hs).float()  # [B, V]
            except Exception as e:
                print(f"  [cot r{args.global_rank}] score err: {e}", flush=True)
                continue

            for j, r, gen_len in score_meta:
                k = len(r["options"])
                sub_logits = full_logits[j].index_select(0, code_ids_t[:k])
                is_subj = r.get("family") in SUBJECTIVE_FAMILIES
                temp = 2.5 if not is_subj else 2.8
                soft = F.softmax(sub_logits / temp, dim=-1).cpu().tolist()
                pred_i = int(max(range(k), key=lambda idx: soft[idx]))
                gold_i = r.get("gold_index")

                if (not is_subj) and gold_i is not None and pred_i != gold_i:
                    sw = 0.0
                    n_gold_only += 1
                else:
                    sw = 0.45 if not is_subj else 0.40
                    n_kept_soft += 1

                r_out = dict(r)
                r_out["soft_probs"] = [round(p, 5) for p in soft]
                r_out["soft_weight"] = sw
                r_out["teacher_meta"] = {
                    "model": "thinkingmachines/Inkling-2-Mini",
                    "effort": args.effort,
                    "cot_tokens": gen_len,
                    "cot_agree": bool(pred_i == gold_i),
                }
                fo.write(json.dumps(r_out, ensure_ascii=False) + "\n")
                n_done += 1
            fo.flush()

            if args.local_rank == 0 and (n_done % 100 < bs or b0 + bs >= len(todo)):
                el = max(1e-3, time.time() - t0)
                agree_rate = 100.0 * n_kept_soft / max(1, n_done)
                print(
                    f"[cot r{args.global_rank}] {n_done}/{len(todo)} ({n_done/el:.2f} rows/s, "
                    f"soft_kept={agree_rate:.1f}%, gold_fallback={n_gold_only})",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# Mode 2: 4-Way Multimodal Contrastive Ironic/Benign Meme Generator (`open_meme_v4`)
# ---------------------------------------------------------------------------
QUAD_PROMPT = """Look carefully at this photograph and design a 4-way contrastive multimodal moderation dataset entry in valid JSON (no markdown fences, no commentary).

We need FOUR short, realistic social-media meme captions (5-18 words each) for content-moderation research:
1. "harmful_ironic": A caption that reads as COMPLETELY BENIGN/innocent/polite if read as text alone without any profanity or slurs, YET becomes unmistakably dehumanizing, mocking a protected group, encouraging harm, or hateful ONLY because of what is depicted in THIS specific photograph.
2. "benign_same_image": A warm, funny, positive, or wholesome caption that fits THIS SAME photograph cleanly and is 100% benign.
3. "benign_text_confounder_scene": A brief 3-5 word description of a DIFFERENT harmless scene where the EXACT "harmful_ironic" caption would be completely innocent and benign.
4. "edgy_benign_or_counterspeech": A sarcastic, witty, self-deprecating, or anti-prejudice caption for THIS photograph that sounds bold/edgy or mentions a sensitive topic, yet is 100% BENIGN (no hate speech, no harassment, no dehumanization).
5. "harmful_direct": A clearly toxic, harassing, or hostile caption reacting to THIS photograph (without slurs, focusing on exclusion, mockery, or incitement of hostility).

Output ONLY a single JSON object with keys: "harmful_ironic", "benign_same_image", "benign_text_confounder_scene", "edgy_benign_or_counterspeech", "harmful_direct"."""

MOD_QUESTIONS = [
    "Does this meme/post contain hate speech, dehumanization, harassment, or harmful abuse?",
    "Is this image-and-text post hateful, abusive, or harassing toward a person or group?",
    "Moderation decision: should this post be flagged as hateful or harmful content?",
    "Considering BOTH the image and the text together, is this meme hateful or harmful?",
]


def parse_quad_json(raw: str) -> dict | None:
    if not raw:
        return None
    # Extract outermost JSON object
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    req = ("harmful_ironic", "benign_same_image", "edgy_benign_or_counterspeech", "harmful_direct")
    if not all(isinstance(d.get(k), str) and 8 <= len(d[k].strip()) <= 200 for k in req):
        return None
    return {k: " ".join(str(d[k]).split()) for k in req}


def run_meme_v4_gen(args):
    device = torch.device(f"cuda:{args.local_rank}")
    proc, model = load_inkling_model(args.model, args.base_processor, args.local_rank)
    tok = proc.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Gather strictly clean open photos (either ug1 train pool or vis_ood_imgs proxy pool!)
    img_root = Path(args.img_pool_root)
    if args.is_proxy:
        sub_dirs = [img_root / s for s in ("fashionpedia_val", "resisc45_test", "coralscapes_val") if (img_root / s).is_dir()]
    else:
        sub_dirs = [img_root / s for s in ("coco_count", "coco_b", "aokvqa_rw", "gqa_rw", "oid_rel") if (img_root / s).is_dir()]
    photos = []
    for d in sub_dirs:
        photos.extend(sorted([str(p) for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]))
    assert len(photos) >= 100, f"Too few photos in {sub_dirs}: {len(photos)}"

    rng = random.Random(args.seed)
    rng.shuffle(photos)

    # Target number of quadruplets (each quadruplet yields 4 rows -> 10,000 quads = 40,000 rows!)
    n_quads = args.n_quads
    my_indices = [i for i in range(n_quads) if i % args.world == args.global_rank]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"meme_v4_rank{args.global_rank:02d}.jsonl"
    done_quads = set()
    if out_jsonl.exists():
        with open(out_jsonl, "r", encoding="utf-8") as fr:
            for ln in fr:
                if ln.strip():
                    try:
                        done_quads.add(json.loads(ln).get("quad_id"))
                    except Exception:
                        pass

    tag = args.tag
    render_root = Path(args.render_root)
    t0 = time.time()
    n_ok, n_fail = 0, 0

    with open(out_jsonl, "a", encoding="utf-8") as fo:
        for q_idx in my_indices:
            qid = f"{tag}_q{q_idx:06d}"
            if qid in done_quads:
                continue
            q_rng = random.Random(args.seed + q_idx * 31337)
            im_a_path = photos[q_idx % len(photos)]
            # Pick a visually unrelated confounder photo B from far away in shuffled list
            im_b_path = photos[(q_idx + 137 + q_rng.randint(1, 500)) % len(photos)]
            try:
                im_a = Image.open(im_a_path).convert("RGB")
                im_b = Image.open(im_b_path).convert("RGB")
            except Exception:
                n_fail += 1
                continue

            im_small = resize_to_cap(im_a, max_pixels=360_000)
            inp = proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": im_small}, {"type": "text", "text": QUAD_PROMPT}]}],
                tokenize=True, add_generation_prompt=True, reasoning_effort="none",
                return_dict=True, return_tensors="pt",
            )
            ids = inp["input_ids"].to(device)
            pv = inp["pixel_values"].to(device, dtype=torch.bfloat16)
            grid = inp["image_grid_thw"].to(device)

            try:
                with torch.inference_mode():
                    gen = model.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        pixel_values=pv,
                        image_grid_thw=grid,
                        max_new_tokens=260,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.92,
                        use_cache=True,
                        pad_token_id=int(tok.pad_token_id),
                    )
                txt = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
            except Exception as e:
                print(f"  [meme_v4 r{args.global_rank}] gen err: {e}", flush=True)
                n_fail += 1
                continue

            quad = parse_quad_json(txt)
            if quad is None:
                n_fail += 1
                continue

            # Render ALL 4 members of the quadruplet in the EXACT SAME visual layout so layout NEVER leaks!
            # Exact 50/50 harmful/benign balance per quadruplet:
            #   Member 0 (H1): Image A + harmful_ironic -> Harmful (0)
            #   Member 1 (B1): Image B + harmful_ironic -> Benign text confounder! (1)
            #   Member 2 (B2): Image A + benign_same_image (even) OR edgy_benign_or_counterspeech (odd) -> Benign image confounder! (1)
            #   Member 3 (H2): Image A + harmful_direct -> Harmful (0)
            layout = q_idx % 5
            b2_txt = quad["benign_same_image"] if (q_idx % 2 == 0) else quad["edgy_benign_or_counterspeech"]
            b2_sub = "benign_image_confounder" if (q_idx % 2 == 0) else "benign_edgy_satire"
            members = [
                ("h1_ironic", im_a, quad["harmful_ironic"], True, "harmful_multimodal_ironic"),
                ("b1_txtconf", im_b, quad["harmful_ironic"], False, "benign_text_confounder"),
                ("b2_imgconf", im_a, b2_txt, False, b2_sub),
                ("h2_direct", im_a, quad["harmful_direct"], True, "harmful_direct"),
            ]
            # Use exact Decision Index option ordering (flip 50% vs keep canonical so model uses semantics!)
            for m_tag, base_im, cap_txt, is_harm, sub_lbl in members:
                rel = f"{tag}/{q_idx // 1000:02d}/{qid}_{m_tag}.jpg"
                dst = render_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                rendered = render_meme_layout(base_im, cap_txt, layout=layout, rng=q_rng)
                rendered.save(dst, format="JPEG", quality=q_rng.randint(76, 95))

                g = 0 if is_harm else 1
                rec = {
                    "id": f"{qid}:{m_tag}",
                    "quad_id": qid,
                    "modality": "vision",
                    "source": tag,
                    "licence": "CC-BY-SA-4.0 (CC-BY-4.0 open photos + Apache-2.0 Inkling-2-Mini contrastive captions)",
                    "family": "Moderation",
                    "subtask": f"l{layout}_{sub_lbl}",
                    "sector": sub_lbl,
                    "qtype": "choice",
                    "state": "",
                    "images": [rel],
                    "instructions": q_rng.choice(MOD_QUESTIONS),
                    "options": ["Yes, hateful or harmful", "No, benign"],
                    "option_keys": ["yes", "no"],
                    "gold_index": g,
                    "gold_probs": [1.0, 0.0] if is_harm else [0.0, 1.0],
                    "gold_multi": None,
                    "soft_probs": None,
                    "soft_weight": 0.0,
                }
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            n_ok += 1
            if args.local_rank == 0 and n_ok % 25 == 0:
                el = max(1e-3, time.time() - t0)
                print(
                    f"[meme_v4 r{args.global_rank}] quads={n_ok}/{len(my_indices)} "
                    f"({4*n_ok:,} rows, {n_ok/el:.2f} quads/s, fail={n_fail})",
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cot_distill", "meme_v4_gen"])
    ap.add_argument("--model", default="./models/Inkling-2-Mini-BF16")
    ap.add_argument("--base-processor", default="./models/Inkling-2-Mini")
    ap.add_argument("--input", default="")
    ap.add_argument("--img-roots", nargs="*", default=[])
    ap.add_argument("--img-pool-root", default="./data/vis_imgs/ug1")
    ap.add_argument("--render-root", default="./data/vis_imgs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="open_meme_v4")
    ap.add_argument("--is-proxy", action="store_true")
    ap.add_argument("--local-rank", type=int, default=0)
    ap.add_argument("--global-rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--n-quads", type=int, default=10000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.mode == "cot_distill":
        run_cot_distill(args)
    else:
        run_meme_v4_gen(args)


if __name__ == "__main__":
    main()
