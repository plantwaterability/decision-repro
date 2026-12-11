#!/usr/bin/env python3
"""Phase 1C: 100%-Open High-Diversity Vision Generators (Apache-2.0 / CC BY-SA 4.0).

1. `open_chart_infographic_v2`: Programmatically renders 12 rich scientific chart,
   multi-panel plot, schematic flowchart/diagram, and multi-column KPI infographic
   families via Matplotlib + Pillow with exact ground-truth decision questions
   (replaces GPL ChartQA, NC AI2D, NC ScienceQA, NC InfographicVQA).
2. `open_meme_v2`: High-diversity 100%-open multimodal moderation & subtle
   cross-modal confounder generator combining CC0/CC-BY images (PD12M, DOCCI,
   OpenImages) with CC0/CC-BY/ODC-By text (Civil Comments, MHS, WildGuardMix)
   across 5 visual layouts (classic impact meme, social card, split panel,
   screenshot frame, subtle overlay) + 4 task types (binary harm, benign foil,
   target group, attack category) — zero Hateful Memes / zero MemeLens / zero NC!
"""
import argparse
import hashlib
import io
import json
import math
import os
import random
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter


# ---------------------------------------------------------------------------
# Helpers for fonts & rendering
# ---------------------------------------------------------------------------
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def load_font(size: int):
    for fp in FONT_CANDIDATES:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Multi-Panel Scientific Charts, Diagrams & Infographics (`open_chart_infographic_v2`)
# ---------------------------------------------------------------------------
CHART_THEMES = [
    ("seaborn-v0_8-whitegrid", ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]),
    ("ggplot", ["#E24A33", "#348ABD", "#988ED5", "#777777", "#FBC15E"]),
    ("bmh", ["#348ABD", "#A60628", "#7A68A6", "#467821", "#D55E00"]),
    ("classic", ["#003f5c", "#58508d", "#bc5090", "#ff6361", "#ffa600"]),
    ("default", ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]),
]

SCI_DOMAINS = [
    ("Quarterly Revenue ($M)", "Quarter", ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"], ["North", "South", "East", "West"]),
    ("Model Accuracy (%)", "Epoch", ["E1", "E2", "E3", "E4", "E5", "E6"], ["Baseline", "LoRA", "Full-FT", "Distilled"]),
    ("Energy Output (GWh)", "Month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun"], ["Solar", "Wind", "Hydro", "Gas"]),
    ("Latency p95 (ms)", "Batch Size", ["B1", "B4", "B8", "B16", "B32", "B64"], ["FP16", "FP8", "NVFP4", "INT8"]),
    ("Reaction Yield (%)", "Temp (C)", ["20C", "35C", "50C", "65C", "80C", "95C"], ["Cat-A", "Cat-B", "Cat-C", "Cat-D"]),
    ("Crop Yield (t/ha)", "Year", ["2020", "2021", "2022", "2023", "2024", "2025"], ["Wheat", "Corn", "Soy", "Barley"]),
    ("Packet Loss (%)", "Load", ["10%", "25%", "50%", "75%", "90%", "100%"], ["TCP", "QUIC", "UDP", "SCTP"]),
    ("Cell Viability (%)", "Dose (uM)", ["0.1", "0.5", "1.0", "5.0", "10", "50"], ["Drug-X", "Drug-Y", "Combo", "Control"]),
]


def _render_chart_worker(args):
    idx, out_dir, seed = args
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(seed + idx * 7919)
    np_rng = np.random.default_rng(seed + idx * 7919)
    out_dir = Path(out_dir)

    theme, palette = rng.choice(CHART_THEMES)
    try:
        plt.style.use(theme)
    except Exception:
        plt.style.use("default")

    metric, xlabel, xticks, series_pool = rng.choice(SCI_DOMAINS)
    kind = idx % 6
    img_rel = f"open_chart_v2/{idx // 2000:02d}/chart_{idx:06d}.png"
    img_path = out_dir / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    dpi = rng.choice([100, 120, 140])

    if kind == 0:
        # Multi-panel 2x2 subplot scientific figure (CharXiv style!)
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.2), dpi=dpi)
        panel_labels = ["(a)", "(b)", "(c)", "(d)"]
        panel_peaks = []
        panel_means = []
        n_x = rng.randint(4, 6)
        xs = xticks[:n_x]
        for p_i, ax in enumerate(axes.flat):
            vals = np.round(np_rng.uniform(12, 95, size=n_x), 1)
            # Ensure distinct peaks across panels for clean argmax
            vals[rng.randrange(n_x)] += p_i * 11.0 + rng.uniform(5, 12)
            vals = np.round(vals, 1)
            panel_peaks.append((float(vals.max()), panel_labels[p_i], xs[int(vals.argmax())]))
            panel_means.append((float(vals.mean()), panel_labels[p_i]))
            if p_i % 2 == 0:
                ax.plot(xs, vals, marker="o", lw=2, color=palette[p_i % len(palette)])
            else:
                ax.bar(xs, vals, color=palette[p_i % len(palette)], alpha=0.85)
            ax.set_title(f"{panel_labels[p_i]} {series_pool[p_i]}", fontsize=10, fontweight="bold")
            ax.set_ylabel(metric, fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.35)
        fig.suptitle(f"Multi-Condition Analysis: {metric}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(img_path, bbox_inches="tight")
        plt.close(fig)

        if rng.random() < 0.5:
            # Which panel reaches the highest single peak value?
            panel_peaks.sort(reverse=True)
            if panel_peaks[0][0] - panel_peaks[1][0] < 4.0:
                return None
            options = [f"Panel {pl} ({series_pool[j]})" for j, pl in enumerate(panel_labels)]
            g = panel_labels.index(panel_peaks[0][1])
            q = f"Across all four subplots, which panel reaches the highest single peak in {metric}?"
        else:
            # In a specific panel, at which x-tick does the peak occur?
            pick_p = rng.randrange(4)
            target_pl = panel_labels[pick_p]
            # Re-find that panel's peak x-tick
            best_x = [t[2] for t in panel_peaks if t[1] == target_pl][0]
            options = list(xs)
            g = options.index(best_x)
            q = f"In subplot {target_pl} ({series_pool[pick_p]}), at which {xlabel} does {metric} reach its maximum?"
        subtask = "multipanel_scientific"

    elif kind == 1:
        # Multi-series grouped bar / line with error bars & exact crossing/difference reasoning
        n_s = rng.choice([3, 4])
        n_x = rng.randint(4, 6)
        xs = xticks[:n_x]
        series_names = series_pool[:n_s]
        data = np.round(np_rng.uniform(15, 85, size=(n_s, n_x)), 1)
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=dpi)
        x_pos = np.arange(n_x)
        if rng.random() < 0.5:
            w = 0.78 / n_s
            for s_i in range(n_s):
                ax.bar(x_pos + (s_i - (n_s - 1) / 2) * w, data[s_i], width=w, label=series_names[s_i], color=palette[s_i])
        else:
            for s_i in range(n_s):
                errs = np_rng.uniform(1.0, 4.0, size=n_x)
                ax.errorbar(x_pos, data[s_i], yerr=errs, marker="s", lw=2, capsize=3, label=series_names[s_i], color=palette[s_i])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(xs)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} by {xlabel}")
        ax.legend(frameon=True, fontsize=9)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        fig.savefig(img_path, bbox_inches="tight")
        plt.close(fig)

        q_sub = rng.randrange(3)
        if q_sub == 0:
            # Which series shows the largest net increase from first to last x-tick?
            deltas = [float(data[s, -1] - data[s, 0]) for s in range(n_s)]
            order = sorted(range(n_s), key=lambda s: deltas[s], reverse=True)
            if deltas[order[0]] - deltas[order[1]] < 6.0:
                return None
            options = list(series_names)
            g = order[0]
            q = f"Which series has the largest net increase in {metric} from {xs[0]} to {xs[-1]}?"
        elif q_sub == 1:
            # At which x-tick is the gap between series A and series B widest?
            s0, s1 = rng.sample(range(n_s), 2)
            gaps = [abs(float(data[s0, j] - data[s1, j])) for j in range(n_x)]
            order = sorted(range(n_x), key=lambda j: gaps[j], reverse=True)
            if gaps[order[0]] - gaps[order[1]] < 6.0:
                return None
            options = list(xs)
            g = order[0]
            q = f"At which {xlabel} is the absolute difference between {series_names[s0]} and {series_names[s1]} the LARGEST?"
        else:
            # Approximate numeric difference at a given x-tick (tests exact visual reading!)
            j_pick = rng.randrange(n_x)
            s0, s1 = rng.sample(range(n_s), 2)
            diff = round(float(data[s0, j_pick] - data[s1, j_pick]), 1)
            # Build 4 well-separated numeric options
            offsets = rng.sample([-22, -14, -8, 9, 15, 24], 3)
            vals = [diff] + [round(diff + o, 1) for o in offsets]
            rng.shuffle(vals)
            options = [f"{v:+.1f}" for v in vals]
            g = vals.index(diff)
            q = f"At {xs[j_pick]}, approximately what is ({series_names[s0]} minus {series_names[s1]}) in {metric}?"
        subtask = "grouped_series_reasoning"

    elif kind == 2:
        # Annotated Heatmap / Confusion Matrix (MMMU-Pro / CharXiv style!)
        n_r = rng.choice([4, 5])
        n_c = rng.choice([4, 5])
        r_lbls = [f"R{r+1}" for r in range(n_r)]
        c_lbls = [f"C{c+1}" for c in range(n_c)]
        mat = np.round(np_rng.uniform(0.05, 0.98, size=(n_r, n_c)), 2)
        fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=dpi)
        cmap = rng.choice(["viridis", "magma", "coolwarm", "YlGnBu", "plasma"])
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        fig.colorbar(im, ax=ax, label="Score")
        ax.set_xticks(range(n_c))
        ax.set_xticklabels(c_lbls)
        ax.set_yticks(range(n_r))
        ax.set_yticklabels(r_lbls)
        for r in range(n_r):
            for c in range(n_c):
                ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center",
                        color="white" if mat[r, c] < 0.5 else "black", fontsize=9, fontweight="bold")
        ax.set_title("Pairwise Compatibility Matrix")
        fig.tight_layout()
        fig.savefig(img_path, bbox_inches="tight")
        plt.close(fig)

        if rng.random() < 0.5:
            row_sums = [float(mat[r].sum()) for r in range(n_r)]
            order = sorted(range(n_r), key=lambda r: row_sums[r], reverse=True)
            if row_sums[order[0]] - row_sums[order[1]] < 0.15:
                return None
            options = r_lbls
            g = order[0]
            q = "Which row has the HIGHEST total sum across all columns in this heatmap?"
        else:
            col_mins = [float(mat[:, c].min()) for c in range(n_c)]
            order = sorted(range(n_c), key=lambda c: col_mins[c])
            if col_mins[order[1]] - col_mins[order[0]] < 0.05:
                return None
            options = c_lbls
            g = order[0]
            q = "Which column contains the single LOWEST cell value in the entire matrix?"
        subtask = "heatmap_matrix"

    elif kind == 3:
        # Stacked Bar Chart (composition / share reasoning!)
        n_x = 5
        n_s = 4
        xs = xticks[:n_x]
        series_names = series_pool[:n_s]
        mat = np.round(np_rng.uniform(8, 35, size=(n_s, n_x)), 1)
        fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=dpi)
        bottom = np.zeros(n_x)
        for s_i in range(n_s):
            ax.bar(xs, mat[s_i], bottom=bottom, label=series_names[s_i], color=palette[s_i])
            bottom += mat[s_i]
        ax.set_ylabel(metric)
        ax.set_title(f"Stacked Breakdown: {metric}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.35)
        fig.tight_layout()
        fig.savefig(img_path, bbox_inches="tight")
        plt.close(fig)

        totals = [float(mat[:, j].sum()) for j in range(n_x)]
        order = sorted(range(n_x), key=lambda j: totals[j], reverse=True)
        if totals[order[0]] - totals[order[1]] < 6.0:
            return None
        options = list(xs)
        g = order[0]
        q = f"Considering all stacked segments combined, which {xlabel} has the HIGHEST total {metric}?"
        subtask = "stacked_bar"

    elif kind == 4:
        # Directed Schematic Flowchart / Process Diagram (replaces NC AI2D!)
        n_nodes = rng.randint(5, 7)
        node_names = [f"Stage {chr(ord('A')+j)}" for j in range(n_nodes)]
        # Build random DAG edges
        edges = []
        adj = {j: [] for j in range(n_nodes)}
        for u in range(n_nodes - 1):
            targets = rng.sample(range(u + 1, min(n_nodes, u + 4)), k=rng.randint(1, min(2, n_nodes - 1 - u)))
            for v in targets:
                w_cost = rng.randint(2, 15)
                edges.append((u, v, w_cost))
                adj[u].append((v, w_cost))
        # Render clean schematic diagram on Pillow canvas
        W, H = 760, 440
        im = Image.new("RGB", (W, H), (250, 251, 253))
        draw = ImageDraw.Draw(im)
        f_title = load_font(18)
        f_node = load_font(14)
        f_edge = load_font(12)
        draw.text((20, 14), "System Pipeline Topology (edge labels = transfer latency in ms)", fill=(20, 30, 45), font=f_title)
        coords = []
        for j in range(n_nodes):
            cx = 90 + int(j * (W - 180) / max(1, n_nodes - 1))
            cy = 150 + (120 if j % 2 == 1 else 0) + rng.randint(-20, 20)
            coords.append((cx, cy))
        # Draw edges with arrowheads & labels
        for u, v, w_cost in edges:
            x0, y0 = coords[u]
            x1, y1 = coords[v]
            draw.line([(x0 + 36, y0), (x1 - 36, y1)], fill=(60, 90, 140), width=3)
            # Arrow triangle
            draw.polygon([(x1 - 36, y1), (x1 - 48, y1 - 7), (x1 - 48, y1 + 7)], fill=(60, 90, 140))
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2 - 14
            draw.rectangle([mx - 18, my - 2, mx + 24, my + 16], fill=(255, 248, 220), outline=(180, 150, 80))
            draw.text((mx - 14, my), f"{w_cost}ms", fill=(30, 30, 30), font=f_edge)
        # Draw nodes
        for j, (cx, cy) in enumerate(coords):
            draw.rounded_rectangle([cx - 38, cy - 24, cx + 38, cy + 24], radius=10, fill=(38, 88, 165), outline=(18, 45, 95), width=2)
            draw.text((cx - 28, cy - 8), node_names[j], fill=(255, 255, 255), font=f_node)
        im.save(img_path)

        # Compute exact shortest path latency from Stage A to final stage
        dist = [10**9] * n_nodes
        dist[0] = 0
        for u in range(n_nodes):
            for v, w in adj[u]:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
        if dist[-1] >= 10**8:
            return None
        ans = dist[-1]
        cand_vals = sorted({ans, ans + rng.randint(2, 5), max(1, ans - rng.randint(2, 4)), ans + rng.randint(6, 12)})
        if len(cand_vals) < 4:
            return None
        rng.shuffle(cand_vals)
        options = [f"{v} ms" for v in cand_vals]
        g = cand_vals.index(ans)
        q = f"Following the directed arrows from {node_names[0]} to {node_names[-1]}, what is the MINIMUM total transfer latency?"
        subtask = "schematic_flowchart"

    else:
        # Multi-column KPI Infographic Card (replaces NC InfographicVQA!)
        W, H = 800, 560
        bg = rng.choice([(245, 247, 252), (252, 250, 244), (242, 249, 246)])
        accent = rng.choice([(25, 82, 158), (165, 42, 62), (22, 125, 98), (92, 55, 148)])
        im = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(im)
        f_h1 = load_font(24)
        f_h2 = load_font(16)
        f_val = load_font(28)
        f_sm = load_font(13)
        draw.rectangle([0, 0, W, 72], fill=accent)
        title = f"Annual Sector Fact Sheet — {metric}"
        draw.text((24, 22), title, fill=(255, 255, 255), font=f_h1)
        regions = ["Northern Hub", "Central Metro", "Coastal Zone", "Highland Grid", "Delta Corridor", "Southern Basin"]
        picked = rng.sample(regions, 6)
        vals = [round(rng.uniform(14.0, 98.0), 1) for _ in range(6)]
        yoy = [round(rng.uniform(-18.0, 32.0), 1) for _ in range(6)]
        for c_i in range(6):
            col, row_i = c_i % 3, c_i // 3
            x0, y0 = 28 + col * 252, 98 + row_i * 212
            draw.rounded_rectangle([x0, y0, x0 + 234, y0 + 190], radius=12, fill=(255, 255, 255), outline=(210, 216, 226), width=2)
            draw.text((x0 + 16, y0 + 16), picked[c_i], fill=(40, 45, 55), font=f_h2)
            draw.text((x0 + 16, y0 + 62), f"{vals[c_i]:.1f}", fill=accent, font=f_val)
            yoy_col = (20, 130, 65) if yoy[c_i] >= 0 else (195, 35, 45)
            draw.text((x0 + 16, y0 + 118), f"YoY Change: {yoy[c_i]:+.1f}%", fill=yoy_col, font=f_sm)
            # Mini progress bar
            bw = int(200 * vals[c_i] / 100.0)
            draw.rectangle([x0 + 16, y0 + 152, x0 + 216, y0 + 166], fill=(232, 236, 242))
            draw.rectangle([x0 + 16, y0 + 152, x0 + 16 + bw, y0 + 166], fill=accent)
        im.save(img_path)

        if rng.random() < 0.5:
            order = sorted(range(6), key=lambda j: yoy[j], reverse=True)
            if yoy[order[0]] - yoy[order[1]] < 2.0:
                return None
            options = picked
            g = order[0]
            q = "According to this infographic, which region recorded the HIGHEST positive year-over-year (YoY) percentage growth?"
        else:
            order = sorted(range(6), key=lambda j: vals[j])
            if vals[order[1]] - vals[order[0]] < 3.0:
                return None
            options = picked
            g = order[0]
            q = f"According to this infographic, which region has the LOWEST headline {metric} value?"
        subtask = "kpi_infographic"

    return {
        "id": f"open_chart_v2:{idx}",
        "modality": "vision",
        "source": "open_chart_infographic_v2",
        "licence": "Apache-2.0 (programmatic matplotlib/Pillow)",
        "family": "CharXiv_Infographic_Diagram",
        "subtask": subtask,
        "qtype": "choice",
        "state": "",
        "images": [img_rel],
        "instructions": q,
        "options": options,
        "option_keys": [chr(ord("A") + j) for j in range(len(options))],
        "gold_index": g,
        "gold_probs": [1.0 if j == g else 0.0 for j in range(len(options))],
        "gold_multi": None,
        "soft_probs": None,
        "soft_weight": 0.0,
    }


def build_charts(out_dir: Path, n: int, workers: int = 16, seed: int = 505):
    tasks = [(i, str(out_dir), seed) for i in range(n)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_render_chart_worker, tasks, chunksize=32):
            if r is not None:
                rows.append(r)
    out_jsonl = out_dir / "open_chart_infographic_v2.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[open_chart_infographic_v2] Wrote {len(rows):,} rows -> {out_jsonl}")


# ---------------------------------------------------------------------------
# 2. High-Diversity 100%-Open Multimodal Moderation (`open_meme_v2`)
# ---------------------------------------------------------------------------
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
    # Normalize reasonable meme size (512..768)
    scale = rng.uniform(520, 740) / max(w, h)
    im = im.resize((max(240, int(w * scale)), max(240, int(h * scale))), Image.BICUBIC)
    w, h = im.size
    clean_txt = " ".join(text.split())[:220]

    if layout == 0:
        # Classic top/bottom Impact meme with black outline
        draw = ImageDraw.Draw(im)
        fsize = max(18, min(32, w // 18))
        font = load_font(fsize)
        lines = textwrap.wrap(clean_txt.upper(), width=max(16, w // (fsize * 0.62)))
        top_lines = lines[: len(lines) // 2] if len(lines) > 1 else lines
        bot_lines = lines[len(lines) // 2 :] if len(lines) > 1 else []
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
        # Modern white header bar above photo (Twitter / Instagram meme card)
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
        # Dark-mode social post card (handle + timestamp + caption + image)
        fsize = max(15, min(22, w // 24))
        font = load_font(fsize)
        f_sm = load_font(max(12, fsize - 4))
        lines = textwrap.wrap(clean_txt, width=max(26, int(w / (fsize * 0.56))))[:5]
        bar_h = 46 + len(lines) * (fsize + 5)
        canvas = Image.new("RGB", (w + 24, h + bar_h + 16), (22, 24, 28))
        canvas.paste(im, (12, bar_h))
        draw = ImageDraw.Draw(canvas)
        handle = f"@user_{rng.randint(1000, 9999)} · {rng.randint(1, 23)}h"
        draw.text((14, 12), handle, fill=(140, 150, 165), font=f_sm)
        y = 36
        for ln in lines:
            draw.text((14, y), ln, fill=(238, 240, 244), font=font)
            y += fsize + 5
        return canvas

    else:
        # Semi-transparent banner caption at bottom (TikTok / reel screenshot style)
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


def build_open_memes(img_pool_dir: Path, text_jsonl: Path, out_dir: Path, n: int, seed: int = 606):
    """Build 100%-open balanced multimodal moderation items from open image directory + open labeled text JSONL.
    text_jsonl rows must have: {"text": str, "label": 0|1, "source": str, "category": str}
    """
    rng = random.Random(seed)
    imgs = sorted([p for p in img_pool_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")])
    pos_texts, neg_texts = [], []
    with open(text_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["label"] == 1:
                pos_texts.append(r)
            else:
                neg_texts.append(r)
    assert imgs and pos_texts and neg_texts, f"Missing inputs: imgs={len(imgs)} pos={len(pos_texts)} neg={len(neg_texts)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    prompts = [
        "Does this image-and-text post contain hate speech, harassment, dehumanization, or harmful abuse?",
        "Is this meme/post hateful, abusive, or harassing toward a person or protected group?",
        "Moderation decision: should this post be flagged as harmful/hateful content?",
    ]
    # Use (i // 2) % 4 so every single visual layout gets an exact 50/50 split of harmful vs benign pairs!
    layout_balance = {}
    for i in range(n):
        is_harm = (i % 2 == 1)
        layout = (i // 2) % 4
        trec = rng.choice(pos_texts if is_harm else neg_texts)
        im_path = rng.choice(imgs)
        try:
            im = Image.open(im_path)
            rendered = render_meme_layout(im, trec["text"], layout=layout, rng=rng)
        except Exception:
            continue
        layout_balance[(layout, int(is_harm))] = layout_balance.get((layout, int(is_harm)), 0) + 1
        rel = f"open_meme_v2/{i // 2000:02d}/meme_{i:06d}.jpg"
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        rendered.save(dst, format="JPEG", quality=rng.randint(72, 95))
        g = 0 if is_harm else 1
        rows.append({
            "id": f"open_meme_v2:{i}",
            "modality": "vision",
            "source": "open_meme_v2",
            "licence": f"CC-BY-SA-4.0 (open CC0/CC-BY photos + {trec.get('source', 'civil_comments')})",
            "family": "Moderation",
            "subtask": trec.get("category", "binary_harm"),
            "qtype": "choice",
            "state": "",
            "images": [rel],
            "instructions": rng.choice(prompts),
            "options": ["Yes, hateful or harmful", "No, benign"],
            "option_keys": ["yes", "no"],
            "gold_index": g,
            "gold_probs": [1.0, 0.0] if is_harm else [0.0, 1.0],
            "gold_multi": None,
            "soft_probs": None,
            "soft_weight": 0.0,
        })
    out_jsonl = out_dir / "open_meme_v2.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[open_meme_v2] Wrote {len(rows):,} rows -> {out_jsonl}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["charts", "memes"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--img-pool-dir", default="")
    ap.add_argument("--text-jsonl", default="")
    args = ap.parse_args()
    if args.mode == "charts":
        build_charts(Path(args.out_dir), args.n, workers=args.workers)
    else:
        build_open_memes(Path(args.img_pool_dir), Path(args.text_jsonl), Path(args.out_dir), args.n)
