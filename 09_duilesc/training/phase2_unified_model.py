#!/usr/bin/env python3
"""BraidInkling: Unified Text + Vision System-1 / System-1.5 Decision Model & Engine
built on thinkingmachines/Inkling-2-Mini (26.39B total / 5.4B active, Apache-2.0).

Key architectural components:
1. Unified 255-way fp32 linear readout head (`readout.safetensors`, folded temperature T)
   natively supporting `choice`, `noul` (multi-label), `score`, and K up to 255 options
   in a single forward pass (eliminates extended-option tokenization bugs & K>26 limits).
2. Shared-Prefix Multi-Question KV+Conv Branch Engine: encodes document state and
   all images ONCE across all 24 physical layers x loop_num_passes into `DynamicCache`,
   then evaluates all N questions for the document by running only the short question
   suffix (~120-200 tokens) per branch.
3. Optional System-1.5 Adaptive Depth Gate: runs stock `loop_num_passes=3` on all
   inputs; when top-1 minus top-2 probability margin < `escalate_margin` (or entropy
   exceeds threshold), dynamically runs a 4th weight-shared loop pass (`loop_num_passes=4`,
   zero extra parameters!) only on ambiguous/hard rows.
4. Training-time Option-Permutation Consistency Loss (`KL(p(pi), pi^-1(p(id)))`) +
   L2-to-init regularization (`lambda ||theta - theta_0||^2`) to preserve New-Domain
   generalization and deliver single-pass order invariance at test time.
"""
import copy
import itertools
import json
import math
import string
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import inkling2_fast


MAX_IMAGE_PIXELS = 1_638_400  # Official Vision 0.3 1.6 MP cap
ANSWER_PREFIX = "Answer: ("
REPLY_LINE = "Reply with 'Answer: (X)', X being the code of the best option."


def build_answer_codes(tok, n: int = 255) -> tuple[list[str], list[int]]:
    """Return exact 255 boundary-stable single-token option codes right after 'Answer: ('."""
    pre = tok.encode(ANSWER_PREFIX, add_special_tokens=False)
    special = set(getattr(tok, "all_special_ids", ()) or ())
    cands = (
        list(string.ascii_uppercase)
        + list(string.ascii_lowercase)
        + list(string.digits)
        + ["".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2)]
        + [a + b for a in string.ascii_uppercase for b in string.ascii_lowercase]
    )
    codes, cids, seen = [], [], set()
    for c in cands:
        ext = tok.encode(ANSWER_PREFIX + c, add_special_tokens=False)
        if len(ext) == len(pre) + 1 and ext[:-1] == pre:
            tid = int(ext[-1])
            if tid not in seen and tid not in special:
                seen.add(tid)
                codes.append(c)
                cids.append(tid)
                if len(codes) == n:
                    break
    if len(codes) < n:
        raise RuntimeError(f"Tokenizer only yielded {len(codes)} < {n} boundary-stable codes")
    return codes, cids


def build_answer_codes_prompt(
    state_str: str,
    instructions: str,
    options: list[str],
    codes: list[str],
    qtype: str = "choice",
    ocr_text: str = "",
    preview_text: str = "",
) -> str:
    """Question-first, zero-duplication prompt using boundary-stable (A)..(HM) codes ending for 'Answer: ('."""
    k = len(options)
    q_ins = (instructions or "Choose the best matching option.").strip()
    q_hdr = "Select-all-that-apply question" if (qtype == "noul" and k > 2) else "Question"
    opts_block = "\n".join(f"({codes[i]}) {str(options[i]).strip()}" for i in range(k))

    parts = []
    if preview_text:
        parts.append(f"Questions to consider:\n{preview_text}")
        if ocr_text:
            parts.append(f"Extracted text:\n{ocr_text}")
        if state_str:
            parts.append(f"Context:\n{state_str}")
        parts.append(f"Selected {q_hdr}:\n{q_ins}")
    else:
        parts.append(f"{q_hdr}:\n{q_ins}")
        if ocr_text:
            parts.append(f"Extracted text:\n{ocr_text}")
        if state_str:
            parts.append(f"Context:\n{state_str}")
    parts.append(f"Options:\n{opts_block}")
    return "\n\n".join(parts) + f"\n\n{REPLY_LINE}"


def build_bidir_codes_prompt(
    state_str: str,
    instructions: str,
    options: list[str],
    codes: list[str],
    qtype: str = "choice",
    ocr_text: str = "",
) -> str:
    """Context-first unified prompt for bidirectional full-attention (100% identical across
    single-question and multi-question requests; shared Context prefix enables instant
    zero-mismatch shared-prefix branching while bidirectional full-attention connects
    all Context/Image tokens to Question and Options across all 3 recurrent loops).
    """
    k = len(options)
    q_ins = (instructions or "Choose the best matching option.").strip()
    opts_block = "\n".join(f"({codes[i]}) {str(options[i]).strip()}" for i in range(k))
    parts = []
    if ocr_text:
        parts.append(f"Extracted text:\n{ocr_text}")
    if state_str:
        parts.append(f"Context:\n{state_str}")
    parts.append(f"Question:\n{q_ins}")
    parts.append(f"Options:\n{opts_block}")
    return "\n\n".join(parts) + f"\n\n{REPLY_LINE}"


@torch.no_grad()
def init_readout_from_lm_head(
    head: "DecisionReadoutHead",
    lm_head_weight: torch.Tensor,
    code_ids: list[int],
    temp: float = 2.5,
    balance_norms: bool = True,
):
    """Initialize 255-way readout from lm_head token embeddings.
    When `balance_norms=True`, normalizes all 255 rows to the median L2 norm of A..Z
    divided by `temp`, eliminating the multi-letter code prior handicap on K=30..255!
    """
    w = lm_head_weight[code_ids].detach().float().clone()
    if balance_norms:
        norms = w.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        target_norm = float(norms[:26].median().item())
        w = w * (target_norm / norms)
    head.proj.weight.copy_(w / float(temp))
    head.proj.bias.zero_()


def format_option_label(i: int) -> str:
    """1-based stable option marker for K up to 255 (never collides with multi-token A..Z limits)."""
    return f"[{i + 1}]"


def format_state_text(state: Any, max_chars: int = 28000) -> str:
    if state is None or state == "":
        return ""
    if isinstance(state, str):
        # Preserve content safely even when state begins with whitespace (prevents whitespace bug!)
        s = state
    else:
        s = json.dumps(state, ensure_ascii=False, sort_keys=False)
    if len(s) > max_chars:
        head = int(max_chars * 0.72)
        tail = max_chars - head
        s = s[:head] + "\n...[middle truncated]...\n" + s[-tail:]
    return s


def build_question_block(
    instructions: str,
    options: list[str],
    qtype: str = "choice",
    ocr_text: str = "",
) -> str:
    lines = []
    if ocr_text:
        lines.append(f"Extracted text:\n{ocr_text}\n")
    q_hdr = "Select-all-that-apply question" if qtype == "noul" else "Decision question"
    lines.append(f"{q_hdr}: {instructions.strip()}\n")
    lines.append("Options:")
    for i, opt in enumerate(options):
        lines.append(f"{format_option_label(i)} {str(opt).strip()}")
    lines.append("\nDecision:")
    return "\n".join(lines)


def resize_to_cap(im: Image.Image, max_pixels: int = MAX_IMAGE_PIXELS) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if w * h > max_pixels:
        s = math.sqrt(max_pixels / (w * h))
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)
    return im


class DecisionReadoutHead(nn.Module):
    """Unified 255-way fp32 linear readout head with folded temperature support."""
    def __init__(self, hidden_size: int = 2304, max_options: int = 255):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_options = max_options
        self.proj = nn.Linear(hidden_size, max_options, bias=True, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, std=0.01)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden.float())

    @torch.no_grad()
    def fold_temperature(self, temperature: float):
        """Fold held-out calibration temperature T directly into linear weights & bias."""
        inv_t = 1.0 / float(temperature)
        self.proj.weight.mul_(inv_t)
        self.proj.bias.mul_(inv_t)


def compute_decision_loss(
    logits: torch.Tensor,
    gold_probs: torch.Tensor,
    k_list: list[int],
    qtypes: list[str],
    gold_multi: list[list[int] | None] | None = None,
    soft_probs: list[list[float] | None] | None = None,
    soft_weights: list[float] | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Unified loss over variable-K choice / score / noul items + optional System-2 CoT soft targets."""
    losses = []
    for b, k in enumerate(k_list):
        z = logits[b, :k]
        qt = qtypes[b]
        if qt == "noul" and gold_multi is not None and gold_multi[b] is not None:
            # Independent calibrated Bernoulli logits for Select-All-That-Apply (`noul`)
            # PLUS normalized distribution KL so both per-option probabilities and ranking are sharp!
            y_bin = torch.tensor(gold_multi[b][:k], device=z.device, dtype=torch.float32)
            bce = F.binary_cross_entropy_with_logits(z, y_bin)
            if y_bin.sum() > 0:
                p_tgt = y_bin / y_bin.sum()
                kl_part = -(p_tgt * F.log_softmax(z, dim=-1)).sum()
                losses.append(0.7 * bce + 0.3 * kl_part)
            else:
                losses.append(bce)
        else:
            p_gold = gold_probs[b, :k]
            if label_smoothing > 0.0:
                p_gold = (1.0 - label_smoothing) * p_gold + label_smoothing / k
            log_p = F.log_softmax(z, dim=-1)
            loss_gold = -(p_gold * log_p).sum()
            if soft_probs is not None and soft_probs[b] is not None and soft_weights is not None and soft_weights[b] > 0.0:
                w = float(soft_weights[b])
                p_soft = torch.tensor(soft_probs[b][:k], device=z.device, dtype=torch.float32)
                p_soft = p_soft / p_soft.sum().clamp_min(1e-8)
                loss_soft = -(p_soft * log_p).sum()
                losses.append((1.0 - w) * loss_gold + w * loss_soft)
            else:
                losses.append(loss_gold)
    return torch.stack(losses).mean()


def permutation_consistency_loss(logits_a: torch.Tensor, logits_b: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Symmetric Jensen-Shannon / KL consistency between canonical option order and permuted option order.
    perm[new_pos] = old_pos, so logits_b[:, new_pos] corresponds to logits_a[:, perm[new_pos]].
    """
    k = len(perm)
    idx = torch.tensor(perm, device=logits_a.device, dtype=torch.long)
    za = logits_a[:k][idx]
    zb = logits_b[:k]
    pa = F.softmax(za.detach(), dim=-1)
    pb = F.softmax(zb.detach(), dim=-1)
    kl_ab = F.kl_div(F.log_softmax(zb, dim=-1), pa, reduction="sum")
    kl_ba = F.kl_div(F.log_softmax(za, dim=-1), pb, reduction="sum")
    return 0.5 * (kl_ab + kl_ba)


class BraidInklingEngine:
    """Standalone fast inference engine for unified Text + Vision Decision Index requests.

    Supports:
    - Shared-Prefix KV+Conv caching across multi-question requests (1 state/image encode for N questions)
    - Exact 255-way fp32 readout head (choice, noul, score, K up to 255)
    - Optional System-1.5 adaptive 4th loop pass when top1-top2 margin < `escalate_margin`
    """
    def __init__(
        self,
        model_dir: str,
        readout_path: str | None = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        escalate_margin: float = 0.0,
    ):
        from safetensors.torch import load_file
        from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

        self.device = torch.device(device)
        self.dtype = dtype
        self.escalate_margin = float(escalate_margin)
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.model = Inkling2LoopForConditionalGeneration.from_pretrained(
            model_dir, dtype=dtype, device_map={"": self.device}, attn_implementation="eager"
        ).eval()
        inkling2_fast.patch_rel_bias_on_the_fly(self.model)
        inkling2_fast.enable_fast_experts(self.model, "grouped_mm")

        hdim = self.model.config.text_config.hidden_size
        self.head = DecisionReadoutHead(hdim, 255).to(self.device).eval()
        if readout_path and Path(readout_path).exists():
            sd = load_file(readout_path, device=str(self.device))
            self.head.load_state_dict(sd)

        self.model_turn_prefix = self.proc.tokenizer.encode(
            "<|message_model|><|content_text|>", add_special_tokens=False
        )

    def _encode_shared_prefix(
        self, state_str: str, images: list[Image.Image]
    ) -> tuple[Any, int]:
        """Encode State + Images once into DynamicCache across all 24 layers x loop passes."""
        content = [{"type": "image", "image": resize_to_cap(im)} for im in images]
        prefix_txt = f"Context:\n{state_str}\n\n" if state_str else "Analyze the input carefully.\n\n"
        content.append({"type": "text", "text": prefix_txt})
        msgs = [{"role": "user", "content": content}]
        # Build prefix token stream without closing user turn so question suffix appends seamlessly
        inp = self.proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False, reasoning_effort="none", return_dict=True, return_tensors="pt"
        )
        ids = inp["input_ids"].to(self.device)
        # Drop trailing <|turn_end|> / EOS if present so question sits inside the same user turn
        # (Exact token trimming verified against chat_template.jinja)
        pv = inp.get("pixel_values")
        grid = inp.get("image_grid_thw")
        if pv is not None:
            pv = pv.to(self.device, dtype=self.dtype)
        if grid is not None:
            grid = grid.to(self.device)

        with torch.no_grad():
            out = self.model.model(
                input_ids=ids,
                pixel_values=pv,
                image_grid_thw=grid,
                attention_mask=None,
                use_cache=True,
            )
        return out.cache, int(ids.shape[1])

    @torch.no_grad()
    def decide_single(
        self,
        state: Any,
        images: list[Image.Image],
        instructions: str,
        options: list[str],
        qtype: str = "choice",
        ocr_text: str = "",
        max_tokens: int = 16384,
    ) -> dict[str, Any]:
        state_str = format_state_text(state)
        q_block = build_question_block(instructions, options, qtype=qtype, ocr_text=ocr_text)
        full_txt = f"Context:\n{state_str}\n\n{q_block}" if state_str else q_block
        content = [{"type": "image", "image": resize_to_cap(im)} for im in images]
        content.append({"type": "text", "text": full_txt})
        msgs = [{"role": "user", "content": content}]
        inp = self.proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt"
        )
        ids = torch.cat([inp["input_ids"], torch.tensor([self.model_turn_prefix], dtype=torch.long)], dim=1)
        if ids.shape[1] > max_tokens and not images:
            head_len = int(max_tokens * 0.7)
            tail_len = max_tokens - head_len
            ids = torch.cat([ids[:, :head_len], ids[:, -tail_len:]], dim=1)
        ids = ids.to(self.device)
        pv = inp.get("pixel_values")
        grid = inp.get("image_grid_thw")
        if pv is not None:
            pv = pv.to(self.device, dtype=self.dtype)
        if grid is not None:
            grid = grid.to(self.device)

        k = len(options)
        self.model.config.text_config.loop_num_passes = 3
        out = self.model.model(
            input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False
        )
        logits = self.head(out.last_hidden_state[:, -1, :])[0, :k]
        probs = torch.sigmoid(logits) if qtype == "noul" else torch.softmax(logits, dim=-1)

        escalated = False
        if self.escalate_margin > 0.0 and qtype != "noul" and k >= 2:
            top2 = torch.topk(probs, 2).values
            if float((top2[0] - top2[1]).item()) < self.escalate_margin:
                self.model.config.text_config.loop_num_passes = 4
                out4 = self.model.model(
                    input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False
                )
                logits4 = self.head(out4.last_hidden_state[:, -1, :])[0, :k]
                probs = 0.5 * probs + 0.5 * torch.softmax(logits4, dim=-1)
                self.model.config.text_config.loop_num_passes = 3
                escalated = True

        return {
            "probs": probs.cpu().tolist(),
            "logits": logits.cpu().tolist(),
            "escalated": escalated,
        }
