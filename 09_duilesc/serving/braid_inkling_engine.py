"""Unified Text + Vision Decision Index engine built on thinkingmachines/Inkling-2-Mini.

Loads this repository's weights (Inkling-2-Mini bf16/fp32 or native MXFP8/NVFP4
safetensors shards) and answers all Decision Index Text and Vision question types
(`choice`, `noul`, `score`, up to 255 options per question) in a single forward pass
with no autoregressive decoding and zero external OCR models:
  - Native Inkling-2-Mini 23-layer Vision Tower (SDPA, up to 1,638,400 pixels) +
    24-layer looped MoE backbone (26.39B total / 5.4B active, loop_num_passes=3 -> 48
    effective layers).
  - Exact O(N)-memory tiled relative-position-bias attention and CUDA `grouped_mm` MoE.
  - Shared-Prefix KV+Conv `DynamicCache` multi-question branching: encodes shared context
    and images once when a request carries multiple questions and branches per question.
  - Optional System-1.5 adaptive 4th loop pass (`escalate_margin`) on tight-margin rows.
  - Unified 255-way fp32 linear readout (`readout.safetensors`) with held-out calibration
    temperature folded into weight and bias.

Text board usage:
    uv run --frozen python -m decision_index run --engine braid_inkling_engine:Engine --compact --out runs/text

Vision board usage:
    uv run --frozen python -m decision_index vision pipeline --dir ../work/vision --engine braid_inkling_engine:Engine --workers 1 --compact --out ../runs/vision
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import string
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from decision_index.engines.base import Engine as KitEngine, Unsupported

HERE = Path(__file__).resolve().parent
MANIFEST_NAME = "engine_manifest.json"
MAX_IMAGE_PIXELS = 1_638_400
DEFAULT_INSTRUCTIONS = "Choose the best matching option."
NOUL_KEYS = ("false", "true")
NOUL_DEFAULTS = ("No / false", "Yes / true")
ANSWER_PREFIX = "Answer: ("
REPLY_LINE = "Reply with 'Answer: (X)', X being the code of the best option."


def build_answer_codes(tok, n: int = 255) -> tuple[list[str], list[int]]:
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


def question_preview(questions: dict, max_chars: int = 4000) -> str:
    seen, lines = set(), []
    for q in questions.values():
        ins = describe(q.get("instructions") or DEFAULT_INSTRUCTIONS).strip()
        if ins and ins not in seen:
            seen.add(ins)
            lines.append(f"- {ins}")
    txt = "\n".join(lines) if lines else f"- {DEFAULT_INSTRUCTIONS}"
    return txt[:max_chars] + "..." if len(txt) > max_chars else txt


def build_answer_codes_prompt(
    state_str: str,
    instructions: str,
    options: list[str],
    codes: list[str],
    qtype: str = "choice",
    preview_text: str = "",
) -> str:
    k = len(options)
    q_ins = (instructions or DEFAULT_INSTRUCTIONS).strip()
    q_hdr = "Select-all-that-apply question" if (qtype == "noul" and k > 2) else "Question"
    opts_block = "\n".join(f"({codes[i]}) {str(options[i]).strip()}" for i in range(k))
    parts = []
    if preview_text:
        parts.append(f"Questions to consider:\n{preview_text}")
        if state_str:
            parts.append(f"Context:\n{state_str}")
        parts.append(f"Selected {q_hdr}:\n{q_ins}")
    else:
        parts.append(f"{q_hdr}:\n{q_ins}")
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
) -> str:
    k = len(options)
    q_ins = (instructions or DEFAULT_INSTRUCTIONS).strip()
    opts_block = "\n".join(f"({codes[i]}) {str(options[i]).strip()}" for i in range(k))
    parts = []
    if state_str:
        parts.append(f"Context:\n{state_str}")
    parts.append(f"Question:\n{q_ins}")
    parts.append(f"Options:\n{opts_block}")
    return "\n\n".join(parts) + f"\n\n{REPLY_LINE}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def describe(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def format_state_text(state: Any, max_chars: int = 24000) -> str:
    if state is None or state == "":
        return ""
    s = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=False)
    if s.strip() in ("", "{}", "[]", "null", "None"):
        return ""
    if len(s) > max_chars:
        head = int(max_chars * 0.72)
        tail = max_chars - head
        s = s[:head] + "\n...[middle truncated]...\n" + s[-tail:]
    return s


def options_of(q: dict) -> tuple[list[str], list[str]]:
    kind = q["type"]
    if kind == "choice":
        crit = q["criteria"]
        keys = list(crit)
        return keys, [k if t is None else f"{k}: {describe(t)}" for k, t in crit.items()]
    if kind == "score":
        levels = q["criteria"]
        return [str(i) for i in range(len(levels))], [describe(x) for x in levels]
    if kind == "noul":
        given = q.get("criteria") or {}
        return list(NOUL_KEYS), [describe(given.get(k) or d) for k, d in zip(NOUL_KEYS, NOUL_DEFAULTS)]
    raise Unsupported(f"Unsupported question type: {kind!r}")


def build_question_block(instructions: str, options: list[str], qtype: str = "choice") -> str:
    q_hdr = "Select-all-that-apply question" if qtype == "noul" else "Decision question"
    lines = [f"{q_hdr}: {(instructions or DEFAULT_INSTRUCTIONS).strip()}\n", "Options:"]
    for i, opt in enumerate(options):
        lines.append(f"[{i + 1}] {str(opt).strip()}")
    lines.append("\nDecision:")
    return "\n".join(lines)


def resize_to_cap(im, max_pixels: int = MAX_IMAGE_PIXELS):
    from PIL import Image

    im = im.convert("RGB")
    w, h = im.size
    if w * h > max_pixels:
        s = math.sqrt(max_pixels / (w * h))
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)
    return im


def patch_inkling2_fast_inference(model, bidir_full_attn: bool = False) -> int:
    """Self-contained O(N)-memory tiled relative-position-bias attention + SDPA ViT + grouped_mm MoE.

    When `bidir_full_attn=True`, all 6 Inkling2LoopFullAttention layers (x 3 recurrent loops = 18
    global passes) attend bidirectionally across all non-padded prompt tokens while all 18
    sliding-window attention layers and short convolutions remain causal.
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m

    def make_fast_forward(attn_mod, is_full: bool):
        def fast_forward(
            hidden_states,
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            key_hidden_states=None,
            value_hidden_states=None,
            cache_offset=0,
            **kwargs,
        ):
            cache_layer_idx = attn_mod.layer_idx + cache_offset
            k_in = hidden_states if key_hidden_states is None else key_hidden_states
            v_in = hidden_states if value_hidden_states is None else value_hidden_states
            input_shape = hidden_states.shape[:-1]
            pos_ids = kwargs["position_ids"]

            query_states = attn_mod.q_proj(hidden_states, pos_ids)
            key_states = attn_mod.k_proj(k_in, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
            value_states = attn_mod.v_proj(v_in, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)

            key_states = m.repeat_kv(key_states, attn_mod.num_key_value_groups)
            value_states = m.repeat_kv(value_states, attn_mod.num_key_value_groups)

            rpb = attn_mod.relative_position_bias
            rel_states = rpb.linear(hidden_states).view(*input_shape, attn_mod.num_heads, -1)
            rel_states = rpb.norm(rel_states, pos_ids)
            sinks = attn_mod.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

            B, H, Q, _ = query_states.shape
            K = key_states.shape[2]
            sliding = attn_mod.sliding_window
            use_bidir = bool(bidir_full_attn and is_full and sliding is None)
            chunk_q = 256 if Q > 256 else Q
            k_offset = K - Q
            neg_inf = torch.finfo(query_states.dtype).min

            outs = []
            for q0 in range(0, Q, chunk_q):
                q1 = min(Q, q0 + chunk_q)
                if sliding is not None and K > sliding + chunk_q:
                    k0 = max(0, q0 + k_offset - sliding + 1)
                    k1 = min(K, q1 + k_offset)
                else:
                    k0, k1 = 0, K

                q_blk = query_states[:, :, q0:q1, :]
                k_blk = key_states[:, :, k0:k1, :]
                v_blk = value_states[:, :, k0:k1, :]

                scores = torch.matmul(q_blk, k_blk.transpose(2, 3)) * attn_mod.scaling
                if relative_distance is not None:
                    rd_blk = relative_distance[q0:q1, k0:k1]
                else:
                    q_idx = torch.arange(k_offset + q0, k_offset + q1, device=query_states.device)
                    k_idx = torch.arange(k0, k1, device=query_states.device)
                    rd_blk = q_idx[:, None] - k_idx[None, :]

                rs_blk = rel_states[:, q0:q1, :, :]
                rel_logits = (rs_blk @ rpb.proj).transpose(1, 2)
                g_idx = rd_blk.clamp(0, rpb.rel_extent - 1).expand(B, H, -1, -1)
                pb_blk = rel_logits.gather(-1, g_idx).masked_fill((rd_blk < 0) | (rd_blk >= rpb.rel_extent), 0.0)
                scores = scores + pb_blk

                if attention_mask is not None and attention_mask.ndim == 4:
                    scores = scores + attention_mask[:, :, q0:q1, k0:k1]
                elif use_bidir:
                    if attention_mask is not None:
                        am_k = attention_mask[:, -K:] if attention_mask.shape[1] > K else attention_mask
                        pad_invalid = (am_k[:, k0:k1] == 0)[:, None, None, :]
                        scores = scores.masked_fill(pad_invalid, neg_inf)
                else:
                    invalid = rd_blk < 0
                    if sliding is not None:
                        invalid = invalid | (rd_blk >= sliding)
                    if attention_mask is not None:
                        am_k = attention_mask[:, -K:] if attention_mask.shape[1] > K else attention_mask
                        pad_invalid = (am_k[:, k0:k1] == 0)[:, None, None, :]
                        scores = scores.masked_fill(invalid[None, None, :, :] | pad_invalid, neg_inf)
                    else:
                        scores = scores.masked_fill(invalid[None, None, :, :], neg_inf)

                s_blk = sinks[:, :, q0:q1, :]
                comb = torch.cat([scores, s_blk], dim=-1).float()
                probs = F.softmax(comb, dim=-1)[..., :-1].to(query_states.dtype)
                outs.append(torch.matmul(probs, v_blk))

            out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
            attn_output = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = attn_mod.o_proj(attn_output, hidden_states)
            return attn_output, None

        def full_adapter(
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=None,
            cache=None,
            cache_offset=0,
            **kwargs,
        ):
            return fast_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                key_hidden_states=key_hidden_states,
                value_hidden_states=value_hidden_states,
                cache_offset=cache_offset,
                **kwargs,
            )

        return full_adapter if is_full else fast_forward

    n_patched = 0
    for mod in model.modules():
        if isinstance(mod, m.Inkling2LoopFullAttention):
            mod.forward = make_fast_forward(mod, is_full=True)
            n_patched += 1
        elif isinstance(mod, m.Inkling2LoopSlidingAttention):
            mod.forward = make_fast_forward(mod, is_full=False)
            n_patched += 1

    for mod in model.modules():
        if isinstance(mod, m.Inkling2LoopTextModel):
            orig_fwd = mod.forward

            def fast_text_forward(
                input_ids=None,
                attention_mask=None,
                position_ids=None,
                cache=None,
                inputs_embeds=None,
                use_cache=None,
                _mod=mod,
                _orig=orig_fwd,
                **kwargs,
            ):
                if attention_mask is None or (torch.is_tensor(attention_mask) and attention_mask.ndim == 2):
                    if (input_ids is None) ^ (inputs_embeds is not None):
                        raise ValueError("Specify exactly one of input_ids or inputs_embeds")
                    if inputs_embeds is None:
                        inputs_embeds = _mod.embed_tokens(input_ids)
                    if use_cache and cache is None:
                        cache = m.DynamicCache(config=_mod.config)
                    if position_ids is None:
                        past_seen = cache.get_seq_length() if cache is not None else 0
                        position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)

                    if attention_mask is not None and bool((attention_mask == 1).all().item()):
                        attn_2d = None
                        conv_mask = None
                    else:
                        attn_2d = attention_mask
                        if attention_mask is not None:
                            q_len = inputs_embeds.shape[1]
                            conv_mask = attention_mask[:, -q_len:].bool()
                        else:
                            conv_mask = None

                    loop_start = _mod.config.loop_layer_index_start
                    loop_end = _mod.config.loop_layer_index_end
                    num_loop_layers = loop_end - loop_start

                    if cache is not None and len(cache.layers) == _mod.config.num_hidden_layers:
                        loop_cache_layers = cache.layers[loop_start:loop_end]
                        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (_mod.config.loop_num_passes - 1)]

                    hidden_states = inputs_embeds
                    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

                    for dl in _mod.layers[:loop_start]:
                        new_h = dl(hidden_states, block_states, attention_mask=attn_2d, relative_distance=None, conv_mask=conv_mask, cache=cache, position_ids=position_ids, **kwargs)
                        if dl.is_block_boundary:
                            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                        hidden_states = new_h

                    pre_h, pre_b = hidden_states, block_states
                    num_pre = pre_b.shape[-2]

                    for dl in _mod.layers[loop_start:loop_end]:
                        new_h = dl(hidden_states, block_states, attention_mask=attn_2d, relative_distance=None, conv_mask=conv_mask, cache=cache, position_ids=position_ids, **kwargs)
                        if dl.is_block_boundary:
                            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                        hidden_states = new_h

                    for loop_idx in range(1, _mod.config.loop_num_passes):
                        prev_b = block_states[..., num_pre + 1 :, :]
                        prev_h = hidden_states
                        hidden_states, block_states = pre_h, pre_b
                        c_off = _mod.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
                        for l_i, dl in enumerate(_mod.layers[loop_start:loop_end]):
                            msgs = _mod.message_input(prev_b, prev_h, l_i)
                            new_h = dl(hidden_states, block_states, msgs, attention_mask=attn_2d, relative_distance=None, conv_mask=conv_mask, cache=cache, cache_offset=c_off, position_ids=position_ids, **kwargs)
                            if dl.is_block_boundary:
                                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                            hidden_states = new_h

                    for dl in _mod.layers[loop_end:]:
                        new_h = dl(hidden_states, block_states, attention_mask=attn_2d, relative_distance=None, conv_mask=conv_mask, cache=cache, position_ids=position_ids, **kwargs)
                        if dl.is_block_boundary:
                            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                        hidden_states = new_h

                    hidden_states = _mod.final_input(block_states, hidden_states)[0]
                    hidden_states = _mod.norm(hidden_states).to(inputs_embeds.dtype)
                    return m.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

                return _orig(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
                )

            mod.forward = fast_text_forward

    vt = getattr(getattr(model, "model", model), "vision_tower", None)
    if vt is not None:
        if hasattr(vt, "config"):
            vt.config._attn_implementation = "sdpa"
        for sub in vt.modules():
            if hasattr(sub, "config") and hasattr(sub.config, "_attn_implementation"):
                sub.config._attn_implementation = "sdpa"

    model.config.text_config._experts_implementation = "grouped_mm"
    if hasattr(model.config, "_experts_implementation"):
        model.config._experts_implementation = "grouped_mm"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_experts_implementation"):
            mod.config._experts_implementation = "grouped_mm"

    return n_patched


def _repeat_obj(obj, repeats: int):
    import torch

    if torch.is_tensor(obj):
        if obj.ndim >= 1 and obj.shape[0] == 1:
            return obj.repeat_interleave(repeats, dim=0)
        return obj.clone()
    if isinstance(obj, list):
        return [_repeat_obj(x, repeats) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_repeat_obj(x, repeats) for x in obj)
    if isinstance(obj, dict):
        return {k: _repeat_obj(v, repeats) for k, v in obj.items()}
    return copy.deepcopy(obj)


def _expand_cache(cache, repeats: int):
    """Expand a batch=1 DynamicCache (KV + all Inkling2Loop conv states) to batch=repeats on GPU."""
    new_cache = copy.copy(cache)
    new_layers = []
    for layer in cache.layers:
        nl = copy.copy(layer)
        for k, v in vars(layer).items():
            setattr(nl, k, _repeat_obj(v, repeats))
        new_layers.append(nl)
    new_cache.layers = new_layers
    return new_cache


class Engine(KitEngine):
    name = "duilesc"
    latency = (
        "CUDA-synchronized in-process request wall time per request on one GPU "
        "(image loading, prompt construction, tokenization, and forward pass); "
        "excludes model loading and warm-up."
    )

    def __init__(
        self,
        model=None,
        device="cuda:0",
        image_root=None,
        max_pixels=None,
        max_len=16384,
        warmup_tokens=2048,
        verify=1,
        escalate_margin=None,
        shared_prefix=1,
        **options,
    ):
        super().__init__(**options)
        import torch
        import transformers
        from safetensors.torch import load_file
        from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration

        repo = Path(model) if model else HERE
        manifest_path = repo / MANIFEST_NAME
        cfg = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        if int(verify) and cfg.get("files"):
            names = sorted(cfg["files"])
            with ThreadPoolExecutor(16) as ex:
                got = dict(zip(names, ex.map(lambda f: sha256(repo / f), names)))
            bad = [f for f in names if got[f] != cfg["files"][f]]
            if bad:
                raise RuntimeError(f"sha256 of {bad[:3]} does not match {MANIFEST_NAME}")

        if cfg.get("name"):
            self.name = str(cfg["name"])

        self.torch = torch
        self.dev = torch.device(device)
        self.image_root = image_root
        self.max_pixels = int(max_pixels or (cfg.get("images") or {}).get("max_pixels") or MAX_IMAGE_PIXELS)
        if self.max_pixels > MAX_IMAGE_PIXELS:
            raise ValueError(f"max_pixels {self.max_pixels} exceeds Vision 0.3 cap {MAX_IMAGE_PIXELS}")
        self.max_len = int(max_len)
        self.warmup_tokens = int(warmup_tokens)
        self.shared_prefix = bool(int(shared_prefix)) if isinstance(shared_prefix, str) else bool(shared_prefix)
        cfg_margin = float((cfg.get("inference") or {}).get("escalate_margin", 0.0))
        self.escalate_margin = cfg_margin if escalate_margin is None else float(escalate_margin)
        self.base_loop_passes = int((cfg.get("inference") or {}).get("loop_num_passes", 3))
        self._warmed = False

        self.proc = AutoProcessor.from_pretrained(str(repo))
        train_meta = json.loads((repo / "train_meta.json").read_text()) if (repo / "train_meta.json").is_file() else {}
        self.prompt_style = str(
            (cfg.get("prompt") or {}).get("style")
            or train_meta.get("prompt_style")
            or "answer_codes"
        )
        cfg_bidir = (cfg.get("inference") or {}).get("bidir_full_attn")
        self.bidir_full_attn = bool(cfg_bidir) if cfg_bidir is not None else bool(train_meta.get("bidir_full_attn", False))
        self.answer_codes = None
        if self.prompt_style in ("answer_codes", "bidir_codes"):
            self.answer_codes, _ = build_answer_codes(self.proc.tokenizer, 255)
            self.model_turn_prefix = self.proc.tokenizer.encode("<|message_model|><|content_text|>Answer: (", add_special_tokens=False)
        else:
            self.model_turn_prefix = self.proc.tokenizer.encode("<|message_model|><|content_text|>", add_special_tokens=False)

        m = Inkling2LoopForConditionalGeneration.from_pretrained(
            str(repo),
            dtype=torch.bfloat16,
            device_map={"": str(self.dev)},
            attn_implementation="eager",
        ).eval()
        patch_inkling2_fast_inference(m, bidir_full_attn=self.bidir_full_attn)
        self.model = m
        self.backbone = m.model.eval()
        self.image_token_id = getattr(m.config, "image_token_id", None)

        ro_file = (cfg.get("readout") or {}).get("file", "readout.safetensors")
        ro_t = load_file(str(repo / ro_file), device=str(self.dev))
        w_key = "proj.weight" if "proj.weight" in ro_t else "weight"
        b_key = "proj.bias" if "proj.bias" in ro_t else "bias"
        self.W = ro_t[w_key].to(self.dev, torch.float32)
        self.b = ro_t[b_key].to(self.dev, torch.float32) if b_key in ro_t else torch.zeros(self.W.shape[0], dtype=torch.float32, device=self.dev)
        self.max_options = int(self.W.shape[0])

        self.provenance = {
            "kind": self.name,
            "model": cfg.get("hf_repo", self.name),
            "weights_source": "local directory" if model else "repository directory",
            "files_verified": bool(int(verify) and bool(cfg.get("files"))),
            "base": cfg.get("base", "thinkingmachines/Inkling-2-Mini@c9d028302cd0f035fdf8e7e91f089a4ce94d2195"),
            "readout": {
                "file": ro_file,
                "rows": self.max_options,
                "bias": True,
                "calibration_temperature_folded": (cfg.get("readout") or {}).get("calibration_temperature_folded", 1.0),
            },
            "images": {"native_vit": True, "ocr": False, "max_pixels": self.max_pixels},
            "inference": {
                "loop_num_passes": self.base_loop_passes,
                "bidir_full_attn": self.bidir_full_attn,
                "prompt_style": self.prompt_style,
                "escalate_margin": self.escalate_margin,
                "shared_prefix_branching": self.shared_prefix,
                "max_len": self.max_len,
            },
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "policy": (
                "Single unified Inkling-2-Mini checkpoint for both Text and Vision; "
                "native 23-layer ViT with zero external OCR; one forward pass per question (shared-prefix "
                "KV+Conv DynamicCache branching for multi-question requests; optional 4th loop pass when "
                "top1-top2 margin < escalate_margin); last-token hidden state through a 255-way fp32 linear "
                "readout with held-out calibration temperature folded into weight and bias."
            ),
        }
        self.warmup()

    def runtime(self):
        t = self.torch
        return {"gpu": t.cuda.get_device_name(self.dev), "device": str(self.dev), "torch": t.__version__}

    def synchronize(self):
        self.torch.cuda.synchronize(self.dev)

    def warmup(self):
        if self._warmed or self.warmup_tokens <= 0:
            return
        self._warmed = True
        from PIL import Image

        torch = self.torch
        with torch.inference_mode():
            for n in (128, 512, min(2048, self.warmup_tokens)):
                if n <= self.warmup_tokens:
                    ids = torch.full((1, n), 100, dtype=torch.long, device=self.dev)
                    self.model.config.text_config.loop_num_passes = self.base_loop_passes
                    _ = self.backbone(input_ids=ids, attention_mask=None, use_cache=False).last_hidden_state[0, -1]
            im = Image.new("RGB", (440, 440), (127, 127, 127))
            enc = self.proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "Warmup."}]}],
                tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt",
            )
            ids = enc["input_ids"].to(self.dev)
            pv = enc["pixel_values"].to(self.dev, dtype=torch.bfloat16)
            grid = enc["image_grid_thw"].to(self.dev)
            _ = self.backbone(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
        self.synchronize()

    def _encode_full(self, full_txt: str, pils: list) -> tuple[Any, Any, Any]:
        torch = self.torch
        content = [{"type": "image", "image": im} for im in pils] + [{"type": "text", "text": full_txt}]
        inp = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=True, return_tensors="pt",
        )
        ids = torch.cat([inp["input_ids"], torch.tensor([self.model_turn_prefix], dtype=torch.long)], dim=1)
        if ids.shape[1] > self.max_len and not pils:
            h = int(self.max_len * 0.72)
            ids = torch.cat([ids[:, :h], ids[:, -(self.max_len - h):]], dim=1)
        ids = ids.to(self.dev)
        pv = inp.get("pixel_values")
        grid = inp.get("image_grid_thw")
        if pv is not None:
            pv = pv.to(self.dev, dtype=torch.bfloat16)
        if grid is not None:
            grid = grid.to(self.dev)
        return ids, pv, grid

    def _score_from_hidden(self, h, k: int):
        return h.float() @ self.W[:k].T + self.b[:k]

    def _score_single(self, full_txt: str, pils: list, k: int, qtype: str):
        torch = self.torch
        ids, pv, grid = self._encode_full(full_txt, pils)
        with torch.inference_mode():
            self.model.config.text_config.loop_num_passes = self.base_loop_passes
            out = self.backbone(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
            logits = self._score_from_hidden(out.last_hidden_state[0, -1], k)
            probs = torch.softmax(logits, dim=-1)
            esc = False
            if self.escalate_margin > 0.0 and k >= 2:
                top2 = torch.topk(probs, 2).values
                if float((top2[0] - top2[1]).item()) < self.escalate_margin:
                    self.model.config.text_config.loop_num_passes = self.base_loop_passes + 1
                    out4 = self.backbone(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
                    logits4 = self._score_from_hidden(out4.last_hidden_state[0, -1], k)
                    probs = 0.5 * probs + 0.5 * torch.softmax(logits4, dim=-1)
                    self.model.config.text_config.loop_num_passes = self.base_loop_passes
                    esc = True
        ntok = int(ids.shape[1])
        img_toks = int((ids == self.image_token_id).sum().item()) if self.image_token_id is not None else 0
        return probs.cpu().tolist(), ntok, img_toks, esc

    def _score_multiq_shared_prefix(self, compiled: list[tuple[str, dict, list[str], str]], pils: list):
        """Exact Batched Shared-Prefix KV+Conv branching when a request has N >= 2 questions.
        Encodes shared prefix (text + images) once, expands cache on GPU, and runs all question
        suffixes in parallel right-padded batches (100% causal-exact, ~15-20x faster on high-N requests).
        """
        torch = self.torch
        encoded = []
        for qkey, q, keys, full_txt in compiled:
            ids, pv, grid = self._encode_full(full_txt, pils)
            encoded.append((qkey, q, keys, ids, pv, grid))

        min_len = min(int(e[3].shape[1]) for e in encoded)
        ids0 = encoded[0][3][0]
        lcp = min_len - 1  # leave at least 1 suffix token per question
        for e in encoded[1:]:
            diff = (ids0[:lcp] != e[3][0, :lcp]).nonzero(as_tuple=False)
            if diff.numel() > 0:
                lcp = min(lcp, int(diff[0].item()))

        has_img_in_suf = (
            self.image_token_id is not None
            and any(bool((e[3][:, lcp:] == self.image_token_id).any().item()) for e in encoded)
        )
        max_full_len = max(int(e[3].shape[1]) for e in encoded)
        # Under bidirectional full-attention, run exact full-sequence parallel batches for
        # short/medium multi-Q text requests (100% train/serve match AND fast), falling back
        # to shared-prefix KV+Conv branching only when N*L is large or images are present.
        use_direct_full_batch = (
            (not pils)
            and self.bidir_full_attn
            and (max_full_len * len(encoded) <= 24_000)
        )
        # Fallback if shared_prefix disabled, image tokens fall inside suffix, or direct full-bidir batch fits
        if use_direct_full_batch or not self.shared_prefix or lcp < 16 or has_img_in_suf:
            out_map = {}
            tot_tok, tot_img, n_esc = 0, 0, 0
            if not pils:
                # Right-padded parallel batch for text-only multi-Q
                chunk_b = max(1, min(16, 16_384 // max(1, max_full_len)))
                for c0 in range(0, len(encoded), chunk_b):
                    chunk = encoded[c0 : c0 + chunk_b]
                    lens = [int(e[3].shape[1]) for e in chunk]
                    max_l = max(lens)
                    pad_ids = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.dev)
                    attn_m = torch.zeros((len(chunk), max_l), dtype=torch.long, device=self.dev)
                    for i, e in enumerate(chunk):
                        L = lens[i]
                        pad_ids[i, :L] = e[3][0]
                        attn_m[i, :L] = 1
                        tot_tok += L
                    with torch.inference_mode():
                        self.model.config.text_config.loop_num_passes = self.base_loop_passes
                        out = self.backbone(input_ids=pad_ids, attention_mask=attn_m, use_cache=False)
                        for i, (qkey, q, keys, ids, pv, grid) in enumerate(chunk):
                            k = len(keys)
                            logits = self._score_from_hidden(out.last_hidden_state[i, lens[i] - 1], k)
                            probs = torch.softmax(logits, dim=-1)
                            out_map[qkey] = probs.cpu().tolist()
                return out_map, tot_tok, tot_img, n_esc

            for qkey, q, keys, ids, pv, grid in encoded:
                k = len(keys)
                with torch.inference_mode():
                    self.model.config.text_config.loop_num_passes = self.base_loop_passes
                    out = self.backbone(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
                    logits = self._score_from_hidden(out.last_hidden_state[0, -1], k)
                    probs = torch.softmax(logits, dim=-1)
                out_map[qkey] = probs.cpu().tolist()
                tot_tok += int(ids.shape[1])
                if self.image_token_id is not None:
                    tot_img += int((ids == self.image_token_id).sum().item())
            return out_map, tot_tok, tot_img, n_esc

        # Run shared prefix ONCE with use_cache=True (includes all image tokens if any!)
        pref_ids = encoded[0][3][:, :lcp]
        pref_pv = encoded[0][4]
        pref_grid = encoded[0][5]
        with torch.inference_mode():
            self.model.config.text_config.loop_num_passes = self.base_loop_passes
            pref_out = self.backbone(
                input_ids=pref_ids, pixel_values=pref_pv, image_grid_thw=pref_grid, attention_mask=None, use_cache=True
            )
            base_cache = pref_out.cache
            del pref_out

            out_map = {}
            tot_tok = lcp
            tot_img = int((pref_ids == self.image_token_id).sum().item()) if self.image_token_id is not None else 0
            n_esc = 0
            # Batch all question suffixes in parallel (right-padded, causal-exact!)
            max_suf_all = max(int(e[3].shape[1]) - lcp for e in encoded)
            # Keep KV-cache + activations comfortably inside 96GB / 80GB VRAM even on long prefixes
            est_kv_bytes = max(1, (lcp + max_suf_all)) * 48 * 8 * 128 * 2 * 2
            chunk_b = max(1, min(len(encoded), 32, int(8_000_000_000 // max(1, est_kv_bytes))))
            for c0 in range(0, len(encoded), chunk_b):
                chunk = encoded[c0 : c0 + chunk_b]
                b = len(chunk)
                sufs = [e[3][0, lcp:] for e in chunk]
                lens = [int(s.shape[0]) for s in sufs]
                max_s = max(lens)
                pad_suf = torch.zeros((b, max_s), dtype=torch.long, device=self.dev)
                attn_m = torch.zeros((b, lcp + max_s), dtype=torch.long, device=self.dev)
                attn_m[:, :lcp] = 1
                for i, s in enumerate(sufs):
                    L = lens[i]
                    pad_suf[i, :L] = s
                    attn_m[i, lcp : lcp + L] = 1
                    tot_tok += L
                pos_ids = (torch.arange(max_s, device=self.dev) + lcp).unsqueeze(0).expand(b, -1)
                branch_cache = _expand_cache(base_cache, b)
                out = self.backbone(
                    input_ids=pad_suf, position_ids=pos_ids, attention_mask=attn_m, cache=branch_cache, use_cache=True
                )
                for i, (qkey, q, keys, ids, pv, grid) in enumerate(chunk):
                    k = len(keys)
                    logits = self._score_from_hidden(out.last_hidden_state[i, lens[i] - 1], k)
                    probs = torch.softmax(logits, dim=-1)
                    if self.escalate_margin > 0.0 and k >= 2:
                        top2 = torch.topk(probs, 2).values
                        if float((top2[0] - top2[1]).item()) < self.escalate_margin:
                            self.model.config.text_config.loop_num_passes = self.base_loop_passes + 1
                            out4 = self.backbone(input_ids=ids, pixel_values=pv, image_grid_thw=grid, attention_mask=None, use_cache=False)
                            logits4 = self._score_from_hidden(out4.last_hidden_state[0, -1], k)
                            probs = 0.5 * probs + 0.5 * torch.softmax(logits4, dim=-1)
                            self.model.config.text_config.loop_num_passes = self.base_loop_passes
                            n_esc += 1
                    out_map[qkey] = probs.cpu().tolist()
                del branch_cache, out
            del base_cache
        return out_map, tot_tok, tot_img, n_esc

    def _load_images(self, images) -> tuple[list, list]:
        if not images:
            return [], []
        from PIL import Image
        try:
            from decision_index.vision import images as di_img
            from decision_index.vision.engines import pixels as di_pixels
        except ImportError:
            di_img = None
            di_pixels = None

        pils, px_meta = [], []
        n_im = len(images)
        per_im_cap = (
            max(262_144, min(self.max_pixels, 2_200_000 // n_im))
            if n_im > 1
            else self.max_pixels
        )
        for ref in images:
            if isinstance(ref, Image.Image):
                im = resize_to_cap(ref, per_im_cap)
                pils.append(im)
                px_meta.append(int(im.size[0] * im.size[1]))
            elif di_img is not None:
                im = di_img.pil(ref, self.image_root, per_im_cap).convert("RGB")
                pils.append(im)
                px_meta.append(int(di_pixels(ref, self.image_root, per_im_cap)))
            else:
                p = Path(ref) if self.image_root is None else (Path(self.image_root) / ref)
                im = resize_to_cap(Image.open(p), per_im_cap)
                pils.append(im)
                px_meta.append(int(im.size[0] * im.size[1]))
        return pils, px_meta

    def __call__(self, state, questions, images=(), prompt=None):
        t0 = time.perf_counter()
        ims = list(images or [])
        pils, px_meta = self._load_images(ims)
        state_str = format_state_text(state)

        is_multi = len(questions) > 1
        preview = question_preview(questions) if (is_multi and self.prompt_style == "answer_codes") else ""
        compiled = []
        for qkey, q in questions.items():
            kind = q.get("type")
            if kind not in ("choice", "noul", "score"):
                raise Unsupported(f"Unsupported question type: {kind!r}")
            keys, opt_texts = options_of(q)
            if len(keys) < 2:
                raise Unsupported(f"Question {qkey!r} has < 2 options")
            if len(keys) > self.max_options:
                raise Unsupported(f"Question {qkey!r} has {len(keys)} > {self.max_options} options")
            q_ins = describe(q.get("instructions") or DEFAULT_INSTRUCTIONS)
            if self.prompt_style == "bidir_codes":
                full_txt = build_bidir_codes_prompt(
                    state_str=state_str, instructions=q_ins, options=opt_texts,
                    codes=self.answer_codes, qtype=kind,
                )
            elif self.prompt_style == "answer_codes":
                full_txt = build_answer_codes_prompt(
                    state_str=state_str, instructions=q_ins, options=opt_texts,
                    codes=self.answer_codes, qtype=kind, preview_text=preview if is_multi else "",
                )
            else:
                q_block = build_question_block(q_ins, opt_texts, qtype=kind)
                full_txt = f"Context:\n{state_str}\n\n{q_block}" if state_str else q_block
            compiled.append((qkey, q, keys, full_txt))

        if len(compiled) == 1:
            qkey, q, keys, full_txt = compiled[0]
            probs, ntok, img_toks, esc = self._score_single(full_txt, pils, len(keys), q["type"])
            probs_map = {qkey: probs}
            n_esc = int(esc)
        else:
            probs_map, ntok, img_toks, n_esc = self._score_multiq_shared_prefix(compiled, pils)

        self.synchronize()

        answers = {}
        for qkey, q, keys, _ in compiled:
            probs = probs_map[qkey]
            dist = {k: float(p) for k, p in zip(keys, probs)}
            kind = q["type"]
            if kind == "noul":
                answers[qkey] = {"type": "noul", "noul": min(1.0, max(0.0, dist["true"]))}
            elif kind == "score":
                exp_score = sum(i * p for i, p in enumerate(probs))
                answers[qkey] = {
                    "type": "score",
                    "score": float(exp_score),
                    "probabilities": dist,
                    "legend": {str(i): v for i, v in enumerate(q["criteria"])},
                }
            else:
                best = max(keys, key=lambda kk: (dist[kk], -keys.index(kk)))
                answers[qkey] = {"type": "choice", "choice": best, "probabilities": dist}

        raw = {
            "input_tokens": ntok,
            "engine_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "escalated_questions": n_esc,
        }
        if pils:
            raw["image_tokens"] = img_toks
            raw["image_pixels"] = px_meta
        resp = {"model": self.name, "answers": answers, "usage": {"input_tokens": ntok}}
        return resp, raw
