"""Damped fixed-point mid-layer refinement loop & 255-way FP32 Decision Readout Head
for Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration).

100% original Apache-2.0 implementation:
- Zero extra backbone parameters: standard Qwen3_5ForConditionalGeneration weights remain untouched
  and fully compatible with HF from_pretrained, uniform multi-seed FP32 averaging, and WiSE-FT.
- Executes a configurable middle reasoning band [loop_start, loop_end) (default [24, 44): 5 full
  4-layer blocks = 15 Gated DeltaNet + 5 Bidirectional Full-Attention layers) twice with a smooth
  damped residual update:
      h_1 = F_band(h_0)
      h_2 = F_band(h_1)
      h   = h_1 + eta * (h_2 - h_1),   eta = eta_max * sigmoid(loop_eta_logit) in (0, 0.75)
- As eta -> 0 (or loop_passes == 1), reduces bit-for-bit identically to stock Qwen3.8-27B.
- Fully compatible with PyTorch FSDP2 (`fully_shard`) and non-reentrant activation checkpointing.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import math
import types
from typing import Callable

import torch
import torch.nn as nn


@contextmanager
def full_attn_mask_ctx(text_model: nn.Module, mask_4d: torch.Tensor | None):
    """Temporarily override the full-attention 4D bool mask while keeping linear GDN masks 2D."""
    prev = getattr(text_model, "_q38_full_attn_4d_mask", None)
    text_model._q38_full_attn_4d_mask = mask_4d
    try:
        yield
    finally:
        text_model._q38_full_attn_4d_mask = prev


class TwoPassLoopCache:
    """Dual DynamicCache supporting bit-exact shared-prefix KV + Gated DeltaNet caching
    across BOTH pass 1 (layers 0..N-1) and pass 2 (looped band [loop_start, loop_end))."""

    def __init__(self, config):
        from transformers.cache_utils import DynamicCache

        self.config = config
        self.cache1 = DynamicCache(config=config)
        self.cache2 = DynamicCache(config=config)

    def get_seq_length(self, layer_idx: int | None = None) -> int:
        if layer_idx is None:
            return self.cache1.get_seq_length()
        return self.cache1.get_seq_length(layer_idx)

    def has_previous_state(self, layer_idx: int | None = None) -> bool:
        return self.cache1.has_previous_state(layer_idx) if layer_idx is not None else self.cache1.has_previous_state()

    @staticmethod
    def _clone_dynamic_cache(src, config, batch_size: int):
        from transformers.cache_utils import DynamicCache

        dst = DynamicCache(config=config)
        dst.layers = []
        for lyr in src.layers:
            c = copy.copy(lyr)
            for attr in ("keys", "values", "conv_states", "recurrent_states"):
                t = getattr(lyr, attr, None)
                if isinstance(t, torch.Tensor):
                    if batch_size == 1:
                        setattr(c, attr, t.clone())
                    else:
                        setattr(c, attr, t.repeat_interleave(batch_size, dim=0).contiguous())
            dst.layers.append(c)
        return dst

    def clone_for_batch(self, batch_size: int) -> "TwoPassLoopCache":
        out = TwoPassLoopCache.__new__(TwoPassLoopCache)
        out.config = self.config
        out.cache1 = self._clone_dynamic_cache(self.cache1, self.config, batch_size)
        out.cache2 = self._clone_dynamic_cache(self.cache2, self.config, batch_size)
        return out


class DecisionReadoutHead(nn.Module):
    """Unified 255-way FP32 linear decision head + optional learnable loop damping scalar."""

    def __init__(
        self,
        hidden_size: int,
        n_codes: int = 255,
        use_loop: bool = True,
        loop_init_eta: float = 0.20,
        loop_max_eta: float = 0.75,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_codes = int(n_codes)
        self.use_loop = bool(use_loop)
        self.loop_max_eta = float(loop_max_eta)
        self.proj = nn.Linear(self.hidden_size, self.n_codes, bias=True, dtype=torch.float32)
        if self.use_loop:
            ratio = min(0.98, max(0.02, float(loop_init_eta) / self.loop_max_eta))
            init_logit = math.log(ratio / (1.0 - ratio))
            self.loop_eta_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        else:
            self.register_parameter("loop_eta_logit", None)

    def current_eta(self) -> torch.Tensor | None:
        if not self.use_loop or self.loop_eta_logit is None:
            return None
        return self.loop_max_eta * torch.sigmoid(self.loop_eta_logit)

    @torch.no_grad()
    def init_from_lm_head(
        self,
        lm_head_weight: torch.Tensor,
        code_ids: list[int],
        temp: float = 1.5,
        balance_norms: bool = True,
    ) -> None:
        w = lm_head_weight.detach()[code_ids].to(dtype=torch.float32, device="cpu").clone()
        if balance_norms:
            norms = w.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            ref_norm = norms[:26].median()
            w = w * (ref_norm / norms)
        w = w / float(temp)
        self.proj.weight.copy_(w.to(device=self.proj.weight.device, dtype=torch.float32))
        self.proj.bias.zero_()

    def forward(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(last_hidden.float())


def install_damped_loop(
    text_model: nn.Module,
    loop_start: int = 24,
    loop_end: int = 44,
    loop_passes: int = 2,
    eta_fn: Callable[[], torch.Tensor | None] | None = None,
) -> None:
    """Bind damped mid-layer refinement forward onto a Qwen3_5TextModel instance.

    Note: Calling `text_model._q38_loop_passes = 1` at any time cleanly disables pass 2 for
    1-pass vs 2-pass ablations without changing weights.
    """
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ModelOutputWithPast

    n_layers = int(text_model.config.num_hidden_layers)
    if not (0 <= loop_start < loop_end <= n_layers):
        raise ValueError(f"Invalid loop band [{loop_start}, {loop_end}) for {n_layers} layers")

    text_model._q38_loop_start = int(loop_start)
    text_model._q38_loop_end = int(loop_end)
    text_model._q38_loop_passes = int(loop_passes)
    text_model._q38_eta_fn = eta_fn

    def _run_layer(self, idx: int, hidden_states, position_embeddings, layer_mask, text_position_ids, past_key_values, use_cache, kwargs, pass_idx: int = 0):
        layer = self.layers[idx]
        outer_ckpt = bool(getattr(self, "_q38_outer_grad_ckpt", False))
        ckpt_mode = str(getattr(self, "_q38_ckpt_mode", "all"))
        # Strictly deterministic across all FSDP2 ranks (NEVER branches on rank-local sequence length!):
        #   "all"            : checkpoint 100% of layers (84/84)
        #   "skip_attn_pass1": skip checkpointing on pass-1 Full-Attention layers (16 layers, ~+13 GB)
        #   "gdn_only"       : skip checkpointing on all Full-Attention passes (21 layers, ~+17 GB)
        if outer_ckpt and ckpt_mode != "all":
            is_full_attn = (self.config.layer_types[idx] == "full_attention")
            if ckpt_mode == "gdn_only" and is_full_attn:
                outer_ckpt = False
            elif ckpt_mode == "skip_attn_pass1" and is_full_attn and pass_idx == 0:
                outer_ckpt = False
        if outer_ckpt and self.training and torch.is_grad_enabled() and not use_cache:
            cos, sin = position_embeddings
            cu_q = kwargs.get("cu_seq_lens_q", None)
            extra_kw = {k: v for k, v in kwargs.items() if k != "cu_seq_lens_q"}

            def _fn(h, c, s):
                call_kw = extra_kw if cu_q is None else {**extra_kw, "cu_seq_lens_q": cu_q}
                return layer(
                    h,
                    position_embeddings=(c, s),
                    attention_mask=layer_mask,
                    position_ids=text_position_ids,
                    past_key_values=None,
                    use_cache=False,
                    **call_kw,
                )

            return torch.utils.checkpoint.checkpoint(_fn, hidden_states, cos, sin, use_reentrant=False)
        return layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=layer_mask,
            position_ids=text_position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )

    def _damped_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            if self._q38_loop_passes >= 2 and self._q38_eta_fn is not None:
                past_key_values = TwoPassLoopCache(config=self.config)
            else:
                past_key_values = DynamicCache(config=self.config)

        if isinstance(past_key_values, TwoPassLoopCache):
            cache1 = past_key_values.cache1
            cache2 = past_key_values.cache2
        else:
            cache1 = past_key_values
            cache2 = None

        if position_ids is None:
            past_seen = cache1.get_seq_length() if cache1 is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = None
            rope_position_ids = position_ids

        override_4d = getattr(self, "_q38_full_attn_4d_mask", None)
        if override_4d is not None:
            causal_mask = override_4d
        else:
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=cache1,
                position_ids=text_position_ids,
            )
        linear_attn_mask = self._update_linear_attn_mask(attention_mask, cache1)
        # Note: HF's `apply_mask_to_padding_states` skips masking when batch_size == 1!
        # In 1D packed mode (B=1 with 3 zero-masked separator tokens between packed sequences),
        # explicitly zeroing sep/pad tokens before each linear_attention layer guarantees exact
        # [0,0,0] left-context into bias-free `in_proj_qkv` + `conv1d(kernel_size=4)` across all 48 GDN layers!
        pack_zero_mask = (
            linear_attn_mask[:, :, None].to(inputs_embeds.dtype)
            if (linear_attn_mask is not None and inputs_embeds.shape[0] == 1 and not use_cache)
            else None
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, rope_position_ids)
        layer_types = self.config.layer_types
        num_layers = int(self.config.num_hidden_layers)

        l_start = self._q38_loop_start
        l_end = self._q38_loop_end
        l_passes = self._q38_loop_passes
        get_eta = self._q38_eta_fn

        # Stage 1: Encoding prefix [0, l_start)
        for i in range(0, l_start):
            is_lin = (layer_types[i] == "linear_attention")
            if is_lin and pack_zero_mask is not None:
                hidden_states = hidden_states * pack_zero_mask
            lmask = linear_attn_mask if is_lin else causal_mask
            hidden_states = _run_layer(
                self, i, hidden_states, position_embeddings, lmask, text_position_ids, cache1, use_cache, kwargs
            )

        # Stage 2: Middle reasoning band [l_start, l_end) - pass 1
        for i in range(l_start, l_end):
            is_lin = (layer_types[i] == "linear_attention")
            if is_lin and pack_zero_mask is not None:
                hidden_states = hidden_states * pack_zero_mask
            lmask = linear_attn_mask if is_lin else causal_mask
            hidden_states = _run_layer(
                self, i, hidden_states, position_embeddings, lmask, text_position_ids, cache1, use_cache, kwargs
            )

        # Stage 2b: Optional damped fixed-point refinement pass(es) (supports both uncached & TwoPassLoopCache!)
        if l_passes >= 2 and get_eta is not None and ((not use_cache) or (cache2 is not None)):
            eta_t = get_eta()
            if eta_t is not None:
                eta = eta_t.to(device=hidden_states.device, dtype=hidden_states.dtype)
                for _ in range(l_passes - 1):
                    h_prev = hidden_states
                    h_next = h_prev
                    pass2_cache = cache2 if use_cache else None
                    for i in range(l_start, l_end):
                        is_lin = (layer_types[i] == "linear_attention")
                        if is_lin and pack_zero_mask is not None:
                            h_next = h_next * pack_zero_mask
                        lmask = linear_attn_mask if is_lin else causal_mask
                        h_next = _run_layer(
                            self, i, h_next, position_embeddings, lmask, text_position_ids, pass2_cache, bool(use_cache and pass2_cache is not None), kwargs, pass_idx=1
                        )
                    hidden_states = h_prev + eta * (h_next - h_prev)

        # Stage 3: Decision readout suffix [l_end, num_layers)
        for i in range(l_end, num_layers):
            is_lin = (layer_types[i] == "linear_attention")
            if is_lin and pack_zero_mask is not None:
                hidden_states = hidden_states * pack_zero_mask
            lmask = linear_attn_mask if is_lin else causal_mask
            hidden_states = _run_layer(
                self, i, hidden_states, position_embeddings, lmask, text_position_ids, cache1, use_cache, kwargs
            )

        hidden_states = self.norm(hidden_states)
        return Qwen3_5ModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    text_model.forward = types.MethodType(_damped_forward, text_model)
