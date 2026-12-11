"""Unified Decision Index Text + Vision Engine for Qwen/Qwen3.8-27B.

Serves BOTH Decision Index Text (`engine(state, questions)`) and Decision Index Vision
(`engine(state, questions, images=[...], prompt={...})`) from ONE single checkpoint:
- Bidirectional full-attention on all 16 full-attention layers (48 Gated DeltaNet layers causal).
- Damped fixed-point mid-layer refinement loop on [loop_start, loop_end) (zero extra backbone params).
- Unified sandwich layout for Text & Vision + 255-way FP32 linear readout head (`readout.safetensors`).
- Concurrent ONNX-GPU PP-OCRv5 (runs asynchronously alongside PIL image resize on Vision rows;
  zero OCR calls on Text rows).
- Multi-question right-padded batching on Text requests (e.g., ToolRet, BRIGHT, ACOS, SATA).
- Optional entropy-gated 2nd pass (`view="reversed"` option reversal on uncertain Text items,
  higher-resolution / reversed option pass on uncertain Vision items) within <1,000 ms on RTX PRO 6000.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q38_layout as LYT
import q38_loop as LOOP
import q38_ocr as OCR
from decision_index.engines.base import Engine as KitEngine, Unsupported


def _normalized_entropy(probs: list[float]) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log(p)
    return h / math.log(k)


class Q38UnifiedEngine(KitEngine):
    name = "q38-unified-27b"
    latency = (
        "CUDA-synchronized in-process request wall time on one GPU (includes image load, "
        "concurrent ONNX PP-OCRv5 on vision rows, model forward pass, and optional entropy-gated 2nd pass)."
    )

    def __init__(
        self,
        model: str,
        device: str = "cuda:0",
        temperature: float | None = None,
        image_root: str | None = None,
        max_len: int = 65536,
        max_pixels: int = LYT.DEFAULT_MAX_PIXELS_SINGLE,
        max_batch_tokens: int = 32768,
        max_batch_size: int = 32,
        batch_multiq: bool = True,
        use_prefix_cache: bool = True,
        ocr_det_dir: str | None = None,
        ocr_rec_dir: str | None = None,
        ocr_device: str = "gpu:0",
        ocr_det_limit: int = 1280,
        ocr_cache_path: str | None = None,
        gate_text_entropy: float = 0.0,
        gate_vis_entropy: float = 0.0,
        gate_vis_highres_pixels: int = 2_359_296,
        loop_passes: int | None = None,
        label: str | None = None,
        **options: Any,
    ):
        super().__init__(**options)
        import torch
        from safetensors.torch import load_file
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        t0 = time.perf_counter()
        self.torch = torch
        self.dev = torch.device(device)
        self.image_root = image_root
        self.max_len = int(max_len)
        self.max_pixels = int(max_pixels)
        self.max_batch_tokens = int(max_batch_tokens)
        self.max_batch_size = int(max_batch_size)
        self.batch_multiq = bool(int(batch_multiq)) if isinstance(batch_multiq, str) else bool(batch_multiq)
        self.use_prefix_cache = bool(int(use_prefix_cache)) if isinstance(use_prefix_cache, str) else bool(use_prefix_cache)
        self.gate_text_entropy = float(gate_text_entropy)
        self.gate_vis_entropy = float(gate_vis_entropy)
        self.gate_vis_highres_pixels = int(gate_vis_highres_pixels)

        ckpt_dir = Path(model)
        cfg_path = ckpt_dir / "q38_config.json"
        self.q38_cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}

        self.proc = AutoProcessor.from_pretrained(str(ckpt_dir))
        LYT.set_processor_pixel_cap(self.proc, max(self.max_pixels, self.gate_vis_highres_pixels))
        self.tok = self.proc.tokenizer
        self.pad_id = int(self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
        if self.q38_cfg.get("codes") and self.q38_cfg.get("code_ids") and len(self.q38_cfg["codes"]) == LYT.N_CODES:
            self.codes = list(self.q38_cfg["codes"])
            self.code_ids = [int(x) for x in self.q38_cfg["code_ids"]]
        else:
            self.codes, self.code_ids = LYT.build_codes(self.tok, LYT.N_CODES)

        self.bidir = bool(self.q38_cfg.get("bidir_full_attn", True))
        self.text_layout = str(self.q38_cfg.get("text_layout", "sandwich"))
        self.use_question_preview = bool(self.q38_cfg.get("use_question_preview", True))
        self.loop_passes = int(loop_passes) if loop_passes is not None else int(self.q38_cfg.get("loop_passes", 1))
        self.loop_start = int(self.q38_cfg.get("loop_start", 24))
        self.loop_end = int(self.q38_cfg.get("loop_end", 44))
        self.temperature = (
            float(temperature)
            if temperature is not None
            else float(self.q38_cfg.get("temperature", 1.0))
        )

        m = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(ckpt_dir), dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
        ).to(self.dev)
        if self.bidir:
            LYT.enable_bidir_on_model(m)

        hidden_size = int(m.config.text_config.hidden_size)
        readout_path = ckpt_dir / "readout.safetensors"
        use_loop = self.loop_passes >= 2
        self.head = LOOP.DecisionReadoutHead(
            hidden_size=hidden_size, n_codes=len(self.codes), use_loop=use_loop
        ).to(self.dev)

        if readout_path.is_file():
            sd = load_file(str(readout_path), device=str(self.dev))
            if "loop_eta_logit" not in sd and use_loop:
                use_loop = False
                self.loop_passes = 1
                self.head = LOOP.DecisionReadoutHead(
                    hidden_size=hidden_size, n_codes=len(self.codes), use_loop=False
                ).to(self.dev)
            self.head.load_state_dict(sd, strict=False)
        else:
            self.head.init_from_lm_head(m.lm_head.weight, self.code_ids, temp=1.0, balance_norms=False)
            if use_loop and "loop_eta" in self.q38_cfg:
                eta = float(self.q38_cfg["loop_eta"])
                ratio = min(0.98, max(0.02, eta / self.head.loop_max_eta))
                with torch.no_grad():
                    self.head.loop_eta_logit.fill_(math.log(ratio / (1.0 - ratio)))

        if use_loop:
            LOOP.install_damped_loop(
                m.model.language_model,
                loop_start=self.loop_start,
                loop_end=self.loop_end,
                loop_passes=self.loop_passes,
                eta_fn=lambda: self.head.current_eta(),
            )

        self.model = m.eval()
        self.backbone = m.model.eval()
        self.head = self.head.eval()
        self.image_token_id = getattr(m.config, "image_token_id", None)

        # Optional OCR (either precomputed cache for offline eval or live concurrent ONNX-GPU PP-OCRv5)
        self.ocr_cache: dict[str, str] | None = None
        self.live_ocr: OCR.LiveOCREngine | None = None
        if ocr_cache_path and Path(ocr_cache_path).is_file():
            self.ocr_cache = OCR.load_ocr_caches([ocr_cache_path])
        elif ocr_det_dir and ocr_rec_dir:
            self.live_ocr = OCR.LiveOCREngine(
                det_dir=ocr_det_dir,
                rec_dir=ocr_rec_dir,
                device=ocr_device,
                det_limit_side_len=int(ocr_det_limit),
            )

        self.provenance = {
            "kind": "in-process",
            "model": str(ckpt_dir),
            "label": label or self.name,
            "bidir_full_attn": self.bidir,
            "text_layout": self.text_layout,
            "loop_passes": self.loop_passes,
            "loop_band": [self.loop_start, self.loop_end] if use_loop else None,
            "loop_eta": round(float(self.head.current_eta().item()), 5) if use_loop else 0.0,
            "temperature": self.temperature,
            "gate_text_entropy": self.gate_text_entropy,
            "gate_vis_entropy": self.gate_vis_entropy,
            "ocr_mode": "cache" if self.ocr_cache is not None else ("live_onnx" if self.live_ocr else "none"),
            "load_seconds": round(time.perf_counter() - t0, 2),
        }

    def synchronize(self) -> None:
        self.torch.cuda.synchronize(self.dev)

    def runtime(self) -> dict:
        return {
            "gpu": self.torch.cuda.get_device_name(self.dev),
            "device": str(self.dev),
            "torch": self.torch.__version__,
        }

    def warmup(self) -> None:
        pass

    def _resolve_image_path(self, ref) -> Path | None:
        if isinstance(ref, (str, Path)):
            p = Path(ref)
            if self.image_root is not None and not p.is_absolute():
                return Path(self.image_root) / p
            return p
        return None

    def _load_pils(self, images, max_pixels: int) -> tuple[list, list[int]]:
        from PIL import Image
        try:
            from decision_index.vision import images as di_img
        except ImportError:
            di_img = None

        per_cap = LYT.per_image_pixel_cap(len(images), single_cap=max_pixels)
        pils, px_meta = [], []
        for ref in images:
            if isinstance(ref, Image.Image):
                im = LYT.resize_to_cap(ref, per_cap)
            elif di_img is not None:
                im = di_img.pil(ref, self.image_root, per_cap).convert("RGB")
                if im.width * im.height > per_cap:
                    im = LYT.resize_to_cap(im, per_cap)
            else:
                p = self._resolve_image_path(ref)
                im = LYT.resize_to_cap(Image.open(p), per_cap)
            pils.append(im)
            px_meta.append(int(im.width * im.height))
        return pils, px_meta

    def _score_text_ids_batch(
        self, seqs: list[list[int]], ks: list[int], prefix_lens: list[int] | None = None
    ) -> list[list[float]]:
        torch = self.torch
        b = len(seqs)
        lm = self.backbone.language_model
        p_lens = prefix_lens or [0] * b
        has_pre = any(0 < p < len(s) for p, s in zip(p_lens, seqs))
        with torch.inference_mode():
            if b == 1:
                t_ids = torch.tensor([seqs[0]], dtype=torch.long, device=self.dev)
                mask_4d = (
                    LYT.build_prefix_bidir_4d_mask([len(seqs[0])], [p_lens[0]], len(seqs[0]), self.dev)
                    if has_pre
                    else None
                )
                with LOOP.full_attn_mask_ctx(lm, mask_4d):
                    out = lm(input_ids=t_ids, use_cache=False)
                h = out.last_hidden_state[0, -1].float()
                z = (self.head(h)[: ks[0]] / self.temperature).cpu().tolist()
                return [z]
            lens = [len(s) for s in seqs]
            max_l = max(lens)
            t_ids = torch.full((b, max_l), self.pad_id, dtype=torch.long, device=self.dev)
            mask = torch.zeros((b, max_l), dtype=torch.long, device=self.dev)
            for i, s in enumerate(seqs):
                L = lens[i]
                t_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=self.dev)
                mask[i, :L] = 1
            mask_4d = LYT.build_prefix_bidir_4d_mask(lens, p_lens, max_l, self.dev) if has_pre else None
            with LOOP.full_attn_mask_ctx(lm, mask_4d):
                out = lm(input_ids=t_ids, attention_mask=mask, use_cache=False)
            idx_b = torch.arange(b, device=self.dev)
            idx_l = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=self.dev)
            hs = out.last_hidden_state[idx_b, idx_l].float()
            zs = (self.head(hs) / self.temperature).cpu()
            return [zs[i, : ks[i]].tolist() for i in range(b)]

    def _score_multiq_shared_prefix(
        self, prefix_ids: list[int], items: list[tuple[str, int, list[int]]]
    ) -> tuple[dict[str, list[float]], int]:
        """Prefill shared prefix ONCE into TwoPassLoopCache, then batch-score all M question suffixes."""
        torch = self.torch
        lm = self.backbone.language_model
        L_p = len(prefix_ids)
        tot_tok = L_p
        logits_map: dict[str, list[float]] = {}

        with torch.inference_mode():
            t_pre = torch.tensor([prefix_ids], dtype=torch.long, device=self.dev)
            pre_out = lm(input_ids=t_pre, use_cache=True)
            pre_cache = pre_out.past_key_values

            # Sort suffixes by length and pack into large GPU batches
            order = sorted(range(len(items)), key=lambda i: len(items[i][2]))
            batches, cur = [], []
            for idx in order:
                it = items[idx]
                sL = len(it[2])
                # Account for KV memory: (L_p + sL) * batch_size
                if cur and (
                    len(cur) >= self.max_batch_size
                    or (L_p + sL) * (len(cur) + 1) > self.max_batch_tokens * 2
                    or sL * (len(cur) + 1) > self.max_batch_tokens
                ):
                    batches.append(cur)
                    cur = [it]
                else:
                    cur.append(it)
            if cur:
                batches.append(cur)

            for batch in batches:
                b = len(batch)
                suf_lens = [len(x[2]) for x in batch]
                max_s = max(suf_lens)
                tot_tok += sum(suf_lens)
                t_suf = torch.full((b, max_s), self.pad_id, dtype=torch.long, device=self.dev)
                for i, x in enumerate(batch):
                    sL = suf_lens[i]
                    t_suf[i, :sL] = torch.tensor(x[2], dtype=torch.long, device=self.dev)

                if isinstance(pre_cache, LOOP.TwoPassLoopCache):
                    c_b = pre_cache.clone_for_batch(b)
                else:
                    c_b = LOOP.TwoPassLoopCache._clone_dynamic_cache(pre_cache, lm.config, b)

                mask_4d = LYT.build_cached_suffix_4d_mask(L_p, suf_lens, max_s, self.dev)
                with LOOP.full_attn_mask_ctx(lm, mask_4d):
                    out = lm(input_ids=t_suf, past_key_values=c_b, use_cache=True)
                idx_b = torch.arange(b, device=self.dev)
                idx_s = torch.tensor([sL - 1 for sL in suf_lens], dtype=torch.long, device=self.dev)
                hs = out.last_hidden_state[idx_b, idx_s].float()
                zs = (self.head(hs) / self.temperature).cpu()
                for i, (qkey, k, _) in enumerate(batch):
                    logits_map[qkey] = zs[i, :k].tolist()
                del c_b, out

        return logits_map, tot_tok

    def _score_vision_single(
        self,
        q_ins: str,
        opt_texts: list[str],
        pils: list,
        ocr_block: str,
        state_text: str,
        options_in_image: bool,
    ) -> tuple[list[float], int, int]:
        torch = self.torch
        prompt = LYT.render_vision_prompt(
            proc=self.proc,
            q_instructions=q_ins,
            opt_texts=opt_texts,
            codes=self.codes,
            n_images=len(pils),
            ocr_block=ocr_block,
            state_text=state_text,
            options_in_image=options_in_image,
        )
        enc = self.proc(text=[prompt], images=pils, return_tensors="pt")
        ntok = int(enc["input_ids"].shape[1])
        img_toks = int((enc["input_ids"][0] == self.image_token_id).sum().item()) if self.image_token_id is not None else 0
        ids = enc["input_ids"].to(self.dev)
        pv = enc["pixel_values"].to(self.dev, dtype=torch.bfloat16) if enc.get("pixel_values") is not None else None
        grid = enc["image_grid_thw"].to(self.dev) if enc.get("image_grid_thw") is not None else None
        mm_tt = enc["mm_token_type_ids"].to(self.dev) if enc.get("mm_token_type_ids") is not None else None
        with torch.inference_mode():
            out = self.backbone(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_tt, use_cache=False)
            h = out.last_hidden_state[0, -1].float()
            z = (self.head(h)[: len(opt_texts)] / self.temperature).cpu().tolist()
        return z, ntok, img_toks

    def __call__(self, state, questions, images=(), prompt=None):
        torch = self.torch
        t0 = time.perf_counter()
        ims = list(images or [])
        state_text = LYT.describe(state)
        pr = prompt or {}
        options_in_image = bool(pr.get("options_in_image", False))

        # Vision request path
        if ims:
            ocr_fut = None
            ocr_block = ""
            ocr_ms = 0.0
            if self.ocr_cache is not None:
                ocr_block = OCR.format_ocr_block([self.ocr_cache.get(str(ref), "") for ref in ims])
            elif self.live_ocr is not None:
                resolved = [self._resolve_image_path(ref) for ref in ims]
                if all(p is not None and p.is_file() for p in resolved):
                    # Run ONNX PP-OCRv5 concurrently while main thread decodes & resizes PIL images for ViT!
                    ocr_fut = self.live_ocr.submit_paths(resolved)

            pils, px_meta = self._load_pils(ims, self.max_pixels)
            if ocr_fut is not None:
                ocr_block, ocr_ms = ocr_fut.result()
            elif self.live_ocr is not None and self.ocr_cache is None and not ocr_block:
                ocr_block, ocr_ms = self.live_ocr.submit_pils(pils).result()

            answers = {}
            tot_tok, tot_img, n_gate = 0, 0, 0
            for qkey, q in questions.items():
                kind = q.get("type")
                if kind not in ("choice", "noul", "score"):
                    raise Unsupported(f"Unsupported question type: {kind!r}")
                keys, opt_texts = LYT.options_of(q)
                k = len(keys)
                if k < 2 or k > len(self.codes):
                    raise Unsupported(f"Option count {k} out of range")
                q_ins = LYT.instructions_of(q)
                z1, ntok, imtok = self._score_vision_single(
                    q_ins, opt_texts, pils, ocr_block, state_text, options_in_image
                )
                tot_tok += ntok
                tot_img += imtok

                z_final = torch.tensor(z1, dtype=torch.float32)
                probs1 = torch.softmax(z_final, dim=-1).tolist()
                if self.gate_vis_entropy > 0.0 and k >= 2 and _normalized_entropy(probs1) >= self.gate_vis_entropy:
                    # Entropy-gated 2nd pass: reversed option order (+ higher res if single image)
                    if len(ims) == 1 and self.gate_vis_highres_pixels > self.max_pixels:
                        pils2, _ = self._load_pils(ims, self.gate_vis_highres_pixels)
                    else:
                        pils2 = pils
                    if kind == "choice" and not options_in_image:
                        rev_opts = list(reversed(opt_texts))
                        z2_rev, ntok2, _ = self._score_vision_single(
                            q_ins, rev_opts, pils2, ocr_block, state_text, False
                        )
                        z2 = torch.tensor(list(reversed(z2_rev)), dtype=torch.float32)
                    else:
                        z2_raw, ntok2, _ = self._score_vision_single(
                            q_ins, opt_texts, pils2, ocr_block, state_text, options_in_image
                        )
                        z2 = torch.tensor(z2_raw, dtype=torch.float32)
                    tot_tok += ntok2
                    # Center logits before averaging to cancel additive shift
                    z_final = 0.5 * (z_final - z_final.mean()) + 0.5 * (z2 - z2.mean())
                    n_gate += 1

                probs = torch.softmax(z_final, dim=-1).tolist()
                dist = {kk: float(p) for kk, p in zip(keys, probs)}
                if kind == "noul":
                    answers[qkey] = {"type": "noul", "noul": min(1.0, max(0.0, dist["true"]))}
                elif kind == "score":
                    answers[qkey] = {
                        "type": "score",
                        "score": float(sum(i * p for i, p in enumerate(probs))),
                        "probabilities": dist,
                        "legend": {str(i): v for i, v in enumerate(q["criteria"])},
                    }
                else:
                    best = max(keys, key=lambda kk: (dist[kk], -keys.index(kk)))
                    answers[qkey] = {"type": "choice", "choice": best, "probabilities": dist}

            self.synchronize()
            raw = {
                "input_tokens": tot_tok,
                "image_tokens": tot_img,
                "image_pixels": px_meta,
                "ocr_ms": round(ocr_ms, 2),
                "gated_passes": n_gate,
                "engine_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return {"model": self.name, "answers": answers, "usage": {"input_tokens": tot_tok}}, raw

        # Text request path:
        # - V6 `ctx_first_shared`: Context -> Question -> Options (zero preview pollution, zero q_ins dup,
        #   bit-exact TwoPassLoopCache shared-prefix on ALL M >= 2 multi-Q requests!)
        # - V1-V5 `sandwich`: backward-compatible sandwich / optional preview path.
        is_ctx_first = (self.text_layout == "ctx_first_shared")
        preview = (
            LYT.question_preview(questions)
            if ((not is_ctx_first) and self.use_question_preview and len(questions) > 1)
            else None
        )
        split_for_cache = bool(is_ctx_first and self.use_prefix_cache and self.batch_multiq and len(questions) >= 2)
        compiled = []
        for qkey, q in questions.items():
            kind = q.get("type")
            if kind not in ("choice", "noul", "score"):
                raise Unsupported(f"Unsupported question type: {kind!r}")
            keys, opt_texts = LYT.options_of(q)
            k = len(keys)
            if k < 2 or k > len(self.codes):
                raise Unsupported(f"Option count {k} out of range")
            q_ins = LYT.instructions_of(q)
            ids, pre_len = LYT.encode_text_prompt_split(
                self.tok,
                state_text,
                q_ins,
                opt_texts,
                self.codes,
                preview_text=preview,
                max_tokens=self.max_len,
                text_layout=self.text_layout,
                split_for_cache=split_for_cache,
            )
            if not ids:
                raise Unsupported(f"Empty prompt for {qkey!r}")
            compiled.append((qkey, q, keys, opt_texts, q_ins, ids, pre_len))

        logits_map: dict[str, list[float]] = {}
        tot_tok = 0
        # Fast path: shared-prefix TwoPassLoopCache when M >= 2 and all questions share the exact prefix
        min_pre_tok = 12 if is_ctx_first else 32
        can_share_prefix = (
            self.use_prefix_cache
            and self.batch_multiq
            and len(compiled) >= 2
            and compiled[0][6] >= min_pre_tok
            and all(c[6] == compiled[0][6] and c[5][: c[6]] == compiled[0][5][: compiled[0][6]] for c in compiled[1:])
        )
        if can_share_prefix:
            L_p = compiled[0][6]
            pre_ids = compiled[0][5][:L_p]
            suf_items = [(c[0], len(c[2]), c[5][L_p:]) for c in compiled]
            logits_map, tot_tok = self._score_multiq_shared_prefix(pre_ids, suf_items)
        else:
            if self.batch_multiq and len(compiled) > 1:
                order = sorted(range(len(compiled)), key=lambda i: len(compiled[i][5]))
                batches, cur = [], []
                for idx in order:
                    it = compiled[idx]
                    L = len(it[5])
                    if cur and (len(cur) >= self.max_batch_size or L * (len(cur) + 1) > self.max_batch_tokens):
                        batches.append(cur)
                        cur = [it]
                    else:
                        cur.append(it)
                if cur:
                    batches.append(cur)
            else:
                batches = [[c] for c in compiled]

            for batch in batches:
                seqs = [c[5] for c in batch]
                ks = [len(c[2]) for c in batch]
                p_lens = [c[6] for c in batch]
                tot_tok += sum(len(s) for s in seqs)
                zs = self._score_text_ids_batch(seqs, ks, prefix_lens=p_lens)
                for c, z in zip(batch, zs):
                    logits_map[c[0]] = z

        # Optional entropy-gated 2nd pass with view="reversed" on uncertain choice questions
        # Skip large multi-Q lists and ultra-long >8k-token prompts to keep RTX PRO 6000 p95 crisp
        n_gate = 0
        if self.gate_text_entropy > 0.0 and len(compiled) <= 4:
            rev_jobs = []
            for c in compiled:
                qkey, q, keys, opt_texts, q_ins, c_ids, _ = c
                if q["type"] != "choice" or len(keys) < 2 or len(c_ids) > 8192:
                    continue
                p1 = torch.softmax(torch.tensor(logits_map[qkey], dtype=torch.float32), dim=-1).tolist()
                if _normalized_entropy(p1) >= self.gate_text_entropy:
                    r_ids, r_pre = LYT.encode_text_prompt_split(
                        self.tok,
                        state_text,
                        q_ins,
                        list(reversed(opt_texts)),
                        self.codes,
                        preview_text=preview,
                        max_tokens=self.max_len,
                        text_layout=self.text_layout,
                        split_for_cache=split_for_cache,
                    )
                    rev_jobs.append((qkey, len(keys), r_ids, r_pre))
            if rev_jobs:
                rev_jobs.sort(key=lambda x: len(x[2]))
                rb, cur = [], []
                for j in rev_jobs:
                    if cur and (len(cur) >= self.max_batch_size or len(j[2]) * (len(cur) + 1) > self.max_batch_tokens):
                        rb.append(cur)
                        cur = [j]
                    else:
                        cur.append(j)
                if cur:
                    rb.append(cur)
                for batch in rb:
                    zs_rev = self._score_text_ids_batch(
                        [x[2] for x in batch], [x[1] for x in batch], prefix_lens=[x[3] for x in batch]
                    )
                    tot_tok += sum(len(x[2]) for x in batch)
                    for (qkey, _, _, _), z_rev in zip(batch, zs_rev):
                        z1 = torch.tensor(logits_map[qkey], dtype=torch.float32)
                        z2 = torch.tensor(list(reversed(z_rev)), dtype=torch.float32)
                        logits_map[qkey] = (0.5 * (z1 - z1.mean()) + 0.5 * (z2 - z2.mean())).tolist()
                        n_gate += 1

        self.synchronize()
        answers = {}
        for qkey, q, keys, _, _, _, _ in compiled:
            z = torch.tensor(logits_map[qkey], dtype=torch.float32)
            probs = torch.softmax(z, dim=-1).tolist()
            dist = {kk: float(p) for kk, p in zip(keys, probs)}
            kind = q["type"]
            if kind == "noul":
                answers[qkey] = {"type": "noul", "noul": min(1.0, max(0.0, dist["true"]))}
            elif kind == "score":
                answers[qkey] = {
                    "type": "score",
                    "score": float(sum(i * p for i, p in enumerate(probs))),
                    "probabilities": dist,
                    "legend": {str(i): v for i, v in enumerate(q["criteria"])},
                }
            else:
                best = max(keys, key=lambda kk: (dist[kk], -keys.index(kk)))
                answers[qkey] = {"type": "choice", "choice": best, "probabilities": dist}

        raw = {
            "input_tokens": tot_tok,
            "gated_passes": n_gate,
            "engine_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return {"model": self.name, "answers": answers, "usage": {"input_tokens": tot_tok}}, raw


Engine = Q38UnifiedEngine
