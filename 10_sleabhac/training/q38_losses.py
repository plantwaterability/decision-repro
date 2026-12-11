"""Unified decision training losses for Qwen/Qwen3.8-27B:
1. Oracle-rectified soft-target distillation (MiMo-V2.6-Pro-RL 535B + Stockfish exact chess):
   never distills a wrong argmax when an exact ground-truth label exists.
2. Label-smoothed cross-entropy on exact-gold choice / score / noul items.
3. Group listwise ranking (ListNet + pairwise margin) loss for multi-candidate retrieval `noul`
   groups (ToolRet / BRIGHT / sparse retrieval)  -  directly optimizes nDCG@10 without skewing the
   global binary `noul` base rate for PhishNChips / ACOS!
4. Symmetric option-permutation consistency KL loss.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def rectify_soft_probs(
    soft_probs: list[float],
    gold_idx: int | None,
    agree_soft_weight: float = 0.70,
    disagree_soft_weight: float = 0.15,
) -> list[float]:
    """Blend teacher soft distribution with exact gold without ever teaching a wrong argmax."""
    k = len(soft_probs)
    s = [max(0.0, float(x)) for x in soft_probs]
    tot = sum(s)
    if tot <= 1e-12:
        if gold_idx is None:
            return [1.0 / k] * k
        out = [0.0] * k
        out[gold_idx] = 1.0
        return out
    s = [x / tot for x in s]
    if gold_idx is None:
        return s

    pred_idx = max(range(k), key=lambda i: s[i])
    one_hot = [1.0 if i == gold_idx else 0.0 for i in range(k)]
    if pred_idx == gold_idx:
        w = float(agree_soft_weight)
        out = [w * s[i] + (1.0 - w) * one_hot[i] for i in range(k)]
    else:
        # Teacher disagreed with exact oracle gold -> keep 85% gold mass + 15% soft runner-up dark knowledge
        w = float(disagree_soft_weight)
        out = [w * s[i] + (1.0 - w) * one_hot[i] for i in range(k)]
    z = sum(out)
    return [x / z for x in out]


def compute_decision_loss(
    logits: torch.Tensor,
    recs: list[dict],
    label_smoothing: float = 0.02,
    listwise_weight: float = 0.35,
    brier_weight: float = 0.0,
) -> torch.Tensor:
    """Compute weighted per-sample decision loss across a mixed batch of choice/noul/score items.

    If multiple items in `recs` share a non-empty `rank_group_id` with both positive (gold_index==1)
    and negative (gold_index==0) binary `noul` candidates, adds a ListNet + pairwise margin ranking
    loss over their `logit(true) - logit(false)` scores!
    """
    dev = logits.device
    losses = []
    weights = []
    group_items: dict[str, list[tuple[torch.Tensor, float]]] = {}

    for bi, r in enumerate(recs):
        k = len(r["options"])
        z = logits[bi, :k].float()
        log_p = F.log_softmax(z, dim=-1)
        row_w = float(r.get("weight", 1.0))

        # Target construction:
        # 1. Pre-rectified soft distribution (MiMo-535B or Stockfish) if supplied
        soft = r.get("soft_probs")
        soft_w = float(r.get("soft_weight", 0.0))
        gold_multi = r.get("gold_multi")
        gold_probs = r.get("gold_probs")

        if soft is not None and len(soft) == k and soft_w > 0.0:
            t_soft = torch.tensor(soft, device=dev, dtype=torch.float32)
            t_soft = t_soft / t_soft.sum().clamp(min=1e-12)
            if soft_w >= 0.999 or gold_probs is None:
                tgt = t_soft
            else:
                t_gold = torch.tensor(gold_probs[:k], device=dev, dtype=torch.float32)
                t_gold = t_gold / t_gold.sum().clamp(min=1e-12)
                tgt = soft_w * t_soft + (1.0 - soft_w) * t_gold
            # Mild smoothing floor only on pure hard targets
            loss_i = -(tgt * log_p).sum()
            if brier_weight > 0.0:
                p = log_p.exp()
                loss_i = loss_i + float(brier_weight) * ((p - tgt) ** 2).sum()
        elif gold_multi is not None and len(gold_multi) == k and sum(gold_multi) > 1:
            # Marginalized log-sum-exp over all valid gold answers
            mask = torch.tensor([bool(x) for x in gold_multi], device=dev, dtype=torch.bool)
            loss_i = -torch.logsumexp(log_p[mask], dim=-1)
        else:
            t_gold_raw = torch.tensor(gold_probs[:k], device=dev, dtype=torch.float32)
            t_gold_raw = t_gold_raw / t_gold_raw.sum().clamp(min=1e-12)
            t_gold = t_gold_raw
            if label_smoothing > 0.0 and r.get("qtype", "choice") != "noul":
                eps = float(label_smoothing)
                t_gold = (1.0 - eps) * t_gold + eps / float(k)
            loss_i = -(t_gold * log_p).sum()
            if brier_weight > 0.0:
                p = log_p.exp()
                loss_i = loss_i + float(brier_weight) * ((p - t_gold_raw) ** 2).sum()

        losses.append(loss_i * row_w)
        weights.append(row_w)

        gid = r.get("rank_group_id")
        if gid and k == 2 and r.get("_use_listwise", True):
            qt = r.get("qtype", "choice")
            pos_idx = None
            if qt == "noul":
                pos_idx = 1
            else:
                okeys = [str(x).lower() for x in (r.get("option_keys") or [])]
                if "yes" in okeys and "no" in okeys:
                    pos_idx = okeys.index("yes")
                elif "true" in okeys and "false" in okeys:
                    pos_idx = okeys.index("true")
            if pos_idx is not None:
                neg_idx = 1 - pos_idx
                margin = z[pos_idx] - z[neg_idx]  # log P(pos) - log P(neg)
                gp = r.get("gold_probs") or [1.0, 0.0]
                y = float(gp[pos_idx])
                group_items.setdefault(str(gid), []).append((margin, y))

    denom = max(1e-6, sum(weights))
    base_loss = torch.stack(losses).sum() / denom

    # Listwise nDCG surrogate (ListNet + Pairwise Margin) on any retrieval/multi-Q noul groups in batch.
    # Scale by `n_rg_items / len(recs)` so mixed packed batches (e.g. 8 RG + 24 std = 32 items) get the
    # EXACT same step-level listwise weight as standalone 8-item RG micro-batches (never 4x over-weighted!).
    if listwise_weight > 0.0 and group_items:
        rank_losses = []
        n_rg_items = 0
        for items in group_items.values():
            if len(items) < 2:
                continue
            ys = torch.tensor([y for _, y in items], device=dev, dtype=torch.float32)
            if float(ys.max()) <= 0.5 or float(ys.min()) >= 0.5:
                continue
            n_rg_items += len(items)
            ms = torch.stack([m for m, _ in items])
            # ListNet softmax CE over candidates in the query group
            q_tgt = ys / ys.sum().clamp(min=1e-6)
            l_listnet = -(q_tgt * F.log_softmax(ms, dim=-1)).sum()
            # Pairwise softplus margin between every positive and negative in the group
            pos_m = ms[ys > 0.5]
            neg_m = ms[ys <= 0.5]
            diff = pos_m[:, None] - neg_m[None, :]
            l_pair = F.softplus(1.0 - diff).mean()
            rank_losses.append(0.6 * l_listnet + 0.4 * l_pair)
        if rank_losses:
            rg_frac = min(1.0, float(n_rg_items) / float(max(1, len(recs))))
            base_loss = base_loss + float(listwise_weight) * rg_frac * torch.stack(rank_losses).mean()

    return base_loss


def permutation_consistency_loss(
    logits1_detached: torch.Tensor,
    logits2: torch.Tensor,
    perm: list[int],
) -> torch.Tensor:
    """Symmetric KL between canonical logits (detached) and permuted-order logits aligned back."""
    k = len(perm)
    z1 = logits1_detached[:k].float()
    z2_aligned = logits2[:k].float()
    # perm[new_i] = old_i => z1[perm[new_i]] corresponds to z2[new_i]
    idx = torch.tensor(perm, device=z1.device, dtype=torch.long)
    z1_reordered = z1[idx]

    p1 = F.softmax(z1_reordered, dim=-1)
    log_p1 = F.log_softmax(z1_reordered, dim=-1)
    p2 = F.softmax(z2_aligned, dim=-1)
    log_p2 = F.log_softmax(z2_aligned, dim=-1)

    kl_12 = (p1 * (log_p1 - log_p2)).sum()
    kl_21 = (p2 * (log_p2 - log_p1)).sum()
    return 0.5 * (kl_12 + kl_21)
