"""Zero-copy split-KV prefix broadcast & `wc-opti` `grpo_tree_plan` adapter for `P3`.

Cures Round-02's `0.163x` Python `DynamicCache` deepcopy/repeat overhead at short `P=328`
via zero-copy prefix KV views (`stride(0) == 0`, unchanged `data_ptr()`), fused split-KV
`bmm` attention, and exact `wc-opti` depth-1 star-tree `NodeTable` schedule/mask parity.
"""
from __future__ import annotations
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GrpoTreeSchedule:
    """Depth-1 star-tree schedule matching `wc_opti.grpo_tree_plan.GrpoTreePlan`."""
    starts: tuple[int, ...]; lengths: tuple[int, ...]; parents: tuple[int, ...]
    input_ids: torch.Tensor; position_ids: torch.Tensor; depth: torch.Tensor
    subtree_end: torch.Tensor; predecessor: torch.Tensor; leaf_count: torch.Tensor
    leaf_spans: tuple[tuple[int, int], ...]; logit_gather_idx: torch.Tensor
    target_ids: torch.Tensor; group_sizes: tuple[int, ...]; flat_tokens: int

    @property
    def tree_tokens(self) -> int:
        return int(self.input_ids.numel())

    @property
    def compression_ratio(self) -> float:
        return 0.0 if self.tree_tokens == 0 else round(self.flat_tokens / float(self.tree_tokens), 6)

    def to_wc_opti_plan_dict(self) -> dict[str, Any]:
        return {"starts": list(self.starts), "lengths": list(self.lengths), "parents": list(self.parents), "leaf_spans": [list(s) for s in self.leaf_spans], "tree_tokens": self.tree_tokens, "flat_tokens": self.flat_tokens, "compression_ratio": self.compression_ratio}


def build_tree_schedule(groups: Sequence[tuple[Sequence[int], Sequence[Sequence[int]]]]) -> GrpoTreeSchedule:
    """Pack `[(prompt, [c_1..c_G]), ...]` into exact `wc-opti` depth-1 NodeTable trees."""
    if not groups:
        raise ValueError("groups must be non-empty")
    starts, lengths, parents, ids, pos, depth, sub_end, pred, leaf_cnt = [], [], [], [], [], [], [], [], []
    leaf_spans, gather, targets, group_sizes, flat_tokens, cursor = [], [], [], [], 0, 0
    for g_idx, (prompt, completions) in enumerate(groups):
        p_len = len(prompt)
        if p_len == 0 or not completions or any(len(c) == 0 for c in completions):
            raise ValueError(f"group {g_idx}: prompt and completions must be non-empty")
        c_lens = [len(c) for c in completions]
        root_node, root_start, root_end = len(starts), cursor, cursor + p_len
        group_end = root_end + sum(c_lens)
        group_sizes.append(len(completions)); flat_tokens += len(completions) * p_len + sum(c_lens)
        starts.append(root_start); lengths.append(p_len); parents.append(-1)
        ids.extend(int(t) for t in prompt); pos.extend(range(p_len)); depth.extend([0] * p_len)
        sub_end.extend([group_end] * p_len); pred.extend([-1, *range(root_start, root_end - 1)]); leaf_cnt.extend([len(completions)] * p_len)
        cursor = root_end
        for comp in completions:
            c_len, c_start, c_end = len(comp), cursor, cursor + len(comp)
            starts.append(c_start); lengths.append(c_len); parents.append(root_node)
            ids.extend(int(t) for t in comp); pos.extend(range(p_len, p_len + c_len)); depth.extend([1] * c_len)
            sub_end.extend([c_end] * c_len); c_preds = [root_end - 1, *range(c_start, c_end - 1)]
            pred.extend(c_preds); gather.extend(c_preds); targets.extend(int(t) for t in comp)
            leaf_cnt.extend([1] * c_len); leaf_spans.append((c_start, c_end)); cursor = c_end
    return GrpoTreeSchedule(
        tuple(starts), tuple(lengths), tuple(parents),
        torch.tensor(ids, dtype=torch.long), torch.tensor(pos, dtype=torch.long), torch.tensor(depth, dtype=torch.long),
        torch.tensor(sub_end, dtype=torch.long), torch.tensor(pred, dtype=torch.long), torch.tensor(leaf_cnt, dtype=torch.long),
        tuple(leaf_spans), torch.tensor(gather, dtype=torch.long), torch.tensor(targets, dtype=torch.long),
        tuple(group_sizes), flat_tokens,
    )


def build_single_group_schedule(prompt_ids: Sequence[int], completions: Sequence[Sequence[int]]) -> GrpoTreeSchedule:
    """Convenience depth-1 schedule builder for one prompt + `G` completions."""
    return build_tree_schedule([(prompt_ids, completions)])


def build_block_causal_tree_mask(schedule: GrpoTreeSchedule) -> torch.Tensor:
    """Exact Halo visibility mask: key `e` visible to query `q` iff `e <= q < subtree_end[e]`."""
    idx = torch.arange(schedule.tree_tokens, dtype=torch.long)
    return (idx[None, :] <= idx[:, None]) & (idx[:, None] < schedule.subtree_end[None, :])


def expand_kv_zero_copy(k_prefix: torch.Tensor, v_prefix: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast `[1, H, P, D]` prefix KV to `[G, H, P, D]` with ZERO bytes copied."""
    if type(group_size) is not int or group_size < 1:
        raise ValueError(f"group_size must be int >= 1, got {group_size!r}")
    if k_prefix.ndim != 4 or v_prefix.ndim != 4 or k_prefix.shape[0] != 1 or v_prefix.shape[0] != 1:
        raise ValueError(f"prefix KV must be [1, H, P, D], got {tuple(k_prefix.shape)} / {tuple(v_prefix.shape)}")
    return k_prefix.expand(group_size, -1, -1, -1), v_prefix.expand(group_size, -1, -1, -1)


def zero_copy_prefix_kv_attention(
    q_suffix: torch.Tensor, k_suffix: torch.Tensor, v_suffix: torch.Tensor,
    k_prefix: torch.Tensor, v_prefix: torch.Tensor,
) -> torch.Tensor:
    """Split-KV causal attention for `[G, H, C, D]` suffixes against uncopied `[1|G, H, P, D]` prefix."""
    g_sz, n_h, c_len, h_dim = q_suffix.shape
    p_len = int(k_prefix.shape[2])
    kp, vp = k_prefix[:1].squeeze(0).float(), v_prefix[:1].squeeze(0).float()
    qf, kf, vf = q_suffix.float(), k_suffix.float(), v_suffix.float()
    scale = 1.0 / math.sqrt(float(h_dim))
    q_flat = qf.transpose(0, 1).reshape(n_h, g_sz * c_len, h_dim)
    s_pref = torch.bmm(q_flat, kp.transpose(1, 2)).reshape(n_h, g_sz, c_len, p_len).transpose(0, 1) * scale
    cmask = torch.triu(torch.ones((c_len, c_len), dtype=torch.bool, device=q_suffix.device), diagonal=1)
    s_suff = (torch.matmul(qf, kf.transpose(-2, -1)) * scale).masked_fill(cmask, float("-inf"))
    probs = torch.softmax(torch.cat((s_pref, s_suff), dim=-1), dim=-1)
    p_pref_flat = probs[..., :p_len].transpose(0, 1).reshape(n_h, g_sz * c_len, p_len)
    out_pref = torch.bmm(p_pref_flat, vp).reshape(n_h, g_sz, c_len, h_dim).transpose(0, 1)
    return (out_pref + torch.matmul(probs[..., p_len:], vf)).to(dtype=q_suffix.dtype)


def tree_star_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, schedule: GrpoTreeSchedule) -> torch.Tensor:
    """Split depth-1 star-tree causal attention on `[H, N_tree, D]`: 0 sibling FLOPs, 0 prefix copy."""
    qf, kf, vf = q.float(), k.float(), v.float()
    out = torch.empty_like(qf)
    scale = 1.0 / math.sqrt(float(qf.shape[-1]))
    for st, ln, par in zip(schedule.starts, schedule.lengths, schedule.parents):
        en = st + ln
        cmask = torch.triu(torch.ones((ln, ln), dtype=torch.bool, device=q.device), diagonal=1)
        if par == -1:
            sc = (torch.matmul(qf[:, st:en], kf[:, st:en].transpose(-2, -1)) * scale).masked_fill(cmask, float("-inf"))
            out[:, st:en] = torch.matmul(torch.softmax(sc, dim=-1), vf[:, st:en])
        else:
            pst, pln = schedule.starts[par], schedule.lengths[par]
            pen = pst + pln
            s_pref = torch.matmul(qf[:, st:en], kf[:, pst:pen].transpose(-2, -1)) * scale
            s_suff = (torch.matmul(qf[:, st:en], kf[:, st:en].transpose(-2, -1)) * scale).masked_fill(cmask, float("-inf"))
            probs = torch.softmax(torch.cat((s_pref, s_suff), dim=-1), dim=-1)
            out[:, st:en] = torch.matmul(probs[..., :pln], vf[:, pst:pen]) + torch.matmul(probs[..., pln:], vf[:, st:en])
    return out.to(dtype=q.dtype)


def score_leaf_logprobs_tree(hidden: torch.Tensor, lm_head_weight: torch.Tensor, schedule: GrpoTreeSchedule) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `lm_head` strictly on leaf completion predictor positions (skipping prompt tokens)."""
    logits = F.linear(hidden.index_select(0, schedule.logit_gather_idx.to(hidden.device)), lm_head_weight).float()
    return F.log_softmax(logits, dim=-1).gather(1, schedule.target_ids.to(hidden.device).unsqueeze(1)).squeeze(1), logits
