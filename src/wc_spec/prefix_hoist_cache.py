"""P3: `ft`-Only Zero-Copy `PrefixHoistCache` & `wc-opti` `grpo_tree_plan` Interface."""
from __future__ import annotations
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Sequence
import torch
from wc_spec.grpo_tree_adapter import GrpoTreeSchedule, build_single_group_schedule, expand_kv_zero_copy


@dataclass(frozen=True)
class GRPOTreeSpec:
    """Depth-1 GRPO `NodeTable` schedule aligned with `wc-opti` `grpo_tree_plan`."""
    prompt_len: int; completion_lens: tuple[int, ...]; parents: tuple[int, ...]
    completion_slices: tuple[tuple[int, int], ...]; total_tree_tokens: int
    naive_tokens: int; token_reduction_ratio: float

    def to_wc_opti_plan_dict(self) -> dict[str, Any]:
        return {
            "starts": [0] + [s[0] for s in self.completion_slices], "lengths": [self.prompt_len, *self.completion_lens],
            "parents": list(self.parents), "leaf_spans": [list(s) for s in self.completion_slices],
            "tree_tokens": self.total_tree_tokens, "flat_tokens": self.naive_tokens, "compression_ratio": self.token_reduction_ratio,
        }


def to_wc_opti_group_tuple(prompt_ids: torch.Tensor, completions: Sequence[torch.Tensor]) -> tuple[list[int], list[list[int]]]:
    """Convert `(prompt_ids, completions)` tensors into `wc_opti.grpo_tree_plan` args."""
    return ([int(x) for x in prompt_ids.detach().cpu().reshape(-1).tolist()], [[int(x) for x in c.detach().cpu().reshape(-1).tolist()] for c in completions])


@dataclass(frozen=True)
class HoistedPrefixEntry:
    """Cached frozen early-layer prefix state for one prompt."""
    key: str; prompt_len: int; frozen_layers: int; hidden_states: torch.Tensor
    layer_kv_cache: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()

    def expand_kv(self, group_size: int) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Zero-copy broadcast of every cached layer KV `[1, H, P, D] -> [G, H, P, D]`."""
        return tuple(expand_kv_zero_copy(k, v, group_size) for k, v in self.layer_kv_cache)

    def expand_hidden(self, group_size: int) -> torch.Tensor:
        """Zero-copy broadcast of cached prefix hidden states `[1, P, D] -> [G, P, D]`."""
        return self.hidden_states.expand(group_size, *self.hidden_states.shape[1:])


def build_grpo_tree_spec(prompt_len: int, completion_lens: Sequence[int]) -> GRPOTreeSpec:
    """Build depth-1 star-tree NodeTable (`nodes=[prompt, c_1..c_G]`, `parents=[-1, 0..0]`)."""
    if type(prompt_len) is not int or prompt_len < 1:
        raise ValueError(f"prompt_len must be int >= 1, got {prompt_len!r}")
    c_lens = tuple(int(c) for c in completion_lens)
    if not c_lens or any(c < 1 for c in c_lens):
        raise ValueError("completion_lens must be non-empty positive integers")
    parents, slices, offset = (-1,) + tuple(0 for _ in c_lens), [], prompt_len
    for length in c_lens:
        slices.append((offset, offset + length)); offset += length
    naive = len(c_lens) * prompt_len + sum(c_lens)
    return GRPOTreeSpec(prompt_len, c_lens, parents, tuple(slices), offset, naive, round(naive / float(offset), 6))


class PrefixHoistCache:
    """`ft`-only frozen early-layer (`L0..5` / `L0..9`) zero-copy prefix cache across GRPO rollouts."""

    def __init__(self, *, track_mode: str = "ft", frozen_layers: int = 6, max_entries: int = 256) -> None:
        if track_mode != "ft":
            raise ValueError(f"OPT_TRACK_FORBIDDEN: PrefixHoistCache is strictly ft-only (got {track_mode!r})")
        if type(frozen_layers) is not int or frozen_layers < 1 or type(max_entries) is not int or max_entries < 1:
            raise ValueError(f"frozen_layers and max_entries must be int >= 1, got {frozen_layers!r}, {max_entries!r}")
        self.track_mode, self.frozen_layers, self.max_entries = track_mode, frozen_layers, max_entries
        self._cache: OrderedDict[str, HoistedPrefixEntry] = OrderedDict()
        self.hits, self.misses = 0, 0

    def prompt_key(self, prompt_ids: torch.Tensor) -> str:
        ids = prompt_ids.detach().cpu().to(torch.int64).contiguous()
        h = hashlib.sha256(f"{self.frozen_layers}|{prompt_ids.dtype}|{tuple(ids.shape)}|".encode("ascii"))
        h.update(memoryview(ids.numpy()).tobytes())
        return h.hexdigest()

    def get_or_compute(self, prompt_ids: torch.Tensor, prefix_fn: Callable[[torch.Tensor], Any]) -> HoistedPrefixEntry:
        """Return cached frozen prefix hidden states (and optional KV states) or compute once."""
        key = self.prompt_key(prompt_ids)
        if key in self._cache:
            self._cache.move_to_end(key); self.hits += 1; return self._cache[key]
        self.misses += 1
        with torch.no_grad():
            out = prefix_fn(prompt_ids)
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], tuple):
            h_prompt, kv_cache = out[0].detach(), tuple((k.detach(), v.detach()) for k, v in out[1])
        else:
            h_prompt, kv_cache = out.detach(), ()
        entry = HoistedPrefixEntry(key, int(prompt_ids.shape[-1]), self.frozen_layers, h_prompt, kv_cache)
        self._cache[key] = entry
        if len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
        return entry

    def hoist_grpo_group(
        self, prompt_ids: torch.Tensor, completions: Sequence[torch.Tensor],
        prefix_fn: Callable[[torch.Tensor], Any], suffix_fn: Callable[[HoistedPrefixEntry, torch.Tensor], torch.Tensor],
    ) -> tuple[list[torch.Tensor], GRPOTreeSpec]:
        """Compute frozen prefix ONCE for `G` rollouts and assemble exact full sequences."""
        entry = self.get_or_compute(prompt_ids, prefix_fn)
        tree_spec = build_grpo_tree_spec(int(prompt_ids.shape[-1]), [int(c.shape[-1]) for c in completions])
        outputs = []
        for comp_ids in completions:
            with torch.no_grad():
                h_comp = suffix_fn(entry, comp_ids)
            outputs.append(torch.cat([entry.hidden_states, h_comp], dim=1))
        return outputs, tree_spec

    def hoist_grpo_group_batched(
        self, prompt_ids: torch.Tensor, completions: torch.Tensor | Sequence[torch.Tensor],
        prefix_fn: Callable[[torch.Tensor], Any],
        batched_suffix_fn: Callable[[HoistedPrefixEntry, torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]], torch.Tensor],
        *, materialize_full: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, GRPOTreeSpec]:
        """Zero-copy batched hoisting (`0` deepcopy/repeat): returns `(prefix_view|full, suffix, spec)`."""
        entry = self.get_or_compute(prompt_ids, prefix_fn)
        comp_batch = completions if isinstance(completions, torch.Tensor) else torch.cat(list(completions), dim=0)
        g_size, c_len = int(comp_batch.shape[0]), int(comp_batch.shape[1])
        tree_spec = build_grpo_tree_spec(int(prompt_ids.shape[-1]), [c_len] * g_size)
        expanded_kv = entry.expand_kv(g_size)
        with torch.no_grad():
            h_suffix = batched_suffix_fn(entry, comp_batch, expanded_kv)
        prefix_view = entry.expand_hidden(g_size)
        return (torch.cat((prefix_view, h_suffix), dim=1) if materialize_full else prefix_view), h_suffix, tree_spec

    def hoist_grpo_group_tree(
        self, prompt_ids: torch.Tensor, completions: Sequence[torch.Tensor],
        prefix_fn: Callable[[torch.Tensor], Any], tree_suffix_fn: Callable[[HoistedPrefixEntry, GrpoTreeSchedule], torch.Tensor],
    ) -> tuple[torch.Tensor, GrpoTreeSchedule]:
        """Dispatch shared-prefix `G` completions through a single `wc-opti` star-tree schedule."""
        entry = self.get_or_compute(prompt_ids, prefix_fn)
        p_list, c_lists = to_wc_opti_group_tuple(prompt_ids, completions)
        schedule = build_single_group_schedule(p_list, c_lists)
        with torch.no_grad():
            h_tree = tree_suffix_fn(entry, schedule)
        return h_tree, schedule

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"track_mode": self.track_mode, "frozen_layers": self.frozen_layers, "entries": len(self._cache), "hits": self.hits, "misses": self.misses, "hit_rate": round(self.hits / float(total), 6) if total else 0.0}
