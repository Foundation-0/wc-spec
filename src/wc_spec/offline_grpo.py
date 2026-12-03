"""P5b: Server-Free AWS-Safe `OfflineGRPO` Rollout-Pack & Group Advantage Builder."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from wc_spec.r_lex_oracle import R_LEX_PARTIAL_MAX, R_LEX_VERIFIED, RLexScore

REFERENCE_MODE = "ADAPTERS_OFF"
PACK_SCHEMA = "wc_spec.offline_grpo_pack.v1"
_DIAG_TMP_PATH_RE = re.compile(r"[^\s:'\"]+[/\\](Verify\.lean:\d+:\d+:)")


def sanitize_lean_diagnostic(diagnostic: str, *, max_chars: int = 400) -> str:
    """Strip ephemeral tempdir prefixes so OfflineGRPO packs are 100% deterministic & leak-free."""
    return _DIAG_TMP_PATH_RE.sub(r"\1", diagnostic.strip())[:max_chars]


@dataclass(frozen=True)
class OfflineRollout:
    """Single pre-verified rollout stored in a server-free OfflineGRPO pack."""

    task_id: str
    prompt: str
    completion: str
    reward: float
    tier: str
    observed_axioms: tuple[str, ...] = ()
    turn_index: int = 1
    diagnostic: str = ""
    entropy_penalty: float = 0.0

    def __post_init__(self) -> None:
        if not self.task_id.strip() or type(self.turn_index) is not int or self.turn_index < 1:
            raise ValueError(f"invalid task_id/turn_index: {self.task_id!r}, {self.turn_index!r}")
        if not math.isfinite(self.reward) or not (0.0 <= self.reward <= 1.25):
            raise ValueError(f"reward out of bounds [0.0, 1.25]: {self.reward!r}")
        if not math.isfinite(self.entropy_penalty) or self.entropy_penalty < 0.0:
            raise ValueError(f"entropy_penalty must be finite >= 0: {self.entropy_penalty!r}")


@dataclass(frozen=True)
class OfflineGRPOGroup:
    """Group-normalized OfflineGRPO training group for one prompt."""

    task_id: str
    prompt: str
    rollouts: tuple[OfflineRollout, ...]
    advantages: tuple[float, ...]
    mean_reward: float
    std_reward: float
    has_verified: bool

    def to_record(self) -> dict[str, Any]:
        return {
            "schema": PACK_SCHEMA, "server_free": True, "reference_mode": REFERENCE_MODE,
            "task_id": self.task_id, "prompt": self.prompt, "mean_reward": self.mean_reward,
            "std_reward": self.std_reward, "has_verified": self.has_verified, "advantages": list(self.advantages),
            "rollouts": [{**asdict(r), "observed_axioms": list(r.observed_axioms)} for r in self.rollouts],
        }


def rollout_from_r_lex(prompt: str, completion: str, score: RLexScore, *, turn_index: int = 1) -> OfflineRollout:
    """Convert a live `RLexScore` into a server-free `OfflineRollout` record."""
    return OfflineRollout(score.task_id, prompt, completion, score.reward, score.tier, score.verdict.observed_axioms, turn_index, sanitize_lean_diagnostic(score.verdict.error_diagnostic), score.entropy_penalty)


def build_repair_prompt(prompt: str, first_attempt: str, diagnostic: str) -> str:
    """Construct deterministic Turn-2 Lean 4.36.0 diagnostic repair prompt."""
    clean_diag = sanitize_lean_diagnostic(diagnostic) or "Lean 4.36.0 elaboration failed."
    return f"{prompt.rstrip()}\n\n-- Prior attempt failed Lean 4.36.0:\n{first_attempt.rstrip()}\n\n-- First diagnostic:\n{clean_diag}\n\n-- Emit corrected Pure-Init Lean 4.36.0 proof body only:\n"


def compute_group_advantages(
    rewards: Sequence[float], *, eps: float = 1e-8, zero_var_tol: float = 1e-12
) -> tuple[tuple[float, ...], float, float]:
    """Compute exact group-normalized GRPO advantages `(r_i - mu) / (sigma + eps)`."""
    if len(rewards) < 2:
        raise ValueError(f"GRPO group requires >= 2 rollouts, got {len(rewards)}")
    vals = [float(r) for r in rewards]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("all group rewards must be finite")
    n = float(len(vals))
    mu = sum(vals) / n
    std = math.sqrt(sum((v - mu) ** 2 for v in vals) / n)
    if std <= zero_var_tol:
        return tuple(0.0 for _ in vals), round(mu, 6), 0.0
    return tuple(round((v - mu) / (std + eps), 6) for v in vals), round(mu, 6), round(std, 6)


def build_offline_grpo_groups(
    rollouts: Sequence[OfflineRollout], *, min_group_size: int = 2,
    drop_degenerate_groups: bool = True, apply_entropy_penalty: bool = False,
) -> tuple[list[OfflineGRPOGroup], dict[str, Any]]:
    """Pack pre-verified `R_lex` rollouts into server-free `OfflineGRPO` groups."""
    if type(min_group_size) is not int or min_group_size < 2:
        raise ValueError(f"min_group_size must be int >= 2, got {min_group_size!r}")
    buckets: dict[str, list[OfflineRollout]] = {}
    for r in rollouts:
        buckets.setdefault(r.task_id, []).append(r)
    groups: list[OfflineGRPOGroup] = []
    dropped_small, dropped_degenerate, mixed_verified, dominance_ok = 0, 0, 0, True
    for task_id in sorted(buckets):
        items = buckets[task_id]
        if len(items) < min_group_size:
            dropped_small += 1
            continue
        eff = [max(0.0, r.reward - (r.entropy_penalty if apply_entropy_penalty else 0.0)) for r in items]
        advs, mu, std = compute_group_advantages(eff)
        if drop_degenerate_groups and std == 0.0:
            dropped_degenerate += 1
            continue
        has_ver = any(r.reward >= R_LEX_VERIFIED for r in items)
        if has_ver and any(r.reward <= R_LEX_PARTIAL_MAX for r in items):
            mixed_verified += 1
            ver_a = [a for r, a in zip(items, advs) if r.reward >= R_LEX_VERIFIED]
            unv_a = [a for r, a in zip(items, advs) if r.reward <= R_LEX_PARTIAL_MAX]
            if not (min(ver_a) > 0.0 and min(ver_a) > max(unv_a)):
                dominance_ok = False
        groups.append(OfflineGRPOGroup(task_id, items[0].prompt, tuple(items), advs, mu, std, has_ver))
    stats = {
        "schema": PACK_SCHEMA, "server_free": True, "reference_mode": REFERENCE_MODE,
        "groups_kept": len(groups), "dropped_small_groups": dropped_small,
        "dropped_degenerate_groups": dropped_degenerate, "mixed_verified_groups": mixed_verified,
        "verified_dominance_ok": dominance_ok,
    }
    return groups, stats


def save_offline_pack(groups: Sequence[OfflineGRPOGroup], path: Path) -> str:
    """Write canonical LF-only JSONL OfflineGRPO pack and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(g.to_record(), sort_keys=True, ensure_ascii=True) for g in groups]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def load_offline_pack(path: Path) -> list[dict[str, Any]]:
    """Read and validate server-free JSONL OfflineGRPO pack from disk."""
    recs = [json.loads(raw) for raw in path.read_text(encoding="utf-8").splitlines() if raw.strip()]
    if any(not isinstance(obj, Mapping) or obj.get("server_free") is not True for obj in recs):
        raise ValueError("OfflineGRPO pack record must declare server_free=True")
    return [dict(obj) for obj in recs]
