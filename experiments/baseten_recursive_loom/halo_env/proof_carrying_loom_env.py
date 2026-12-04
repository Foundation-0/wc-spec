"""HALO `EnvironmentBase` + MCP Tool Interface for `Proof-Carrying Recursive Loom`.

Directly pluggable into `whitecircle/halo@competition` (`_reset_single`, `_step_single`,
`_grade_episode`, `get_tools_schema`, plus standalone MCP JSON-RPC tool dispatch).
When `halo` is installed in the runtime environment, `build_halo_registered_environment()`
binds cleanly onto `halo.environments.environment_base.EnvironmentBase`; when imported
standalone (zero third-party deps), the identical protocol contract runs deterministically
with zero bare asserts and full `oracle_lock_fs` + `pure_init_purifier` + `loom_gate`
+ `WarpAtomicController` enforcement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable

_STUDY_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _STUDY_SRC not in sys.path:
    sys.path.insert(0, _STUDY_SRC)

import loom_gate as lg
import pure_init_purifier as pip

_LEAN_FENCE_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:lean4?)?\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE)

MCP_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "verify_lean_pure_init",
            "description": "Compile and kernel-verify a Lean 4.36.0 proof inside Oracle-Lock (leanchecker --fresh + #print axioms <= {propext, Quot.sound}).",
            "parameters": {
                "type": "object",
                "properties": {
                    "prelude": {"type": "string"},
                    "signature": {"type": "string"},
                    "theorem_name": {"type": "string"},
                    "proof_body": {"type": "string"},
                },
                "required": ["signature", "theorem_name", "proof_body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "purify_choice_proof",
            "description": "Mechanically rewrite a compiling Classical.choice-leaking Lean 4.36.0 proof into a verified Pure-Init proof and log the self-supervision delta.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prelude": {"type": "string"},
                    "signature": {"type": "string"},
                    "theorem_name": {"type": "string"},
                    "raw_proof": {"type": "string"},
                },
                "required": ["signature", "theorem_name", "raw_proof"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gate_adapter_update",
            "description": "Evaluate a recursive weight delta through weft 2-class BetaEdit + zero-oracle Certified Rank-Growth + warp <5ms rollback controller.",
            "parameters": {
                "type": "object",
                "properties": {
                    "slot_id": {"type": "integer"},
                    "delta_w": {"type": "array"},
                    "anchor_keys": {"type": "array"},
                    "certified_basis": {"type": "array"},
                    "shard_a": {"type": "array"},
                    "shard_b": {"type": "array"},
                },
                "required": ["slot_id", "delta_w"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "warp_rollback",
            "description": "Trigger an immediate <5ms atomic multi-bank rollback (kv_cache, ssm_recurrent, lattice_horizontal_streams) and LoRA slot clear.",
            "parameters": {
                "type": "object",
                "properties": {
                    "slot_id": {"type": "integer"},
                    "reason_codes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["slot_id", "reason_codes"],
            },
        },
    },
)


def get_mcp_tool_schemas() -> list[dict[str, Any]]:
    return [dict(item) for item in MCP_TOOL_SCHEMAS]


def extract_lean_proof_body(action_text: str) -> str:
    m = _LEAN_FENCE_RE.search(action_text)
    if m:
        return m.group(1).strip()
    m2 = _ANY_FENCE_RE.search(action_text)
    if m2:
        return m2.group(1).strip()
    m3 = _UNCLOSED_FENCE_RE.search(action_text)
    if m3:
        return m3.group(1).rstrip("`").strip()
    return action_text.strip()


@dataclass
class ProofCarryingLoomEpisode:
    episode_id: int
    task_id: str
    theorem_name: str
    signature: str
    prelude: str
    messages: list[dict[str, str]] = field(default_factory=list)
    done: bool = False
    turns: int = 0
    raw_passed: bool = False
    purified_passed: bool = False
    purification_delta: dict[str, Any] | None = None
    last_verdict: dict[str, Any] | None = None
    info: dict[str, Any] = field(default_factory=dict)


class ProofCarryingLoomEnvironment:
    """HALO `EnvironmentBase`-compatible multi-turn Lean 4.36.0 Proof-Carrying Loom Env."""

    DEFAULT_MAX_TURNS: int = 2
    requires_answer: bool = False

    def __init__(
        self,
        *,
        max_turns: int = 2,
        enable_mechanical_purifier: bool = True,
        verifier_fn: Callable[..., pip.LeanCheckResult] | None = None,
        warp_controller: lg.WarpAtomicController | None = None,
    ) -> None:
        lg.require_strict_int(max_turns, "max_turns", min_value=1)
        lg.require_gate(
            type(enable_mechanical_purifier) is bool,
            "INVALID_BOOL",
            "enable_mechanical_purifier must be bool",
        )
        self.max_turns = max_turns
        self.enable_mechanical_purifier = enable_mechanical_purifier
        self._verifier_fn = verifier_fn or pip.verify_lean_proof_hardened
        self._warp = warp_controller or lg.WarpAtomicController(sla_ms=5.0)
        self._episodes: dict[int, ProofCarryingLoomEpisode] = {}
        self._next_id = 0

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return get_mcp_tool_schemas()

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> ProofCarryingLoomEpisode:
        ctx = context or {}
        eid = self._next_id
        self._next_id += 1
        msgs = (
            [{"role": "user", "content": prompt}]
            if isinstance(prompt, str)
            else [dict(m) for m in prompt]
        )
        ep = ProofCarryingLoomEpisode(
            episode_id=eid,
            task_id=str(ctx.get("task_id", f"task_{eid}")),
            theorem_name=str(ctx.get("theorem_name", f"thm_{eid}")),
            signature=str(ctx.get("signature", "")),
            prelude=str(ctx.get("prelude", "")),
            messages=msgs,
        )
        self._episodes[eid] = ep
        return ep

    def _step_single(
        self,
        trajectory: ProofCarryingLoomEpisode,
        action: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del context
        trajectory.turns += 1
        trajectory.messages.append({"role": "assistant", "content": action})
        proof_body = extract_lean_proof_body(action)
        check = self._verifier_fn(
            prelude=trajectory.prelude,
            signature=trajectory.signature,
            theorem_name=trajectory.theorem_name,
            proof_body=proof_body,
        )
        trajectory.last_verdict = check.to_dict()
        if check.passed:
            trajectory.raw_passed = True
            trajectory.purified_passed = True
            trajectory.done = True
            obs = f"VERIFIED_PURE_INIT status={check.status} axioms={check.axioms}"
        elif self.enable_mechanical_purifier and check.lean_rc == 0 and check.status == "LEAK_CLASSICAL_CHOICE":
            rescue = pip.purify_choice_leaking_proof(
                prelude=trajectory.prelude,
                signature=trajectory.signature,
                theorem_name=trajectory.theorem_name,
                raw_proof=proof_body,
                raw_check=check,
            )
            if rescue["rescued"]:
                trajectory.purified_passed = True
                trajectory.purification_delta = rescue["delta_cert"]
                trajectory.done = True
                obs = (
                    f"PURIFIED_CHOICE_LEAK rule={rescue['winning_rule_id']} "
                    f"tau_gain_x100={rescue['delta_cert']['tau_gain_x100']}"
                )
            else:
                trajectory.done = trajectory.turns >= self.max_turns
                obs = f"UNRESCUED_CHOICE_LEAK axioms={check.axioms}"
        else:
            trajectory.done = trajectory.turns >= self.max_turns
            obs = f"REJECTED status={check.status} refusals={check.refusal_codes} diag={check.diagnostic[:240]}"

        trajectory.messages.append({"role": "user", "content": obs})
        trajectory.info["turns"] = trajectory.turns
        trajectory.info["raw_passed"] = trajectory.raw_passed
        trajectory.info["purified_passed"] = trajectory.purified_passed
        return {"observation": obs, "done": trajectory.done, "verdict": trajectory.last_verdict}

    def _grade_episode(
        self,
        trajectory: ProofCarryingLoomEpisode,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del context
        if trajectory.raw_passed:
            score = 1.0
            outcome = "raw_pure_init_pass"
        elif trajectory.purified_passed:
            score = 0.5
            outcome = "mechanically_purified_delta"
        else:
            score = 0.0
            outcome = "failed"
        return {
            "reward": score,
            "outcome": outcome,
            "raw_passed": trajectory.raw_passed,
            "purified_passed": trajectory.purified_passed,
            "has_delta": trajectory.purification_delta is not None,
        }


def dispatch_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    warp_controller: lg.WarpAtomicController | None = None,
    verifier_fn: Callable[..., pip.LeanCheckResult] | None = None,
) -> dict[str, Any]:
    """Execute one MCP tool call cleanly with fail-closed validation."""
    lg.require_gate(isinstance(arguments, dict), "INVALID_ARGUMENTS", "arguments must be dict")
    warp = warp_controller or lg.WarpAtomicController(sla_ms=5.0)
    verify = verifier_fn or pip.verify_lean_proof_hardened

    if tool_name == "verify_lean_pure_init":
        res = verify(
            prelude=str(arguments.get("prelude", "")),
            signature=str(arguments["signature"]),
            theorem_name=str(arguments["theorem_name"]),
            proof_body=str(arguments["proof_body"]),
        )
        return {"ok": True, "tool": tool_name, "result": res.to_dict()}

    if tool_name == "purify_choice_proof":
        raw_proof = str(arguments["raw_proof"])
        raw_res = verify(
            prelude=str(arguments.get("prelude", "")),
            signature=str(arguments["signature"]),
            theorem_name=str(arguments["theorem_name"]),
            proof_body=raw_proof,
        )
        rescued = pip.purify_choice_leaking_proof(
            prelude=str(arguments.get("prelude", "")),
            signature=str(arguments["signature"]),
            theorem_name=str(arguments["theorem_name"]),
            raw_proof=raw_proof,
            raw_check=raw_res,
        )
        return {"ok": True, "tool": tool_name, "input_check": raw_res.to_dict(), "result": rescued}

    if tool_name == "gate_adapter_update":
        slot_id = lg.require_strict_int(arguments["slot_id"], "slot_id", min_value=0)
        delta_w = arguments["delta_w"]
        beta_cert = None
        eval_mat = delta_w
        allow_skip_betaedit = arguments.get("allow_skip_betaedit", False)
        lg.require_gate(
            type(allow_skip_betaedit) is bool,
            "INVALID_BOOL",
            "allow_skip_betaedit must be bool",
        )
        if arguments.get("anchor_keys") is not None:
            eval_mat, cert_obj = lg.compile_betaedit_nullspace_patch(
                delta_w,
                arguments["anchor_keys"],
                max_frob_norm=float(arguments.get("max_frob_norm", 50.0)),
                max_anchor_leak=float(arguments.get("max_anchor_leak", 1e-6)),
            )
            beta_cert = asdict(cert_obj)
        else:
            lg.require_gate(
                allow_skip_betaedit,
                "MISSING_ANCHOR_KEYS",
                "anchor_keys required for BetaEdit unless allow_skip_betaedit=True",
            )
        spec = lg.evaluate_certified_rank_growth_gate(
            eval_mat,
            certified_basis=arguments.get("certified_basis"),
            shard_a=arguments.get("shard_a"),
            shard_b=arguments.get("shard_b"),
        )
        digest = hashlib.sha256(
            json.dumps(eval_mat, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        warp.stage_and_activate(slot_id, digest)
        rollback_rec = None
        admit = spec.admit and (beta_cert is None or bool(beta_cert["certified_pass"]))
        if not admit:
            reasons = list(spec.refusal_codes)
            if beta_cert is not None and not beta_cert["certified_pass"]:
                reasons.extend(beta_cert["refusal_codes"])
            rollback_rec = asdict(warp.atomic_rollback(slot_id, reasons))
        return {
            "ok": True,
            "tool": tool_name,
            "admit": admit,
            "adapter_sha256": digest,
            "betaedit_applied": beta_cert is not None,
            "betaedit_cert": beta_cert,
            "spectral_decision": asdict(spec),
            "warp_rollback_receipt": rollback_rec,
        }

    if tool_name == "warp_rollback":
        slot_id = lg.require_strict_int(arguments["slot_id"], "slot_id", min_value=0)
        reasons = [str(r) for r in arguments.get("reason_codes", ["MANUAL_TRIGGER"])]
        rec = warp.atomic_rollback(slot_id, reasons)
        return {"ok": True, "tool": tool_name, "result": asdict(rec)}

    raise lg.LoomGateError("UNKNOWN_MCP_TOOL", f"unsupported MCP tool: {tool_name}")
