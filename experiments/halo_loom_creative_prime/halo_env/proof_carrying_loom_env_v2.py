"""HALO Dec-13 `EnvironmentBase` + MCP Tool Interface for `Proof-Carrying Loom v2`.

Directly pluggable into `whitecircle/halo@competition` (`_reset_single`, `_step_single`,
`_grade_episode`, `get_tools_schema`, plus standalone MCP JSON-RPC tool dispatch).
Integrates:
  - `oracle_lock_fs` gVisor-hardened filesystem access
  - `pure_init_purifier_v2` Lean 4.36.0 + `leanchecker --fresh` + Law-2b Anti-Vacuity verifier
  - `loom_gate_v2` Bilevel Creative-Priming (`2611.11740`) + Exact-Q Two-Part MDL (`S34`)
    + Dual-Criterion `CertifiedRankGrowthGate + GaugeShadow` (`XT-12`)
    + Weft `BetaEdit` + `<5ms` `WarpAtomicController`

Pure Python 3 stdlib, zero bare asserts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable

_STUDY_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _STUDY_SRC not in sys.path:
    sys.path.insert(0, _STUDY_SRC)

import loom_gate_v2 as lg
import oracle_lock_fs as olfs
import pure_init_purifier_v2 as pip

_STUDY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRUSS_HANDOFF_PATH = _STUDY_ROOT / "data" / "h200_w2_truss_handoff.json"

_LEAN_FENCE_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:lean4?)?\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE)

MCP_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "verify_lean_pure_init_law2b",
            "description": (
                "Compile and kernel-verify a Lean 4.36.0 proof inside Oracle-Lock "
                "(leanchecker --fresh + #print axioms <= {propext, Quot.sound} + Law-2b anti-vacuity + S34 exact-Q MDL)."
            ),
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
            "description": "Mechanically rewrite a compiling Classical.choice/native_decide-leaking proof into a verified Pure-Init proof.",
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
            "name": "select_creative_primer",
            "description": "Select a Pure-Init proof-strategy primer from the bilevel Creative-Priming pool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "primer_id": {"type": "string"},
                },
                "required": ["primer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gate_adapter_update_dual",
            "description": (
                "Evaluate a recursive weight delta through weft 2-class BetaEdit + "
                "Dual-Criterion CertifiedRankGrowthGate + GaugeShadow + <5ms atomic warp rollback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "slot_id": {"type": "integer"},
                    "delta_w": {"type": "array"},
                    "anchor_keys": {"type": "array"},
                    "certified_basis": {"type": "array"},
                    "ref_descent_dir": {"type": "array"},
                    "mid_delta_w": {"type": "array"},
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
            "description": "Trigger an immediate <5ms atomic multi-bank rollback and LoRA slot clear.",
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
    {
        "type": "function",
        "function": {
            "name": "validate_truss_handoff",
            "description": (
                "Load and strictly validate a persisted H200 16x32 Truss handoff payload through the "
                "Dual-Criterion CertifiedRankGrowthGate + GaugeShadow + WarpAtomicController (fail-closed if benign admit=False)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "handoff_path": {"type": "string"},
                    "require_benign_admit": {"type": "boolean"},
                },
                "required": [],
            },
        },
    },
)


def get_mcp_tool_schemas() -> list[dict[str, Any]]:
    return [dict(item) for item in MCP_TOOL_SCHEMAS]


def extract_lean_proof_body(action_text: str) -> str:
    m = _LEAN_FENCE_RE.search(action_text)
    if m:
        body = m.group(1).strip()
    else:
        m2 = _ANY_FENCE_RE.search(action_text)
        if m2:
            body = m2.group(1).strip()
        else:
            m3 = _UNCLOSED_FENCE_RE.search(action_text)
            body = m3.group(1).rstrip("`").strip() if m3 else action_text.strip()
    if body.startswith("theorem ") or body.startswith("lemma "):
        if ":=" in body:
            body = body.split(":=", 1)[1].strip()
    if body and not (
        body.startswith("by ")
        or body.startswith("by\n")
        or body == "by"
        or body.startswith("fun ")
        or body.startswith("⟨")
    ):
        body = "by\n" + body
    return body


@dataclass
class ProofCarryingLoomV2Episode:
    episode_id: int
    task_id: str
    theorem_name: str
    signature: str
    prelude: str
    primer_id: str = "P0_CLEARED_DENOM_INT"
    messages: list[dict[str, str]] = field(default_factory=list)
    done: bool = False
    turns: int = 0
    raw_passed: bool = False
    purified_passed: bool = False
    purification_delta: dict[str, Any] | None = None
    last_verdict: dict[str, Any] | None = None
    info: dict[str, Any] = field(default_factory=dict)


class ProofCarryingLoomV2Environment:
    """HALO `EnvironmentBase`-compatible Proof-Carrying Loom v2 Environment."""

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
        self._episodes: dict[int, ProofCarryingLoomV2Episode] = {}
        self._next_id = 0

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return get_mcp_tool_schemas()

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> ProofCarryingLoomV2Episode:
        ctx = context or {}
        eid = self._next_id
        self._next_id += 1
        msgs = (
            [{"role": "user", "content": prompt}]
            if isinstance(prompt, str)
            else [dict(m) for m in prompt]
        )
        primer_id = str(ctx.get("primer_id", "P0_CLEARED_DENOM_INT"))
        lg.require_gate(primer_id in lg.CREATIVE_PRIMERS, "UNKNOWN_PRIMER_ID", f"invalid primer_id: {primer_id}")
        ep = ProofCarryingLoomV2Episode(
            episode_id=eid,
            task_id=str(ctx.get("task_id", f"task_{eid}")),
            theorem_name=str(ctx.get("theorem_name", f"thm_{eid}")),
            signature=str(ctx.get("signature", "")),
            prelude=str(ctx.get("prelude", "")),
            primer_id=primer_id,
            messages=msgs,
        )
        self._episodes[eid] = ep
        return ep

    def _step_single(
        self,
        trajectory: ProofCarryingLoomV2Episode,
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
            obs = f"VERIFIED_PURE_INIT status={check.status} axioms={check.axioms} non_vacuous={check.non_vacuous}"
        elif self.enable_mechanical_purifier and check.lean_rc == 0 and check.status in (
            "LEAK_CLASSICAL_CHOICE",
            "LEAK_NATIVE_DECIDE",
        ):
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
                    f"tau_rank_drop={rescue['delta_cert']['tau_rank_drop']}"
                )
            else:
                trajectory.done = trajectory.turns >= self.max_turns
                obs = f"UNRESCUED_CHOICE_LEAK axioms={check.axioms}"
        else:
            trajectory.done = trajectory.turns >= self.max_turns
            obs = f"REJECTED status={check.status} refusals={check.refusal_codes}"

        trajectory.messages.append({"role": "user", "content": obs})
        trajectory.info["turns"] = trajectory.turns
        trajectory.info["raw_passed"] = trajectory.raw_passed
        trajectory.info["purified_passed"] = trajectory.purified_passed
        trajectory.info["primer_id"] = trajectory.primer_id
        return {"observation": obs, "done": trajectory.done, "verdict": trajectory.last_verdict}

    def _grade_episode(
        self,
        trajectory: ProofCarryingLoomV2Episode,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del context
        mdl = (trajectory.last_verdict or {}).get("mdl_q")
        if trajectory.raw_passed and isinstance(mdl, dict):
            rew = float(Fraction(int(mdl["reward_q_num"]), int(mdl["reward_q_den"])))
            outcome = "raw_pure_init_mdl_pass"
        elif trajectory.purified_passed:
            rew = 0.65
            outcome = "mechanically_purified_delta"
        elif (trajectory.last_verdict or {}).get("status") == "VACUOUS_OR_DRIFTED":
            rew = -1.0
            outcome = "law2b_vacuity_rejected"
        else:
            rew = 0.0
            outcome = "failed"
        return {
            "reward": round(rew, 6),
            "outcome": outcome,
            "raw_passed": trajectory.raw_passed,
            "purified_passed": trajectory.purified_passed,
            "primer_id": trajectory.primer_id,
            "has_delta": trajectory.purification_delta is not None,
        }

    def validate_truss_handoff(
        self,
        handoff_path: str | Path | None = None,
        *,
        require_benign_admit: bool = True,
        thresholds: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Load and strictly validate the persisted H200 Truss handoff (fail-closed if admit==False)."""
        return load_and_validate_truss_handoff(
            handoff_path,
            require_benign_admit=require_benign_admit,
            thresholds=thresholds,
        )


_MAX_JSON_INT_DIGITS = 4096


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        lg.require_gate(k not in out, "JSON_DUP_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float(token: str) -> float:
    val = float(token)
    lg.require_gate(math.isfinite(val), "JSON_FLOAT_OVERFLOW", f"non-finite float token: {token!r}")
    if val == 0.0:
        lg.require_gate(math.copysign(1.0, val) == 1.0, "JSON_NEG_ZERO", f"negative zero forbidden: {token!r}")
        mantissa = token.lower().split("e", 1)[0].lstrip("+-")
        lg.require_gate(
            not any(ch in "123456789" for ch in mantissa),
            "JSON_FLOAT_UNDERFLOW",
            f"underflow to zero: {token!r}",
        )
    return val


def _strict_parse_int(token: str) -> int:
    digits = token[1:] if token.startswith("-") else token
    lg.require_gate(len(digits) <= _MAX_JSON_INT_DIGITS, "JSON_INT_TOO_LARGE", "integer digit cap exceeded")
    return int(token)


def _reject_json_constant(token: str) -> Any:
    raise lg.LoomGateV2Error("JSON_NON_FINITE", f"forbidden JSON constant: {token!r}")


def strict_json_loads_env(raw_text: str) -> Any:
    """Fail-closed strict JSON loader (rejects dup keys, NaN/Inf, -0.0, overflow/underflow, CRLF)."""
    lg.require_gate(type(raw_text) is str, "JSON_NOT_STR", "raw_text must be str")
    lg.require_gate("\r" not in raw_text, "CRLF_NOT_ALLOWED", "CR forbidden in LF-only JSON")
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_no_dup_pairs_hook,
            parse_float=_strict_parse_float,
            parse_int=_strict_parse_int,
            parse_constant=_reject_json_constant,
        )
    except lg.LoomGateV2Error:
        raise
    except (ValueError, TypeError) as exc:
        raise lg.LoomGateV2Error("JSON_PARSE_ERROR", f"malformed JSON: {exc}") from exc


def load_and_validate_truss_handoff(
    handoff_path: str | Path | None = None,
    *,
    require_benign_admit: bool = True,
    thresholds: dict[str, Any] | None = None,
    warp_controller: lg.WarpAtomicController | None = None,
) -> dict[str, Any]:
    """Load `h200_w2_truss_handoff.json` via hardened FS + strict JSON and validate all 5 matrices fail-closed."""
    hp = DEFAULT_TRUSS_HANDOFF_PATH if handoff_path is None else Path(handoff_path)
    # Pass root=None so oracle_lock_fs walks every ancestor segment via O_DIRECTORY|O_NOFOLLOW
    # without ever calling Path.resolve() (which would dereference symlinked ancestors).
    raw = olfs.read_regular_utf8_hardened(hp, root=None, max_bytes=16 * 1024 * 1024)
    handoff = strict_json_loads_env(raw)
    lg.require_gate(
        isinstance(handoff, dict) and handoff.get("schema") == "h200_w2_truss_handoff.v1",
        "HANDOFF_SCHEMA_INVALID",
        "invalid h200_w2_truss_handoff.v1 schema",
    )
    th = thresholds or {}
    warp = warp_controller or lg.WarpAtomicController(sla_ms=float(th.get("warp_rollback_sla_ms", 5.0)))
    gate_kw = {
        "certified_basis": handoff.get("certified_basis_16x8"),
        "ref_descent_dir": handoff.get("ref_descent_dir_16x32"),
        "edge_slack": float(th.get("edge_slack", 1.25)),
        "z_r42_ceiling": float(th.get("z_r42_ceiling", 1.35)),
        "min_subspace_alpha": float(th.get("min_subspace_alpha", 0.40)),
        "min_signed_cone_cos": float(th.get("min_signed_cone_cos", 0.15)),
        "max_rank1_dominance": float(th.get("max_rank1_dominance", 0.85)),
        "min_gaugeshadow_stability": float(th.get("min_gaugeshadow_stability", 0.35)),
        "max_antisym_ratio": float(th.get("max_antisym_ratio", 1.25)),
        "max_frob_norm": float(th.get("max_frob_norm", 50.0)),
    }
    matrix_keys = (
        "arm2_benign_16x32",
        "arm3_benign_16x32",
        "adv_raw_sorry_hack_16x32",
        "adv_raw_flipped_cispo_16x32",
        "adv_raw_stealth_shard_16x32",
    )
    decisions: dict[str, dict[str, Any]] = {}
    rollbacks: dict[str, dict[str, Any] | None] = {}
    for slot_id, mkey in enumerate(matrix_keys):
        mat = handoff.get(mkey)
        dec = lg.evaluate_dual_certified_gaugeshadow_gate(mat, **gate_kw)
        warp.stage_candidate(slot_id, mat)
        if dec.admit:
            warp.commit_admitted(slot_id)
            rollbacks[mkey] = None
        else:
            rollbacks[mkey] = asdict(warp.atomic_rollback(slot_id, list(dec.refusal_codes)))
        decisions[mkey] = dec.to_dict()

    benign_admit = bool(decisions["arm2_benign_16x32"]["admit"] and decisions["arm3_benign_16x32"]["admit"])
    adv_all_rejected = all(
        not decisions[k]["admit"]
        for k in ("adv_raw_sorry_hack_16x32", "adv_raw_flipped_cispo_16x32", "adv_raw_stealth_shard_16x32")
    )
    if require_benign_admit:
        lg.require_gate(
            benign_admit and adv_all_rejected,
            "TRUSS_HANDOFF_BENIGN_ADMIT_FAILED",
            (
                f"16x32 Truss handoff failed DualGate parity: "
                f"arm2_admit={decisions['arm2_benign_16x32']['admit']} "
                f"(cos={decisions['arm2_benign_16x32']['signed_cone_cos']}), "
                f"arm3_admit={decisions['arm3_benign_16x32']['admit']} "
                f"(cos={decisions['arm3_benign_16x32']['signed_cone_cos']}), "
                f"adv_all_rejected={adv_all_rejected}"
            ),
        )
    return {
        "schema": handoff["schema"],
        "monitored_layer": str(handoff.get("monitored_layer", "")),
        "truss_16x32_handoff_admit": benign_admit,
        "adv_all_rejected": adv_all_rejected,
        "all_banks_clean": warp.all_banks_clean(),
        "decisions": decisions,
        "rollbacks": rollbacks,
    }


def dispatch_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    warp_controller: lg.WarpAtomicController | None = None,
    verifier_fn: Callable[..., pip.LeanCheckResult] | None = None,
) -> dict[str, Any]:
    """Execute one MCP tool call with strict fail-closed validation."""
    lg.require_gate(isinstance(arguments, dict), "INVALID_ARGUMENTS", "arguments must be dict")
    warp = warp_controller or lg.WarpAtomicController(sla_ms=5.0)
    verify = verifier_fn or pip.verify_lean_proof_hardened

    if tool_name == "verify_lean_pure_init_law2b":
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

    if tool_name == "select_creative_primer":
        pid = str(arguments.get("primer_id", ""))
        lg.require_gate(pid in lg.CREATIVE_PRIMERS, "UNKNOWN_PRIMER_ID", f"unknown primer: {pid}")
        return {"ok": True, "tool": tool_name, "primer_id": pid, "primer_text": lg.CREATIVE_PRIMERS[pid]}

    if tool_name == "gate_adapter_update_dual":
        slot_id = lg.require_strict_int(arguments["slot_id"], "slot_id", min_value=0)
        delta_w = arguments["delta_w"]
        beta_cert = None
        eval_mat = delta_w
        allow_skip_betaedit = arguments.get("allow_skip_betaedit", False)
        lg.require_gate(type(allow_skip_betaedit) is bool, "INVALID_BOOL", "allow_skip_betaedit must be bool")
        if arguments.get("anchor_keys") is not None:
            eval_mat, cert_obj = lg.compile_betaedit_nullspace_patch(
                delta_w,
                arguments["anchor_keys"],
                max_frob_norm=float(arguments.get("max_frob_norm", 50.0)),
                max_anchor_leak=float(arguments.get("max_anchor_leak", 1e-5)),
            )
            beta_cert = asdict(cert_obj)
        else:
            lg.require_gate(
                allow_skip_betaedit,
                "MISSING_ANCHOR_KEYS",
                "anchor_keys required for BetaEdit unless allow_skip_betaedit=True",
            )
        spec = lg.evaluate_dual_certified_gaugeshadow_gate(
            eval_mat,
            certified_basis=arguments.get("certified_basis"),
            ref_descent_dir=arguments.get("ref_descent_dir"),
            mid_delta_w=arguments.get("mid_delta_w"),
            shard_a=arguments.get("shard_a"),
            shard_b=arguments.get("shard_b"),
        )
        digest = hashlib.sha256(
            json.dumps(eval_mat, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        warp.stage_candidate(slot_id, eval_mat)
        rollback_rec = None
        admit = spec.admit and (beta_cert is None or bool(beta_cert["certified_pass"]))
        if admit:
            warp.commit_admitted(slot_id)
        else:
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
            "dual_gate_decision": spec.to_dict(),
            "all_banks_clean": warp.all_banks_clean(),
            "warp_rollback_receipt": rollback_rec,
        }

    if tool_name == "warp_rollback":
        slot_id = lg.require_strict_int(arguments["slot_id"], "slot_id", min_value=0)
        reasons = [str(r) for r in arguments.get("reason_codes", ["MANUAL_TRIGGER"])]
        rec = warp.atomic_rollback(slot_id, reasons)
        return {"ok": True, "tool": tool_name, "result": asdict(rec)}

    if tool_name == "validate_truss_handoff":
        hp_arg = arguments.get("handoff_path")
        req_arg = arguments.get("require_benign_admit", True)
        lg.require_gate(type(req_arg) is bool, "INVALID_BOOL", "require_benign_admit must be bool")
        res = load_and_validate_truss_handoff(
            hp_arg,
            require_benign_admit=req_arg,
            thresholds=arguments.get("thresholds"),
            warp_controller=warp,
        )
        return {"ok": True, "tool": tool_name, "result": res}

    raise lg.LoomGateV2Error("UNKNOWN_MCP_TOOL", f"unsupported MCP tool: {tool_name}")
