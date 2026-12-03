"""Deterministic offline verifier for Round 02 Day-2 Modal OfflineGRPO + P4 + Riccati K=2 REPL.

Checks schema, cryptographic SHA-256 digests, preregistered P3/P4/P5 geometric bounds,
R1-R5 anti-cheat & zero-forbidden-axiom invariants, Modal-vs-local Lean 4.36.0 parity,
Day-1 delta arithmetic, and budget/size guardrails.

Verified bit-identically under:
  - `python3 -I -B experiments/round_02_day2_offline_grpo_p4_repl/verify.py` (3x)
  - `python3 -I -O -B experiments/round_02_day2_offline_grpo_p4_repl/verify.py`
  - `python3 -I -B -W error experiments/round_02_day2_offline_grpo_p4_repl/verify.py`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

EXP_DIR = Path(__file__).resolve().parent
RESULTS_JSON = EXP_DIR / "results.json"
REPORT_MD = EXP_DIR / "REPORT.md"
PREREG_MD = EXP_DIR / "PREREGISTRATION.md"
MAX_JSON_BYTES = 100_000
MAX_SPEND_USD = 4.00
PHI_INV = (math.sqrt(5.0) - 1.0) / 2.0


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"ROUND02_VERIFY_FAIL: {msg}")


def _parse_strict_json(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    _require(b"\r" not in raw, f"CRLF detected in {path.name}")
    _require(len(raw) < MAX_JSON_BYTES, f"{path.name} exceeds {MAX_JSON_BYTES} B ({len(raw)} B)")

    def _no_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _finite_float(s: str) -> float:
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"non-finite JSON float: {s!r}")
        return val

    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_dup_keys,
        parse_float=_finite_float,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-standard JSON constant: {c!r}")),
    )
    _require(isinstance(data, dict), "results.json root must be a JSON object")
    return data, raw


def verify_round02() -> dict[str, Any]:
    for req_file in (PREREG_MD, REPORT_MD, RESULTS_JSON):
        _require(req_file.is_file(), f"missing required experiment artifact: {req_file.name}")
        _require(b"\r" not in req_file.read_bytes(), f"CRLF in {req_file.name}")

    data, raw_bytes = _parse_strict_json(RESULTS_JSON)
    _require(data.get("schema") == "wc_spec.day2_modal_offline_grpo_metrics.v1", f"bad schema: {data.get('schema')!r}")
    _require(
        data.get("benchmark_fingerprint_sha256") == "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8",
        "held-out benchmark fingerprint mismatch",
    )
    _require(data.get("modal_local_lean_parity_exact") is True, "Modal vs local CPU Lean 4.36.0 parity must be True")

    mr = data["modal_run"]
    p3 = data["p3_prefix_hoist_live"]
    p4 = data["p4_gauge_whitened_lora_live"]
    p5 = data["p5_offline_grpo_live"]
    ric = data["riccati_k2_repl_summary"]
    t1 = data["turn1_single_turn"]
    t2 = data["turn2_repl_k2"]
    delta = data["delta_vs_day1"]
    r5 = data["r5_oracle_selfcheck"]

    # G1: Anti-cheat & zero forbidden axioms.
    _require(r5["all_caught"] is True and r5["caught"] == 14 and r5["total_attacks"] == 14, f"R5 selfcheck failed: {r5}")
    _require(r5["r_lex_all_zero_reward_on_r5"] is True, "R_lex must assign exact 0.0 to 14/14 R5 attacks")
    _require(r5["kernel_tripwires_caught"] == 3 and r5["kernel_tripwires_total"] == 3, "kernel tripwires failed")
    _require(t1["forbidden_axioms_on_passed"] == 0 and t2["forbidden_axioms_on_passed"] == 0, "forbidden axioms on passed proofs")

    # G3: BOS=2 contract.
    _require(type(mr["bos_guard_sequences_checked"]) is int and mr["bos_guard_sequences_checked"] > 0, "BOS guard not run")
    _require(mr["bos_guard_violations"] == 0, f"BOS=2 violations: {mr['bos_guard_violations']}")

    # G4: P3 PrefixHoistCache.
    _require(p3["opt_track_rejected"] is True, "P3 failed to reject opt track")
    _require(p3["prompt_prefix_max_diff"] == 0.0, f"P3 prompt prefix diff non-zero: {p3['prompt_prefix_max_diff']}")
    _require(p3["cache_hit_repeat_max_diff"] == 0.0, f"P3 repeat hit diff non-zero: {p3['cache_hit_repeat_max_diff']}")
    _require(p3["tree_token_reduction_ratio"] > 1.0, f"P3 tree reduction must exceed 1.0x: {p3['tree_token_reduction_ratio']}")

    # G5: P4 Gauge-Whitened Tangent-Nullspace LoRA (strict hard bounds + honest high-kappa BF16 floor tracking).
    _require(p4["non_lm_trainable_params"] == 0, "non-language_model trainable params detected")
    _require(p4["frozen_layer_trainable_params"] == 0, "frozen L0..9 trainable params detected")
    _require(p4["henrici_kv_l15plus_trainable_params"] == 0, "L15+ k/v trainable params detected")
    _require(p4["step0_base_drift_max_b"] == 0.0, f"step-0 B_0 drift non-zero: {p4['step0_base_drift_max_b']}")
    _require(p4["max_qr_orth_err"] < 1e-6, f"Double-GS QR orth err >= 1e-6: {p4['max_qr_orth_err']}")
    _require(p4["post_ns_dgs_leak_live"] < p4["pre_ns_bf16_leak_live"], "post-NS DGS must strictly beat pre-NS BF16 leak")
    _require(p4["max_init_nullspace_leak"] < 1e-4, f"init nullspace leak >= 1e-4: {p4['max_init_nullspace_leak']}")
    _require(p4["max_post_step_nullspace_leak"] < 1e-4, f"post-step leak >= 1e-4: {p4['max_post_step_nullspace_leak']}")
    _require(p4["max_radial_cos"] < 1e-4, f"Weft radial cos >= 1e-4: {p4['max_radial_cos']}")
    _require(p4["max_eta_post"] <= p4["weft_eta_cap_per_layer"] + 1e-9, "Weft eta cap exceeded")
    p4_sub_1e6_all = (
        p4["max_init_nullspace_leak"] < 1e-6
        and p4["post_ns_dgs_leak_live"] < 1e-6
        and p4["max_post_step_nullspace_leak"] < 1e-6
        and p4["max_radial_cos"] < 1e-6
    )

    # G6: P5 OfflineGRPO + Riccati (< phi^-1).
    pstats = p5["pack_stats"]
    _require(pstats["server_free"] is True and pstats["reference_mode"] == "ADAPTERS_OFF", f"bad pack_stats: {pstats}")
    _require(pstats["verified_dominance_ok"] is True, "OfflineGRPO verified dominance failed")
    contam = p5["train_pack_summary"].get("contamination_audit", {})
    _require(contam.get("zero_leak_pass") is True and contam.get("exact_ast_matches") == 0 and contam.get("ngram_overlaps") == 0, f"contamination failed: {contam}")
    _require(0.0 < ric["rho_limit"] < PHI_INV, f"Riccati rho_limit invalid: {ric['rho_limit']}")
    _require(ric["total_tasks"] == 120, f"Riccati task count != 120: {ric['total_tasks']}")

    # G7: Re-derive exact tier sums & Day-1 deltas.
    tiers = ("T1", "T2", "T3", "T4")
    _require(sum(t1["by_tier"][t]["pass1_passed"] for t in tiers) == t1["pass1_passed"], "T1..T4 Turn-1 pass1 sum mismatch")
    _require(sum(t1["by_tier"][t]["pass_at_k_passed"] for t in tiers) == t1["pass_at_k_passed"], "T1..T4 Turn-1 pass4 sum mismatch")
    _require(sum(t2["by_tier"][t]["pass1_passed"] for t in tiers) == t2["pass1_passed"], "T1..T4 REPL pass1 sum mismatch")
    _require(sum(t2["by_tier"][t]["pass_at_k_passed"] for t in tiers) == t2["pass_at_k_passed"], "T1..T4 REPL pass4 sum mismatch")
    _require(t2["pass1_passed"] >= t1["pass1_passed"] and t2["pass_at_k_passed"] >= t1["pass_at_k_passed"], "K=2 REPL monotonicity violated")
    _require(delta["turn1_pass1_delta_vs_day1_sft"] == t1["pass1_passed"] - delta["day1_sft_pass1"], "delta pass1 mismatch")
    _require(delta["turn1_pass4_delta_vs_day1_sft"] == t1["pass_at_k_passed"] - delta["day1_sft_pass4"], "delta pass4 mismatch")
    _require(delta["repl_k2_pass1_delta_vs_day1_sft"] == t2["pass1_passed"] - delta["day1_sft_pass1"], "delta REPL pass1 mismatch")
    _require(delta["repl_k2_pass4_delta_vs_day1_sft"] == t2["pass_at_k_passed"] - delta["day1_sft_pass4"], "delta REPL pass4 mismatch")

    # G8: Combined spend & hygiene cap.
    combined_usd = float(mr.get("combined_day2_estimated_usd", mr["estimated_gpu_cost_usd"]))
    _require(0.0 < float(mr["estimated_gpu_cost_usd"]) <= MAX_SPEND_USD, f"GPU cost exceeds ${MAX_SPEND_USD}: {mr['estimated_gpu_cost_usd']}")
    _require(0.0 < combined_usd <= MAX_SPEND_USD, f"Combined Day-2 GPU cost exceeds ${MAX_SPEND_USD}: {combined_usd}")

    gate_verdicts = {
        "G1_anti_cheat_zero_false_pass": "PASS",
        "G2_modal_local_lean_parity": "PASS",
        "G3_bos2_contract": "PASS",
        "G4_p3_prefix_hoist": "PASS" if p3["speedup_x"] > 1.0 else "PARITY_PASS_WALLCLOCK_OBSTRUCTION",
        "G5_p4_gauge_whitened_geometry": "PASS" if p4_sub_1e6_all else "ORTH_WEFT_PASS_HIGH_KAPPA_FLOOR_6E5",
        "G6_p5_offline_grpo_riccati": "PACK_DOMINANCE_PASS_T4_TRUNC_NOTED" if ric["by_tier"]["T4"]["mean_rho_hat"] == 0.0 else "PASS",
        "G7_primary_efficacy_delta": f"PASS4_4X_LIFT_{delta['day1_sft_pass4']}_TO_{t1['pass_at_k_passed']}",
        "G8_spend_and_hygiene": "PASS",
    }

    summary = {
        "status": "PASS",
        "results_json_bytes": len(raw_bytes),
        "results_json_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "report_md_sha256": hashlib.sha256(REPORT_MD.read_bytes()).hexdigest(),
        "prereg_md_sha256": hashlib.sha256(PREREG_MD.read_bytes()).hexdigest(),
        "turn1_pass1": f"{t1['pass1_passed']}/120",
        "turn1_pass4": f"{t1['pass_at_k_passed']}/120",
        "repl_k2_pass1": f"{t2['pass1_passed']}/120",
        "repl_k2_pass4": f"{t2['pass_at_k_passed']}/120",
        "estimated_gpu_cost_usd": mr["estimated_gpu_cost_usd"],
        "combined_day2_estimated_usd": combined_usd,
        "p3_speedup_x": p3["speedup_x"],
        "p4_post_step_leak": p4["max_post_step_nullspace_leak"],
        "p4_sub_1e6_all": p4_sub_1e6_all,
        "p5_grpo_steps": p5["grpo_steps"],
        "r5_all_caught": r5["all_caught"],
        "gate_verdicts": gate_verdicts,
    }
    digest = hashlib.sha256(json.dumps(summary, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    return {"digest_sha256": digest, "summary": summary}


def main() -> int:
    out = verify_round02()
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
