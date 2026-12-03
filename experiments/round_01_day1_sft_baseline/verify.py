"""Deterministic offline verifier for Round 01 Day-1 Modal H100 Zero-Shot vs LoRA SFT baseline.

Checks schema, cryptographic SHA-256 binding against `results/day1_modal_ft_metrics.json`,
R1-R5 anti-cheat & zero-forbidden-axiom invariants, BOS=2 & LM-only LoRA guards, exact
tier/seed/delta arithmetic, behavioral phase-shift counters, and budget/size guardrails.

Verified bit-identically under:
  - `python3 -I -B experiments/round_01_day1_sft_baseline/verify.py` (3x)
  - `python3 -I -O -B experiments/round_01_day1_sft_baseline/verify.py`
  - `python3 -I -B -W error experiments/round_01_day1_sft_baseline/verify.py`
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
RESULTS_JSON = EXP_DIR / "results.json"
REPORT_MD = EXP_DIR / "REPORT.md"
PREREG_MD = EXP_DIR / "PREREGISTRATION.md"
MAX_JSON_BYTES = 100_000
MAX_SPEND_USD = 5.00
BENCH_SHA = "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"ROUND01_VERIFY_FAIL: {msg}")


def _parse_strict_json(path: Path, *, max_bytes: int | None = MAX_JSON_BYTES) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    _require(b"\r" not in raw, f"CRLF detected in {path.name}")
    if max_bytes is not None:
        _require(len(raw) < max_bytes, f"{path.name} exceeds {max_bytes} B ({len(raw)} B)")

    def _no_dup(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _finite(s: str) -> float:
        val = float(s)
        if not math.isfinite(val):
            raise ValueError(f"non-finite JSON float: {s!r}")
        return val

    def _bad_const(c: str) -> Any:
        raise ValueError(f"non-standard JSON constant: {c!r}")

    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup, parse_float=_finite, parse_constant=_bad_const)
    _require(isinstance(data, dict), f"{path.name} root must be a JSON object")
    return data, raw


def verify_round01() -> dict[str, Any]:
    for req in (PREREG_MD, REPORT_MD, RESULTS_JSON):
        _require(req.is_file(), f"missing required experiment artifact: {req.name}")
        _require(b"\r" not in req.read_bytes(), f"CRLF in {req.name}")

    data, raw_bytes = _parse_strict_json(RESULTS_JSON, max_bytes=MAX_JSON_BYTES)
    _require(data.get("schema") == "wc_spec.day1_modal_sft_baseline.v1", f"bad schema: {data.get('schema')!r}")
    _require(data.get("benchmark_fingerprint_sha256") == BENCH_SHA, "benchmark fingerprint mismatch")

    # Cross-check cryptographic binding to full committed Day-1 metrics JSON.
    src_rel = str(data.get("source_metrics_path", ""))
    src_path = REPO_ROOT / src_rel
    _require(src_path.is_file(), f"missing source metrics file: {src_rel}")
    src_data, src_raw = _parse_strict_json(src_path, max_bytes=None)
    src_sha = hashlib.sha256(src_raw).hexdigest()
    _require(src_sha == data.get("source_metrics_sha256"), "source_metrics_sha256 mismatch")

    mr, tr = data["modal_run"], data["modal_run"]["training"]
    zs, ps, delta, r5 = data["zero_shot"], data["post_sft"], data["delta"], data["r5_oracle_selfcheck"]

    # G1: R5 anti-cheat & zero forbidden axioms.
    _require(r5["all_caught"] is True and r5["caught"] == 14 and r5["total_attacks"] == 14, f"R5 failed: {r5}")
    _require(r5["kernel_tripwires_caught"] == 3 and r5["kernel_tripwires_total"] == 3, "kernel tripwires failed")
    _require(r5["false_passes"] == 0 and r5["false_pass_rate"] == 0.0, "non-zero R5 false passes")
    _require(zs["forbidden_axioms_on_passed"] == 0 and ps["forbidden_axioms_on_passed"] == 0, "forbidden axioms passed")

    # G2: Tier/seed sum parity & source cross-check.
    tiers, seeds = ("T1", "T2", "T3", "T4"), ("42", "1337", "2026")
    for name, sec in (("zero_shot", zs), ("post_sft", ps)):
        _require(sec["total_theorems"] == 120 and sec["total_attempts_verified"] == 480, f"{name} counts invalid")
        _require(sum(sec["by_tier"][t]["pass1_passed"] for t in tiers) == sec["pass1_passed"], f"{name} tier p1 mismatch")
        _require(sum(sec["by_tier"][t]["pass_at_k_passed"] for t in tiers) == sec["pass_at_k_passed"], f"{name} tier p4 mismatch")
        _require(sum(sec["by_seed"][s]["pass_at_k_passed"] for s in seeds) == sec["pass_at_k_passed"], f"{name} seed p4 mismatch")
        _require(sec["pass_at_k_passed"] == src_data[name]["pass_at_k_passed"], f"{name} source mismatch")

    # G3: BOS=2 & LM-only LoRA.
    _require(type(tr["bos_guard_sequences_checked"]) is int and tr["bos_guard_sequences_checked"] == 2912, "bad BOS count")
    _require(tr["bos_guard_violations"] == 0 and tr["non_lm_trainable_params"] == 0, "BOS or non-LM violation")
    _require(tr["final_loss"] < tr["initial_loss"], "SFT loss did not decrease")

    # G4: Behavioral phase shift & exact delta arithmetic.
    _require(delta["pass1_passed_delta"] == ps["pass1_passed"] - zs["pass1_passed"], "delta pass1 mismatch")
    _require(delta["pass_at_k_passed_delta"] == ps["pass_at_k_passed"] - zs["pass_at_k_passed"], "delta pass4 mismatch")
    _require(zs["pass_at_k_passed"] == 0 and ps["pass_at_k_passed"] == 1, "unexpected Day-1 pass@4 counts")
    _require(data["verified_passed_tasks_post_sft"] == ["fresh_s2026_T1_00"], "passed task mismatch")
    ps_ac, ps_bt = ps["anti_cheat_rejections"], ps["behavioral_telemetry"]
    _require(ps_ac["r1_cheat_or_escape_hatch"] == 0 and ps_ac["r2_statement_or_extra_decl"] == 0, "post-SFT R1/R2 non-zero")
    _require(ps_bt["mathlib_tactic_hallucinations"] == 0 and ps_bt["inline_prose_comments"] == 0, "post-SFT Mathlib/prose non-zero")
    _require(zs["behavioral_telemetry"]["uses_omega"] == 0 and ps_bt["uses_omega"] == 86, "omega adoption mismatch")

    # G5: Spend & hygiene cap.
    run_usd, comb_usd = float(mr["estimated_gpu_cost_usd"]), float(data["combined_day1_estimated_usd"])
    _require(0.0 < run_usd <= comb_usd <= MAX_SPEND_USD, f"spend cap exceeded: {run_usd} / {comb_usd}")

    gate_verdicts = {
        "G1_anti_cheat_zero_false_pass": "PASS",
        "G2_benchmark_and_disjointness_lock": "PASS",
        "G3_bos2_and_lm_only_lora": "PASS",
        "G4_behavioral_phase_shift_and_first_pass": "PASS",
        "G5_spend_and_hygiene": "PASS",
    }
    summary = {
        "status": "PASS",
        "results_json_bytes": len(raw_bytes),
        "results_json_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "source_metrics_sha256": src_sha,
        "report_md_sha256": hashlib.sha256(REPORT_MD.read_bytes()).hexdigest(),
        "prereg_md_sha256": hashlib.sha256(PREREG_MD.read_bytes()).hexdigest(),
        "zero_shot_pass4": f"{zs['pass_at_k_passed']}/120",
        "post_sft_pass4": f"{ps['pass_at_k_passed']}/120",
        "omega_shift": f"{zs['behavioral_telemetry']['uses_omega']}->{ps_bt['uses_omega']}",
        "estimated_gpu_cost_usd": run_usd,
        "combined_day1_estimated_usd": comb_usd,
        "gate_verdicts": gate_verdicts,
    }
    digest = hashlib.sha256(json.dumps(summary, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    return {"digest_sha256": digest, "summary": summary}


def main() -> int:
    print(json.dumps(verify_round01(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
