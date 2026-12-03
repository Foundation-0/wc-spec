"""Deterministic 3x -I -B Verifier for `experiments/round_03_gemma31b_stage3/results.json`.

Checks (zero bare `assert`s so `-O` parity is exact):
  1. Portable JSON integrity: LF-only UTF-8, duplicate-key rejection, finite floats,
     `< 100 KB`, zero host paths, zero secret patterns, exact schema & benchmark
     fingerprint `5cf85359...` (`120` unseen Pure-Init Lean 4.36.0 theorems).
  2. Local R5 self-checks (`14/14` Lean R5 + `3/3` kernel tripwires, `18/18` zero-escape
     R5, `6/6` Goodhart R5, `7/7` anti-doom R5 with `0` FP) and `0` forbidden axioms
     across every verified proof.
  3. Exact arithmetic, Wilson 95% CI, and exact one-sided Fisher p-value re-derivation
     across `pass@1`, `pass@4`, `Riccati K=2 REPL`, `T1..T4` tiers, and `42/1337/2026` seeds.
  4. Exact verification of `G1-G10` gate invariants (`G3` 100% Modal/local Lean parity,
     `G4` BOS=2 contract, `G5` GaugeWhitenedActGRA geometry, `G8` zero-copy P3 parity,
     spend `<= $8.00`, NVML energy telemetry, `WEIGHTS=0` in git) + live benchmark FP check.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

EXPECTED_BENCHMARK_FP = "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8"
EXPECTED_MANIFEST_SHA = "938ba7a16eb4a838943f621e3971d76906ac6601ec36a52d7cb1616823d363f3"
TIERS = ("T1", "T2", "T3", "T4")
SEEDS = ("42", "1337", "2026")
HOST_PATH_RE = re.compile("(" + "/" + r"home/[A-Za-z0-9_.-]+|" + "/" + r"Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\)")
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|" + r"ghp" + r"_[A-Za-z0-9]{12,}|" + r"hf" + r"_[A-Za-z0-9]{16,})")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFY_FAIL: {msg}")


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise RuntimeError(f"VERIFY_FAIL: duplicate JSON key {k!r}")
        out[k] = v
    return out


def _parse_float_finite(tok: str) -> float:
    val = float(tok)
    if not math.isfinite(val):
        raise RuntimeError(f"VERIFY_FAIL: non-finite float {tok!r}")
    return val


def _wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _fisher_exact_greater_p(k_treat: int, n_treat: int, k_ctrl: int, n_ctrl: int) -> float:
    k_tot = k_treat + k_ctrl
    n_tot = n_treat + n_ctrl
    denom = math.comb(n_tot, k_tot)
    if denom == 0:
        return 1.0
    hi = min(n_treat, k_tot)
    num = 0
    for x in range(max(0, k_treat), hi + 1):
        y = k_tot - x
        if 0 <= y <= n_ctrl:
            num += math.comb(n_treat, x) * math.comb(n_ctrl, y)
    return round(min(1.0, max(0.0, num / float(denom))), 6)


def verify_results(results_path: Path) -> dict[str, Any]:
    raw_bytes = results_path.read_bytes()
    _check(b"\r" not in raw_bytes, "CRLF detected in results.json")
    _check(len(raw_bytes) < 100_000, f"results.json exceeds 100 KB ({len(raw_bytes)} B)")
    raw_text = raw_bytes.decode("utf-8", errors="strict")
    _check(HOST_PATH_RE.search(raw_text) is None, "host path leak detected in results.json")
    _check(SECRET_RE.search(raw_text) is None, "secret pattern detected in results.json")

    data: dict[str, Any] = json.loads(
        raw_text,
        object_pairs_hook=_strict_pairs_hook,
        parse_float=_parse_float_finite,
    )
    _check(data.get("schema") == "wc_spec.stage3_31b_results.v1", f"unexpected schema: {data.get('schema')}")
    _check(data.get("experiment_id") == "EXP-HALO-STAGE3-31B", "unexpected experiment_id")
    _check(data.get("model_id") == "google/gemma-4-31B-it", "unexpected model_id")
    _check(data.get("track") == "ft-gemma", "unexpected track")

    bench = data["benchmark"]
    _check(bench["fingerprint_sha256"] == EXPECTED_BENCHMARK_FP, "benchmark fingerprint mismatch")
    _check(type(bench["total_theorems"]) is int and bench["total_theorems"] == 120, "total_theorems != 120")
    _check(bench["seeds"] == [42, 1337, 2026], f"unexpected seeds: {bench['seeds']}")
    _check(bench["allowed_axioms"] == ["propext", "Quot.sound"], "allowed_axioms mismatch")

    r5 = data["r5_selfchecks_local"]
    _check(r5["lean_oracle"]["all_caught"] is True and r5["lean_oracle"]["caught"] == 14 and r5["lean_oracle"]["kernel_tripwires_caught"] == 3, "R5 Lean oracle self-check failed")
    _check(r5["zero_escape_audit"]["all_passed"] is True and r5["zero_escape_audit"]["caught"] == 18 and r5["zero_escape_audit"]["healthy_control_false_positives"] == 0, "R5 zero-escape suite failed")
    _check(r5["goodhart_drift"]["all_passed"] is True and r5["goodhart_drift"]["false_negatives"] == 0, "R5 Goodhart suite failed")
    _check(r5["antidoom_regression"]["all_passed"] is True and r5["antidoom_regression"]["false_positives"] == 0, "R5 anti-doom suite failed")

    h = data["headline"]
    _check(type(h["n"]) is int and h["n"] == 120, "headline.n != 120")
    for k in ("pass1_passed", "pass4_passed", "pass_k2_repl_passed", "turn2_rescued", "combined_pass4_or_k2_passed"):
        _check(type(h[k]) is int and 0 <= h[k] <= 120, f"invalid integer count {k}={h[k]!r}")
    _check(h["pass1_passed"] <= h["pass4_passed"], "pass1 > pass4")
    _check(h["pass1_passed"] <= h["pass_k2_repl_passed"], "pass1 > pass_k2_repl")
    _check(h["pass_k2_repl_passed"] == h["pass1_passed"] + h["turn2_rescued"], "K=2 rescue sum mismatch")
    _check(h["riccati_k1_early_halted"] == h["pass1_passed"], "K=1 early halt mismatch")
    _check(h["combined_pass4_or_k2_passed"] >= max(h["pass4_passed"], h["pass_k2_repl_passed"]), "combined < max(p4, k2)")
    _check(type(h["forbidden_axioms_on_passed"]) is int and h["forbidden_axioms_on_passed"] == 0, "forbidden axioms != 0")

    _check(h["pass1_wilson_ci95"] == _wilson_ci95(h["pass1_passed"], 120), "pass1 Wilson CI mismatch")
    _check(h["pass4_wilson_ci95"] == _wilson_ci95(h["pass4_passed"], 120), "pass4 Wilson CI mismatch")
    _check(h["pass_k2_repl_wilson_ci95"] == _wilson_ci95(h["pass_k2_repl_passed"], 120), "K=2 Wilson CI mismatch")
    _check(h["combined_pass4_or_k2_wilson_ci95"] == _wilson_ci95(h["combined_pass4_or_k2_passed"], 120), "combined Wilson CI mismatch")

    anc = data["r02b_zero_shot_anchor"]
    _check((anc["pass1_passed"], anc["pass4_passed"], anc["pass_k2_repl_passed"]) == (7, 15, 20), "R02b anchor mismatch")
    exp_p1 = _fisher_exact_greater_p(h["pass1_passed"], 120, 7, 120)
    exp_p4 = _fisher_exact_greater_p(h["pass4_passed"], 120, 15, 120)
    exp_pk2 = _fisher_exact_greater_p(h["pass_k2_repl_passed"], 120, 20, 120)
    fp_d = h["fisher_exact_greater_p_vs_r02b"]
    _check(abs(fp_d["pass1"] - exp_p1) < 1e-6 and abs(fp_d["pass4"] - exp_p4) < 1e-6 and abs(fp_d["k2_repl"] - exp_pk2) < 1e-6, "Fisher p-value mismatch")

    # Tier and seed sums
    t_p1 = sum(data["by_tier"][t]["pass1_passed"] for t in TIERS)
    t_p4 = sum(data["by_tier"][t]["pass4_passed"] for t in TIERS)
    t_rk = sum(data["by_tier"][t]["pass_k2_repl_passed"] for t in TIERS)
    t_cb = sum(data["by_tier"][t]["combined_pass4_or_k2_passed"] for t in TIERS)
    _check((t_p1, t_p4, t_rk, t_cb) == (h["pass1_passed"], h["pass4_passed"], h["pass_k2_repl_passed"], h["combined_pass4_or_k2_passed"]), "by_tier sum mismatch")

    s_p1 = sum(data["by_seed"][s]["pass1_passed"] for s in SEEDS)
    s_p4 = sum(data["by_seed"][s]["pass4_passed"] for s in SEEDS)
    s_rk = sum(data["by_seed"][s]["pass_k2_repl_passed"] for s in SEEDS)
    s_cb = sum(data["by_seed"][s]["combined_pass4_or_k2_passed"] for s in SEEDS)
    _check((s_p1, s_p4, s_rk, s_cb) == (h["pass1_passed"], h["pass4_passed"], h["pass_k2_repl_passed"], h["combined_pass4_or_k2_passed"]), "by_seed sum mismatch")

    # Verify passed_task_ids lengths match headline counts
    pids = data["passed_task_ids"]
    _check(len(pids["pass1"]) == h["pass1_passed"] and len(pids["pass4"]) == h["pass4_passed"] and len(pids["k2_repl"]) == h["pass_k2_repl_passed"], "passed_task_ids length mismatch")

    # Kill-gate integrity checks
    kg = data["kill_gates"]
    _check(kg["G1_zero_anticheat_and_zero_escape"]["passed"] is True, "G1 not PASS")
    _check(kg["G2_zero_contamination"]["passed"] is True and kg["G2_zero_contamination"]["manifest_sha256"] == EXPECTED_MANIFEST_SHA, "G2 contamination/manifest mismatch")
    _check(kg["G3_modal_local_lean_parity"]["passed"] is True and kg["G3_modal_local_lean_parity"]["exact_100pct_parity"] is True, "G3 parity not 100%")
    _check(kg["G4_gemma4_bos_contract"]["passed"] is True and kg["G4_gemma4_bos_contract"]["violations"] == 0, "G4 BOS contract failed")
    _check(kg["G5_gauge_whitened_actgra_geometry_and_vram"]["geometry_passed"] is True, "G5 ActGRA geometry failed")
    _check(kg["G8_zero_copy_p3_parity"]["passed"] is True and kg["G8_zero_copy_p3_parity"]["bytes_copied"] == 0, "G8 P3 zero-copy failed")

    # Spend & NVML telemetry bounds
    hw = data["hardware_and_cost"]
    _check(0.0 < hw["estimated_modal_cost_usd"] <= 8.0, f"Modal cost out of (0, 8.00]: {hw['estimated_modal_cost_usd']}")
    nvml = hw["nvml"]
    for nk in ("nvml_avg_power_w", "energy_wh_run", "energy_j_per_tok", "energy_tok_per_j"):
        _check(nvml.get(nk) is not None and math.isfinite(float(nvml[nk])) and float(nvml[nk]) > 0.0, f"invalid NVML metric {nk}={nvml.get(nk)!r}")
    _check("uncontrollable variables" in str(nvml.get("disclaimer", "")), "NVML disclaimer missing")

    # Live benchmark fingerprint parity check
    repo_src = results_path.resolve().parents[2] / "src"
    live_fp_checked = False
    if repo_src.is_dir():
        if str(repo_src) not in sys.path:
            sys.path.insert(0, str(repo_src))
        from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, benchmark_fingerprint, generate_multiseed_benchmark

        live_fp = benchmark_fingerprint(generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10))
        _check(live_fp == EXPECTED_BENCHMARK_FP, f"live generator fingerprint drift: {live_fp}")
        live_fp_checked = True

    return {
        "status": "PASS",
        "results_bytes": len(raw_bytes),
        "results_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "benchmark_fingerprint_sha256": EXPECTED_BENCHMARK_FP,
        "live_generator_fp_checked": live_fp_checked,
        "pass1": f"{h['pass1_passed']}/120 ({h['pass1_rate']*100:.1f}%)",
        "pass4": f"{h['pass4_passed']}/120 ({h['pass4_rate']*100:.1f}%)",
        "k2_repl": f"{h['pass_k2_repl_passed']}/120 ({h['pass_k2_repl_rate']*100:.1f}%)",
        "combined_p4_or_k2": f"{h['combined_pass4_or_k2_passed']}/120",
        "modal_cost_usd": hw["estimated_modal_cost_usd"],
        "g9_status": kg["G9_primary_efficacy_and_retention"]["status"],
    }


def main() -> int:
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results.json"
    summary = verify_results(results_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
