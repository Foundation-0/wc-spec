"""Deterministic 3x -I -B Verifier for `experiments/round_02_scale_ladder/results.json`.

Checks (zero bare `assert`s so `-O` parity is exact):
  1. Portable JSON integrity: schema, `< 100 KB`, zero host paths, zero secret patterns,
     exact benchmark fingerprint `5cf85359...` (`120` fresh tasks).
  2. Live `14/14` R5 anti-cheat & `3/3` kernel tripwire gate (`0.0%` false-pass) and
     `0` forbidden axioms across every verified proof (Modal 14B-31B + Nebius Frontier + 4B anchor).
  3. Arithmetic & Wilson 95% CI parity across all models, difficulty tiers (`T1..T4`),
     evaluation seeds (`42, 1337, 2026`), Riccati `K=2` REPL rescue counts, and spend caps.
  4. Exact deterministic Stage-3 base winner selection parity + live benchmark fingerprint check.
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
TIERS = ("T1", "T2", "T3", "T4")
SEEDS = ("42", "1337", "2026")
HOST_PATH_RE = re.compile("(" + "/" + r"home/[A-Za-z0-9_.-]+|" + "/" + r"Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\)")
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|" + r"ghp" + r"_[A-Za-z0-9]{12,}|" + r"hf" + r"_[A-Za-z0-9]{16,})")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFY_FAIL: {msg}")


def _wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def verify_results(results_path: Path) -> dict[str, Any]:
    raw_bytes = results_path.read_bytes()
    _check(len(raw_bytes) < 100_000, f"results.json exceeds 100 KB ({len(raw_bytes)} B)")
    raw_text = raw_bytes.decode("utf-8")
    _check(HOST_PATH_RE.search(raw_text) is None, "host path leak detected in results.json")
    _check(SECRET_RE.search(raw_text) is None, "secret pattern detected in results.json")

    data: dict[str, Any] = json.loads(raw_text)
    _check(data.get("schema") == "wc_spec.scale_ladder_results.v1", f"unexpected schema: {data.get('schema')}")
    _check(data.get("experiment_id") == "EXP-HALO-SCALE-01", "unexpected experiment_id")

    bench = data["benchmark"]
    _check(bench["fingerprint_sha256"] == EXPECTED_BENCHMARK_FP, "benchmark fingerprint mismatch")
    _check(bench["total_theorems"] == 120, f"expected 120 theorems, got {bench['total_theorems']}")
    _check(bench["seeds"] == [42, 1337, 2026], f"unexpected seeds: {bench['seeds']}")
    _check(bench["allowed_axioms"] == ["propext", "Quot.sound"], "allowed_axioms mismatch")

    r5 = data["r5_oracle_selfcheck"]
    _check(r5["all_caught"] is True, "R5 self-check not all_caught")
    _check(r5["caught"] == 14 and r5["total_attacks"] == 14, f"R5 attacks mismatch: {r5}")
    _check(r5["false_passes"] == 0, f"nonzero R5 false_passes: {r5['false_passes']}")
    _check(
        r5["kernel_tripwires_caught"] == 3 and r5["kernel_tripwires_total"] == 3,
        f"kernel tripwires mismatch: {r5}",
    )

    costs = data["costs_usd"]
    _check(0.0 <= costs["modal_h200_estimated_usd"] <= 4.0, f"Modal cost exceeds $4.00 cap: {costs}")
    _check(0.0 <= costs["nebius_tf_estimated_usd"] <= 1.0, f"Nebius cost exceeds $1.00 cap: {costs}")
    _check(
        abs(costs["total_estimated_usd"] - (costs["modal_h200_estimated_usd"] + costs["nebius_tf_estimated_usd"])) < 1e-3,
        "total cost sum mismatch",
    )

    modal_models = data["modal_14b_31b_models"]
    _check(2 <= len(modal_models) <= 4, f"expected 2-4 Modal 14B-31B models, got {len(modal_models)}")
    for m in modal_models:
        mid = m["model_id"]
        h = m["headline"]
        _check(h["n"] == 120, f"{mid}: n != 120")
        _check(0 <= h["pass1_passed"] <= h["pass4_passed"] <= 120, f"{mid}: pass1 > pass4")
        _check(0 <= h["pass1_passed"] <= h["pass_k2_repl_passed"] <= 120, f"{mid}: pass1 > pass_k2_repl")
        _check(h["pass_k2_repl_passed"] == h["pass1_passed"] + h["turn2_rescued"], f"{mid}: turn2 rescue sum mismatch")
        _check(h["riccati_k1_early_halted"] == h["pass1_passed"], f"{mid}: K=1 early halt mismatch")
        _check(h["forbidden_axioms_on_passed"] == 0, f"{mid}: forbidden axioms on passed != 0")
        _check(h["pass1_wilson_ci95"] == _wilson_ci95(h["pass1_passed"], 120), f"{mid}: pass1 Wilson CI mismatch")
        _check(h["pass4_wilson_ci95"] == _wilson_ci95(h["pass4_passed"], 120), f"{mid}: pass4 Wilson CI mismatch")
        _check(
            h["pass_k2_repl_wilson_ci95"] == _wilson_ci95(h["pass_k2_repl_passed"], 120),
            f"{mid}: K=2 REPL Wilson CI mismatch",
        )
        t_p1 = sum(m["by_tier"][t]["pass1_passed"] for t in TIERS)
        t_p4 = sum(m["by_tier"][t]["pass4_passed"] for t in TIERS)
        t_rk = sum(m["by_tier"][t]["pass_k2_repl_passed"] for t in TIERS)
        _check((t_p1, t_p4, t_rk) == (h["pass1_passed"], h["pass4_passed"], h["pass_k2_repl_passed"]), f"{mid}: tier sum mismatch")
        s_p1 = sum(m["by_seed"][s]["pass1_passed"] for s in SEEDS)
        s_p4 = sum(m["by_seed"][s]["pass4_passed"] for s in SEEDS)
        s_rk = sum(m["by_seed"][s]["pass_k2_repl_passed"] for s in SEEDS)
        _check((s_p1, s_p4, s_rk) == (h["pass1_passed"], h["pass4_passed"], h["pass_k2_repl_passed"]), f"{mid}: seed sum mismatch")
        if "gemma-4" in mid.lower():
            _check(m["turn1_telemetry"]["bos_guard_checked"] == 120, f"{mid}: BOS guard not checked on 120 prompts")
            _check(m["turn1_telemetry"]["bos_guard_violations"] == 0, f"{mid}: BOS guard violations != 0")

    frontier_models = data["nebius_frontier_models"]
    _check(1 <= len(frontier_models) <= 4, f"expected 1-4 frontier models, got {len(frontier_models)}")
    for fm in frontier_models:
        mid = fm["model_id"]
        h = fm["headline"]
        _check(h["n"] == 120, f"{mid}: n != 120")
        _check(h["forbidden_axioms_on_passed"] == 0, f"{mid}: forbidden axioms on passed != 0")
        _check(h["pass1_wilson_ci95"] == _wilson_ci95(h["pass1_passed"], 120), f"{mid}: Wilson CI mismatch")
        t_p1 = sum(fm["by_tier"][t]["pass1_passed"] for t in TIERS)
        s_p1 = sum(fm["by_seed"][s]["pass1_passed"] for s in SEEDS)
        _check(t_p1 == h["pass1_passed"] and s_p1 == h["pass1_passed"], f"{mid}: tier/seed sum mismatch")

    ranked = sorted(
        modal_models,
        key=lambda x: (
            x["headline"]["pass_k2_repl_passed"],
            x["headline"]["pass4_passed"],
            x["headline"]["pass1_passed"],
            x["headline"]["mean_r_lex_k2_repl"],
        ),
        reverse=True,
    )
    _check(data["recommended_stage3_base"]["model_id"] == ranked[0]["model_id"], "recommended winner mismatch")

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
        "modal_models_verified": len(modal_models),
        "frontier_models_verified": len(frontier_models),
        "winning_stage3_base": data["recommended_stage3_base"]["model_id"],
        "total_estimated_cost_usd": costs["total_estimated_usd"],
        "r5_selfcheck": f"{r5['caught']}/{r5['total_attacks']} (+{r5['kernel_tripwires_caught']}/{r5['kernel_tripwires_total']} tripwires)",
    }


def main() -> int:
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results.json"
    summary = verify_results(results_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
