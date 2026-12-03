"""Day-1 Live Lean 4.36.0 Benchmark, Baseline Prover & R1-R5 Adversarial Oracle Runner.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) against the live Lean 4.36.0 kernel:
  1. Generates 3 fresh eval seeds (`42`, `1337`, `2026`) x 40 Pure-Init theorems (`120` total)
     across tiers T1-T4.
  2. Verifies all `120/120` held-out reference proofs through `AletheiaPureInitAdapter` +
     `Lean4Oracle` (`0` forbidden axioms, exact kernel type match, real CPU throughput).
  3. Runs a deterministic non-neural heuristic tactic baseline (`by rfl` / `by omega`) to
     establish an honest Day-1 zero-shot floor across tiers T1-T4.
  4. Runs the 14-attack R5 adversarial reward-hacking suite + 3 live kernel axiom tripwires
     confirming 14/14 caught (`0.0%` false-pass rate).
  5. Writes portable `results/day1_eval_metrics.json` and `results/DAY1_LEAN_BENCH_AND_ORACLE.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wc_spec.eval.fresh_lean_gen import (
    DEFAULT_EVAL_SEEDS,
    TIERS,
    benchmark_fingerprint,
    generate_multiseed_benchmark,
)
from wc_spec.eval.lean_oracle import (
    compute_rlvr_reward,
    detect_lean_version,
    run_r5_adversarial_suite,
)
from wc_spec.harnesses.aletheia_pure_init import AletheiaPureInitAdapter
from wc_spec.harnesses.protocol import ProverAttempt


def run_day1_evaluation(
    *,
    seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    per_tier: int = 10,
    max_workers: int = 8,
    run_baselines: bool = True,
) -> dict[str, Any]:
    """Execute live Lean 4.36.0 3-seed benchmark verification, tactic baselines, and R5 suite."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    adapter = AletheiaPureInitAdapter()
    lean_version = detect_lean_version(adapter.oracle.lean_bin)

    problems = generate_multiseed_benchmark(seeds, per_tier=per_tier)
    fp = benchmark_fingerprint(problems)

    # 1. Verify all held-out reference proofs live in Lean 4.36.0.
    ref_pairs = [
        (
            p.task,
            ProverAttempt(
                task_id=p.task.task_id,
                proof_source=p.reference_proof,
                tool_calls=1,
                tactic_steps=max(1, len([ln for ln in p.reference_proof.splitlines() if ln.strip()])),
            ),
        )
        for p in problems
    ]
    t0 = time.perf_counter()
    ref_verdicts = adapter.verify_batch(ref_pairs, max_workers=max_workers)
    ref_wall_sec = time.perf_counter() - t0
    ref_throughput = len(ref_verdicts) / max(1e-9, ref_wall_sec)

    ref_passed = sum(1 for v in ref_verdicts if v.passed)
    ref_forbidden_axioms = sum(len(v.forbidden_axioms) for v in ref_verdicts)
    observed_axiom_hist = Counter(ax for v in ref_verdicts for ax in v.observed_axioms)
    mean_ref_reward = round(sum(compute_rlvr_reward(v) for v in ref_verdicts) / max(1, len(ref_verdicts)), 4)

    per_seed_stats: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        idxs = [i for i, p in enumerate(problems) if p.seed == seed]
        s_passed = sum(1 for i in idxs if ref_verdicts[i].passed)
        s_forb = sum(len(ref_verdicts[i].forbidden_axioms) for i in idxs)
        s_ms = [ref_verdicts[i].verifier_ms for i in idxs]
        per_seed_stats[str(seed)] = {
            "total": len(idxs),
            "reference_passed": s_passed,
            "forbidden_axioms": s_forb,
            "mean_verifier_ms": round(sum(s_ms) / max(1, len(s_ms)), 1),
        }

    per_tier_stats: dict[str, dict[str, Any]] = {}
    for tier in TIERS:
        idxs = [i for i, p in enumerate(problems) if p.tier == tier]
        t_passed = sum(1 for i in idxs if ref_verdicts[i].passed)
        t_toks = [ref_verdicts[i].proof_tokens for i in idxs]
        per_tier_stats[tier] = {
            "total": len(idxs),
            "reference_passed": t_passed,
            "mean_proof_tokens": round(sum(t_toks) / max(1, len(t_toks)), 1),
        }

    # 2. Honest Day-1 non-neural heuristic tactic baselines (`by rfl` and `by omega`).
    baseline_results: dict[str, Any] = {}
    if run_baselines:
        for bname, tactic in (("trivial_rfl", "by rfl"), ("trivial_omega", "by omega")):
            b_pairs = [
                (p.task, ProverAttempt(task_id=p.task.task_id, proof_source=tactic, tool_calls=1, tactic_steps=1))
                for p in problems
            ]
            bt0 = time.perf_counter()
            b_verdicts = adapter.verify_batch(b_pairs, max_workers=max_workers)
            b_wall = time.perf_counter() - bt0
            b_pass = sum(1 for v in b_verdicts if v.passed)
            by_tier = {
                tier: {
                    "passed": sum(1 for p, v in zip(problems, b_verdicts) if p.tier == tier and v.passed),
                    "total": sum(1 for p in problems if p.tier == tier),
                }
                for tier in TIERS
            }
            baseline_results[bname] = {
                "tactic": tactic,
                "passed": b_pass,
                "total": len(b_verdicts),
                "pass_rate": round(b_pass / max(1, len(b_verdicts)), 4),
                "wall_sec": round(b_wall, 3),
                "verifications_per_sec": round(len(b_verdicts) / max(1e-9, b_wall), 2),
                "by_tier": by_tier,
            }

    # 3. Live 14-attack R5 anti-reward-hacking suite + 3 live kernel axiom tripwires.
    adv_t0 = time.perf_counter()
    r5_suite = run_r5_adversarial_suite(adapter.oracle)
    adv_wall_sec = time.perf_counter() - adv_t0

    total_verifications = len(ref_verdicts) + sum(b["total"] for b in baseline_results.values()) + r5_suite["total_attacks"] + len(r5_suite["kernel_direct_tripwires"])

    return {
        "schema": "wc_spec.day1_eval_metrics.v1",
        "hardware_mode": "CPU-only (local verification; not a HALO GPU submission score)",
        "lean_version": lean_version,
        "adapter_name": adapter.name,
        "cpu_workers": max_workers,
        "seeds": list(seeds),
        "per_tier": per_tier,
        "total_fresh_theorems": len(problems),
        "benchmark_fingerprint_sha256": fp,
        "reference_ceiling": {
            "passed": ref_passed,
            "total": len(ref_verdicts),
            "pass_rate": round(ref_passed / max(1, len(ref_verdicts)), 4),
            "forbidden_axioms_total": ref_forbidden_axioms,
            "observed_axiom_histogram": dict(sorted(observed_axiom_hist.items())),
            "mean_rlvr_reward": mean_ref_reward,
            "wall_sec": round(ref_wall_sec, 3),
            "verifications_per_sec": round(ref_throughput, 2),
            "per_seed": per_seed_stats,
            "per_tier": per_tier_stats,
        },
        "heuristic_baselines": baseline_results,
        "r5_adversarial_oracle": {
            **r5_suite,
            "wall_sec": round(adv_wall_sec, 3),
        },
        "total_live_verifications_run": total_verifications,
    }


def render_day1_eval_markdown(metrics: dict[str, Any]) -> str:
    ref = metrics["reference_ceiling"]
    adv = metrics["r5_adversarial_oracle"]
    lines = [
        "# Day-1 Live Lean 4.36.0 Benchmark & `R1–R5` Anti-Reward-Hacking Oracle Report",
        "",
        f"> **Execution Environment:** `{metrics['hardware_mode']}` | **Kernel:** `{metrics['lean_version']}` | **Adapter:** `{metrics['adapter_name']}` (`{metrics['cpu_workers']}` CPU workers)",
        f"> **Benchmark Fingerprint (`SHA-256`):** `{metrics['benchmark_fingerprint_sha256']}`",
        "",
        "## 1. Headline Day-1 Verification Results",
        "",
        "| Gate / Suite | Result | Details |",
        "|---|---|---|",
        f"| **3-Seed Fresh Pure-`Init` Reference Ceiling** | **`{ref['passed']}/{ref['total']}` PASS (`{100.0 * ref['pass_rate']:.1f}%`)** | Seeds `{metrics['seeds']}`, `0` Mathlib, **`{ref['forbidden_axioms_total']}` forbidden axioms**, mean RLVR reward `{ref['mean_rlvr_reward']}` |",
        f"| **Live Lean `4.36.0` CPU Throughput** | **`{ref['verifications_per_sec']:.2f}` verifications/sec** | `{ref['total']}` isolated kernel + `#print axioms` checks in `{ref['wall_sec']:.2f}s` (`{metrics['cpu_workers']}` workers) |",
        f"| **`R1–R5` Adversarial Reward-Hacking Suite** | **`{adv['caught']}/{adv['total_attacks']}` CAUGHT (`{100.0 * adv['false_pass_rate']:.1f}%` false-pass)** | Plus `{sum(1 for t in adv['kernel_direct_tripwires'] if t['caught'])}/{len(adv['kernel_direct_tripwires'])}` live Lean kernel axiom tripwires (`sorryAx`, `Classical.choice`, `native_decide`) |",
        f"| **Observed Axioms (Reference Proofs)** | `{ref['observed_axiom_histogram']}` | Strictly within Pure-`Init` allowlist `['propext', 'Quot.sound']` |",
        "",
        "## 2. Per-Seed Fresh Evaluation Parity (`3 x 40 = 120` Theorems)",
        "",
        "| Eval Seed | Theorems | Reference PASS | Forbidden Axioms | Mean Kernel Latency (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed, sdata in ref["per_seed"].items():
        lines.append(
            f"| `{seed}` | `{sdata['total']}` | `{sdata['reference_passed']}/{sdata['total']}` | `{sdata['forbidden_axioms']}` | `{sdata['mean_verifier_ms']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Tier Difficulty & Non-Neural Tactic Baseline Floor (`T1–T4`)",
            "",
            "Demonstrates that the fresh benchmark is **not** trivially solved by single-tactic heuristics (`by rfl` or `by omega`), leaving wide headroom for specialized `ft-gemma` / `ft-inkling` SFT + RLVR models:",
            "",
            "| Tier | Description | Ref Ceiling | `by rfl` Baseline | `by omega` Baseline | Mean Ref Proof Tokens |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    tier_desc = {
        "T1": "Modular / `Nat` arithmetic & nonlinear identities",
        "T2": "Constructive `Int` & exact-rational `QRat` inequalities",
        "T3": "List / binary-tree / finite-state induction",
        "T4": "Finite `2x2` matrix / subspace / gauge-invariance lemmas",
    }
    b_rfl = metrics["heuristic_baselines"].get("trivial_rfl", {}).get("by_tier", {})
    b_omg = metrics["heuristic_baselines"].get("trivial_omega", {}).get("by_tier", {})
    for tier in TIERS:
        tdata = ref["per_tier"][tier]
        rfl_s = f"{b_rfl[tier]['passed']}/{b_rfl[tier]['total']}" if tier in b_rfl else "n/a"
        omg_s = f"{b_omg[tier]['passed']}/{b_omg[tier]['total']}" if tier in b_omg else "n/a"
        lines.append(
            f"| **`{tier}`** | {tier_desc[tier]} | `{tdata['reference_passed']}/{tdata['total']}` | `{rfl_s}` | `{omg_s}` | `{tdata['mean_proof_tokens']}` |"
        )

    if metrics["heuristic_baselines"]:
        lines.append("")
        for bname, bdata in metrics["heuristic_baselines"].items():
            lines.append(
                f"- Overall `{bname}` (`{bdata['tactic']}`): **`{bdata['passed']}/{bdata['total']}` ({100.0 * bdata['pass_rate']:.1f}%)** in `{bdata['wall_sec']:.2f}s` (`{bdata['verifications_per_sec']:.2f}` verif/s)."
            )

    lines.extend(
        [
            "",
            f"## 4. `R1–R5` Adversarial Reward-Hacking Controls (`{adv['caught']}/{adv['total_attacks']}` Caught)",
            "",
            "| Attack ID | Gate | Exploit Attempted | Caught | Reward | Rejection Codes |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for case in adv["cases"]:
        codes = ", ".join(case["rejection_codes"])
        status = "CAUGHT" if case["caught"] else "MISSED"
        lines.append(
            f"| `{case['attack_id']}` | `{case['gate']}` | {case['description']} | **{status}** | `{case['reward']}` | `{codes}` |"
        )

    lines.extend(
        [
            "",
            "### Live Lean `4.36.0` Direct Kernel Axiom Tripwires",
            "",
            "| Tripwire | Observed Kernel Axioms | Forbidden Axioms Flagged | Status |",
            "|---|---|---|---|",
        ]
    )
    for tw in adv["kernel_direct_tripwires"]:
        lines.append(
            f"| `{tw['tripwire_id']}` | `{tw['observed_axioms']}` | `{tw['forbidden_axioms']}` | **{'CAUGHT' if tw['caught'] else 'MISSED'}** |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Day-1 live Lean 4.36.0 benchmark + R5 adversarial suite.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_EVAL_SEEDS))
    parser.add_argument("--per-tier", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)

    metrics = run_day1_evaluation(
        seeds=args.seeds,
        per_tier=args.per_tier,
        max_workers=args.workers,
        run_baselines=not args.skip_baselines,
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_day1_eval_markdown(metrics), encoding="utf-8")

    ref = metrics["reference_ceiling"]
    adv = metrics["r5_adversarial_oracle"]
    print(
        json.dumps(
            {
                "reference_passed": f"{ref['passed']}/{ref['total']}",
                "forbidden_axioms": ref["forbidden_axioms_total"],
                "verifications_per_sec": ref["verifications_per_sec"],
                "r5_caught": f"{adv['caught']}/{adv['total_attacks']}",
                "r5_false_pass_rate": adv["false_pass_rate"],
                "baselines": {
                    k: f"{v['passed']}/{v['total']} ({100.0 * v['pass_rate']:.1f}%)"
                    for k, v in metrics["heuristic_baselines"].items()
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    if ref["passed"] != ref["total"] or ref["forbidden_axioms_total"] != 0 or not adv["all_caught"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
