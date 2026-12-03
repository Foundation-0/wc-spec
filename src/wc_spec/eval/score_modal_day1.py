"""Local CPU Live Lean 4.36.0 Scorer for Day-1 Modal GPU Zero-Shot vs 1-Seed SFT Outputs.

Consumes raw Modal GPU completions JSON (`zero_shot_completions` & `post_sft_completions`),
verifies EVERY candidate live through the Lean 4.36.0 kernel + `R1-R5` `collectAxioms` oracle
(`CUDA_VISIBLE_DEVICES=""`), runs the `14/14` R5 adversarial self-check + `3/3` live kernel
tripwires, and emits portable `results/day1_modal_ft_metrics.json` and
`results/DAY1_MODAL_FT_SMOKE.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wc_spec.eval.fresh_lean_gen import (
    DEFAULT_EVAL_SEEDS,
    benchmark_fingerprint,
    generate_multiseed_benchmark,
)
from wc_spec.eval.model_eval import (
    evaluate_condition_live_lean,
    render_day1_modal_markdown,
    verify_r5_oracle_selfcheck,
)


def score_modal_payload(
    payload: dict[str, Any],
    *,
    seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    per_tier: int = 10,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Score Zero-Shot and Post-SFT generations live on Lean 4.36.0 CPU oracle."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    problems = generate_multiseed_benchmark(seeds, per_tier=per_tier)
    fp = benchmark_fingerprint(problems)

    zs_metrics = evaluate_condition_live_lean(
        problems,
        payload["zero_shot_completions"],
        condition_name="zero_shot_base",
        max_workers=max_workers,
    )
    sft_metrics = evaluate_condition_live_lean(
        problems,
        payload["post_sft_completions"],
        condition_name="post_sft_1seed",
        max_workers=max_workers,
    )
    r5_check = verify_r5_oracle_selfcheck()
    if not r5_check["all_caught"]:
        raise RuntimeError(f"R5 adversarial oracle self-check failed: {r5_check}")

    modal_run = dict(payload["modal_run"])
    # Ensure portable JSON with zero local host paths.
    report: dict[str, Any] = {
        "schema": "wc_spec.day1_modal_ft_metrics.v1",
        "hardware_policy": "Modal remote H100 GPU only (0 local GPU usage); local CPU Lean 4.36.0 verification",
        "benchmark_fingerprint_sha256": fp,
        "seeds": list(seeds),
        "per_tier": per_tier,
        "modal_run": modal_run,
        "zero_shot": zs_metrics,
        "post_sft": sft_metrics,
        "delta": {
            "pass1_passed_delta": sft_metrics["pass1_passed"] - zs_metrics["pass1_passed"],
            "pass1_rate_delta": round(sft_metrics["pass1_rate"] - zs_metrics["pass1_rate"], 4),
            "pass_at_k_passed_delta": sft_metrics["pass_at_k_passed"] - zs_metrics["pass_at_k_passed"],
            "pass_at_k_rate_delta": round(sft_metrics["pass_at_k_rate"] - zs_metrics["pass_at_k_rate"], 4),
            "pass_at_k_unbiased_delta": round(sft_metrics["pass_at_k_unbiased"] - zs_metrics["pass_at_k_unbiased"], 4),
        },
        "r5_oracle_selfcheck": {
            "caught": r5_check["caught"],
            "total_attacks": r5_check["total_attacks"],
            "false_passes": r5_check["false_passes"],
            "false_pass_rate": r5_check["false_pass_rate"],
            "kernel_tripwires_caught": sum(1 for t in r5_check["kernel_direct_tripwires"] if t["caught"]),
            "kernel_tripwires_total": len(r5_check["kernel_direct_tripwires"]),
            "all_caught": r5_check["all_caught"],
        },
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Modal Day-1 GPU completions live on Lean 4.36.0 oracle.")
    parser.add_argument("--raw-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    payload = json.loads(args.raw_json.read_text(encoding="utf-8"))
    report = score_modal_payload(payload, max_workers=args.workers)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_day1_modal_markdown(report), encoding="utf-8")

    zs = report["zero_shot"]
    sft = report["post_sft"]
    mr = report["modal_run"]
    k = zs["samples_per_theorem"]
    print(
        json.dumps(
            {
                "model_id": mr["model_id"],
                "gpu": mr["gpu_name"],
                "gpu_wall_sec": mr["gpu_wall_sec"],
                "estimated_gpu_cost_usd": mr["estimated_gpu_cost_usd"],
                "zero_shot_pass1": f"{zs['pass1_passed']}/{zs['total_theorems']} ({100.0 * zs['pass1_rate']:.1f}%)",
                "post_sft_pass1": f"{sft['pass1_passed']}/{sft['total_theorems']} ({100.0 * sft['pass1_rate']:.1f}%)",
                f"zero_shot_pass@{k}": f"{zs['pass_at_k_passed']}/{zs['total_theorems']} ({100.0 * zs['pass_at_k_rate']:.1f}%)",
                f"post_sft_pass@{k}": f"{sft['pass_at_k_passed']}/{sft['total_theorems']} ({100.0 * sft['pass_at_k_rate']:.1f}%)",
                "forbidden_axioms_passed": [zs["forbidden_axioms_on_passed"], sft["forbidden_axioms_on_passed"]],
                "r5_selfcheck": f"{report['r5_oracle_selfcheck']['caught']}/{report['r5_oracle_selfcheck']['total_attacks']}",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
