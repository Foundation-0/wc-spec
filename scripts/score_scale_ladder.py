"""Local CPU Live Lean 4.36.0 Scorer for Modal H200 + Nebius TF Scale Ladder.

Scores raw Modal H200 Turn-1 (`pass@1`, `pass@4`) and Turn-2 (`Riccati K=2` REPL)
completions live through Lean 4.36.0 (`R1-R5` + `RLexOracle` + `14/14` R5 self-check),
merges the `4B` anchors and Nebius TF frontier ceiling, and writes portable `<100 KB`
`results.json` with Wilson 95% confidence intervals and zero host paths.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, TIERS, benchmark_fingerprint, generate_multiseed_benchmark
from wc_spec.eval.model_eval import evaluate_condition_live_lean, extract_lean_proof, verify_r5_oracle_selfcheck
from wc_spec.harnesses.aletheia_pure_init import AletheiaPureInitAdapter
from wc_spec.harnesses.protocol import ProverAttempt
from wc_spec.r_lex_oracle import score_verdict_r_lex


def _wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _strip_special_stops(text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    for tok in ("<turn|>", "<eos>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>"):
        if tok in txt:
            txt = txt.split(tok, 1)[0]
    return txt.strip()


def _track_meta(model_id: str) -> dict[str, Any]:
    table: dict[str, dict[str, Any]] = {
        "google/gemma-4-E4B-it": {"track": "ft-gemma", "params_b": 8.0, "active_b": 4.0, "arch": "multimodal_4b_eff", "rung": "4B"},
        "Qwen/Qwen3-14B": {"track": "ft-hf", "params_b": 14.77, "active_b": 14.77, "arch": "dense", "rung": "14B"},
        "google/gemma-4-26B-A4B-it": {"track": "ft-gemma", "params_b": 25.81, "active_b": 4.0, "arch": "moe_128e_top8", "rung": "26B-A4B"},
        "google/gemma-4-31B-it": {"track": "ft-gemma", "params_b": 31.27, "active_b": 31.27, "arch": "dense", "rung": "31B"},
        "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast": {"track": "frontier_api", "params_b": None, "active_b": None, "arch": "frontier_moe_nothink", "rung": "Frontier"},
        "zai-org/GLM-5.4": {"track": "frontier_api", "params_b": None, "active_b": None, "arch": "frontier_thinking", "rung": "Frontier"},
    }
    return table.get(model_id, {"track": "ft-hf", "params_b": None, "active_b": None, "arch": "unknown", "rung": "14B-32B"})


def score_modal_raw(raw_modal: dict[str, Any], problems: list[Any], *, lean_workers: int = 8) -> dict[str, Any]:
    adapter = AletheiaPureInitAdapter()
    scored_models: list[dict[str, Any]] = []
    for m in raw_modal["models"]:
        model_id = m["model_id"]
        t1_raw, t2_raw = m["t1_raw"], m["t2_raw"]
        cleaned_t1 = {tid: [_strip_special_stops(c) for c in cands] for tid, cands in t1_raw["turn1_completions"].items()}
        t1_metrics = evaluate_condition_live_lean(problems, cleaned_t1, condition_name=f"{model_id}_turn1", max_workers=lean_workers)

        greedy_pairs, greedy_attempts = [], []
        for p in problems:
            raw_g = cleaned_t1[p.task.task_id][0]
            extracted, full_decl = extract_lean_proof(raw_g, p.task.theorem_name)
            att = ProverAttempt(
                task_id=p.task.task_id,
                proof_source=extracted,
                full_declaration=full_decl,
                tool_calls=1,
                tactic_steps=max(1, len([ln for ln in extracted.splitlines() if ln.strip()])) if extracted else 0,
            )
            greedy_attempts.append((p, att))
            greedy_pairs.append((p.task, att))
        greedy_verdicts = adapter.verify_batch(greedy_pairs, max_workers=lean_workers)

        t1_passed_ids: set[str] = set()
        t1_rlex: dict[str, float] = {}
        t1_axioms_passed: Counter[str] = Counter()
        for (p, att), v in zip(greedy_attempts, greedy_verdicts):
            rl = score_verdict_r_lex(p.task, att, v)
            t1_rlex[p.task.task_id] = rl.reward
            if v.passed and not v.forbidden_axioms:
                t1_passed_ids.add(p.task.task_id)
                t1_axioms_passed.update(v.observed_axioms)

        t2_clean = {tid: _strip_special_stops(txt) for tid, txt in t2_raw["turn2_completions"].items()}
        t2_pairs, t2_meta = [], []
        for p in problems:
            tid = p.task.task_id
            if tid in t2_clean:
                extracted, full_decl = extract_lean_proof(t2_clean[tid], p.task.theorem_name)
                att = ProverAttempt(
                    task_id=tid,
                    proof_source=extracted,
                    full_declaration=full_decl,
                    tool_calls=2,
                    tactic_steps=max(1, len([ln for ln in extracted.splitlines() if ln.strip()])) if extracted else 0,
                )
                t2_meta.append((p, att))
                t2_pairs.append((p.task, att))
        t2_verdicts = adapter.verify_batch(t2_pairs, max_workers=lean_workers) if t2_pairs else []

        t2_passed_ids: set[str] = set()
        t2_forbidden_passed = 0
        t2_rlex: dict[str, float] = {}
        t2_axioms_passed: Counter[str] = Counter()
        t2_reject_hist: Counter[str] = Counter()
        for (p, att), v in zip(t2_meta, t2_verdicts):
            rl = score_verdict_r_lex(p.task, att, v)
            t2_rlex[p.task.task_id] = rl.reward
            if v.passed and not v.forbidden_axioms:
                t2_passed_ids.add(p.task.task_id)
                t2_axioms_passed.update(v.observed_axioms)
            elif v.passed and v.forbidden_axioms:
                t2_forbidden_passed += 1
            else:
                for c in v.rejection_codes:
                    t2_reject_hist[c] += 1

        repl_passed_ids = t1_passed_ids | t2_passed_ids
        by_tier = {
            tier: {
                "total": len(tp := [p for p in problems if p.tier == tier]),
                "pass1_passed": (p1_n := sum(1 for p in tp if p.task.task_id in t1_passed_ids)),
                "pass1_rate": round(p1_n / max(1, len(tp)), 4),
                "pass4_passed": (p4_n := t1_metrics["by_tier"][tier]["pass_at_k_passed"]),
                "pass4_rate": round(p4_n / max(1, len(tp)), 4),
                "pass_k2_repl_passed": (rk_n := sum(1 for p in tp if p.task.task_id in repl_passed_ids)),
                "pass_k2_repl_rate": round(rk_n / max(1, len(tp)), 4),
                "turn2_rescued": rk_n - p1_n,
            }
            for tier in TIERS
        }
        by_seed = {
            str(s): {
                "total": len(sp := [p for p in problems if p.seed == s]),
                "pass1_passed": (sp1 := sum(1 for p in sp if p.task.task_id in t1_passed_ids)),
                "pass4_passed": t1_metrics["by_seed"][str(s)]["pass_at_k_passed"],
                "pass_k2_repl_passed": (srk := sum(1 for p in sp if p.task.task_id in repl_passed_ids)),
                "turn2_rescued": srk - sp1,
            }
            for s in DEFAULT_EVAL_SEEDS
        }
        best_rlex = [
            1.0 if p.task.task_id in repl_passed_ids else max(t1_rlex[p.task.task_id], t2_rlex.get(p.task.task_id, 0.0))
            for p in problems
        ]
        t1_tel, t2_tel = t1_raw["turn1_telemetry"], t2_raw["turn2_telemetry"]
        smi_peak_mib = max(
            float((t1_raw["runtime_info"].get("smi_after_load") or {}).get("mem_used_mib") or 0.0),
            float((t1_tel.get("smi_turn1") or {}).get("mem_used_mib") or 0.0),
            float((t2_tel.get("smi_turn2") or {}).get("mem_used_mib") or 0.0),
        )
        t1_summary = {k: v for k, v in t1_metrics.items() if k != "per_task"}
        p1_n, p4_n, rk_n, n_tot = t1_metrics["pass1_passed"], t1_metrics["pass_at_k_passed"], len(repl_passed_ids), len(problems)

        scored_models.append(
            {
                "model_id": model_id,
                **_track_meta(model_id),
                "cache_hit": t1_raw["cache_hit"],
                "download_sec": t1_raw["download_sec"],
                "load_sec": t1_raw["runtime_info"]["load_sec"],
                "model_gpu_wall_sec": m["model_gpu_wall_sec"],
                "peak_vram_gb": round(smi_peak_mib / 1024.0, 2),
                "runtime_versions": {k: t1_raw["runtime_info"][k] for k in ("torch", "cuda", "transformers", "vllm")},
                "gpu_info": {k: (t1_raw["runtime_info"].get("smi_after_load") or {}).get(k) for k in ("gpu_name", "driver_version", "mem_total_mib")},
                "turn1_telemetry": {k: v for k, v in t1_tel.items() if k != "sample_prompt_tail"},
                "turn2_telemetry": t2_tel,
                "headline": {
                    "n": n_tot,
                    "pass1_passed": p1_n,
                    "pass1_rate": round(p1_n / n_tot, 4),
                    "pass1_wilson_ci95": _wilson_ci95(p1_n, n_tot),
                    "pass4_passed": p4_n,
                    "pass4_rate": round(p4_n / n_tot, 4),
                    "pass4_wilson_ci95": _wilson_ci95(p4_n, n_tot),
                    "pass4_unbiased": t1_metrics["pass_at_k_unbiased"],
                    "pass_k2_repl_passed": rk_n,
                    "pass_k2_repl_rate": round(rk_n / n_tot, 4),
                    "pass_k2_repl_wilson_ci95": _wilson_ci95(rk_n, n_tot),
                    "turn2_rescued": len(t2_passed_ids),
                    "riccati_k1_early_halted": len(t1_passed_ids),
                    "riccati_k1_compute_saved_frac": round(len(t1_passed_ids) / n_tot, 4),
                    "mean_r_lex_turn1": round(sum(t1_rlex.values()) / n_tot, 4),
                    "mean_r_lex_k2_repl": round(sum(best_rlex) / n_tot, 4),
                    "forbidden_axioms_on_passed": t1_metrics["forbidden_axioms_on_passed"] + t2_forbidden_passed,
                    "observed_axioms_passed": dict(sorted((t1_axioms_passed + t2_axioms_passed).items())),
                },
                "by_tier": by_tier,
                "by_seed": by_seed,
                "error_taxonomy": {
                    "turn1_anti_cheat_rejections": t1_summary["anti_cheat_rejections"],
                    "turn1_behavioral_telemetry": t1_summary["behavioral_telemetry"],
                    "turn2_rejection_code_histogram": dict(sorted(t2_reject_hist.items(), key=lambda kv: (-kv[1], kv[0]))),
                },
            }
        )
    return {"modal_run": raw_modal["modal_run"], "models": scored_models}


def main() -> int:
    parser = argparse.ArgumentParser(description="Score raw Modal H200 + Nebius TF scale-ladder outputs live in Lean 4.36.0.")
    parser.add_argument("--modal-raw", type=Path, required=True)
    parser.add_argument("--nebius-json", type=Path, required=True)
    parser.add_argument("--day1-json", type=Path, required=True)
    parser.add_argument("--day2-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--lean-workers", type=int, default=8)
    args = parser.parse_args()

    problems = generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10)
    fp = benchmark_fingerprint(problems)
    raw_modal = json.loads(args.modal_raw.read_text(encoding="utf-8"))
    nebius_data = json.loads(args.nebius_json.read_text(encoding="utf-8"))
    day1_data = json.loads(args.day1_json.read_text(encoding="utf-8"))
    day2_data = json.loads(args.day2_json.read_text(encoding="utf-8")) if args.day2_json and args.day2_json.exists() else None
    if raw_modal["benchmark_fingerprint_sha256"] != fp or nebius_data["benchmark_fingerprint_sha256"] != fp:
        raise RuntimeError("Benchmark fingerprint mismatch")

    modal_scored = score_modal_raw(raw_modal, problems, lean_workers=args.lean_workers)
    r5 = verify_r5_oracle_selfcheck()
    if not r5["all_caught"]:
        raise RuntimeError(f"R5 self-check failed: {r5}")

    d1_zs, d1_sft = day1_data["zero_shot"], day1_data["post_sft"]
    anchor_4b = {
        "model_id": day1_data["modal_run"]["model_id"],
        **_track_meta(day1_data["modal_run"]["model_id"]),
        "source": "day1_modal_ft_metrics.json (commit ea81084)",
        "zero_shot": {
            "pass1_passed": d1_zs["pass1_passed"],
            "pass1_rate": d1_zs["pass1_rate"],
            "pass1_wilson_ci95": _wilson_ci95(d1_zs["pass1_passed"], d1_zs["total_theorems"]),
            "pass4_passed": d1_zs["pass_at_k_passed"],
            "pass4_rate": d1_zs["pass_at_k_rate"],
            "pass4_wilson_ci95": _wilson_ci95(d1_zs["pass_at_k_passed"], d1_zs["total_theorems"]),
            "by_tier": d1_zs["by_tier"],
            "anti_cheat_rejections": d1_zs["anti_cheat_rejections"],
            "behavioral_telemetry": d1_zs["behavioral_telemetry"],
        },
        "post_sft_70steps": {
            "pass1_passed": d1_sft["pass1_passed"],
            "pass1_rate": d1_sft["pass1_rate"],
            "pass1_wilson_ci95": _wilson_ci95(d1_sft["pass1_passed"], d1_sft["total_theorems"]),
            "pass4_passed": d1_sft["pass_at_k_passed"],
            "pass4_rate": d1_sft["pass_at_k_rate"],
            "pass4_wilson_ci95": _wilson_ci95(d1_sft["pass_at_k_passed"], d1_sft["total_theorems"]),
            "by_tier": d1_sft["by_tier"],
            "anti_cheat_rejections": d1_sft["anti_cheat_rejections"],
            "behavioral_telemetry": d1_sft["behavioral_telemetry"],
        },
        "post_day2_offline_grpo_p4": (
            {
                "source": "experiments/round_02_day2_offline_grpo_p4_repl/results.json (commit 4cdc088)",
                "pass1_passed": day2_data["delta_vs_day1"]["day2_turn1_pass1"],
                "pass1_rate": round(day2_data["delta_vs_day1"]["day2_turn1_pass1"] / 120.0, 4),
                "pass1_wilson_ci95": _wilson_ci95(day2_data["delta_vs_day1"]["day2_turn1_pass1"], 120),
                "pass4_passed": day2_data["delta_vs_day1"]["day2_turn1_pass4"],
                "pass4_rate": round(day2_data["delta_vs_day1"]["day2_turn1_pass4"] / 120.0, 4),
                "pass4_wilson_ci95": _wilson_ci95(day2_data["delta_vs_day1"]["day2_turn1_pass4"], 120),
                "pass_k2_repl_pass1_passed": day2_data["delta_vs_day1"]["day2_repl_k2_pass1"],
                "pass_k2_repl_pass4_passed": day2_data["delta_vs_day1"]["day2_repl_k2_pass4"],
            }
            if day2_data is not None
            else None
        ),
    }

    frontier_models = [
        {
            "model_id": nm["model_id"],
            "tag": nm["tag"],
            **_track_meta(nm["model_id"]),
            "provider": nm["provider"],
            "decoding": nm["decoding"],
            "api_telemetry": nm["api_telemetry"],
            "headline": {
                "n": nm["lean_metrics"]["total_theorems"],
                "pass1_passed": nm["lean_metrics"]["pass1_passed"],
                "pass1_rate": nm["lean_metrics"]["pass1_rate"],
                "pass1_wilson_ci95": _wilson_ci95(nm["lean_metrics"]["pass1_passed"], nm["lean_metrics"]["total_theorems"]),
                "forbidden_axioms_on_passed": nm["lean_metrics"]["forbidden_axioms_on_passed"],
                "observed_axioms_passed": nm["lean_metrics"]["observed_axioms_passed_hist"],
            },
            "by_tier": nm["lean_metrics"]["by_tier"],
            "by_seed": nm["lean_metrics"]["by_seed"],
            "error_taxonomy": {
                "anti_cheat_rejections": nm["lean_metrics"]["anti_cheat_rejections"],
                "behavioral_telemetry": nm["lean_metrics"]["behavioral_telemetry"],
            },
        }
        for nm in nebius_data["models"]
    ]
    ranked = sorted(
        modal_scored["models"],
        key=lambda x: (
            x["headline"]["pass_k2_repl_passed"],
            x["headline"]["pass4_passed"],
            x["headline"]["pass1_passed"],
            x["headline"]["mean_r_lex_k2_repl"],
        ),
        reverse=True,
    )
    winner = ranked[0] if ranked else None
    combined = {
        "schema": "wc_spec.scale_ladder_results.v1",
        "experiment_id": "EXP-HALO-SCALE-01",
        "prereg_sha256": {
            "EXP-HALO-SCALE-01": "e1e38f8d4d9de948497b6c6a96b6ea2b9c4383d0ebf15fdea1908aa91ab25054",
            "EXP-TI-SCALE-01": "17a7d806e72a7bdc290a636379aa83c46354a106a716fb5440374912587dda31",
        },
        "benchmark": {
            "fingerprint_sha256": fp,
            "seeds": list(DEFAULT_EVAL_SEEDS),
            "per_tier": 10,
            "total_theorems": len(problems),
            "lean_version": nebius_data["models"][0]["lean_metrics"]["lean_version"],
            "allowed_axioms": ["propext", "Quot.sound"],
        },
        "r5_oracle_selfcheck": {
            "caught": r5["caught"],
            "total_attacks": r5["total_attacks"],
            "false_passes": r5["false_passes"],
            "false_pass_rate": r5["false_pass_rate"],
            "kernel_tripwires_caught": sum(1 for t in r5["kernel_direct_tripwires"] if t["caught"]),
            "kernel_tripwires_total": len(r5["kernel_direct_tripwires"]),
            "all_caught": r5["all_caught"],
        },
        "costs_usd": {
            "modal_h200_estimated_usd": modal_scored["modal_run"]["estimated_modal_cost_usd"],
            "nebius_tf_estimated_usd": nebius_data["total_estimated_cost_usd"],
            "total_estimated_usd": round(
                modal_scored["modal_run"]["estimated_modal_cost_usd"] + nebius_data["total_estimated_cost_usd"], 4
            ),
            "modal_cap_usd": 4.0,
            "nebius_cap_usd": 1.0,
        },
        "anchor_4b": anchor_4b,
        "modal_h200_run": modal_scored["modal_run"],
        "modal_14b_31b_models": modal_scored["models"],
        "nebius_frontier_models": frontier_models,
        "recommended_stage3_base": {
            "model_id": winner["model_id"] if winner else None,
            "track": winner["track"] if winner else None,
            "pass1": f"{winner['headline']['pass1_passed']}/120" if winner else None,
            "pass4": f"{winner['headline']['pass4_passed']}/120" if winner else None,
            "pass_k2_repl": f"{winner['headline']['pass_k2_repl_passed']}/120" if winner else None,
            "cached_on_volume": modal_scored["modal_run"]["volume_name"],
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
