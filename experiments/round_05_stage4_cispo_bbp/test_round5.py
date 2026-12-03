"""Deterministic unit, R5 negative-control, and mutation-hardening tests for Round 05.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`), zero bare `assert`s, zero dependence on
on-disk `modal_raw.json` or live GPU runs. Covers `verify.py` (strict JSON, strict-type JSON
equality, Wilson CI, paired McNemar, non-vacuous G1..G10 re-derivation, strict `eta_cap`,
`modal_raw` parity via `score_round5_stage4`, `SHA256SUMS`, live R5 count parity, doc/deviation
parity, full bundle hygiene, 32/32 R5 negative controls) and Round-05 runner helpers
(`rstation_p40_v3`, BOS guard, 6/6 G2 shard scan, 4-way split check, selection rules, QR SVD,
`CISPO`, and `G10_BBP`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

R5_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("WC_SPEC_REPO_ROOT", str(R5_DIR.parents[1])))
if str(R5_DIR) not in sys.path:
    sys.path.insert(0, str(R5_DIR))

import verify as r5_verify  # noqa: E402


def _make_synthetic_bundle(
    *,
    p1_per_tier: tuple[int, int, int, int] = (14, 10, 18, 12),
    p4_per_tier: tuple[int, int, int, int] = (18, 14, 21, 15),
    k2_extra_per_tier: tuple[int, int, int, int] = (4, 3, 4, 4),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, set[str]], dict[str, set[str]]]:
    pop = r5_verify._build_synthetic_population()
    all_ids = set(pop.keys())
    by_tier_ids = {t: sorted(tid for tid, (tr, _s, _sf) in pop.items() if tr == t) for t in r5_verify.TIERS}

    p1_set: set[str] = set()
    p4_set: set[str] = set()
    k2_set: set[str] = set()
    for tier, n1, n4, nk in zip(r5_verify.TIERS, p1_per_tier, p4_per_tier, k2_extra_per_tier):
        tids = by_tier_ids[tier]
        p1_set.update(tids[:n1])
        p4_set.update(tids[:n4])
        k2_set.update(tids[:n1])
        k2_set.update(tids[n1 : n1 + nk])
    t2_rescued = k2_set - p1_set
    union_set = p4_set | k2_set

    r03_sets = {
        "pass1": set(by_tier_ids["T1"][:10] + by_tier_ids["T3"][:24] + by_tier_ids["T4"][:6]),
        "pass4": set(by_tier_ids["T1"][:14] + by_tier_ids["T3"][:24] + by_tier_ids["T4"][:6]),
        "k2_repl": set(by_tier_ids["T1"][:16] + by_tier_ids["T2"][:1] + by_tier_ids["T3"][:24] + by_tier_ids["T4"][:12]),
    }
    r03_sets["union"] = r03_sets["pass4"] | r03_sets["k2_repl"]

    r04_sets = {
        "pass1": set(by_tier_ids["T1"][:12] + by_tier_ids["T2"][:3] + by_tier_ids["T3"][:11] + by_tier_ids["T4"][:12]),
        "pass4": set(by_tier_ids["T1"][:13] + by_tier_ids["T2"][:8] + by_tier_ids["T3"][:16] + by_tier_ids["T4"][:14]),
        "k2_repl": set(by_tier_ids["T1"][:17] + by_tier_ids["T2"][:4] + by_tier_ids["T3"][:12] + by_tier_ids["T4"][:15]),
    }
    r04_sets["union"] = r04_sets["pass4"] | r04_sets["k2_repl"]
    r05_sets = {"pass1": p1_set, "pass4": p4_set, "k2_repl": k2_set, "union": union_set}

    eval_records: list[dict[str, Any]] = []
    total_solved = 0
    for tid in sorted(pop.keys()):
        tier, sd, sf = pop[tid]
        in_p1 = tid in p1_set
        in_p4 = tid in p4_set
        in_t2 = tid in t2_rescued
        t1_list = [
            {
                "passed": in_p1,
                "observed_axioms": ["propext", "Quot.sound"] if in_p1 else [],
                "forbidden_axioms": [],
                "extracted_proof": "by omega",
                "diagnostic": "",
                "reward": 1.0 if in_p1 else 0.0,
            },
            {
                "passed": in_p4 and (not in_p1),
                "observed_axioms": ["propext", "Quot.sound"] if (in_p4 and not in_p1) else [],
                "forbidden_axioms": [],
                "extracted_proof": "by decide",
                "diagnostic": "",
                "reward": 1.0 if (in_p4 and not in_p1) else 0.0,
            },
            {"passed": False, "observed_axioms": [], "forbidden_axioms": [], "extracted_proof": "by rfl", "diagnostic": "", "reward": 0.0},
            {"passed": False, "observed_axioms": [], "forbidden_axioms": [], "extracted_proof": "by simp", "diagnostic": "", "reward": 0.0},
        ]
        total_solved += sum(1 for a in t1_list if a["passed"])
        t2_rec = None
        if not in_p1:
            t2_rec = {
                "passed": in_t2,
                "observed_axioms": ["propext", "Quot.sound"] if in_t2 else [],
                "forbidden_axioms": [],
                "extracted_proof": "by constructor <;> omega",
                "diagnostic": "",
                "reward": 1.0 if in_t2 else 0.0,
            }
            if in_t2:
                total_solved += 1
        eval_records.append(
            {"task_id": tid, "tier": tier, "seed": int(sd), "subfamily": sf, "turn1": t1_list, "turn2": t2_rec}
        )

    obs_ax = {"Quot.sound": total_solved, "propext": total_solved}
    by_tier = {
        t: {
            "n": 30,
            "pass1_passed": len(set(by_tier_ids[t]) & p1_set),
            "pass4_passed": len(set(by_tier_ids[t]) & p4_set),
            "pass_k2_repl_passed": len(set(by_tier_ids[t]) & k2_set),
            "combined_pass4_or_k2_passed": len(set(by_tier_ids[t]) & union_set),
        }
        for t in r5_verify.TIERS
    }
    by_seed = {
        sd: {
            "n": 40,
            "pass1_passed": len({tid for tid, (_t, s, _sf) in pop.items() if s == sd} & p1_set),
            "pass4_passed": len({tid for tid, (_t, s, _sf) in pop.items() if s == sd} & p4_set),
            "pass_k2_repl_passed": len({tid for tid, (_t, s, _sf) in pop.items() if s == sd} & k2_set),
            "combined_pass4_or_k2_passed": len({tid for tid, (_t, s, _sf) in pop.items() if s == sd} & union_set),
        }
        for sd in r5_verify.SEEDS
    }
    by_subfamily = {}
    for sf in sorted({sf for (_t, _s, sf) in pop.values()}):
        elig = {tid for tid, (_t, _s, s_f) in pop.items() if s_f == sf}
        t_sf = next(t for (_tid, (t, _s, s_f)) in pop.items() if s_f == sf)
        by_subfamily[sf] = {
            "tier": t_sf,
            "n": len(elig),
            "pass1_passed": len(elig & p1_set),
            "pass4_passed": len(elig & p4_set),
            "pass_k2_repl_passed": len(elig & k2_set),
            "combined_pass4_or_k2_passed": len(elig & union_set),
        }

    def _mk_paired(ref: dict[str, set[str]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in r5_verify.MODES:
            out[m] = {"all": r5_verify.compute_paired_comparison(ref[m], r05_sets[m], all_ids)}
            for t in r5_verify.TIERS:
                out[m][t] = r5_verify.compute_paired_comparison(ref[m], r05_sets[m], set(by_tier_ids[t]))
        return out

    pa_hist = [
        {"step": 1, "loss": 2.2, "eta": 1e-6},
        {"step": 60, "loss": 0.2, "eta": 8e-4},
        {"step": 119, "loss": 0.19, "eta": 8e-4},
    ]
    pb_hist = [
        {"step": i + 1, "entropy": 0.20 + 0.01 * i, "kl": 0.05, "tactic_kl": 0.2, "grpo_dead_zone_rescued_frac": 0.01 * i}
        for i in range(4)
    ]
    hc = {
        "budget_cap_usd": 7.5,
        "h200_hourly_usd": 4.54,
        "resume_from_saved_sft": True,
        "prior_phase_a_wall_sec": 2000.0,
        "resume_container_wall_sec": 2200.0,
        "container_wall_sec": 4200.0,
        "estimated_modal_cost_usd": round((4200.0 / 3600.0) * 4.54, 4),
        "vram_total_gb": 140.401,
        "peak_vram_allocated_gb": 85.201,
        "vram_free_headroom_gb": 55.2,
        "nvml": {
            "telemetry_complete": True,
            "nvml_sample_ok": 100,
            "nvml_sample_fail": 0,
            "energy_joules_run": 360000.0,
            "energy_wh_run": 100.0,
            "total_tokens_accounted": 100000,
            "energy_j_per_tok": 3.6,
            "energy_tok_per_j": round(100000.0 / 360000.0, 4),
        },
    }
    ric = {
        "truncation_max_length": 2048,
        "non_k1_prompt_truncated_tasks": 0,
        "total_tasks": 120,
        "k1_early_halt_sentinels": len(p1_set),
        "measured_non_k1_tasks": 120 - len(p1_set),
        "contractive_measured_non_k1": 20,
        "contractive_all": 20 + len(p1_set),
        "mean_rho_hat_measured_non_k1": 0.42174,
        "halt_reasons": {
            "VERIFIED_EARLY_HALT": len(p1_set) + len(t2_rescued),
            "RICCATI_CONVERGED": 120 - len(p1_set) - len(t2_rescued) - 2,
            "CONTRACTION_GUARD_MAX_K": 2,
        },
    }
    ret = {
        "base_31b": {"token_top1_acc": 0.6059},
        "post_phase_a_sft": {"token_top1_acc": 0.6101},
        "selected_final": {"token_top1_acc": 0.6101},
        "sft_vs_base_top1_drop_pp": -0.42,
        "final_vs_base_top1_drop_pp": -0.42,
    }
    phase_b = {
        "online_rollout_stats": {"groups_active": 12, "zero_escape_breaches": 0, "tasks": 28, "total_rollouts": 112, "verified_rollouts": 31},
        "steps_completed": len(pb_hist),
        "history": pb_hist,
        "goodhart_halted": False,
        "time_cutoff_hit": False,
        "min_protected_entropy": round(min(r["entropy"] for r in pb_hist), 5),
        "mean_protected_entropy": round(sum(r["entropy"] for r in pb_hist) / len(pb_hist), 5),
        "max_kl": 0.05,
        "max_tactic_kl": 0.2,
        "mean_grpo_dead_zone_rescued_frac": round(sum(r["grpo_dead_zone_rescued_frac"] for r in pb_hist) / len(pb_hist), 5),
        "val_summary": {"passed_task_ids": ["s4_val_01"]},
        "actgra_init": {"non_lm_trainable": 0, "frozen_l0_9_trainable": 0, "henrici_kv_l15plus_trainable": 0},
        "geometry": {"max_qr_orth_err": 6e-8, "max_nullspace_leak": 3e-8, "max_radial_cos": 2e-8, "max_eta_post": 8e-4},
    }
    phase_a_base = {
        "eff_batch": 8,
        "steps_completed": 119,
        "skipped_long": 5,
        "tokens_trained": 0,
        "actgra_init": {"non_lm_trainable": 0, "frozen_l0_9_trainable": 0, "henrici_kv_l15plus_trainable": 0},
        "geometry": {"max_qr_orth_err": 5e-8, "max_nullspace_leak": 2e-8, "max_radial_cos": 1e-8, "max_eta_post": 8e-4, "eta_cap_per_layer": 8e-4},
    }
    bbp = {
        "probe_layers": ["L15_q_proj", "L25_down_proj", "L35_q_proj", "L45_down_proj", "L55_q_proj"],
        "checkpoints": [{"step": s, "source": "phase_a_container1_live"} for s in (15, 30, 45, 60, 75, 90, 105)]
        + [{"step": s, "source": "live_reloaded_saved_adapter"} for s in (80, 119)],
        "summary": {"num_checkpoints": 9},
    }
    bos = {"checked": 776, "violation_count": 0, "violations": []}
    ckpt_sel = {"selected_stage": "sft_fallback", "selection_reason": "val_overall_regressed(9<10)"}
    eval_audit = {
        "antidoom_checked": 546,
        "antidoom_flagged": 1,
        "antidoom_fp_on_verified": 0,
        "forbidden_axioms_total": 0,
        "observed_axioms_modal": dict(obs_ax),
        "solved_grind_hits": 0,
        "t2_diagnostic_error_classes": {"unsolved_goals": 120 - len(p1_set)},
        "t2_guard_passed": 120 - len(p1_set),
        "t2_repaired_attempted": 120 - len(p1_set),
        "zero_escape_audited": total_solved,
        "zero_escape_failures": [],
        "zero_escape_passed": total_solved,
    }
    g2_corpus = {
        "manifest_sha256": r5_verify.EXPECTED_STAGE4_MANIFEST_SHA,
        "verified_shards_count": 6,
        "rows_scanned": 3317,
        "exact_matches": 0,
        "alpha_ast_matches": 0,
        "ngram13_overlaps": 0,
        "pairwise_disjoint_verified": True,
        "sft_count": 960,
        "sft_by_tier": {"T1": 140, "T2": 340, "T3": 320, "T4": 160},
        "sft_qrat_count": 104,
        "sft_k2_repair_count": 150,
        "cispo_count": 28,
        "val_count": 30,
    }

    modal_raw: dict[str, Any] = {
        "schema": "wc_spec.round5_modal_raw.v1",
        "experiment_id": r5_verify.EXPECTED_EXPERIMENT_ID,
        "model_id": "google/gemma-4-31B-it",
        "prompt_style": "rstation_p40_v3",
        "benchmark_fingerprint_sha256": r5_verify.EXPECTED_BENCHMARK_FP,
        "lean_version": "Lean (version 4.36.0)",
        "runtime": {"allow_tf32_matmul": False, "allow_tf32_cudnn": False, "expandable_segments": True},
        "eval_records": eval_records,
        "modal_parity_anchor": {
            "pass1_passed": len(p1_set),
            "pass4_passed": len(p4_set),
            "pass_k2_repl_passed": len(k2_set),
            "combined_pass4_or_k2_passed": len(union_set),
            "k2_rescued_count": len(t2_rescued),
            "mean_unique_turn1_proofs": 4.0,
            "passed_task_ids": {m: sorted(s) for m, s in r05_sets.items()},
            "by_tier_pass1": {t: by_tier[t]["pass1_passed"] for t in r5_verify.TIERS},
            "by_tier_pass4": {t: by_tier[t]["pass4_passed"] for t in r5_verify.TIERS},
            "by_tier_k2_repl": {t: by_tier[t]["pass_k2_repl_passed"] for t in r5_verify.TIERS},
            "by_tier_union": {t: by_tier[t]["combined_pass4_or_k2_passed"] for t in r5_verify.TIERS},
            "observed_axioms": dict(obs_ax),
            "forbidden_axioms_total": 0,
            "solved_grind_hits": 0,
            "t2_diagnostic_error_classes": copy.deepcopy(eval_audit["t2_diagnostic_error_classes"]),
            "t2_guard_passed": 120 - len(p1_set),
            "t2_repaired_attempted": 120 - len(p1_set),
            "zero_escape_audited": total_solved,
            "zero_escape_passed": total_solved,
            "zero_escape_failures": [],
            "antidoom_checked": 546,
            "antidoom_flagged": 1,
            "antidoom_fp_on_verified": 0,
        },
        "g2_stage4_corpus_audit": {
            "manifest_sha256": r5_verify.EXPECTED_STAGE4_MANIFEST_SHA,
            "verified_shards": {
                "base_standalone_clean_sft.jsonl": {"lines": 1005},
                "t2_gold_verified_sft.jsonl": {"lines": 480},
                "t3_gold_verified_sft.jsonl": {"lines": 292},
                "k2_repair_traces_sft.jsonl": {"lines": 428},
                "stage4_combined_sft.jsonl": {"lines": 2205},
                "stage4_train_tasks.jsonl": {"lines": 1112},
            },
            "rows_scanned": 3317,
            "exact_matches": 0,
            "alpha_ast_matches": 0,
            "ngram13_overlaps": 0,
        },
        "split_stats": {
            "pairwise_disjoint_verified": True,
            "sft_count": 960,
            "sft_by_tier": {"T1": 140, "T2": 340, "T3": 320, "T4": 160},
            "sft_qrat_count": 104,
            "sft_k2_repair_count": 150,
            "cispo_count": 28,
            "val_count": 30,
        },
        "bos_audit": copy.deepcopy(bos),
        "checkpoint_selection": copy.deepcopy(ckpt_sel),
        "phase_a_sft": {**copy.deepcopy(phase_a_base), "history": pa_hist},
        "g10_bbp_telemetry": copy.deepcopy(bbp),
        "phase_b_online_cispo": copy.deepcopy(phase_b),
        "retention": copy.deepcopy(ret),
        "riccati_hidden": copy.deepcopy(ric),
        "hardware_and_cost": copy.deepcopy(hc),
    }

    data: dict[str, Any] = {
        "schema": r5_verify.EXPECTED_SCHEMA,
        "experiment_id": r5_verify.EXPECTED_EXPERIMENT_ID,
        "status_tag": "[PRE-AUDIT / TEAM-OPEN]",
        "model_id": "google/gemma-4-31B-it",
        "prompt_style": "rstation_p40_v3",
        "preregistration_sha256": "a" * 64,
        "preregistration_commit": "b" * 40,
        "modal_raw_sha256": "c" * 64,
        "benchmark": {
            "seeds": [42, 1337, 2026],
            "tiers": list(r5_verify.TIERS),
            "total_theorems": 120,
            "benchmark_fingerprint_sha256": r5_verify.EXPECTED_BENCHMARK_FP,
            "allowed_axioms": ["propext", "Quot.sound"],
        },
        "runtime": {
            "allow_tf32_matmul": False,
            "allow_tf32_cudnn": False,
            "expandable_segments": True,
            "lean_version_modal": "Lean (version 4.36.0)",
            "lean_version_local": "Lean (version 4.36.0)",
        },
        "preregistration_deviations": [{"id": d_id} for d_id in r5_verify.REQUIRED_DEVIATION_IDS],
        "two_container_provenance": {
            "container1_json_receipt_committed": False,
            "sft_examples_stepped": 952,
            "sft_split_total": 960,
            "bos_audit_disk_verified_checked": 776,
        },
        "headline": {
            "pass1_passed": len(p1_set),
            "pass1_rate": round(len(p1_set) / 120.0, 4),
            "pass1_ci95": r5_verify.wilson_ci95(len(p1_set), 120),
            "pass4_passed": len(p4_set),
            "pass4_rate": round(len(p4_set) / 120.0, 4),
            "pass4_ci95": r5_verify.wilson_ci95(len(p4_set), 120),
            "pass_k2_repl_passed": len(k2_set),
            "pass_k2_repl_rate": round(len(k2_set) / 120.0, 4),
            "pass_k2_repl_ci95": r5_verify.wilson_ci95(len(k2_set), 120),
            "combined_pass4_or_k2_passed": len(union_set),
            "combined_pass4_or_k2_rate": round(len(union_set) / 120.0, 4),
            "combined_pass4_or_k2_ci95": r5_verify.wilson_ci95(len(union_set), 120),
            "k2_rescued_count": len(t2_rescued),
            "mean_unique_turn1_proofs": 4.0,
            "beats_deepseek_v41_flash_1turn_p1": len(p1_set) > 50,
        },
        "passed_task_ids": {m: sorted(s) for m, s in r05_sets.items()},
        "by_tier": by_tier,
        "by_seed": by_seed,
        "by_subfamily": by_subfamily,
        "paired_mcnemar_vs_r03": _mk_paired(r03_sets),
        "paired_mcnemar_vs_r04": _mk_paired(r04_sets),
        "local_lean_parity": {
            "leanchecker_used": True,
            "leanchecker_failures": [],
            "pass1_exact_match": True,
            "pass4_exact_match": True,
            "k2_repl_exact_match": True,
            "union_exact_match": True,
            "total_proofs_replayed": total_solved,
            "local_lean_passed": total_solved,
            "leanchecker_passed": total_solved,
            "local_zero_escape_passed": total_solved,
            "local_forbidden_axioms_total": 0,
            "local_solved_grind_hits": 0,
            "observed_axioms_local": dict(obs_ax),
            "parity_100pct": True,
        },
        "r5_selfchecks_local": {
            "all_passed": True,
            "lean_oracle_caught": 14,
            "lean_oracle_total": 14,
            "kernel_tripwires_caught": 3,
            "kernel_tripwires_total": 3,
            "zero_escape_caught": 18,
            "zero_escape_total": 18,
            "goodhart_caught": 6,
            "goodhart_total": 6,
            "antidoom_caught": 7,
            "antidoom_total": 7,
            "antidoom_valid_fp": 0,
        },
        "eval_audit": eval_audit,
        "g2_stage4_corpus": g2_corpus,
        "bos_audit": bos,
        "checkpoint_selection": ckpt_sel,
        "phase_a_sft": {
            **phase_a_base,
            "history_summary": {
                "first_step": pa_hist[0],
                "mid_step": pa_hist[1],
                "last_step": pa_hist[2],
                "total_logged_steps": 3,
            },
        },
        "g10_bbp_telemetry": bbp,
        "phase_b_online_cispo": phase_b,
        "retention": ret,
        "riccati_hidden": ric,
        "hardware_and_cost": hc,
    }
    data["kill_gates"] = r5_verify.rederive_kill_gates(data)
    return data, modal_raw, r03_sets, r04_sets


class TestRound5Verifier(unittest.TestCase):
    def test_strict_json_types_and_eq(self) -> None:
        obj = r5_verify.strict_json_loads('{"x": 0, "y": 0.0, "z": 1.25}')
        self.assertEqual(obj, {"x": 0, "y": 0.0, "z": 1.25})
        self.assertTrue(r5_verify.strict_json_eq({"a": [1, True, "x"]}, {"a": [1, True, "x"]}))
        self.assertFalse(r5_verify.strict_json_eq(True, 1))
        self.assertFalse(r5_verify.strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(r5_verify.strict_json_eq([1, 2], [1]))
        self.assertFalse(r5_verify.strict_json_eq([1, 2], [1, 3]))
        self.assertEqual(r5_verify.strict_json_loads('{"i": ' + "9" * 64 + "}")["i"], int("9" * 64))
        self.assertAlmostEqual(r5_verify.strict_json_loads('{"f": 0.' + "1" * 62 + "}")["f"], 1.0 / 9.0, places=10)
        with self.assertRaises(r5_verify.VerifyError) as ctx_len:
            r5_verify.strict_json_loads('{"big": ' + "9" * 65 + "}")
        self.assertEqual(ctx_len.exception.code, "R5_INT_LITERAL_LEN")
        with self.assertRaises(r5_verify.VerifyError) as ctx_flen:
            r5_verify.strict_json_loads('{"f": 0.' + "1" * 65 + "}")
        self.assertEqual(ctx_flen.exception.code, "R5_FLOAT_LITERAL_LEN")
        with self.assertRaises(r5_verify.VerifyError) as ctx_b:
            r5_verify.require_bool(1, "flag")
        self.assertEqual(ctx_b.exception.code, "R5_BOOL_TYPE")
        with self.assertRaises(r5_verify.VerifyError) as ctx_n:
            r5_verify.require_finite_num(True, "num")
        self.assertEqual(ctx_n.exception.code, "R5_NUM_TYPE")
        with self.assertRaises(r5_verify.VerifyError) as ctx_nan:
            r5_verify.require_finite_num(float("nan"), "num")
        self.assertEqual(ctx_nan.exception.code, "R5_02_NONFINITE_NAN")
        with self.assertRaises(r5_verify.VerifyError) as ctx_lo:
            r5_verify.require_int(-1, "k", lo=0)
        self.assertEqual(ctx_lo.exception.code, "R5_INT_RANGE")
        with self.assertRaises(r5_verify.VerifyError) as ctx_hi:
            r5_verify.require_int(121, "k", hi=120)
        self.assertEqual(ctx_hi.exception.code, "R5_INT_RANGE")

    def test_exhaustive_guard_coverage(self) -> None:
        eq_data, _eq_raw, r03_s, r04_s = _make_synthetic_bundle(
            p1_per_tier=(14, 10, 18, 12), p4_per_tier=(14, 10, 18, 12), k2_extra_per_tier=(0, 0, 0, 0)
        )
        r5_verify.validate_results_dict(eq_data, r03_ids=r03_s, r04_ids=r04_s)

        d_ok, raw_ok, _, _ = _make_synthetic_bundle()
        with self.assertRaises(r5_verify.VerifyError):
            r5_verify.validate_results_dict([])  # type: ignore[arg-type]

        def _check_fail(mut_fn: Any, expected_code: str) -> None:
            d = copy.deepcopy(d_ok)
            mut_fn(d)
            with self.assertRaises(r5_verify.VerifyError) as ctx:
                r5_verify.validate_results_dict(d)
            self.assertEqual(ctx.exception.code, expected_code)

        _check_fail(lambda d: d.__setitem__("experiment_id", "WRONG"), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d.__setitem__("preregistration_sha256", "short"), "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
        _check_fail(lambda d: d["benchmark"].__setitem__("total_theorems", 119), "R5_09_BENCHMARK_FP_MISMATCH")
        _check_fail(lambda d: d["passed_task_ids"].__setitem__("pass1", "not_a_list"), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["passed_task_ids"]["pass1"].append(d["passed_task_ids"]["pass1"][0]), "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["passed_task_ids"]["pass1"].append("unknown_tid"), "R5_11_UNION_SET_MISMATCH")

        # Preregistration deviation ledger guards (tuple isolates isinstance(devs, list) from dev_ids check)
        _check_fail(lambda d: d.__setitem__("preregistration_deviations", tuple(d["preregistration_deviations"])), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["preregistration_deviations"][0].__setitem__("id", "WRONG"), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d.__setitem__("two_container_provenance", None), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["two_container_provenance"].__setitem__("container1_json_receipt_committed", True), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["two_container_provenance"].__setitem__("sft_examples_stepped", 960), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["two_container_provenance"].__setitem__("sft_split_total", 952), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["two_container_provenance"].__setitem__("bos_audit_disk_verified_checked", 1214), "R5_08_BAD_SCHEMA")

        def _mut_p1_not_sub_k2(d: dict[str, Any]) -> None:
            k2_list = list(d["passed_task_ids"]["k2_repl"])
            k2_list.remove("fresh_s2026_T1_00")
            k2_list.append("fresh_s2026_T1_09")
            d["passed_task_ids"]["k2_repl"] = sorted(k2_list)
            new_u = sorted(set(d["passed_task_ids"]["pass4"]) | set(k2_list))
            d["passed_task_ids"]["union"] = new_u
            d["headline"]["combined_pass4_or_k2_passed"] = len(new_u)
            d["headline"]["combined_pass4_or_k2_rate"] = round(len(new_u) / 120.0, 4)
            d["headline"]["combined_pass4_or_k2_ci95"] = r5_verify.wilson_ci95(len(new_u), 120)
            d["headline"]["k2_rescued_count"] = len(set(k2_list) - set(d["passed_task_ids"]["pass1"]))
            d["by_tier"]["T1"]["combined_pass4_or_k2_passed"] += 1
            d["by_seed"]["2026"]["combined_pass4_or_k2_passed"] += 1

        _check_fail(_mut_p1_not_sub_k2, "R5_11_UNION_SET_MISMATCH")

        def _mut_union_swap(d: dict[str, Any]) -> None:
            u_list = list(d["passed_task_ids"]["union"])
            u_list.remove("fresh_s2026_T1_00")
            u_list.append("fresh_s2026_T1_09")
            d["passed_task_ids"]["union"] = sorted(u_list)

        _check_fail(_mut_union_swap, "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["headline"].__setitem__("pass1_passed", d["headline"]["pass1_passed"] - 1), "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["headline"].__setitem__("pass4_passed", d["headline"]["pass4_passed"] - 1), "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["headline"].__setitem__("pass_k2_repl_passed", d["headline"]["pass_k2_repl_passed"] - 1), "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["headline"].__setitem__("combined_pass4_or_k2_passed", d["headline"]["combined_pass4_or_k2_passed"] - 1), "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["headline"].__setitem__("k2_rescued_count", d["headline"]["k2_rescued_count"] + 1), "R5_11_UNION_SET_MISMATCH")
        _check_fail(lambda d: d["headline"].__setitem__("beats_deepseek_v41_flash_1turn_p1", False), "R5_08_BAD_SCHEMA")
        _check_fail(lambda d: d["headline"].__setitem__("pass1_rate", 0.1111), "R5_12_WILSON_CI_DRIFT")
        _check_fail(lambda d: d["by_tier"]["T1"].__setitem__("n", 29), "R5_13_TIER_SUM_DRIFT")
        _check_fail(lambda d: d["by_seed"]["42"].__setitem__("n", 39), "R5_14_SEED_SUM_DRIFT")
        _check_fail(lambda d: d["paired_mcnemar_vs_r03"]["pass1"]["all"].__setitem__("neither", 0), "R5_15_MCNEMAR_P_DRIFT")
        _check_fail(lambda d: d["paired_mcnemar_vs_r03"]["pass1"]["all"].__setitem__("net", 99), "R5_15_MCNEMAR_P_DRIFT")
        _check_fail(lambda d: d["paired_mcnemar_vs_r03"]["pass1"]["all"].__setitem__("mcnemar_p_one_sided_gain", 0.555555), "R5_15_MCNEMAR_P_DRIFT")
        _check_fail(lambda d: d["kill_gates"].pop("G10_bbp_mcnemar_hygiene"), "R5_08_BAD_SCHEMA")

        # Validate raw bytes, size boundaries, live R5 summary & recorded_r5 parity, and benchmark FP helper
        self.assertEqual(r5_verify.validate_raw_bytes_and_text(b"a" * 10, b"b" * 10, max_res_bytes=10, max_raw_bytes=10), ("a" * 10, "b" * 10))
        with self.assertRaises(r5_verify.VerifyError) as c_r1:
            r5_verify.validate_raw_bytes_and_text(b"a" * 11, b"b", max_res_bytes=10, max_raw_bytes=10)
        self.assertEqual(c_r1.exception.code, "R5_SIZE_LIMIT")
        with self.assertRaises(r5_verify.VerifyError) as c_r2:
            r5_verify.validate_raw_bytes_and_text(b"a", b"b" * 11, max_res_bytes=10, max_raw_bytes=10)
        self.assertEqual(c_r2.exception.code, "R5_SIZE_LIMIT")
        with self.assertRaises(r5_verify.VerifyError) as c_r3:
            r5_verify.validate_raw_bytes_and_text(("/" + "home/bob").encode(), b"b")
        self.assertEqual(c_r3.exception.code, "R5_HYGIENE_HOST_PATH")
        with self.assertRaises(r5_verify.VerifyError) as c_r3b:
            r5_verify.validate_raw_bytes_and_text(b"a", ("/" + "workspace/run").encode())
        self.assertEqual(c_r3b.exception.code, "R5_HYGIENE_HOST_PATH")
        with self.assertRaises(r5_verify.VerifyError) as c_r4:
            r5_verify.validate_raw_bytes_and_text(("hf" + "_" + "a" * 20).encode(), b"b")
        self.assertEqual(c_r4.exception.code, "R5_HYGIENE_SECRET")

        tw3 = [{"caught": True}, {"caught": True}, {"caught": True}]
        ok_r5 = r5_verify.check_live_r5_summary(
            {"all_caught": True, "caught": 14, "total_attacks": 14, "kernel_direct_tripwires": tw3},
            {"all_passed": True, "caught": 18, "total_attacks": 18},
            {"all_passed": True, "caught": 6, "total_attacks": 6},
            {"all_passed": True, "caught": 7, "degenerate_loops": 7, "false_positives": 0},
            recorded_r5=d_ok["r5_selfchecks_local"],
        )
        self.assertTrue(ok_r5["executed"])
        with self.assertRaises(r5_verify.VerifyError) as c_l5:
            r5_verify.check_live_r5_summary(
                {"all_caught": False, "caught": 13, "total_attacks": 14, "kernel_direct_tripwires": tw3},
                {"all_passed": True, "caught": 18, "total_attacks": 18},
                {"all_passed": True, "caught": 6, "total_attacks": 6},
                {"all_passed": True, "caught": 7, "degenerate_loops": 7, "false_positives": 0},
            )
        self.assertEqual(c_l5.exception.code, "R5_16_G1_FORBIDDEN_AXIOM_SPIN")
        with self.assertRaises(r5_verify.VerifyError) as c_l5_tw:
            r5_verify.check_live_r5_summary(
                {"all_caught": True, "caught": 14, "total_attacks": 14, "kernel_direct_tripwires": tw3[:2]},
                {"all_passed": True, "caught": 18, "total_attacks": 18},
                {"all_passed": True, "caught": 6, "total_attacks": 6},
                {"all_passed": True, "caught": 7, "degenerate_loops": 7, "false_positives": 0},
            )
        self.assertEqual(c_l5_tw.exception.code, "R5_16_G1_FORBIDDEN_AXIOM_SPIN")
        bad_rec_r5 = dict(d_ok["r5_selfchecks_local"], lean_oracle_caught=13)
        with self.assertRaises(r5_verify.VerifyError) as c_l5_par:
            r5_verify.check_live_r5_summary(
                {"all_caught": True, "caught": 14, "total_attacks": 14, "kernel_direct_tripwires": tw3},
                {"all_passed": True, "caught": 18, "total_attacks": 18},
                {"all_passed": True, "caught": 6, "total_attacks": 6},
                {"all_passed": True, "caught": 7, "degenerate_loops": 7, "false_positives": 0},
                recorded_r5=bad_rec_r5,
            )
        self.assertEqual(c_l5_par.exception.code, "R5_16_G1_FORBIDDEN_AXIOM_SPIN")

        r5_verify.check_benchmark_fp(r5_verify.EXPECTED_BENCHMARK_FP)
        with self.assertRaises(r5_verify.VerifyError) as c_fp:
            r5_verify.check_benchmark_fp("0" * 64)
        self.assertEqual(c_fp.exception.code, "R5_09_BENCHMARK_FP_MISMATCH")

        # Live Lean replay parity helper + scorer module loader error guards
        lp_ok = r5_verify.check_live_lean_replay_parity(d_ok["local_lean_parity"], copy.deepcopy(d_ok["local_lean_parity"]))
        self.assertTrue(lp_ok["executed"])
        bad_lp = copy.deepcopy(d_ok["local_lean_parity"])
        bad_lp["parity_100pct"] = False
        with self.assertRaises(r5_verify.VerifyError) as c_lp:
            r5_verify.check_live_lean_replay_parity(d_ok["local_lean_parity"], bad_lp)
        self.assertEqual(c_lp.exception.code, "R5_18_G3_PARITY_SPIN")
        with tempfile.TemporaryDirectory() as td_mod:
            p_td = Path(td_mod)
            with self.assertRaises(r5_verify.VerifyError) as c_m1:
                r5_verify._load_score_round5_module(p_td)
            self.assertEqual(c_m1.exception.code, "R5_08_BAD_SCHEMA")
            bad_txt = p_td / "not_python.txt"
            bad_txt.write_text("noop\n", encoding="utf-8")
            with self.assertRaises(r5_verify.VerifyError) as c_m2:
                r5_verify._load_score_round5_module(p_td, scorer_path=bad_txt)
            self.assertEqual(c_m2.exception.code, "R5_08_BAD_SCHEMA")

        # Validate modal_raw parity + drift detection
        score_mod = r5_verify._load_score_round5_module(REPO_ROOT)
        pop = r5_verify._build_synthetic_population()
        mp = r5_verify.validate_modal_raw_parity(d_ok, raw_ok, suite_index=pop, score_mod=score_mod)
        self.assertTrue(mp["modal_raw_verified"])
        d_bad_rt = copy.deepcopy(d_ok)
        d_bad_rt["runtime"]["lean_version_modal"] = "Lean (tampered)"
        with self.assertRaises(r5_verify.VerifyError) as c_rt:
            r5_verify.validate_modal_raw_parity(d_bad_rt, raw_ok, suite_index=pop, score_mod=score_mod)
        self.assertEqual(c_rt.exception.code, "R5_26_MODAL_RAW_PARITY_DRIFT")
        d_bad_rep = copy.deepcopy(d_ok)
        d_bad_rep["local_lean_parity"]["total_proofs_replayed"] = 1
        with self.assertRaises(r5_verify.VerifyError) as c_rep:
            r5_verify.validate_modal_raw_parity(d_bad_rep, raw_ok, suite_index=pop, score_mod=score_mod)
        self.assertEqual(c_rep.exception.code, "R5_26_MODAL_RAW_PARITY_DRIFT")
        d_bad_ax = copy.deepcopy(d_ok)
        d_bad_ax["local_lean_parity"]["observed_axioms_local"] = {"propext": 1}
        with self.assertRaises(r5_verify.VerifyError) as c_ax:
            r5_verify.validate_modal_raw_parity(d_bad_ax, raw_ok, suite_index=pop, score_mod=score_mod)
        self.assertEqual(c_ax.exception.code, "R5_26_MODAL_RAW_PARITY_DRIFT")

    def test_wilson_and_mcnemar_exact(self) -> None:
        self.assertEqual(r5_verify.wilson_ci95(0, 120), [0.0, 3.1])
        self.assertEqual(r5_verify.wilson_ci95(60, 120), [41.19, 58.81])
        self.assertEqual(r5_verify.wilson_ci95(120, 120), [96.9, 100.0])
        with self.assertRaises(r5_verify.VerifyError):
            r5_verify.wilson_ci95(5, 4)
        self.assertEqual(r5_verify.exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertEqual(r5_verify.exact_mcnemar_one_sided_gain(0, 0), 1.0)
        self.assertEqual(r5_verify.exact_mcnemar_two_sided(10, 0), round(2.0 / 1024.0, 6))
        self.assertEqual(r5_verify.exact_mcnemar_one_sided_gain(10, 0), round(1.0 / 1024.0, 6))
        self.assertEqual(r5_verify.exact_mcnemar_two_sided(3, 3), 1.0)

    def test_full_validation_and_32_r5_controls(self) -> None:
        data, modal_raw, r03_sets, r04_sets = _make_synthetic_bundle()
        score_mod = r5_verify._load_score_round5_module(REPO_ROOT)
        res = r5_verify.validate_results_dict(
            data,
            r03_ids=r03_sets,
            r04_ids=r04_sets,
            expected_modal_raw_sha="c" * 64,
            expected_prereg_sha="a" * 64,
        )
        self.assertTrue(all(v == "PASS" for v in res["expected_gates"].values()))
        r5 = r5_verify.run_r5_negative_controls(data, baseline_raw=modal_raw, score_mod=score_mod)
        self.assertEqual(r5["total_controls"], 32)
        self.assertEqual(r5["caught"], 32)
        self.assertTrue(r5["all_passed"])

    def test_gate_boundaries_and_failure_branches(self) -> None:
        low_data, _low_raw, r03_s, r04_s = _make_synthetic_bundle(p1_per_tier=(11, 11, 11, 11))
        self.assertEqual(low_data["kill_gates"]["G9_primary_efficacy_spend"], "FAIL_PRIMARY_EFFICACY")
        r5_verify.validate_results_dict(low_data, r03_ids=r03_s, r04_ids=r04_s)

        # G1 non-vacuous & r5_selfchecks_local count boundaries
        d_ok, _, _, _ = _make_synthetic_bundle()
        for k_field, bad_v in (
            ("lean_oracle_total", 13),
            ("kernel_tripwires_total", 2),
            ("zero_escape_total", 17),
            ("goodhart_total", 5),
            ("antidoom_total", 6),
            ("antidoom_valid_fp", 1),
        ):
            d_m = copy.deepcopy(d_ok)
            d_m["r5_selfchecks_local"][k_field] = bad_v
            if k_field.endswith("_total"):
                d_m["r5_selfchecks_local"][k_field.replace("_total", "_caught")] = bad_v
            self.assertEqual(r5_verify.rederive_kill_gates(d_m)["G1_zero_escape_axioms"], "FAIL")

        d_ze0 = copy.deepcopy(d_ok)
        d_ze0["eval_audit"]["zero_escape_audited"] = 0
        d_ze0["eval_audit"]["zero_escape_passed"] = 0
        d_ze0["local_lean_parity"]["total_proofs_replayed"] = 0
        d_ze0["local_lean_parity"]["local_lean_passed"] = 0
        d_ze0["local_lean_parity"]["leanchecker_passed"] = 0
        d_ze0["local_lean_parity"]["local_zero_escape_passed"] = 0
        g_vac = r5_verify.rederive_kill_gates(d_ze0)
        self.assertEqual(g_vac["G1_zero_escape_axioms"], "FAIL")
        self.assertEqual(g_vac["G3_local_modal_parity"], "FAIL")

        d_lcf = copy.deepcopy(d_ok)
        d_lcf["local_lean_parity"]["leanchecker_failures"] = ["FORGED"]
        self.assertEqual(r5_verify.rederive_kill_gates(d_lcf)["G3_local_modal_parity"], "FAIL")

        d_axf = copy.deepcopy(d_ok)
        d_axf["local_lean_parity"]["observed_axioms_local"] = {"propext": 1, "Classical.choice": 1}
        d_axf["eval_audit"]["observed_axioms_modal"] = {"propext": 1, "Classical.choice": 1}
        self.assertEqual(r5_verify.rederive_kill_gates(d_axf)["G3_local_modal_parity"], "FAIL")

        d_g2_0 = copy.deepcopy(d_ok)
        d_g2_0["g2_stage4_corpus"]["rows_scanned"] = 0
        self.assertEqual(r5_verify.rederive_kill_gates(d_g2_0)["G2_zero_leak_stage4"], "FAIL")

        # G4 exact boundary (T3 union=19 and k2=17 -> FAIL; T3 k2=18 -> PASS; T3 union=20 -> PASS)
        g4_fail = copy.deepcopy(low_data)
        g4_fail["by_tier"]["T3"]["combined_pass4_or_k2_passed"] = 19
        g4_fail["by_tier"]["T3"]["pass_k2_repl_passed"] = 17
        self.assertEqual(r5_verify.rederive_kill_gates(g4_fail)["G4_retention_t3_recovery_bos"], "FAIL")

        g4_k2_ok = copy.deepcopy(low_data)
        g4_k2_ok["by_tier"]["T3"]["combined_pass4_or_k2_passed"] = 19
        g4_k2_ok["by_tier"]["T3"]["pass_k2_repl_passed"] = 18
        g4_k2_ok["by_tier"]["T2"]["combined_pass4_or_k2_passed"] = 9
        g4_k2_ok["by_tier"]["T4"]["combined_pass4_or_k2_passed"] = 15
        self.assertEqual(r5_verify.rederive_kill_gates(g4_k2_ok)["G4_retention_t3_recovery_bos"], "PASS")

        # G5 strict eta_cap (no *1.001 slack!) & CISPO step==0 vs >0
        d_eta_sft = copy.deepcopy(d_ok)
        d_eta_sft["phase_a_sft"]["geometry"]["max_eta_post"] = 8.001e-4
        self.assertEqual(r5_verify.rederive_kill_gates(d_eta_sft)["G5_actgra_fp64_vram_headroom"], "FAIL")

        d_eta_c = copy.deepcopy(d_ok)
        d_eta_c["phase_b_online_cispo"]["geometry"]["max_eta_post"] = 8.001e-4
        self.assertEqual(r5_verify.rederive_kill_gates(d_eta_c)["G5_actgra_fp64_vram_headroom"], "FAIL")

        d_c0 = copy.deepcopy(d_ok)
        d_c0["phase_b_online_cispo"]["steps_completed"] = 0
        d_c0["phase_b_online_cispo"]["min_protected_entropy"] = None
        gates_c0 = r5_verify.rederive_kill_gates(d_c0)
        self.assertEqual(gates_c0["G5_actgra_fp64_vram_headroom"], "PASS")
        self.assertEqual(gates_c0["G6_cispo_anti_collapse"], "FAIL")

        d_cleak = copy.deepcopy(d_ok)
        d_cleak["phase_b_online_cispo"]["geometry"]["max_nullspace_leak"] = 2e-6
        self.assertEqual(r5_verify.rederive_kill_gates(d_cleak)["G5_actgra_fp64_vram_headroom"], "FAIL")

        d_wall = copy.deepcopy(d_ok)
        d_wall["hardware_and_cost"]["container_wall_sec"] = 5701.0
        self.assertEqual(r5_verify.rederive_kill_gates(d_wall)["G9_primary_efficacy_spend"], "FAIL_SPEND")

        d_bbp = copy.deepcopy(d_ok)
        d_bbp["g10_bbp_telemetry"]["summary"]["num_checkpoints"] = 3
        self.assertEqual(r5_verify.rederive_kill_gates(d_bbp)["G10_bbp_mcnemar_hygiene"], "FAIL")

        with self.assertRaises(r5_verify.VerifyError) as c_raw:
            r5_verify.validate_results_dict(d_ok, expected_modal_raw_sha="f" * 64)
        self.assertEqual(c_raw.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
        with self.assertRaises(r5_verify.VerifyError) as c_pre:
            r5_verify.validate_results_dict(d_ok, expected_prereg_sha="f" * 64)
        self.assertEqual(c_pre.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")

        d_bad_mc = copy.deepcopy(d_ok)
        d_bad_mc["paired_mcnemar_vs_r04"]["pass1"]["all"]["retained"] += 1
        d_bad_mc["paired_mcnemar_vs_r04"]["pass1"]["all"]["neither"] -= 1
        with self.assertRaises(r5_verify.VerifyError) as c_mc:
            r5_verify.validate_results_dict(d_bad_mc, r04_ids=r04_s)
        self.assertEqual(c_mc.exception.code, "R5_15_MCNEMAR_P_DRIFT")

        with self.assertRaises(r5_verify.VerifyError) as c_nc:
            r5_verify._expect_code("noop", "R5_01_DUPLICATE_KEY", lambda: None)
        self.assertEqual(c_nc.exception.code, "R5_CONTROL_NOT_CAUGHT")
        with self.assertRaises(r5_verify.VerifyError) as c_wc:
            r5_verify._expect_code("wrong", "R5_01_DUPLICATE_KEY", lambda: r5_verify.require(False, "R5_08_BAD_SCHEMA", "x"))
        self.assertEqual(c_wc.exception.code, "R5_CONTROL_WRONG_CODE")

    def test_doc_parity_sha256sums_and_repo_hygiene(self) -> None:
        d, _, _, _ = _make_synthetic_bundle()
        hl = d["headline"]
        bt = d["by_tier"]
        hc = d["hardware_and_cost"]
        pb = d["phase_b_online_cispo"]
        ric = d["riccati_hidden"]
        lp = d["local_lean_parity"]
        bos = d["bos_audit"]
        p1, p4, k2, un = (
            f"{hl['pass1_passed']}/120",
            f"{hl['pass4_passed']}/120",
            f"{hl['pass_k2_repl_passed']}/120",
            f"{hl['combined_pass4_or_k2_passed']}/120",
        )
        t_row = " | ".join(
            f"**`{bt[t]['pass1_passed']} / {bt[t]['pass4_passed']} / {bt[t]['pass_k2_repl_passed']} / {bt[t]['combined_pass4_or_k2_passed']}`**"
            for t in r5_verify.TIERS
        )
        rep = (
            f"{d['experiment_id']} {d['status_tag']} {d['preregistration_sha256'][:16]} {d['modal_raw_sha256'][:16]} "
            f"{p1} {p4} {k2} {un} {t_row} {lp['leanchecker_passed']}/{lp['total_proofs_replayed']} "
            f"{bos['checked']}/{bos['checked']} {hc['vram_free_headroom_gb']} GB ${hc['estimated_modal_cost_usd']:.4f} "
            f"{pb['min_protected_entropy']:.5f} {ric['mean_rho_hat_measured_non_k1']:.5f} "
            f"{d['kill_gates']['G9_primary_efficacy_spend']} Preregistration Deviations DEV-01 DEV-02 DEV-03 "
            f"952 0.51% 2.63% VERIFIED_EARLY_HALT = 73 scripts/score_round5_stage4.py"
        )
        idx = f"Round 05 round_05_stage4_cispo_bbp {p1} {p4} {k2} {un} score_round5_stage4.py SHA256SUMS"
        rdm = f"Round 05 {p1} score_round5_stage4.py"
        sub = 'final_review: false\n  round05_status: "ok"\n'
        r5_verify.validate_doc_parity(d, rep, idx, rdm, submission_yaml_text=sub)

        with self.assertRaises(r5_verify.VerifyError) as c_hp:
            r5_verify.validate_doc_parity(d, rep + " /" + "home/alice/x", idx, rdm)
        self.assertEqual(c_hp.exception.code, "R5_HYGIENE_HOST_PATH")
        with self.assertRaises(r5_verify.VerifyError) as c_root:
            r5_verify.scan_bundle_text_hygiene({"x": "/" + "root/secret"})
        self.assertEqual(c_root.exception.code, "R5_HYGIENE_HOST_PATH")
        with self.assertRaises(r5_verify.VerifyError) as c_crlf:
            r5_verify.scan_bundle_text_hygiene({"x": "ok\r\n"})
        self.assertEqual(c_crlf.exception.code, "R5_06_CRLF_FORBIDDEN")
        with self.assertRaises(r5_verify.VerifyError) as c_sec:
            r5_verify.validate_doc_parity(d, rep + " " + "ghp" + "_1234567890abcdef", idx, rdm)
        self.assertEqual(c_sec.exception.code, "R5_HYGIENE_SECRET")
        with self.assertRaises(r5_verify.VerifyError) as c_dp:
            r5_verify.validate_doc_parity(d, "missing", idx, rdm)
        self.assertEqual(c_dp.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_1214:
            r5_verify.validate_doc_parity(d, rep + " 1,214", idx, rdm)
        self.assertEqual(c_1214.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_cc:
            r5_verify.validate_doc_parity(d, rep + " climbed cleanly", idx, rdm)
        self.assertEqual(c_cc.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_dp2:
            r5_verify.validate_doc_parity(d, rep, "missing", rdm)
        self.assertEqual(c_dp2.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_dp3:
            r5_verify.validate_doc_parity(d, rep, idx, "missing")
        self.assertEqual(c_dp3.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_sub:
            r5_verify.validate_doc_parity(d, rep, idx, rdm, submission_yaml_text="final_review: true\n")
        self.assertEqual(c_sub.exception.code, "R5_DOC_PARITY")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.txt").write_text("clean\n", encoding="utf-8")
            self.assertEqual(r5_verify.scan_repo_hygiene(root), {"weights_in_git": 0, "pycache_count": 0})
            (root / "bad.pt").write_bytes(b"123")
            with self.assertRaises(r5_verify.VerifyError) as c_w:
                r5_verify.scan_repo_hygiene(root)
            self.assertEqual(c_w.exception.code, "R5_HYGIENE_WEIGHTS")
            (root / "bad.pt").unlink()
            (root / "bad.pyc").write_bytes(b"123")
            with self.assertRaises(r5_verify.VerifyError) as c_p:
                r5_verify.scan_repo_hygiene(root)
            self.assertEqual(c_p.exception.code, "R5_HYGIENE_PYCACHE")
            (root / "bad.pyc").unlink()

            # SHA256SUMS positive + negative controls
            sha_lines = []
            for fname in r5_verify.REQUIRED_SHA256SUM_FILES:
                content = f"content-{fname}\n".encode("utf-8")
                (root / fname).write_bytes(content)
                sha_lines.append(f"{hashlib.sha256(content).hexdigest()}  {fname}")
            good_sha = "\n".join(sha_lines) + "\n"
            parsed = r5_verify.verify_sha256sums(root, good_sha)
            self.assertEqual(set(parsed.keys()), set(r5_verify.REQUIRED_SHA256SUM_FILES))
            with self.assertRaises(r5_verify.VerifyError) as c_s_crlf:
                r5_verify.verify_sha256sums(root, good_sha.replace("\n", "\r\n"))
            self.assertEqual(c_s_crlf.exception.code, "R5_06_CRLF_FORBIDDEN")
            with self.assertRaises(r5_verify.VerifyError) as c_s_bad:
                r5_verify.verify_sha256sums(root, "bad line\n")
            self.assertEqual(c_s_bad.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
            with self.assertRaises(r5_verify.VerifyError) as c_s_dup:
                r5_verify.verify_sha256sums(root, sha_lines[0] + "\n" + good_sha)
            self.assertEqual(c_s_dup.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
            with self.assertRaises(r5_verify.VerifyError) as c_s_miss:
                r5_verify.verify_sha256sums(root, "\n".join(sha_lines[:2]) + "\n")
            self.assertEqual(c_s_miss.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
            with self.assertRaises(r5_verify.VerifyError) as c_s_mis:
                r5_verify.verify_sha256sums(root, good_sha.replace(sha_lines[0][:8], "0" * 8))
            self.assertEqual(c_s_mis.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
            with self.assertRaises(r5_verify.VerifyError) as c_s_nofile:
                r5_verify.verify_sha256sums(root, f"{'0' * 64}  nonexistent.json\n" + good_sha)
            self.assertEqual(c_s_nofile.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")

    def test_runner_helpers_cispo_bbp_g2_and_4way_splits(self) -> None:
        if not (REPO_ROOT / "src" / "wc_spec").is_dir():
            return
        for p in (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "experiments" / "convergence_wave_p393_p400" / "p396_cispo_anti_collapse"),
            str(REPO_ROOT / "experiments" / "convergence_wave_p393_p400" / "p400_bbp_early_stopping"),
        ):
            if p not in sys.path:
                sys.path.insert(0, p)
        import bbp_early_stop as bbp_mod
        import cispo_objective as cispo_mod
        import modal_round5_h200 as r5_runner

        m1 = r5_runner.build_r5_turn1_messages("theorem foo (n : Nat) : n = n", tier="T1")
        self.assertIn("NEVER use `grind`", m1[0]["content"])
        self.assertIn("constructor <;> omega", m1[0]["content"])
        plan = r5_runner.build_r5_k2_repair_plan("theorem foo (n : Nat) : n = n", "by omega", "Verify.lean:1:1: error: unsolved goals", tier="T2")
        self.assertTrue(plan.guard.passed)
        self.assertIn("constructor <;> omega", plan.messages[1]["content"])
        self.assertIsNone(r5_runner._check_gemma4_bos_strict([2, 10, 20]))
        self.assertIsNotNone(r5_runner._check_gemma4_bos_strict([10, 20]))
        self.assertEqual(r5_runner._select_sft_checkpoint_prereg(12, 10)[0], "sft_step80")
        self.assertEqual(r5_runner._select_sft_checkpoint_prereg(11, 10)[0], "sft_step120")
        self.assertEqual(
            r5_runner._select_final_checkpoint_prereg(
                cispo_active_groups=6, cispo_steps_completed=4, cispo_goodhart_halted=False,
                cispo_min_entropy=0.25, cispo_zero_escape_violations=0, sft_val_passed=10,
                cispo_val_passed=11, cispo_retention_top1_drop_pp=0.5,
            )[0],
            "online_cispo",
        )
        cfg = cispo_mod.CISPOConfig(eps_low=0.20, eps_high=0.20, c_max=0.50, strict_r_lex_margin=True)
        pen = cispo_mod.apply_turn_quantile_penalties([1.0, 0.2, 0.0], [100, 120, 200], [1, 1, 1], cfg)
        self.assertTrue(pen["verified_dominates_all"])
        gate = bbp_mod.BBPEarlyStoppingGate(bbp_mod.BBPGateConfig())
        tel = gate.update_from_singular_values(15, [10.0, 4.0, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7], 8, 64, require_sorted=True)
        self.assertGreater(tel.signal_fraction, 0.0)

        # Verify P2-1 (4-way eval disjointness) & P2-2 (6/6 shard scan + manifest line-count check)
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            msg = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
            sft_rows = [
                {"task_id": "s4_t1_0", "tier": "T1", "seed": 201, "dataset_split": "stage3_base_clean", "subfamily": "t1_a", "theorem_signature": "theorem t1_0 (n : Nat) : n = n", "messages": msg},
                {"task_id": "s4_t2_0", "tier": "T2", "seed": 202, "dataset_split": "stage4_t2_gold", "subfamily": "t2_qrat_field_order", "theorem_signature": "theorem t2_0 (n : Int) : n = n", "messages": msg},
                {"task_id": "s4_t3_0", "tier": "T3", "seed": 203, "dataset_split": "stage4_t3_gold", "subfamily": "t3_a", "theorem_signature": "theorem t3_0 (n : Nat) : n + 0 = n", "messages": msg},
                {"task_id": "s4_t4_0", "tier": "T4", "seed": 204, "dataset_split": "stage4_k2_repair", "subfamily": "t4_a", "theorem_signature": "theorem t4_0 (n : Nat) : 0 + n = n", "messages": msg},
            ]
            task_rows = [
                {"task_id": "s4_val_t2", "tier": "T2", "seed": 247, "subfamily": "t2_a", "theorem_signature": "theorem vt2 (n : Nat) : n = n"},
                {"task_id": "s4_val_t3", "tier": "T3", "seed": 248, "subfamily": "t3_a", "theorem_signature": "theorem vt3 (n : Nat) : n = n"},
                {"task_id": "s4_cispo_t2", "tier": "T2", "seed": 210, "subfamily": "t2_a", "theorem_signature": "theorem ct2 (n : Nat) : n = n"},
                {"task_id": "s4_cispo_t3", "tier": "T3", "seed": 211, "subfamily": "t3_a", "theorem_signature": "theorem ct3 (n : Nat) : n = n"},
            ]
            shard_data = {
                "base_standalone_clean_sft.jsonl": [sft_rows[0]],
                "t2_gold_verified_sft.jsonl": [sft_rows[1]],
                "t3_gold_verified_sft.jsonl": [sft_rows[2]],
                "k2_repair_traces_sft.jsonl": [sft_rows[3]],
                "stage4_combined_sft.jsonl": sft_rows,
                "stage4_train_tasks.jsonl": task_rows,
            }
            artifacts: dict[str, Any] = {}
            for fname, rows in shard_data.items():
                fp = cdir / fname
                txt = "\n".join(json.dumps(r) for r in rows) + "\n"
                fp.write_text(txt, encoding="utf-8")
                artifacts[fname] = {
                    "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
                    "bytes": fp.stat().st_size,
                    "lines": len(rows),
                }
            manifest_obj = {"eval_anchor": {"eval_fingerprint_sha256": r5_runner.EXPECTED_EVAL_FP}, "artifacts": artifacts}
            (cdir / "manifest.json").write_text(json.dumps(manifest_obj) + "\n", encoding="utf-8")
            m_sha = hashlib.sha256((cdir / "manifest.json").read_bytes()).hexdigest()
            eval_raw = [{"task_id": "fresh_s42_T1_00", "theorem_signature": "theorem ev_unique (a b : Nat) : a + b = b + a", "prelude_code": ""}]
            orig_msha = r5_runner.EXPECTED_STAGE4_MANIFEST_SHA
            r5_runner.EXPECTED_STAGE4_MANIFEST_SHA = m_sha
            try:
                g2_out = r5_runner.verify_stage4_corpus_integrity_and_zero_leak(cdir, eval_raw)
                self.assertEqual(g2_out["shards_content_scanned_count"], 6)
                self.assertEqual(g2_out["rows_scanned"], 8)
                # Line-count mismatch vs manifest must fail closed
                bad_m = copy.deepcopy(manifest_obj)
                bad_m["artifacts"]["base_standalone_clean_sft.jsonl"]["lines"] = 99
                (cdir / "manifest.json").write_text(json.dumps(bad_m) + "\n", encoding="utf-8")
                r5_runner.EXPECTED_STAGE4_MANIFEST_SHA = hashlib.sha256((cdir / "manifest.json").read_bytes()).hexdigest()
                with self.assertRaises(RuntimeError):
                    r5_runner.verify_stage4_corpus_integrity_and_zero_leak(cdir, eval_raw)
            finally:
                r5_runner.EXPECTED_STAGE4_MANIFEST_SHA = orig_msha

            _s, _c, _v, st = r5_runner.build_round5_splits(
                cdir, seed=42, val_target=2, cispo_target=2, sft_target=4, eval_task_ids={"fresh_s42_T1_00"}
            )
            self.assertTrue(st["four_way_eval_disjoint_verified"])
            with self.assertRaises(RuntimeError):
                r5_runner.build_round5_splits(
                    cdir, seed=42, val_target=2, cispo_target=2, sft_target=4, eval_task_ids={"s4_val_t2"}
                )


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRound5Verifier)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
