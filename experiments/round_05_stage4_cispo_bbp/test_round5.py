"""Deterministic unit, R5 negative-control, and mutation-hardening tests for Round 05.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`), zero bare `assert`s, zero dependence on
`modal_raw.json` or live GPU runs. Covers `verify.py` (strict JSON, Wilson CI, paired McNemar,
G1..G10 re-derivation, doc parity, repo hygiene, 24/24 R5 negative controls) and Round-05
runner helpers (`rstation_p40_v3` `NO grind`/`constructor <;> omega`, BOS guard, selection
rules, QR active SVD, `CISPO`, and `G10_BBP`).
"""

from __future__ import annotations

import copy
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


def _make_synthetic_results(
    *,
    p1_per_tier: tuple[int, int, int, int] = (14, 10, 18, 12),
    p4_per_tier: tuple[int, int, int, int] = (18, 14, 21, 15),
    k2_extra_per_tier: tuple[int, int, int, int] = (4, 3, 4, 4),
) -> tuple[dict[str, Any], dict[str, set[str]], dict[str, set[str]]]:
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

    def _mk_paired(ref: dict[str, set[str]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in r5_verify.MODES:
            out[m] = {"all": r5_verify.compute_paired_comparison(ref[m], r05_sets[m], all_ids)}
            for t in r5_verify.TIERS:
                elig = set(by_tier_ids[t])
                out[m][t] = r5_verify.compute_paired_comparison(ref[m], r05_sets[m], elig)
        return out

    by_tier = {}
    for t in r5_verify.TIERS:
        elig = set(by_tier_ids[t])
        by_tier[t] = {
            "n": 30,
            "pass1_passed": len(elig & p1_set),
            "pass4_passed": len(elig & p4_set),
            "pass_k2_repl_passed": len(elig & k2_set),
            "combined_pass4_or_k2_passed": len(elig & union_set),
        }

    by_seed = {}
    for sd in r5_verify.SEEDS:
        elig = {tid for tid, (_t, s, _sf) in pop.items() if s == sd}
        by_seed[sd] = {
            "n": 40,
            "pass1_passed": len(elig & p1_set),
            "pass4_passed": len(elig & p4_set),
            "pass_k2_repl_passed": len(elig & k2_set),
            "combined_pass4_or_k2_passed": len(elig & union_set),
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
            "k2_rescued_count": len(k2_set - p1_set),
            "mean_unique_turn1_proofs": 2.85,
            "beats_deepseek_v41_flash_1turn_p1": len(p1_set) > 50,
        },
        "passed_task_ids": {m: sorted(s) for m, s in r05_sets.items()},
        "by_tier": by_tier,
        "by_seed": by_seed,
        "paired_mcnemar_vs_r03": _mk_paired(r03_sets),
        "paired_mcnemar_vs_r04": _mk_paired(r04_sets),
        "local_lean_parity": {
            "leanchecker_used": True,
            "pass1_exact_match": True,
            "pass4_exact_match": True,
            "k2_repl_exact_match": True,
            "union_exact_match": True,
            "total_proofs_replayed": 150,
            "local_lean_passed": 150,
            "leanchecker_passed": 150,
            "local_zero_escape_passed": 150,
            "local_forbidden_axioms_total": 0,
            "local_solved_grind_hits": 0,
            "parity_100pct": True,
        },
        "r5_selfchecks_local": {"all_passed": True},
        "g2_stage4_corpus": {
            "manifest_sha256": r5_verify.EXPECTED_STAGE4_MANIFEST_SHA,
            "verified_shards_count": 6,
            "rows_scanned": 3317,
            "exact_matches": 0,
            "alpha_ast_matches": 0,
            "ngram13_overlaps": 0,
            "pairwise_disjoint_verified": True,
        },
        "phase_a_sft": {
            "actgra_init": {"non_lm_trainable": 0, "frozen_l0_9_trainable": 0, "henrici_kv_l15plus_trainable": 0},
            "geometry": {
                "max_qr_orth_err": 5e-8,
                "max_nullspace_leak": 2e-8,
                "max_radial_cos": 1e-8,
                "max_eta_post": 8e-4,
                "eta_cap_per_layer": 8e-4,
            },
        },
        "g10_bbp_telemetry": {
            "probe_layers": ["L15_q_proj", "L25_down_proj", "L35_q_proj", "L45_down_proj", "L55_q_proj"],
            "summary": {"num_checkpoints": 9},
        },
        "phase_b_online_cispo": {
            "online_rollout_stats": {"groups_active": 12, "zero_escape_breaches": 0},
            "steps_completed": 8,
            "goodhart_halted": False,
            "min_protected_entropy": 0.42,
            "actgra_init": {"non_lm_trainable": 0, "frozen_l0_9_trainable": 0, "henrici_kv_l15plus_trainable": 0},
            "geometry": {
                "max_qr_orth_err": 6e-8,
                "max_nullspace_leak": 3e-8,
                "max_radial_cos": 2e-8,
                "max_eta_post": 8e-4,
            },
        },
        "retention": {"final_vs_base_top1_drop_pp": 0.25},
        "bos_audit": {"checked": 2200, "violation_count": 0},
        "riccati_hidden": {"truncation_max_length": 2048, "non_k1_prompt_truncated_tasks": 0},
        "eval_audit": {
            "zero_escape_audited": 150,
            "zero_escape_passed": 150,
            "zero_escape_failures": [],
            "forbidden_axioms_total": 0,
            "solved_grind_hits": 0,
            "antidoom_fp_on_verified": 0,
        },
        "hardware_and_cost": {
            "vram_free_headroom_gb": 55.2,
            "container_wall_sec": 4200.0,
            "estimated_modal_cost_usd": 5.2967,
            "nvml": {"telemetry_complete": True},
        },
    }
    data["kill_gates"] = r5_verify.rederive_kill_gates(data)
    return data, r03_sets, r04_sets


class TestRound5Verifier(unittest.TestCase):
    def test_strict_json_and_types(self) -> None:
        obj = r5_verify.strict_json_loads('{"x": 0, "y": 0.0, "z": 1.25}')
        self.assertEqual(obj, {"x": 0, "y": 0.0, "z": 1.25})
        # Exact 64-char int and float boundary MUST pass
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
        # Exact pass1 == pass4 == k2_repl boundary MUST pass
        eq_data, r03_s, r04_s = _make_synthetic_results(
            p1_per_tier=(14, 10, 18, 12), p4_per_tier=(14, 10, 18, 12), k2_extra_per_tier=(0, 0, 0, 0)
        )
        r5_verify.validate_results_dict(eq_data, r03_ids=r03_s, r04_ids=r04_s)

        d_ok, _, _ = _make_synthetic_results()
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

        # Isolate M042 (pass1 <= k2_repl) keeping len(k2_repl), k2_rescued_count, & tier/seed counts identical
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

        # Isolate M044 (union == pass4 | k2_repl) keeping len(union) & all tier/seed counts identical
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

        # Validate raw bytes, size boundaries, live R5 summary, and benchmark FP helper
        self.assertEqual(r5_verify.validate_raw_bytes_and_text(b"a" * 10, b"b" * 10, max_res_bytes=10, max_raw_bytes=10), "a" * 10)
        with self.assertRaises(r5_verify.VerifyError) as c_r1:
            r5_verify.validate_raw_bytes_and_text(b"a" * 11, b"b", max_res_bytes=10, max_raw_bytes=10)
        self.assertEqual(c_r1.exception.code, "R5_SIZE_LIMIT")
        with self.assertRaises(r5_verify.VerifyError) as c_r2:
            r5_verify.validate_raw_bytes_and_text(b"a", b"b" * 11, max_res_bytes=10, max_raw_bytes=10)
        self.assertEqual(c_r2.exception.code, "R5_SIZE_LIMIT")
        with self.assertRaises(r5_verify.VerifyError) as c_r3:
            r5_verify.validate_raw_bytes_and_text(("/" + "home/bob").encode(), b"b")
        self.assertEqual(c_r3.exception.code, "R5_HYGIENE_HOST_PATH")
        with self.assertRaises(r5_verify.VerifyError) as c_r4:
            r5_verify.validate_raw_bytes_and_text(("hf" + "_" + "a" * 20).encode(), b"b")
        self.assertEqual(c_r4.exception.code, "R5_HYGIENE_SECRET")

        ok_r5 = r5_verify.check_live_r5_summary(
            {"all_caught": True, "caught": 14, "total_attacks": 14},
            {"all_passed": True, "caught": 18, "total_attacks": 18},
            {"all_passed": True, "caught": 6, "total_attacks": 6},
            {"all_passed": True, "caught": 7, "degenerate_loops": 7},
        )
        self.assertTrue(ok_r5["executed"])
        with self.assertRaises(r5_verify.VerifyError) as c_l5:
            r5_verify.check_live_r5_summary(
                {"all_caught": False, "caught": 13, "total_attacks": 14},
                {"all_passed": True, "caught": 18, "total_attacks": 18},
                {"all_passed": True, "caught": 6, "total_attacks": 6},
                {"all_passed": True, "caught": 7, "degenerate_loops": 7},
            )
        self.assertEqual(c_l5.exception.code, "R5_16_G1_FORBIDDEN_AXIOM_SPIN")

        r5_verify.check_benchmark_fp(r5_verify.EXPECTED_BENCHMARK_FP)
        with self.assertRaises(r5_verify.VerifyError) as c_fp:
            r5_verify.check_benchmark_fp("0" * 64)
        self.assertEqual(c_fp.exception.code, "R5_09_BENCHMARK_FP_MISMATCH")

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

    def test_full_validation_and_24_r5_controls(self) -> None:
        data, r03_sets, r04_sets = _make_synthetic_results()
        res = r5_verify.validate_results_dict(
            data,
            r03_ids=r03_sets,
            r04_ids=r04_sets,
            expected_modal_raw_sha="c" * 64,
            expected_prereg_sha="a" * 64,
        )
        self.assertTrue(all(v == "PASS" for v in res["expected_gates"].values()))
        r5 = r5_verify.run_r5_negative_controls(data)
        self.assertEqual(r5["total_controls"], 24)
        self.assertEqual(r5["caught"], 24)
        self.assertTrue(r5["all_passed"])

    def test_gate_boundaries_and_failure_branches(self) -> None:
        # G9 efficacy fail boundary (pass1 == 44 -> not > 44 -> FAIL_PRIMARY_EFFICACY)
        low_data, r03_s, r04_s = _make_synthetic_results(p1_per_tier=(11, 11, 11, 11))
        self.assertEqual(low_data["kill_gates"]["G9_primary_efficacy_spend"], "FAIL_PRIMARY_EFFICACY")
        r5_verify.validate_results_dict(low_data, r03_ids=r03_s, r04_ids=r04_s)

        # G4 exact boundary (T3 union=19 and k2=17 -> FAIL; T3 k2=18 -> PASS)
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

        # G5 CISPO step == 0 skips cispo geometry check; CISPO leak >= 1e-6 fails G5
        d_ok, _, _ = _make_synthetic_results()
        d_c0 = copy.deepcopy(d_ok)
        d_c0["phase_b_online_cispo"]["steps_completed"] = 0
        d_c0["phase_b_online_cispo"]["min_protected_entropy"] = None
        gates_c0 = r5_verify.rederive_kill_gates(d_c0)
        self.assertEqual(gates_c0["G5_actgra_fp64_vram_headroom"], "PASS")
        self.assertEqual(gates_c0["G6_cispo_anti_collapse"], "FAIL")

        d_cleak = copy.deepcopy(d_ok)
        d_cleak["phase_b_online_cispo"]["geometry"]["max_nullspace_leak"] = 2e-6
        self.assertEqual(r5_verify.rederive_kill_gates(d_cleak)["G5_actgra_fp64_vram_headroom"], "FAIL")

        # G9 wall > 5700s -> FAIL_SPEND; G10 num_checkpoints < 4 -> FAIL
        d_wall = copy.deepcopy(d_ok)
        d_wall["hardware_and_cost"]["container_wall_sec"] = 5701.0
        self.assertEqual(r5_verify.rederive_kill_gates(d_wall)["G9_primary_efficacy_spend"], "FAIL_SPEND")

        d_bbp = copy.deepcopy(d_ok)
        d_bbp["g10_bbp_telemetry"]["summary"]["num_checkpoints"] = 3
        self.assertEqual(r5_verify.rederive_kill_gates(d_bbp)["G10_bbp_mcnemar_hygiene"], "FAIL")

        # Disk SHA mismatch checks
        with self.assertRaises(r5_verify.VerifyError) as c_raw:
            r5_verify.validate_results_dict(d_ok, expected_modal_raw_sha="f" * 64)
        self.assertEqual(c_raw.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")
        with self.assertRaises(r5_verify.VerifyError) as c_pre:
            r5_verify.validate_results_dict(d_ok, expected_prereg_sha="f" * 64)
        self.assertEqual(c_pre.exception.code, "R5_24_PREREG_OR_RAW_SHA_MISMATCH")

        # Baseline McNemar drift caught when r04_ids supplied
        d_bad_mc = copy.deepcopy(d_ok)
        d_bad_mc["paired_mcnemar_vs_r04"]["pass1"]["all"]["retained"] += 1
        d_bad_mc["paired_mcnemar_vs_r04"]["pass1"]["all"]["neither"] -= 1
        with self.assertRaises(r5_verify.VerifyError) as c_mc:
            r5_verify.validate_results_dict(d_bad_mc, r04_ids=r04_s)
        self.assertEqual(c_mc.exception.code, "R5_15_MCNEMAR_P_DRIFT")

        # Control wrapper catches missing exception & wrong error code
        with self.assertRaises(r5_verify.VerifyError) as c_nc:
            r5_verify._expect_code("noop", "R5_01_DUPLICATE_KEY", lambda: None)
        self.assertEqual(c_nc.exception.code, "R5_CONTROL_NOT_CAUGHT")
        with self.assertRaises(r5_verify.VerifyError) as c_wc:
            r5_verify._expect_code("wrong", "R5_01_DUPLICATE_KEY", lambda: r5_verify.require(False, "R5_08_BAD_SCHEMA", "x"))
        self.assertEqual(c_wc.exception.code, "R5_CONTROL_WRONG_CODE")

    def test_doc_parity_and_repo_hygiene(self) -> None:
        d, _, _ = _make_synthetic_results()
        hl = d["headline"]
        p1, p4, k2, un = (
            f"{hl['pass1_passed']}/120",
            f"{hl['pass4_passed']}/120",
            f"{hl['pass_k2_repl_passed']}/120",
            f"{hl['combined_pass4_or_k2_passed']}/120",
        )
        rep = f"{d['experiment_id']} {d['status_tag']} {d['preregistration_sha256'][:16]} {d['modal_raw_sha256'][:16]} {p1} {p4} {k2} {un}"
        idx = f"Round 05 round_05_stage4_cispo_bbp {p1} {p4} {k2} {un}"
        rdm = f"Round 05 {p1}"
        r5_verify.validate_doc_parity(d, rep, idx, rdm)

        with self.assertRaises(r5_verify.VerifyError) as c_hp:
            r5_verify.validate_doc_parity(d, rep + " /" + "home/alice/x", idx, rdm)
        self.assertEqual(c_hp.exception.code, "R5_HYGIENE_HOST_PATH")
        with self.assertRaises(r5_verify.VerifyError) as c_sec:
            r5_verify.validate_doc_parity(d, rep + " " + "ghp" + "_1234567890abcdef", idx, rdm)
        self.assertEqual(c_sec.exception.code, "R5_HYGIENE_SECRET")
        with self.assertRaises(r5_verify.VerifyError) as c_dp:
            r5_verify.validate_doc_parity(d, "missing", idx, rdm)
        self.assertEqual(c_dp.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_dp2:
            r5_verify.validate_doc_parity(d, rep, "missing", rdm)
        self.assertEqual(c_dp2.exception.code, "R5_DOC_PARITY")
        with self.assertRaises(r5_verify.VerifyError) as c_dp3:
            r5_verify.validate_doc_parity(d, rep, idx, "missing")
        self.assertEqual(c_dp3.exception.code, "R5_DOC_PARITY")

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

    def test_runner_helpers_cispo_and_bbp(self) -> None:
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


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRound5Verifier)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    raise SystemExit(0 if res.wasSuccessful() else 1)
