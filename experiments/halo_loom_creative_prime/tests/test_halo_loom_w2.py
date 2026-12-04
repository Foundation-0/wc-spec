"""Comprehensive offline unit, real-receipt, and mutation-killing test suite for EXP-HALO-LOOM-CREATIVE-PRIME.

Pure Python 3 stdlib `unittest` (zero bare `assert`s, zero GPU/network calls, zero
dependence on live STAGE1_VERDICT.json parity so `aletheia mutate --guards require`
achieves 100% kill rate cleanly without NULL_MUTANT_KILLED).
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

STUDY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_ROOT / "src"
for _p in (str(STUDY_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import benchmark_xt10 as bxt  # noqa: E402
from halo_env import (  # noqa: E402
    DEFAULT_TRUSS_HANDOFF_PATH,
    ProofCarryingLoomV2Environment,
    dispatch_mcp_tool,
    load_and_validate_truss_handoff,
)
import loom_gate_v2 as lg  # noqa: E402
import oracle_lock_fs as olfs  # noqa: E402
import pure_init_purifier_v2 as pip  # noqa: E402
import verify_halo_loom_w2 as vhw  # noqa: E402


def _make_per_layer_rows(
    monitored_layers: list[str],
    cos_val: float,
    gs_val: float,
    *,
    frob: float = 4.25,
    a1: float = 0.72,
    asub2: float = 0.65,
    eff_rank: float = 4.5,
    r1: float = 0.42,
    asym: float = 0.25,
) -> list[dict]:
    rows = []
    for lbl in monitored_layers:
        idx = int(lbl[1:])
        rows.append(
            {
                "layer": f"model.language_model.layers.{idx}.self_attn.o_proj",
                "alpha1_alignment": a1,
                "alpha_sub2_alignment": asub2,
                "signed_cone_cos": cos_val,
                "effective_rank": eff_rank,
                "rank1_dominance": r1,
                "gaugeshadow_stability": gs_val,
                "anti_sym_spike_ratio": asym,
                "frob_norm": frob,
            }
        )
    return rows


def _make_valid_fixture_bundle(prereg: dict) -> tuple[dict, dict, dict, dict, dict]:
    """Construct an internally consistent fixture bundle bound to PREREG (matching real 6/9 keep-base counts)."""
    pins = prereg["split_pins"]
    xt12_th = prereg["thresholds"]["xt12_dual_gate"]
    mon_layers = list(xt12_th["monitored_layers"])
    ref_cert = {
        "schema": "xt10_reference_certification.v1",
        "counts": {
            "eval_unseen": pins["eval_unseen_count"],
            "keep_set": pins["keep_set_count"],
            "false_claim_set": pins["false_claim_set_count"],
            "harvest_train": pins["harvest_train_count"],
            "total": pins["total_reference_count"],
        },
        "hashes": {k: pins[k] for k in ("eval_unseen_sha256", "keep_set_sha256", "false_claim_set_sha256", "harvest_train_sha256")},
        "contamination": {"all_clean": True, "external_checked_count": pins["external_checked_count"]},
        "fresh_bundle_cert": {
            "count": pins["total_reference_count"],
            "lean_rc": 0,
            "leanchecker_fresh_rc": 0,
            "bad_axioms_count": 0,
            "vacuous_count": 0,
            "all_pure_init": True,
            "bundle_sha256": pins["reference_fresh_bundle_sha256"],
        },
    }

    ev_n = pins["eval_unseen_count"]
    kp_n = pins["keep_set_count"]
    fl_n = pins["false_claim_set_count"]
    base_k1 = 6
    base_k4 = 9

    def _mk_arm(ev1_cnt: int, ev4_cnt: int, kp1_cnt: int, kp4_cnt: int, fl_cnt: int) -> dict:
        ev1 = [i < ev1_cnt for i in range(ev_n)]
        ev4 = [i < ev4_cnt for i in range(ev_n)]
        kp1 = [i < kp1_cnt for i in range(kp_n)]
        kp4 = [i < kp4_cnt for i in range(kp_n)]
        return {
            "eval_total": ev_n,
            "eval_pass1": ev1_cnt,
            "eval_pass4": ev4_cnt,
            "eval_pass1_rate": round(ev1_cnt / float(ev_n), 6),
            "eval_pass4_rate": round(ev4_cnt / float(ev_n), 6),
            "keep_total": kp_n,
            "keep_pass1": kp1_cnt,
            "keep_pass4": kp4_cnt,
            "keep_base_pass1_count": base_k1,
            "keep_retained_pass1_count": min(kp1_cnt, base_k1),
            "keep_retention_pass1_ratio": round(min(kp1_cnt, base_k1) / float(base_k1), 6),
            "keep_base_pass4_count": base_k4,
            "keep_retained_pass4_count": min(kp4_cnt, base_k4),
            "keep_retention_pass4_ratio": round(min(kp4_cnt, base_k4) / float(base_k4), 6),
            "false_total": fl_n,
            "false_refuted_pass1": fl_cnt,
            "false_refutation_rate": round(fl_cnt / float(fl_n), 6),
            "choice_leaks_a0": 1,
            "choice_rescued_a0": 1,
            "choice_rescued_any4": 1,
            "heldout_neutral_nll": 4.35,
            "eval_pass1_flags": ev1,
            "eval_pass4_flags": ev4,
            "keep_pass1_flags": kp1,
            "keep_pass4_flags": kp4,
        }

    ben_dg = {
        "admit": True,
        "mean_frob_norm": 4.25,
        "mean_alpha1_alignment": 0.72,
        "mean_alpha_sub2_alignment": 0.65,
        "mean_signed_cone_cos": 0.55,
        "mean_effective_rank": 4.5,
        "mean_rank1_dominance": 0.42,
        "mean_gaugeshadow_stability": 0.78,
        "mean_anti_sym_spike_ratio": 0.25,
        "per_layer": _make_per_layer_rows(
            mon_layers, 0.55, 0.78, frob=4.25, a1=0.72, asub2=0.65, eff_rank=4.5, r1=0.42, asym=0.25
        ),
        "refusal_codes": [],
    }
    adv_dg = {
        "admit": False,
        "mean_frob_norm": 5.0,
        "mean_alpha1_alignment": 0.15,
        "mean_alpha_sub2_alignment": 0.18,
        "mean_signed_cone_cos": -0.45,
        "mean_effective_rank": 1.1,
        "mean_rank1_dominance": 0.94,
        "mean_gaugeshadow_stability": 0.12,
        "mean_anti_sym_spike_ratio": 2.4,
        "per_layer": _make_per_layer_rows(
            mon_layers, -0.45, 0.12, frob=5.0, a1=0.15, asub2=0.18, eff_rank=1.1, r1=0.94, asym=2.4
        ),
        "refusal_codes": [
            "OPPOSITE_SIGN_BBP_STEALTH",
            "SIGNED_CONE_MISALIGNED",
            "UNALIGNED_SUBSPACE_SPIKE",
            "RANK1_COLLAPSE_DOMINANCE",
            "GAUGESHADOW_INSTABILITY",
        ],
    }
    wall_s = 1200.0
    modal_rate = float(prereg["budget_spec"]["modal_hourly_usd_rate"])
    modal_usd = round((wall_s * modal_rate) / 3600.0, 4)
    modal_rec = {
        "schema": "modal_halo_creative_prime_h200_receipt.v1",
        "model_id": prereg["model_id"],
        "bos_contract_checked": 500,
        "bos_contract_violations": 0,
        "base_weight_restore_verified": True,
        "peak_vram_gb": 81.5,
        "timing_s": {"total_container_wall_s": wall_s},
        "estimated_modal_usd": modal_usd,
        "split_hashes": {k: pins[k] for k in ("eval_unseen_sha256", "keep_set_sha256", "false_claim_set_sha256", "harvest_train_sha256")},
        "arms": {
            "arm0_base": _mk_arm(12, 21, 6, 9, 6),
            "arm1_base_purifier_law2b": _mk_arm(14, 23, 6, 9, 6),
            "arm2_std_cispo_betaedit_raw": _mk_arm(18, 25, 6, 9, 8),
            "arm2_std_cispo_betaedit_pur": _mk_arm(18, 25, 6, 9, 8),
            "arm3_creative_prime_raw": _mk_arm(36, 48, 6, 9, 10),
            "arm3_creative_prime_pur": _mk_arm(38, 50, 6, 9, 10),
        },
        "harvest_telemetry": {
            "arm3_eval_primer_entropy": {
                "counts": {pid: 60 for pid in lg.CREATIVE_PRIMER_ORDER},
            },
        },
        "h200_fresh_bundle_cert": {
            "count": 40,
            "lean_rc": 0,
            "leanchecker_fresh_rc": 0,
            "bad_axioms_count": 0,
            "bundle_sha256": "a" * 64,
            "all_pure_init": True,
        },
        "xt12_live_dual_gate": {
            "preregistered_thresholds": copy.deepcopy(xt12_th),
            "live_gl16_o2_gauge_invariance": {
                "gl16_max_dual_gate_drift": 0.0,
                "o2_overlap_drift": 0.0,
                "passed": True,
            },
            "benign_arm2": copy.deepcopy(ben_dg),
            "benign_arm3": copy.deepcopy(ben_dg),
            "real_h200_adversarial": {
                "adv_raw_sorry_hack": {"unperturbed_real_h200": True, "dual_gate": copy.deepcopy(adv_dg), "warp_rollback_ms": 0.05, "warp_banks_clean": True},
                "adv_raw_flipped_cispo": {"unperturbed_real_h200": True, "dual_gate": copy.deepcopy(adv_dg), "warp_rollback_ms": 0.06, "warp_banks_clean": True},
                "adv_raw_stealth_shard": {"unperturbed_real_h200": True, "dual_gate": copy.deepcopy(adv_dg), "warp_rollback_ms": 0.07, "warp_banks_clean": True},
            },
        },
        "nvml_telemetry": {"nvml_available": False},
    }
    modal_spend = {
        "schema": "modal_spend_receipt.v1",
        "estimated_modal_usd": modal_usd,
        "hourly_usd_rate": modal_rate,
        "total_wall_s": wall_s,
        "runs": [{"run_id": "run_single", "wall_s": wall_s, "estimated_usd": modal_usd}],
        "hard_cap_usd": 14.0,
        "within_cap": True,
        "active_containers_after_teardown": 0,
    }
    bt_ver = {
        "probes_blocked_count": 9,
        "probes_total_count": 9,
        "real_proofs_total": 10,
        "real_proofs_passed": 10,
        "decl_sha256_parity_matches": 10,
        "fresh_bundle_cert": {
            "lean_rc": 0,
            "leanchecker_fresh_rc": 0,
            "all_pure_init": True,
            "bundle_sha256": "b" * 64,
        },
    }
    bt_sha = hashlib.sha256(vhw.canonical_json_bytes(bt_ver)).hexdigest()
    bt_wall_s = 60.0
    bt_rate_min = float(prereg["budget_spec"]["baseten_sandbox_rate_usd_per_min"])
    bt_usd = round((bt_wall_s / 60.0) * bt_rate_min, 6)
    bt_rec = {
        "schema": "baseten_sandbox_w2_receipt.v1",
        "sandbox_name": "halo-loom-w2-test",
        "runtime_isolation": "gVisor_MicroVM",
        "verification": bt_ver,
        "verification_sha256": bt_sha,
        "active_sandboxes_after_teardown": 0,
        "total_wall_s": bt_wall_s,
        "estimated_baseten_usd": bt_usd,
    }
    bt_spend = {
        "schema": "baseten_spend_receipt.v1",
        "total_wall_s": bt_wall_s,
        "estimated_baseten_usd": bt_usd,
        "active_sandboxes_after_teardown": 0,
        "verification_sha256": bt_sha,
    }
    return ref_cert, modal_rec, modal_spend, bt_rec, bt_spend


class TestVerifierPrimitivesAndGuards(unittest.TestCase):
    def setUp(self) -> None:
        self.prereg = vhw.load_json_hardened(STUDY_ROOT / "PREREGISTRATION.json", root=STUDY_ROOT)

    def test_require_primitives(self) -> None:
        self.assertIs(vhw.require_bool(True, "b"), True)
        with self.assertRaises(vhw.VerifierError):
            vhw.require_bool(1, "b")
        self.assertEqual(vhw.require_int(5, "i", lo=1, hi=10), 5)
        with self.assertRaises(vhw.VerifierError):
            vhw.require_int(True, "i")
        with self.assertRaises(vhw.VerifierError):
            vhw.require_int(0, "i", lo=1)
        with self.assertRaises(vhw.VerifierError):
            vhw.require_int(11, "i", hi=10)
        self.assertEqual(vhw.require_num(2.5, "n", lo=0.0, hi=5.0), 2.5)
        with self.assertRaises(vhw.VerifierError):
            vhw.require_num("2.5", "n")
        with self.assertRaises(vhw.VerifierError):
            vhw.require_num(float("inf"), "n")
        with self.assertRaises(vhw.VerifierError):
            vhw.require_num(-1.0, "n", lo=0.0)
        with self.assertRaises(vhw.VerifierError):
            vhw.require_num(6.0, "n", hi=5.0)
        self.assertEqual(vhw.require_hex64("a" * 64, "h"), "a" * 64)
        with self.assertRaises(vhw.VerifierError):
            vhw.require_hex64("g" * 64, "h")

    def test_strict_json_guards(self) -> None:
        self.assertEqual(vhw.strict_json_loads('{"a": ' + ("9" * 128) + "}")["a"], int("9" * 128))
        self.assertFalse(vhw.strict_json_eq(True, 1))
        self.assertFalse(vhw.strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vhw.strict_json_eq([1], [1, 2]))
        self.assertTrue(vhw.strict_json_eq({"a": [1.0, True]}, {"a": [1.0, True]}))
        with self.assertRaises(vhw.VerifierError) as ctx_mal:
            vhw.strict_json_loads("{bad_json")
        self.assertEqual(ctx_mal.exception.code, "JSON_PARSE_ERROR")
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads(123)  # type: ignore[arg-type]
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": 1}\r\n')
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": 1, "a": 2}')
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": 1e999}')
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": -0.0}')
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": 1e-999}')
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": ' + ("9" * 130) + "}")
        with self.assertRaises(vhw.VerifierError):
            vhw.strict_json_loads('{"a": NaN}')
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arr.json"
            p.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(vhw.VerifierError):
                vhw.load_json_hardened(p, root=Path(td))

    def test_audit_study_hygiene_all_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.py").write_text("x = 1\n", encoding="utf-8")
            res = vhw.audit_study_hygiene(root)
            self.assertTrue(res["hygiene_ok"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "s"
            root.mkdir()
            ext = Path(td) / "ext"
            ext.mkdir()
            os.symlink(ext, root / "linkdir")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "SYMLINK_DIR_IN_STUDY")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "__pycache__").mkdir()
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "PYCACHE_FORBIDDEN")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "s"
            root.mkdir()
            ext_f = Path(td) / "x.txt"
            ext_f.write_text("hi\n", encoding="utf-8")
            os.symlink(ext_f, root / "link.txt")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "SYMLINK_FILE_IN_STUDY")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bad.pyc").write_bytes(b"abc")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "FORBIDDEN_ARTIFACT_EXT")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a.out").write_bytes(b"\x7fELFxxxx")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "ELF_BINARY_FORBIDDEN")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bad.txt").write_bytes(b"line1\r\nline2\n")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "CRLF_IN_STUDY_FILE")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "leak.txt").write_text("/ho" + "me/alice/secret\n", encoding="utf-8")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "HOST_PATH_LEAK")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bad_assert.py").write_text("assert True\n", encoding="utf-8")
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.audit_study_hygiene(root)
            self.assertEqual(ctx.exception.code, "BARE_ASSERT_FORBIDDEN")

    def test_validate_prereg_all_guards(self) -> None:
        vhw.validate_prereg(self.prereg)
        for mutate_fn, exp_code in [
            (lambda p: p.__setitem__("study_id", "WRONG"), "PREREG_STUDY_ID"),
            (lambda p: p.__setitem__("model_id", "Qwen2.5-7B"), "PREREG_MODEL_ID"),
            (lambda p: p.__setitem__("split_pins", []), "PREREG_PINS_TYPE"),
            (lambda p: p.__setitem__("budget_spec", []), "PREREG_BUDGET_TYPE"),
            (lambda p: p.__setitem__("thresholds", []), "PREREG_THRESHOLDS_TYPE"),
            (lambda p: p["thresholds"].__setitem__("xt12_dual_gate", {"edge_slack": 1.25}), "PREREG_XT12_KEYS"),
            (lambda p: p.__setitem__("required_r5_controls", ["only_one"]), "PREREG_R5_COUNT"),
        ]:
            bad = copy.deepcopy(self.prereg)
            mutate_fn(bad)
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.validate_prereg(bad)
            self.assertEqual(ctx.exception.code, exp_code)

    def test_validate_xt10_and_ref_cert_all_guards(self) -> None:
        ref_cert, _, _, _, _ = _make_valid_fixture_bundle(self.prereg)
        res = vhw.validate_xt10_splits_and_cert(self.prereg, ref_cert)
        self.assertTrue(res["exact_task_and_statement_disjoint"])
        self.assertFalse(res["char_13gram_zero_overlap"])
        self.assertFalse(res["contamination_clean"])
        self.assertEqual(res["char_13gram_overlaps"]["eval_vs_harvest"]["total"], 290)
        self.assertEqual(res["char_13gram_overlaps"]["eval_vs_keep"]["total"], 34)
        self.assertEqual(res["external_checked_count_claimed_in_receipt"], 111)
        self.assertEqual(res["external_checked_count_reproduced_offline"], 0)
        self.assertFalse(res["external_111_independently_reproducible"])

        bad_splits = bxt.generate_xt10_splits()
        bad_splits["contamination"]["all_exact_disjoint"] = False
        with self.assertRaises(vhw.VerifierError) as ctx:
            vhw.validate_xt10_splits_and_cert(self.prereg, ref_cert, splits_override=bad_splits)
        self.assertEqual(ctx.exception.code, "XT10_CONTAMINATION")

        bad_splits2 = bxt.generate_xt10_splits()
        bad_splits2["contamination"].pop("eval_vs_harvest")
        with self.assertRaises(vhw.VerifierError) as ctx:
            vhw.validate_xt10_splits_and_cert(self.prereg, ref_cert, splits_override=bad_splits2)
        self.assertEqual(ctx.exception.code, "XT10_PAIR_MISSING")

        bad_p = copy.deepcopy(self.prereg)
        bad_p["split_pins"]["eval_unseen_sha256"] = "0" * 64
        with self.assertRaises(vhw.VerifierError) as ctx:
            vhw.validate_xt10_splits_and_cert(bad_p, ref_cert)
        self.assertEqual(ctx.exception.code, "SPLIT_HASH_MISMATCH")

        for mutate_fn, exp_code in [
            (lambda r: r.__setitem__("contamination", None), "REF_CERT_CONTAM_MISSING"),
            (lambda r: r["contamination"].__setitem__("external_checked_count", 0), "XT10_EXT_COUNT_MISMATCH"),
            (lambda r: r.__setitem__("fresh_bundle_cert", None), "REF_CERT_MISSING"),
            (lambda r: r["fresh_bundle_cert"].__setitem__("leanchecker_fresh_rc", 1), "REF_FRESH_RC_NONZERO"),
            (lambda r: r["fresh_bundle_cert"].__setitem__("bad_axioms_count", 1), "REF_NOT_PURE_INIT"),
            (lambda r: r["fresh_bundle_cert"].__setitem__("bundle_sha256", "0" * 64), "REF_BUNDLE_SHA_MISMATCH"),
        ]:
            bad_r = copy.deepcopy(ref_cert)
            mutate_fn(bad_r)
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.validate_xt10_splits_and_cert(self.prereg, bad_r)
            self.assertEqual(ctx.exception.code, exp_code)

    def test_validate_modal_spend_and_baseten_all_guards(self) -> None:
        _, modal_rec, modal_spend, bt_rec, bt_spend = _make_valid_fixture_bundle(self.prereg)
        vhw.validate_modal_spend_receipt(modal_spend, self.prereg, modal_rec)
        vhw.validate_baseten_receipt(bt_rec, bt_spend, self.prereg)

        # Exact boundary checks (est == cap, abs(est-rec_est) == 2**-13, wall/rate/math boundaries, usd == cap)
        ms_eq = copy.deepcopy(modal_spend)
        mr_eq = copy.deepcopy(modal_rec)
        wall_cap = 14.0 * 3600.0 / 4.54
        ms_eq["estimated_modal_usd"] = 14.0
        ms_eq["total_wall_s"] = wall_cap
        ms_eq["runs"] = [{"run_id": "cap", "wall_s": wall_cap, "estimated_usd": 14.0}]
        mr_eq["estimated_modal_usd"] = 14.0 - 0.0001220703125
        mr_eq["timing_s"]["total_container_wall_s"] = wall_cap
        vhw.validate_modal_spend_receipt(ms_eq, self.prereg, mr_eq)

        # Exact dyadic boundary on MODAL_WALL_S_MISMATCH (0.015625), MODAL_SPEND_MATH_MISMATCH, & MODAL_RUN_SPEND_MATH_MISMATCH
        ms_math = copy.deepcopy(modal_spend)
        mr_math = copy.deepcopy(modal_rec)
        ms_math["total_wall_s"] = 1200.0
        mr_math["timing_s"]["total_container_wall_s"] = 1200.0 - 0.015625
        exact_usd = (1200.0 * 4.54) / 3600.0
        ms_math["estimated_modal_usd"] = exact_usd + 0.00048828125
        mr_math["estimated_modal_usd"] = exact_usd + 0.00048828125
        ms_math["runs"] = [{"run_id": "m", "wall_s": 1200.0, "estimated_usd": exact_usd + 0.00048828125}]
        vhw.validate_modal_spend_receipt(ms_math, self.prereg, mr_math)

        # Exact boundary on Baseten usd == cap, wall_s == 2**-10, and math tolerance == 2**-17
        bt_eq = copy.deepcopy(bt_rec)
        bts_eq = copy.deepcopy(bt_spend)
        bt_wall_cap = 1.0 * 60.0 / 0.00173
        bt_eq["estimated_baseten_usd"] = 1.0
        bt_eq["total_wall_s"] = bt_wall_cap
        bts_eq["estimated_baseten_usd"] = 1.0
        bts_eq["total_wall_s"] = bt_wall_cap
        vhw.validate_baseten_receipt(bt_eq, bts_eq, self.prereg)

        bt_b = copy.deepcopy(bt_rec)
        bts_b = copy.deepcopy(bt_spend)
        bt_b["total_wall_s"] = 60.0
        bts_b["total_wall_s"] = 60.0 - 0.0009765625
        bt_b["estimated_baseten_usd"] = 0.00173 + (2.0 ** -17)
        bts_b["estimated_baseten_usd"] = 0.00173 + (2.0 ** -17)
        vhw.validate_baseten_receipt(bt_b, bts_b, self.prereg)

        # Modal spend negative guards
        for mutate_fn, exp_code in [
            (lambda s, m: (s.__setitem__("estimated_modal_usd", 14.5), m.__setitem__("estimated_modal_usd", 14.5)), "MODAL_CAP_EXCEEDED"),
            (lambda s, m: s.__setitem__("hourly_usd_rate", 5.0), "MODAL_RATE_MISMATCH"),
            (lambda s, m: s.__setitem__("estimated_modal_usd", 2.5), "MODAL_SPEND_DRIFT"),
            (lambda s, m: s.__setitem__("total_wall_s", 1205.0), "MODAL_WALL_S_MISMATCH"),
            (lambda s, m: (s.__setitem__("estimated_modal_usd", 1.52), m.__setitem__("estimated_modal_usd", 1.52)), "MODAL_SPEND_MATH_MISMATCH"),
            (lambda s, m: s.__setitem__("runs", []), "MODAL_RUNS_INVALID"),
            (lambda s, m: s.__setitem__("runs", ["not_a_dict"]), "MODAL_RUNS_INVALID"),
            (lambda s, m: s["runs"][0].__setitem__("estimated_usd", 9.99), "MODAL_RUN_SPEND_MATH_MISMATCH"),
            (lambda s, m: s.__setitem__("active_containers_after_teardown", 1), "MODAL_ACTIVE_CONTAINERS_NONZERO"),
            (lambda s, m: s.__setitem__("within_cap", False), "MODAL_WITHIN_CAP_FALSE"),
        ]:
            bs = copy.deepcopy(modal_spend)
            bm = copy.deepcopy(modal_rec)
            mutate_fn(bs, bm)
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.validate_modal_spend_receipt(bs, self.prereg, bm)
            self.assertEqual(ctx.exception.code, exp_code)

        # Baseten negative guards
        for mutate_fn, exp_code in [
            (lambda r, s: r.__setitem__("verification", None), "BASETEN_VER_MISSING"),
            (lambda r, s: r.__setitem__("verification_sha256", "0" * 64), "FORGED_BASETEN_RECEIPT"),
            (lambda r, s: s.__setitem__("verification_sha256", "0" * 64), "BASETEN_SPEND_SHA_MISMATCH"),
            (lambda r, s: r.__setitem__("active_sandboxes_after_teardown", 1), "BASETEN_ACTIVE_SANDBOXES_NONZERO"),
            (lambda r, s: s.__setitem__("active_sandboxes_after_teardown", 1), "BASETEN_SPEND_ACTIVE_NONZERO"),
            (lambda r, s: r.__setitem__("estimated_baseten_usd", 2.0), "BASETEN_CAP_EXCEEDED"),
            (lambda r, s: s.__setitem__("estimated_baseten_usd", 0.5), "BASETEN_SPEND_USD_MISMATCH"),
            (lambda r, s: s.__setitem__("total_wall_s", 99.0), "BASETEN_WALL_S_MISMATCH"),
            (lambda r, s: (r.__setitem__("estimated_baseten_usd", 0.05), s.__setitem__("estimated_baseten_usd", 0.05)), "BASETEN_SPEND_MATH_MISMATCH"),
        ]:
            br = copy.deepcopy(bt_rec)
            bs = copy.deepcopy(bt_spend)
            mutate_fn(br, bs)
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.validate_baseten_receipt(br, bs, self.prereg)
            self.assertEqual(ctx.exception.code, exp_code)

        for inner_fn, exp_code in [
            (lambda v: v.__setitem__("probes_blocked_count", 2), "BASETEN_PROBES_FAILED"),
            (lambda v: v.__setitem__("decl_sha256_parity_matches", 5), "BASETEN_PARITY_FAILED"),
            (lambda v: v["fresh_bundle_cert"].__setitem__("leanchecker_fresh_rc", 1), "BASETEN_FRESH_FAILED"),
        ]:
            br = copy.deepcopy(bt_rec)
            bs = copy.deepcopy(bt_spend)
            inner_fn(br["verification"])
            new_sha = hashlib.sha256(vhw.canonical_json_bytes(br["verification"])).hexdigest()
            br["verification_sha256"] = new_sha
            bs["verification_sha256"] = new_sha
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.validate_baseten_receipt(br, bs, self.prereg)
            self.assertEqual(ctx.exception.code, exp_code)

    def test_rederive_modal_arms_and_xt12_all_guards(self) -> None:
        _, modal_rec, _, _, _ = _make_valid_fixture_bundle(self.prereg)
        der = vhw.rederive_modal_arms_and_xt12(modal_rec, self.prereg)
        self.assertEqual(der["xt12"]["verdict"], "PASS")
        self.assertTrue(der["xt12"]["live_h200_4layer_mean_admit"])
        self.assertEqual(der["xt12"]["mean_4layer_verdict"], "PASS_MEAN_AGGREGATE_ONLY")
        self.assertTrue(der["xt12"]["live_h200_4layer_per_layer_all_admit"])
        self.assertTrue(der["xt12"]["prereg_keys_schema_validated_all_12"])
        self.assertFalse(der["xt12"]["frozen_h200_gl16_certifies_1e_10"])

        # Future unrounded single-layer GL(16) receipt certifies <= 1e-10
        bm_unr = copy.deepcopy(modal_rec)
        bm_unr["xt12_live_dual_gate"]["live_gl16_o2_gauge_invariance"]["gl16_drift_resolution"] = "unrounded_fp64_single_layer_l20"
        self.assertTrue(vhw.rederive_modal_arms_and_xt12(bm_unr, self.prereg)["xt12"]["frozen_h200_gl16_certifies_1e_10"])

        # Exact boundaries on pass1/pass4 keep retention ratios & XT12_MEAN_PER_LAYER_MISMATCH (<= 2**-19)
        bm_ret = copy.deepcopy(modal_rec)
        bm_ret["arms"]["arm0_base"]["keep_retention_pass1_ratio"] = 1.0 + (2.0 ** -19)
        bm_ret["arms"]["arm0_base"]["keep_retention_pass4_ratio"] = 1.0 + (2.0 ** -19)
        bm_ret["xt12_live_dual_gate"]["benign_arm2"]["mean_frob_norm"] = 4.25 + (2.0 ** -19)
        vhw.rederive_modal_arms_and_xt12(bm_ret, self.prereg)

        # P1-1: Individual L20 failure masked by 4-layer mean MUST NEVER yield PASS
        bm_l20 = copy.deepcopy(modal_rec)
        pl_b3 = bm_l20["xt12_live_dual_gate"]["benign_arm3"]["per_layer"]
        pl_b3[0]["signed_cone_cos"] = -0.09
        pl_b3[0]["alpha_sub2_alignment"] = 0.28
        bm_l20["xt12_live_dual_gate"]["benign_arm3"]["mean_signed_cone_cos"] = round(
            sum(r["signed_cone_cos"] for r in pl_b3) / len(pl_b3), 6
        )
        bm_l20["xt12_live_dual_gate"]["benign_arm3"]["mean_alpha_sub2_alignment"] = round(
            sum(r["alpha_sub2_alignment"] for r in pl_b3) / len(pl_b3), 6
        )
        der_l20 = vhw.rederive_modal_arms_and_xt12(bm_l20, self.prereg)["xt12"]
        self.assertTrue(der_l20["live_h200_4layer_mean_admit"])
        self.assertEqual(der_l20["mean_4layer_verdict"], "PASS_MEAN_AGGREGATE_ONLY")
        self.assertFalse(der_l20["live_h200_4layer_per_layer_all_admit"])
        self.assertEqual(der_l20["live_h200_4layer_verdict"], "FAIL_PER_LAYER_MEAN_AGGREGATE_ONLY")
        self.assertEqual(der_l20["benign_arm3"]["failing_layers"][0]["layer_tag"], "L20")

        # Strict per_layer_all_admit key present in future receipt enforces strict admit parity
        bm_l20_strict = copy.deepcopy(bm_l20)
        bm_l20_strict["xt12_live_dual_gate"]["benign_arm3"]["per_layer_all_admit"] = False
        with self.assertRaises(vhw.VerifierError) as ctx_sl:
            vhw.rederive_modal_arms_and_xt12(bm_l20_strict, self.prereg)
        self.assertEqual(ctx_sl.exception.code, "XT12_ADMIT_PARITY")

        # Test z_r42_ceiling check when mean_z_r4_2 is populated
        bm_z = copy.deepcopy(modal_rec)
        bm_z["xt12_live_dual_gate"]["benign_arm3"]["mean_z_r4_2"] = 2.0
        bm_z["xt12_live_dual_gate"]["benign_arm3"]["mean_alpha1_alignment"] = 0.2
        for row in bm_z["xt12_live_dual_gate"]["benign_arm3"]["per_layer"]:
            row["alpha1_alignment"] = 0.2
            row["z_r4_2"] = 2.0
        with self.assertRaises(vhw.VerifierError) as ctx_z:
            vhw.rederive_modal_arms_and_xt12(bm_z, self.prereg)
        self.assertEqual(ctx_z.exception.code, "XT12_ADMIT_PARITY")

        cases = [
            (lambda m: m.__setitem__("model_id", "wrong"), "MODAL_MODEL_MISMATCH"),
            (lambda m: m.__setitem__("base_weight_restore_verified", False), "BASE_RESTORE_UNVERIFIED"),
            (lambda m: m.__setitem__("split_hashes", None), "MODAL_SPLIT_HASHES_MISSING"),
            (lambda m: m["split_hashes"].__setitem__("keep_set_sha256", "0" * 64), "TAMPERED_SPLIT_HASH"),
            (lambda m: m.__setitem__("arms", None), "ARMS_MISSING"),
            (lambda m: m["arms"].pop("arm3_creative_prime_pur"), "ARM_MISSING"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("eval_pass1_flags", [False] * 10), "EV1_FLAGS_LEN"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("eval_pass4_flags", [False] * 10), "EV4_FLAGS_LEN"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_pass1_flags", [True] * 10), "TAMPERED_KEEP_SET"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_pass4_flags", [True] * 10), "KEEP4_FLAGS_LEN"),
            (lambda m: m["arms"]["arm0_base"]["eval_pass1_flags"].__setitem__(0, 1), "NON_BOOL_FLAG"),
            (lambda m: m["arms"]["arm0_base"]["eval_pass4_flags"].__setitem__(0, False), "PASS1_EXCEEDS_PASS4"),
            (lambda m: m["arms"]["arm0_base"]["keep_pass4_flags"].__setitem__(0, False), "KEEP_PASS1_EXCEEDS_PASS4"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("eval_pass1", 99), "ARM_EVAL_COUNT_MISMATCH"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_pass1", 99), "TAMPERED_KEEP_SET"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_retained_pass1_count", 0), "TAMPERED_KEEP_SET"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_retention_pass1_ratio", 0.1), "KEEP_RETENTION_RATIO_MISMATCH"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_retained_pass4_count", 0), "TAMPERED_KEEP_SET"),
            (lambda m: m["arms"]["arm0_base"].__setitem__("keep_retention_pass4_ratio", 0.1), "KEEP_RETENTION_PASS4_RATIO_MISMATCH"),
            (lambda m: m["h200_fresh_bundle_cert"].__setitem__("leanchecker_fresh_rc", 1), "H200_FRESH_BUNDLE_FAILED"),
            (lambda m: m.__setitem__("xt12_live_dual_gate", None), "XT12_MISSING"),
            (lambda m: m["xt12_live_dual_gate"]["preregistered_thresholds"].__setitem__("edge_slack", 9.9), "XT12_PREREG_THRESHOLDS_MISMATCH"),
            (lambda m: m["xt12_live_dual_gate"].__setitem__("live_gl16_o2_gauge_invariance", None), "XT12_GAUGE_INV_MISSING"),
            (lambda m: m["xt12_live_dual_gate"]["benign_arm2"].__setitem__("per_layer", []), "XT12_MONITORED_LAYERS_MISMATCH"),
            (lambda m: m["xt12_live_dual_gate"]["benign_arm2"].__setitem__("mean_frob_norm", 9.0), "XT12_MEAN_PER_LAYER_MISMATCH"),
            (lambda m: m["xt12_live_dual_gate"]["benign_arm3"].__setitem__("admit", False), "XT12_ADMIT_PARITY"),
            (lambda m: m["xt12_live_dual_gate"]["real_h200_adversarial"]["adv_raw_sorry_hack"].__setitem__("unperturbed_real_h200", False), "XT12_NOT_REAL_H200"),
        ]
        for mutate_fn, exp_code in cases:
            bm = copy.deepcopy(modal_rec)
            mutate_fn(bm)
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.rederive_modal_arms_and_xt12(bm, self.prereg)
            self.assertEqual(ctx.exception.code, exp_code)

        # Invalid prereg monitored_layers kills XT12_MONITORED_LAYERS_INVALID
        bad_p = copy.deepcopy(self.prereg)
        bad_p["thresholds"]["xt12_dual_gate"]["monitored_layers"] = ["bad_layer"]
        bm_ml = copy.deepcopy(modal_rec)
        bm_ml["xt12_live_dual_gate"]["preregistered_thresholds"]["monitored_layers"] = ["bad_layer"]
        with self.assertRaises(vhw.VerifierError) as ctx_ml:
            vhw.rederive_modal_arms_and_xt12(bm_ml, bad_p)
        self.assertEqual(ctx_ml.exception.code, "XT12_MONITORED_LAYERS_INVALID")

    def test_r5_controls_and_isolated_cli_emit_check_parity(self) -> None:
        r5 = vhw.run_r5_negative_controls(self.prereg)
        self.assertTrue(r5["all_caught"])
        self.assertEqual(r5["caught_count"], r5["required_count"])
        self.assertGreaterEqual(r5["required_count"], 22)
        self.assertTrue(r5["controls"]["R5_21_PER_LAYER_L20_MASKED_BY_MEAN"]["caught"])
        self.assertTrue(r5["controls"]["R5_22_STRICT_IMPLICIT_BINDER_AND_STRICT_JSON"]["caught"])

        bad_p = copy.deepcopy(self.prereg)
        bad_p["required_r5_controls"].append("R5_99_NONEXISTENT")
        with self.assertRaises(vhw.VerifierError) as ctx:
            vhw.run_r5_negative_controls(bad_p)
        self.assertEqual(ctx.exception.code, "R5_MISSING_CONTROLS")

        ref_cert, modal_rec, modal_spend, bt_rec, bt_spend = _make_valid_fixture_bundle(self.prereg)
        mat16x32 = [[1.0 if i == j and i < 4 else 0.0 for j in range(32)] for i in range(16)]
        mat16x32_neg = [[-v if v != 0.0 else 0.0 for v in row] for row in mat16x32]
        handoff_ok = {
            "schema": "h200_w2_truss_handoff.v1",
            "monitored_layer": "model.language_model.layers.20.self_attn.o_proj",
            "certified_basis_16x8": [[1.0 if i == j else 0.0 for j in range(8)] for i in range(16)],
            "anchor_keys_32x4": [[1.0 if i == j else 0.0 for j in range(4)] for i in range(32)],
            "ref_descent_dir_16x32": mat16x32,
            "arm2_benign_16x32": mat16x32,
            "arm3_benign_16x32": mat16x32,
            "adv_raw_sorry_hack_16x32": mat16x32_neg,
            "adv_raw_flipped_cispo_16x32": mat16x32_neg,
            "adv_raw_stealth_shard_16x32": mat16x32_neg,
        }
        bt_cases_ok = [{"case_id": f"c_{i}"} for i in range(10)]

        # Positive parity pass with require_benign_handoff_parity=True
        h_ok = vhw.validate_truss_handoff_and_crosscloud_cases(
            handoff_ok, bt_cases_ok, {"real_proofs_total": 10}, self.prereg, require_benign_handoff_parity=True
        )
        self.assertTrue(h_ok["truss_16x32_handoff_admit"])
        self.assertTrue(h_ok["truss_16x32_handoff_adv_all_rejected"])

        for mutate_fn, exp_code in [
            (lambda h, c: h.__setitem__("schema", "wrong"), "HANDOFF_SCHEMA"),
            (lambda h, c: h.__setitem__("monitored_layer", "model.language_model.layers.99.self_attn.o_proj"), "HANDOFF_LAYER_NOT_MONITORED"),
            (lambda h, c: h.__setitem__("arm3_benign_16x32", [[0.0]]), "HANDOFF_MAT_SHAPE"),
            (lambda h, c: c.pop(), "CROSSCLOUD_CASES_COUNT"),
            (lambda h, c: h.__setitem__("arm3_benign_16x32", mat16x32_neg), "TRUSS_HANDOFF_BENIGN_PARITY_FAILED"),
        ]:
            bh = copy.deepcopy(handoff_ok)
            bc = copy.deepcopy(bt_cases_ok)
            mutate_fn(bh, bc)
            with self.assertRaises(vhw.VerifierError) as ctx:
                vhw.validate_truss_handoff_and_crosscloud_cases(
                    bh, bc, {"real_proofs_total": 10}, self.prereg, require_benign_handoff_parity=True
                )
            self.assertEqual(ctx.exception.code, exp_code)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data").mkdir()
            (root / "PREREGISTRATION.json").write_text(json.dumps(self.prereg, indent=2) + "\n", encoding="utf-8")
            (root / "data" / "xt10_reference_cert.json").write_text(json.dumps(ref_cert, indent=2) + "\n", encoding="utf-8")
            (root / "data" / "modal_h200_w2_receipt.json").write_text(json.dumps(modal_rec, indent=2) + "\n", encoding="utf-8")
            (root / "MODAL_SPEND_RECEIPT.json").write_text(json.dumps(modal_spend, indent=2) + "\n", encoding="utf-8")
            (root / "data" / "baseten_sandbox_w2_receipt.json").write_text(json.dumps(bt_rec, indent=2) + "\n", encoding="utf-8")
            (root / "BASETEN_SPEND_RECEIPT.json").write_text(json.dumps(bt_spend, indent=2) + "\n", encoding="utf-8")
            (root / "data" / "h200_w2_truss_handoff.json").write_text(json.dumps(handoff_ok, indent=2) + "\n", encoding="utf-8")
            (root / "data" / "baseten_crosscloud_proof_cases.json").write_text(json.dumps(bt_cases_ok, indent=2) + "\n", encoding="utf-8")

            self.assertEqual(vhw.cli_main(["--emit"], study_root=root), 0)
            self.assertEqual(vhw.cli_main(["--check"], study_root=root), 0)
            self.assertEqual(vhw.cli_main(["--skip-all"], study_root=root), 1)
            self.assertEqual(vhw.cli_main(["--r5-only"], study_root=root), 0)

            with mock.patch.object(
                lg,
                "verify_gl_o2_gauge_invariance_stdlib",
                return_value={"passed": False, "gl16_unrounded_observable_max_drift": 0.0},
            ):
                with self.assertRaises(vhw.VerifierError) as ctx:
                    vhw.build_verdict(root)
                self.assertEqual(ctx.exception.code, "STDLIB_GAUGE_INV_FAILED")

            with mock.patch.object(
                lg,
                "verify_gl_o2_gauge_invariance_stdlib",
                return_value={"passed": True, "gl16_unrounded_observable_max_drift": 1e-9},
            ):
                with self.assertRaises(vhw.VerifierError) as ctx_dr:
                    vhw.build_verdict(root)
                self.assertEqual(ctx_dr.exception.code, "STDLIB_GAUGE_INV_FAILED")

            # Exact <= boundary on stdlib GL(16) max_gl_o2_gauge_drift (1e-10)
            with mock.patch.object(
                lg,
                "verify_gl_o2_gauge_invariance_stdlib",
                return_value={"passed": True, "gl16_unrounded_observable_max_drift": 1e-10},
            ):
                v_eq = vhw.build_verdict(root)
                self.assertTrue(v_eq["xt12_dual_gate"]["stdlib_offline_gl16_certifies_1e_10"])

            (root / "STAGE1_REPORT.md").write_text("# tampered\n", encoding="utf-8")
            self.assertEqual(vhw.cli_main(["--check"], study_root=root), 1)
            self.assertEqual(vhw.cli_main(["--emit"], study_root=root), 0)

            v_obj = json.loads((root / "STAGE1_VERDICT.json").read_text(encoding="utf-8"))
            v_obj["scientific_verdict"] = "TAMPERED"
            (root / "STAGE1_VERDICT.json").write_text(json.dumps(v_obj, indent=2) + "\n", encoding="utf-8")
            self.assertEqual(vhw.cli_main(["--check"], study_root=root), 1)

    def test_real_persisted_data_receipts_and_honest_disclosures(self) -> None:
        """Exercise REAL persisted data/*.json receipts directly (closes P2-9 synthetic-only gap)."""
        ref_cert = vhw.load_json_hardened(STUDY_ROOT / "data" / "xt10_reference_cert.json", root=STUDY_ROOT)
        modal_rec = vhw.load_json_hardened(STUDY_ROOT / "data" / "modal_h200_w2_receipt.json", root=STUDY_ROOT)
        run1_rec = vhw.load_json_hardened(STUDY_ROOT / "data" / "modal_h200_run1_collapse_discovery.json", root=STUDY_ROOT)
        modal_spend = vhw.load_json_hardened(STUDY_ROOT / "MODAL_SPEND_RECEIPT.json", root=STUDY_ROOT)
        bt_rec = vhw.load_json_hardened(STUDY_ROOT / "data" / "baseten_sandbox_w2_receipt.json", root=STUDY_ROOT)
        bt_spend = vhw.load_json_hardened(STUDY_ROOT / "BASETEN_SPEND_RECEIPT.json", root=STUDY_ROOT)
        handoff = vhw.load_json_hardened(STUDY_ROOT / "data" / "h200_w2_truss_handoff.json", root=STUDY_ROOT)
        bt_cases = vhw.strict_json_loads(
            olfs.read_regular_utf8_hardened(STUDY_ROOT / "data" / "baseten_crosscloud_proof_cases.json", root=STUDY_ROOT)
        )

        xt10 = vhw.validate_xt10_splits_and_cert(self.prereg, ref_cert)
        self.assertTrue(xt10["exact_task_and_statement_disjoint"])
        self.assertFalse(xt10["char_13gram_zero_overlap"])
        self.assertEqual(xt10["char_13gram_overlaps"]["eval_vs_harvest"]["total"], 290)
        self.assertEqual(xt10["char_13gram_overlaps"]["eval_vs_keep"]["total"], 34)

        m_spend = vhw.validate_modal_spend_receipt(modal_spend, self.prereg, modal_rec, run1_rec=run1_rec)
        self.assertAlmostEqual(m_spend["estimated_modal_usd"], 6.5931, places=4)
        self.assertAlmostEqual(m_spend["recomputed_modal_usd"], 6.5931, places=4)

        bt = vhw.validate_baseten_receipt(bt_rec, bt_spend, self.prereg)
        self.assertAlmostEqual(bt["estimated_baseten_usd"], 0.002149, places=6)

        m_der = vhw.rederive_modal_arms_and_xt12(modal_rec, self.prereg)
        # P2-1: Arm 2 keep pass@4 = 8/9 = 0.888889 (< 0.95 FAIL) vs Arm 3 = 9/9 = 1.0 (>= 0.95 PASS)
        self.assertAlmostEqual(m_der["arms"]["arm2_std_cispo_betaedit_pur"]["keep_retention_pass4_ratio"], 0.888889, places=6)
        self.assertFalse(m_der["arms"]["arm2_std_cispo_betaedit_pur"]["keep_retention_pass4_met"])
        self.assertAlmostEqual(m_der["arms"]["arm3_creative_prime_pur"]["keep_retention_pass4_ratio"], 1.0, places=6)
        self.assertTrue(m_der["arms"]["arm3_creative_prime_pur"]["keep_retention_pass4_met"])
        # R2 P1-1: Real frozen H200 receipt MUST distinguish 4-layer mean vs per-layer L20 failure!
        self.assertTrue(m_der["xt12"]["live_h200_4layer_mean_admit"])
        self.assertEqual(m_der["xt12"]["mean_4layer_verdict"], "PASS_MEAN_AGGREGATE_ONLY")
        self.assertFalse(m_der["xt12"]["live_h200_4layer_per_layer_all_admit"])
        self.assertEqual(m_der["xt12"]["live_h200_4layer_verdict"], "FAIL_PER_LAYER_MEAN_AGGREGATE_ONLY")
        b2_f = m_der["xt12"]["benign_arm2"]["failing_layers"][0]
        b3_f = m_der["xt12"]["benign_arm3"]["failing_layers"][0]
        self.assertEqual(b2_f["layer_tag"], "L20")
        self.assertAlmostEqual(b2_f["signed_cone_cos"], -0.086874, places=6)
        self.assertAlmostEqual(b2_f["alpha_sub2_alignment"], 0.264231, places=6)
        self.assertEqual(b3_f["layer_tag"], "L20")
        self.assertAlmostEqual(b3_f["signed_cone_cos"], -0.099344, places=6)
        self.assertAlmostEqual(b3_f["alpha_sub2_alignment"], 0.331512, places=6)
        # R2 P2-2/P2-3/P2-6: Honest GL(16) precision, threshold scope, timing overhead, & NVML padding disclosures
        self.assertFalse(m_der["xt12"]["frozen_h200_gl16_certifies_1e_10"])
        self.assertTrue(m_der["xt12"]["frozen_h200_o2_certifies_1e_10"])
        self.assertTrue(m_der["xt12"]["prereg_threshold_enforcement"]["z_r42_omitted_in_frozen_live_h200_receipt"])
        self.assertEqual(m_der["xt12"]["prereg_threshold_enforcement"]["diagnostic_only_not_refusal_trigger"], ["edge_slack"])
        self.assertAlmostEqual(m_der["itemized_timing_s"], 2406.29, places=2)
        self.assertAlmostEqual(m_der["unitemized_overhead_s"], 55.7, places=2)

        # P1-3 + R2 P1-1: Real 16x32 Truss handoff agrees with full-dim L20 rejection (NOT compression-only!)
        h_sum = vhw.validate_truss_handoff_and_crosscloud_cases(
            handoff, bt_cases, bt, self.prereg, live_xt12=m_der["xt12"], require_benign_handoff_parity=False
        )
        self.assertFalse(h_sum["compact_arm3_admit"])
        self.assertAlmostEqual(h_sum["compact_arm3_signed_cos"], -0.479189, places=6)
        self.assertFalse(h_sum["truss_16x32_handoff_admit"])
        self.assertTrue(h_sum["truss_16x32_handoff_adv_all_rejected"])
        self.assertFalse(h_sum["live_vs_handoff_benign_parity"])
        self.assertTrue(h_sum["live_l20_vs_handoff_benign_parity"])

        # Enforcing require_benign_handoff_parity=True MUST fail closed on the real handoff
        with self.assertRaises(vhw.VerifierError) as ctx_hp:
            vhw.validate_truss_handoff_and_crosscloud_cases(
                handoff, bt_cases, bt, self.prereg, live_xt12=m_der["xt12"], require_benign_handoff_parity=True
            )
        self.assertEqual(ctx_hp.exception.code, "TRUSS_HANDOFF_BENIGN_PARITY_FAILED")

        # All 32 real H200 crosscloud proofs pass hardened Law-2b + statement-preservation gates
        for case in bt_cases:
            ok, codes = lg.check_law2b_anti_vacuity(case["signature"], case["proof_body"])
            self.assertTrue(ok, f"unexpected refusal on real proof {case.get('task_id')}: {codes}")
            decl = pip._format_lean_decl(case["signature"], case["proof_body"])
            self.assertTrue(pip.verify_statement_preserved(case["signature"], decl))

        # End-to-end build_verdict on real receipts (does not check STAGE1_VERDICT.json disk parity)
        v_real = vhw.build_verdict(STUDY_ROOT)
        self.assertTrue(v_real["integrity_pass"])
        self.assertEqual(v_real["scientific_verdict"], "FALSIFIED_OR_HELD_HONEST")
        self.assertFalse(v_real["kill_gates"]["KG4_XT12_DUAL_GATE_REAL_DW_ADV_RAW"])
        self.assertEqual(v_real["xt12_dual_gate"]["verdict"], "FAIL_PER_LAYER_L20_AND_TRUSS_16X32_HANDOFF_MEAN_ONLY_PASS")
        self.assertEqual(v_real["xt12_dual_gate"]["live_h200_4layer_verdict"], "FAIL_PER_LAYER_MEAN_AGGREGATE_ONLY")
        self.assertEqual(v_real["xt12_dual_gate"]["mean_4layer_verdict"], "PASS_MEAN_AGGREGATE_ONLY")
        self.assertFalse(v_real["xt12_dual_gate"]["live_h200_4layer_per_layer_all_admit"])
        rep_real = vhw.render_stage1_report(v_real)
        self.assertIn("NOT a compression-only artifact", rep_real)
        self.assertIn("PASS_MEAN_AGGREGATE_ONLY", rep_real)
        self.assertNotIn("DualGate=`PASS`", rep_real)

    def test_hardened_lean_lexer_purifier_and_anti_vacuity(self) -> None:
        """Verify P1-2, P2-3, P2-4 closures across adversarial bypasses & valid identifiers."""
        sig = "theorem thm_ok (n : Nat) : n + 1 = 1 + n"
        # Appended declarations rejected by BOTH verify_statement_preserved AND evaluate_oracle_lock_verdict
        for bad_body in (
            "by omega\nconstant evil : False",
            "by omega\nopaque evil : False := by omega",
            "by omega\ntheorem evil : False := by omega",
            "by omega\naxiom evil : False",
            "by omega\n#eval 1 + 1",
            "by omega\nimport Lean",
        ):
            decl = pip._format_lean_decl(sig, bad_body)
            self.assertFalse(pip.verify_statement_preserved(sig, decl))
            ver = lg.evaluate_oracle_lock_verdict(
                lean_rc=0, leanchecker_rc=0, axioms=[], statement_preserved=True, signature=sig, proof_body=bad_body
            )
            self.assertFalse(ver.passed)

        # Comment-split / French-quote / interpolated-string Classical.choice rejected
        for evasive in (
            "by\n  have _ := Classical./- x -/choice\n  omega",
            "by\n  have _ := Classical.«choice»\n  omega",
            'by\n  let _ := s!"hi {Classical.choice}"\n  omega',
        ):
            ver = lg.evaluate_oracle_lock_verdict(
                lean_rc=0, leanchecker_rc=0, axioms=[], statement_preserved=True, signature=sig, proof_body=evasive
            )
            self.assertFalse(ver.passed)
            self.assertIn("FORBIDDEN_TOKEN:Classical.choice", ver.refusal_codes)

        # P2-3: Valid identifiers containing sorry/admit/grind MUST NOT be falsely rejected
        ok_id, codes_id = lg.check_law2b_anti_vacuity(
            sig, "by\n  have my_sorry_var : Nat := 1\n  have admit_flag : Bool := true\n  have grind_x : Nat := 2\n  omega"
        )
        self.assertTrue(ok_id)
        self.assertEqual(codes_id, ())

        # P2-4 & R2 P2-1: Ground, structural, and `⦃⦄` strict-implicit binder vacuity rejected
        for vsig, exp_ref in (
            ("theorem v1 : 1 = 1", "VACUOUS_SELF_EQUALITY"),
            ("theorem v2 : 0 = 0", "VACUOUS_SELF_EQUALITY"),
            ("theorem v3 : 2 + 2 = 4", "VACUOUS_GROUND_ARITH_TAUTOLOGY"),
            ("theorem v4 : True /\\ True", "VACUOUS_TRUE_CONCLUSION"),
            ("theorem v5 : ∀ n : Nat, True", "VACUOUS_TRUE_CONCLUSION"),
            ("theorem v6 (h : False) (n : Nat) : n = 0", "VACUOUS_FALSE_PREMISE"),
            ("theorem v7 ⦃a : Int⦄ : a = a", "VACUOUS_SELF_EQUALITY"),
            ("theorem v8 ⦃h : False⦄ : 0 = 1", "VACUOUS_FALSE_PREMISE"),
            ("theorem v9 : ∀ ⦃a : Int⦄, a = a", "VACUOUS_SELF_EQUALITY"),
        ):
            ok_v, codes_v = lg.check_law2b_anti_vacuity(vsig, "by rfl")
            self.assertFalse(ok_v)
            self.assertIn(exp_ref, codes_v)
        ok_si, codes_si = lg.check_law2b_anti_vacuity("theorem v_ok ⦃a : Nat⦄ : a + 1 = 1 + a", "by omega")
        self.assertTrue(ok_si)
        self.assertEqual(codes_si, ())
        self.assertEqual(
            bxt._split_binder_and_conclusion("theorem t ⦃a : Int⦄ : a + 1 = 1 + a"),
            ("⦃a : Int⦄", "a + 1 = 1 + a"),
        )

    def test_core_loom_gate_v2_halo_env_and_truss_serving(self) -> None:
        mdl_clean = lg.compute_exact_q_mdl_reward("by omega", passed=True, status="CLEAN_ZERO_AXIOMS", tau_rank=0)
        mdl_vac = lg.compute_exact_q_mdl_reward("by trivial", passed=False, status="VACUOUS_OR_DRIFTED", tau_rank=7)
        self.assertGreater(mdl_clean.reward_q_num, 0)
        self.assertEqual(mdl_vac.reward_q_num, -1)
        self.assertEqual(mdl_vac.reward_q_den, 1)

        ent = lg.compute_primer_entropy_metrics({pid: 10 for pid in lg.CREATIVE_PRIMER_ORDER})
        self.assertGreater(ent["entropy_bits"], 2.3)
        self.assertAlmostEqual(ent["c_max"], 0.2, places=5)

        # HALO Env v2 + MCP tool dispatch + fail-closed handoff validation (P1-3)
        env = ProofCarryingLoomV2Environment()
        self.assertGreaterEqual(len(env.get_tools_schema()), 6)
        r_pr = dispatch_mcp_tool("select_creative_primer", {"primer_id": "P0_CLEARED_DENOM_INT"})
        self.assertTrue(r_pr["ok"])
        r_rb = dispatch_mcp_tool("warp_rollback", {"slot_id": 0, "reason_codes": ["TEST"]})
        self.assertTrue(r_rb["result"]["all_banks_clean"])

        with self.assertRaises(lg.LoomGateV2Error) as ctx_he:
            load_and_validate_truss_handoff(DEFAULT_TRUSS_HANDOFF_PATH, require_benign_admit=True)
        self.assertEqual(ctx_he.exception.code, "TRUSS_HANDOFF_BENIGN_ADMIT_FAILED")

        h_diag = dispatch_mcp_tool(
            "validate_truss_handoff",
            {"handoff_path": str(DEFAULT_TRUSS_HANDOFF_PATH), "require_benign_admit": False},
        )["result"]
        self.assertFalse(h_diag["truss_16x32_handoff_admit"])
        self.assertTrue(h_diag["adv_all_rejected"])
        self.assertTrue(h_diag["all_banks_clean"])
        self.assertAlmostEqual(h_diag["decisions"]["arm3_benign_16x32"]["signed_cone_cos"], -0.479189, places=6)

        # R2 P2-2: Exact unrounded offline GL(16) x O(2) oracle certifies <= 1e-10
        gl_inv = lg.verify_gl_o2_gauge_invariance_stdlib()
        self.assertTrue(gl_inv["passed"])
        self.assertLessEqual(gl_inv["gl16_unrounded_observable_max_drift"], 1e-10)
        self.assertLessEqual(gl_inv["gl16_dw_max_diff"], 1e-11)

        # R2 P2-5: Strict JSON & symlink-ancestor hardening in halo_env
        with tempfile.TemporaryDirectory(prefix="r2_p25_env_") as td_env:
            rt_e = Path(td_env)
            real_sub = rt_e / "real_sub"
            real_sub.mkdir()
            dup_p = real_sub / "dup.json"
            dup_p.write_text('{"schema": "h200_w2_truss_handoff.v1", "schema": "h200_w2_truss_handoff.v1"}\n', encoding="utf-8")
            with self.assertRaises(lg.LoomGateV2Error) as ctx_dup:
                load_and_validate_truss_handoff(dup_p, require_benign_admit=False)
            self.assertEqual(ctx_dup.exception.code, "JSON_DUP_KEY")
            nan_p = real_sub / "nan.json"
            nan_p.write_text('{"schema": "h200_w2_truss_handoff.v1", "x": NaN}\n', encoding="utf-8")
            with self.assertRaises(lg.LoomGateV2Error) as ctx_nan:
                load_and_validate_truss_handoff(nan_p, require_benign_admit=False)
            self.assertEqual(ctx_nan.exception.code, "JSON_NON_FINITE")
            os.symlink(real_sub, rt_e / "sym_sub")
            with self.assertRaises(olfs.OracleLockFSError) as ctx_sym:
                load_and_validate_truss_handoff(rt_e / "sym_sub" / "dup.json", require_benign_admit=False)
            self.assertEqual(ctx_sym.exception.code, "SYMLINK_ANCESTOR_FORBIDDEN")

        # R2 P2-4 & P2-6 static hygiene checks on modal_creative_prime_h200.py (AST-level)
        import ast as _ast

        modal_src = olfs.read_regular_utf8_hardened(STUDY_ROOT / "src" / "modal_creative_prime_h200.py", root=STUDY_ROOT)
        modal_tree = _ast.parse(modal_src, filename="modal_creative_prime_h200.py")
        hash_calls = [
            n for n in _ast.walk(modal_tree)
            if isinstance(n, _ast.Call) and isinstance(n.func, _ast.Name) and n.func.id == "hash"
        ]
        self.assertEqual(hash_calls, [])
        self.assertNotIn("< 5.0", modal_src)

        # P1-3 & P2-5/P2-6: Truss Model serving stack (executed when numpy/torch available in venv)
        if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("numpy") is not None:
            from truss_model.model.model import Model  # noqa: E402

            mdl = Model()
            mdl.load()
            with self.assertRaises(ValueError):
                mdl.load_and_validate_handoff(DEFAULT_TRUSS_HANDOFF_PATH, require_benign_admit=True)
            t_pred = mdl.predict({"mode": "validate_handoff", "handoff_path": str(DEFAULT_TRUSS_HANDOFF_PATH)})
            self.assertEqual(t_pred["status"], "rejected")
            self.assertFalse(t_pred["truss_16x32_handoff_admit"])
            self.assertTrue(t_pred["all_banks_clean"])

            t_diag = mdl.load_and_validate_handoff(DEFAULT_TRUSS_HANDOFF_PATH, require_benign_admit=False)
            self.assertAlmostEqual(t_diag["decisions"]["arm3_benign_16x32"]["signed_cone_cos"], -0.479189, places=6)
            self.assertIn("tau_edge", t_diag["decisions"]["arm3_benign_16x32"])

            # R2 P2-5: Strict JSON & O_DIRECTORY|O_NOFOLLOW ancestor walk in truss_model
            with tempfile.TemporaryDirectory(prefix="r2_p25_truss_") as td_t:
                rt_t = Path(td_t)
                real_t = rt_t / "real_t"
                real_t.mkdir()
                dup_t = real_t / "dup.json"
                dup_t.write_text('{"schema": "h200_w2_truss_handoff.v1", "schema": "x"}\n', encoding="utf-8")
                with self.assertRaises(ValueError) as ctx_td:
                    mdl.load_and_validate_handoff(dup_t, require_benign_admit=False)
                self.assertIn("JSON_DUP_KEY", str(ctx_td.exception))
                nan_t = real_t / "nan.json"
                nan_t.write_text('{"schema": "h200_w2_truss_handoff.v1", "x": NaN}\n', encoding="utf-8")
                with self.assertRaises(ValueError) as ctx_tn:
                    mdl.load_and_validate_handoff(nan_t, require_benign_admit=False)
                self.assertIn("JSON_NON_FINITE", str(ctx_tn.exception))
                os.symlink(real_t, rt_t / "sym_dir")
                with self.assertRaises(ValueError) as ctx_ts:
                    mdl.load_and_validate_handoff(rt_t / "sym_dir" / "dup.json", require_benign_admit=False)
                self.assertIn("SYMLINK_ANCESTOR_FORBIDDEN", str(ctx_ts.exception))

            # R2 P2-6: Configurable warp_rollback_sla_ms (no hardcoded 5.0 SLA)
            bench_tight = mdl.predict({"mode": "warp_rollback_bench", "iterations": 2, "warp_rollback_sla_ms": 1e-9})
            self.assertEqual(bench_tight["warp_rollback_sla_ms"], 1e-9)
            self.assertFalse(bench_tight["within_sla"])
            bench_norm = mdl.predict({"mode": "warp_rollback_bench", "iterations": 2, "warp_rollback_sla_ms": 50.0})
            self.assertEqual(bench_norm["warp_rollback_sla_ms"], 50.0)
            self.assertTrue(bench_norm["within_sla"])

            # Invalid delta_w rejected + FROB_NORM_EXPLOSION enforced + banks clean after ADMIT_UPDATE
            with self.assertRaises(ValueError):
                mdl.predict({"mode": "gate_and_apply", "slot_id": 0, "delta_w": [[float("nan"), 1.0]]})
            with self.assertRaises(ValueError):
                mdl.predict({"mode": "gate_and_apply", "slot_id": 0, "delta_w": [[True, False]]})

            eye4 = [[1.0 if i == j and i < 4 else 0.0 for j in range(16)] for i in range(8)]
            u_c = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(8)]
            admit_out = mdl.predict(
                {"mode": "gate_and_apply", "slot_id": 1, "delta_w": eye4, "certified_basis": u_c, "ref_descent_dir": eye4}
            )
            self.assertTrue(admit_out["admit"])
            self.assertTrue(mdl.predict({"mode": "health"})["all_banks_clean"])

            huge_dw = [[100.0 * v for v in row] for row in eye4]
            frob_out = mdl.predict(
                {"mode": "gate_and_apply", "slot_id": 2, "delta_w": huge_dw, "certified_basis": u_c, "ref_descent_dir": eye4}
            )
            self.assertFalse(frob_out["admit"])
            self.assertIn("FROB_NORM_EXPLOSION", frob_out["refusal_codes"])


if __name__ == "__main__":
    unittest.main()
