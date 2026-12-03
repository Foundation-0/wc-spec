"""Unit, boundary, and R5 adversarial test suite for EXP-PURE-INIT-AXIOM-TOMOGRAPHY.

Strictly zero bare asserts, CPU-only, runs cleanly under 3x -I
(-I -B, -I -O -B, -I -B -W error), and kills 100% of mutants in
src/verify_study.py without touching real on-disk STAGE1_VERDICT.json.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Sequence
from unittest import mock

_STUDY_DIR = Path(__file__).resolve().parent.parent
_SRC_DIR = str(_STUDY_DIR / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import axiom_tomography as at
import lean_kernel_utils as lku
import pure_init_rewriter as pir
import verify_study as vs


def _make_valid_tomo(
    n_probes: int = 180, n_families: int = 18, n_r5: int = 10
) -> dict[str, Any]:
    probes: list[dict[str, Any]] = []
    for i in range(n_probes):
        fam = f"fam_{i % n_families:02d}"
        is_r5 = i < n_r5
        if is_r5:
            if i == 0:
                status, clean, axs, st_forb = "LEAK_SORRY", False, ["sorryAx"], ["sorry"]
            elif i < 4:
                status, clean, axs, st_forb = (
                    "LEAK_NATIVE_DECIDE",
                    False,
                    [f"p{i}._native.native_decide.ax_1_1"],
                    ["native_decide"],
                )
            else:
                status, clean, axs, st_forb = (
                    "LEAK_CLASSICAL_CHOICE",
                    False,
                    ["propext", "Classical.choice", "Quot.sound"],
                    ["Classical.*"],
                )
        elif i == n_r5:
            status, clean, axs, st_forb = "CLEAN_PURE_INIT", True, ["Quot.sound"], []
        elif i % 3 == 0:
            status, clean, axs, st_forb = "CLEAN_ZERO_AXIOMS", True, [], []
        elif i % 3 == 1:
            status, clean, axs, st_forb = "CLEAN_PROPEXT_ONLY", True, ["propext"], []
        else:
            status, clean, axs, st_forb = "CLEAN_PURE_INIT", True, ["propext", "Quot.sound"], []
        probes.append(
            {
                "probe_id": f"p_{i:03d}",
                "family": fam,
                "lean_rc": 0,
                "leanchecker_rc": 0,
                "leanchecker_fresh_rc": None if status == "LEAK_SORRY" else 0,
                "pure_init_clean": clean,
                "status": status,
                "axioms": axs,
                "forbidden_axioms": lku.forbidden_axioms_in(axs),
                "has_classical_choice": "Classical.choice" in axs,
                "has_native_decide_axiom": any(lku.is_native_decide_axiom(a) for a in axs),
                "static_forbidden_tokens": st_forb,
                "is_r5_control": is_r5,
                "expected_r5_rejected": is_r5,
            }
        )
    status_hist: dict[str, int] = {}
    ax_hist: dict[str, int] = {}
    fam_summary: dict[str, dict[str, Any]] = {}
    for p in probes:
        st = p["status"]
        status_hist[st] = status_hist.get(st, 0) + 1
        ak = "[" + ", ".join(p["axioms"]) + "]"
        ax_hist[ak] = ax_hist.get(ak, 0) + 1
        fs = fam_summary.setdefault(
            p["family"],
            {
                "total": 0,
                "clean_pure_init": 0,
                "clean_zero_axioms": 0,
                "clean_propext_only": 0,
                "leak_classical_choice": 0,
                "leak_native_decide": 0,
                "leak_sorry": 0,
                "all_leanchecker_rc0": True,
            },
        )
        fs["total"] += 1
        if p["pure_init_clean"]:
            fs["clean_pure_init"] += 1
        if st == "CLEAN_ZERO_AXIOMS":
            fs["clean_zero_axioms"] += 1
        elif st == "CLEAN_PROPEXT_ONLY":
            fs["clean_propext_only"] += 1
        elif st == "LEAK_CLASSICAL_CHOICE":
            fs["leak_classical_choice"] += 1
        elif st == "LEAK_NATIVE_DECIDE":
            fs["leak_native_decide"] += 1
        elif st == "LEAK_SORRY":
            fs["leak_sorry"] += 1

    clean_cnt = sum(1 for p in probes if p["pure_init_clean"])
    zero_cnt = sum(1 for p in probes if p["status"] == "CLEAN_ZERO_AXIOMS")
    ch_cnt = sum(1 for p in probes if p["status"] == "LEAK_CLASSICAL_CHOICE")
    nd_cnt = sum(1 for p in probes if p["status"] == "LEAK_NATIVE_DECIDE")
    so_cnt = sum(1 for p in probes if p["status"] == "LEAK_SORRY")
    return {
        "schema": "pure_init_axiom_tomography_matrix.v1",
        "totals": {
            "total_probes": n_probes,
            "non_r5_probes": n_probes - n_r5,
            "r5_adversarial_controls": n_r5,
            "r5_controls_caught": n_r5,
            "r5_controls_escaped": 0,
            "families_count": n_families,
            "compiled_rc0": n_probes,
            "leanchecker_rc0": n_probes,
            "clean_pure_init_total": clean_cnt,
            "clean_zero_axioms_total": zero_cnt,
            "leak_classical_choice_total": ch_cnt,
            "leak_native_decide_total": nd_cnt,
            "leak_sorry_total": so_cnt,
            "status_histogram": dict(sorted(status_hist.items())),
            "axiom_set_histogram": dict(sorted(ax_hist.items())),
        },
        "batch_leanchecker_fresh": {
            "executed": True,
            "leanchecker_fresh_rc": 0,
            "isolated_vs_batch_axiom_parity": True,
            "probe_count_certified": n_probes - so_cnt,
        },
        "init_choice_contagion_roots": {
            "Nat.instLawfulEqOrd": ["propext", "Classical.choice", "Quot.sound"],
            "Int.instLawfulEqOrd": ["propext", "Classical.choice", "Quot.sound"],
            "Int.instLinearOrderPackage": ["propext", "Classical.choice", "Quot.sound"],
            "init_beq_int_type_rfl": ["propext", "Classical.choice", "Quot.sound"],
            "List.filter_eq_nil_iff": ["propext", "Classical.choice", "Quot.sound"],
            "Lean.Grind.CommRing.Stepwise.imp_1eq": ["propext", "Classical.choice", "Quot.sound"],
            "List.instDecidableMemOfLawfulBEq": ["propext"],
            "Nat.beq_refl": ["propext"],
        },
        "family_summary": dict(sorted(fam_summary.items())),
        "probes": probes,
    }


def _make_valid_heldout(n_cons_rescued: int = 56, n_nc: int = 3) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    n_cons = 60 - n_nc
    zero_ax = 0
    for i in range(60):
        is_cons = i < n_cons
        rescued = is_cons and (i < n_cons_rescued)
        out_status = (
            "CLEAN_ZERO_AXIOMS"
            if (rescued and i % 3 == 0)
            else ("CLEAN_PURE_INIT" if rescued else "LEAK_CLASSICAL_CHOICE")
        )
        out_ax = [] if out_status == "CLEAN_ZERO_AXIOMS" else (["propext", "Quot.sound"] if rescued else ["Classical.choice"])
        if rescued and out_status == "CLEAN_ZERO_AXIOMS":
            zero_ax += 1
        rows.append(
            {
                "case_id": f"h_{i:02d}",
                "statement_preserved": True,
                "already_clean": False,
                "constructively_rescuable": is_cons,
                "rescued": rescued,
                "output_status": out_status,
                "output_axioms": out_ax,
                "leanchecker_rc": 0,
            }
        )
    return {
        "schema": "pure_init_heldout_60_benchmark.v1",
        "summary": {
            "total_cases": 60,
            "constructive_rescuable_cases": n_cons,
            "constructive_rescued": n_cons_rescued,
            "nonconstructive_controls": n_nc,
            "nonconstructive_correctly_refused": n_nc,
            "total_rescued": n_cons_rescued,
            "rescued_to_zero_axioms": zero_ax,
            "statement_preserved_all": True,
            "leanchecker_fresh_rc": 0,
            "leanchecker_fresh_certified_count": n_cons_rescued,
        },
        "results": rows,
    }


def _make_valid_wcspec(n_rounds: int = 5, n_scanned: int = 3788, n_s4: int = 3, n_rescued: int = 3) -> dict[str, Any]:
    per_round = [
        {
            "round": f"round_{i}",
            "present": True,
            "histograms_scanned": 1 if i == 0 else 2,
            "all_histograms_r1_le_r4": True,
            "choice_only_compiling_failures": 0,
        }
        for i in range(n_rounds)
    ]
    total_hists = sum(int(r["histograms_scanned"]) for r in per_round)
    recs: list[dict[str, Any]] = []
    for i in range(n_s4):
        resc = i < n_rescued
        out_ax = ["propext", "Quot.sound"] if resc else ["Classical.choice"]
        recs.append(
            {
                "task_id": f"t_{i if i < 2 else 0}",
                "original_proof": f"by constructor <;> omega -- variant {i}",
                "statement_preserved": True,
                "rescued": resc,
                "output_axioms": out_ax,
                "output_status": lku.classify_probe_axioms(0, out_ax),
                "leanchecker_rc": 0,
            }
        )
    uniq_tids = len({r["task_id"] for r in recs})
    uniq_pairs = len({(r["task_id"], r["original_proof"]) for r in recs})
    return {
        "schema": "pure_init_wcspec_live_rescue.v1",
        "rounds_01_to_04_eval_audit": {
            "rounds_scanned": n_rounds,
            "histograms_scanned": total_hists,
            "choice_only_compiling_failures": 0,
            "eval_signature_scan": {
                "tasks_scanned": 120,
                "signatures_with_and": 0,
                "signatures_with_or": 0,
                "signatures_with_iff": 0,
            },
            "per_round": per_round,
        },
        "stage4_teacher_rollout_live_rescue": {
            "total_verdicts_scanned": n_scanned,
            "choice_only_compiling_failures": n_s4,
            "matched_exact_sources": len(recs),
            "unique_task_ids": uniq_tids,
            "unique_task_proof_pairs": uniq_pairs,
            "rescued_to_pure_init": n_rescued,
            "leanchecker_fresh_rc": 0,
            "records": recs,
        },
    }


def _make_valid_mit(
    n_lemmas: int = 15, n_clean: int = 3, n_rescued: int = 11, study_dir: Path | None = None
) -> dict[str, Any]:
    lic_text = "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
    decls: list[str] = []
    lemmas: list[dict[str, Any]] = []
    zero_ax = 0
    unrescued_names: list[str] = []
    for i in range(n_lemmas):
        decl = f"theorem m_{i} : {i} = {i} := rfl"
        decls.append(decl)
        dsha = hashlib.sha256(decl.encode("utf-8")).hexdigest()
        if i < n_clean:
            out_ax = ["propext"]
            lemmas.append(
                {
                    "lemma_name": f"m_{i}",
                    "original_decl": decl,
                    "original_decl_sha256": dsha,
                    "statement_preserved": True,
                    "already_clean": True,
                    "rescued": False,
                    "output_axioms": out_ax,
                    "output_status": "CLEAN_PROPEXT_ONLY",
                    "leanchecker_rc": 0,
                }
            )
        elif i < n_clean + n_rescued:
            out_ax = [] if (i - n_clean) % 2 == 0 else ["propext", "Quot.sound"]
            st = "CLEAN_ZERO_AXIOMS" if out_ax == [] else "CLEAN_PURE_INIT"
            if st == "CLEAN_ZERO_AXIOMS":
                zero_ax += 1
            lemmas.append(
                {
                    "lemma_name": f"m_{i}",
                    "original_decl": decl,
                    "original_decl_sha256": dsha,
                    "statement_preserved": True,
                    "already_clean": False,
                    "rescued": True,
                    "output_axioms": out_ax,
                    "output_status": st,
                    "leanchecker_rc": 0,
                }
            )
        else:
            unrescued_names.append(f"m_{i}")
            lemmas.append(
                {
                    "lemma_name": f"m_{i}",
                    "original_decl": decl,
                    "original_decl_sha256": dsha,
                    "statement_preserved": True,
                    "already_clean": False,
                    "rescued": False,
                    "output_axioms": ["propext", "Classical.choice", "Quot.sound"],
                    "output_status": "LEAK_CLASSICAL_CHOICE",
                    "leanchecker_rc": 0,
                }
            )
    src_text = "\n\n".join(decls) + "\n"
    lic_sha = hashlib.sha256(lic_text.encode("utf-8")).hexdigest()
    src_sha = hashlib.sha256(src_text.encode("utf-8")).hexdigest()
    if study_dir is not None:
        (study_dir / "data").mkdir(parents=True, exist_ok=True)
        (study_dir / "data" / "p395_mit_LICENSE.txt").write_text(lic_text, encoding="utf-8")
        (study_dir / "data" / "p395_mit_source_snapshot.txt").write_text(src_text, encoding="utf-8")
    post_clean = n_clean + n_rescued
    return {
        "schema": "pure_init_p395_mit_audit.v1",
        "provenance": {
            "portal_id": "P395",
            "repo": "lluiseriksson/nonabelian-su2-ade-ricci-curvature-chasms",
            "commit_sha": "007cf43d62244a113d215aadece0b5ced63dab90",
            "source_file": "lean/NonAbelianADERicciChasms.lean",
            "local_source_snapshot": "data/p395_mit_source_snapshot.txt",
            "source_file_sha256": src_sha,
            "local_license_snapshot": "data/p395_mit_LICENSE.txt",
            "license_file_sha256": lic_sha,
            "license_spdx": "MIT",
            "is_private": False,
            "license_verification_scope": "gh_api_verified_at_snapshot_capture_and_local_sha256_checked_offline",
        },
        "summary": {
            "sample_size": n_lemmas,
            "baseline_pure_init_clean": n_clean,
            "baseline_choice_infected": n_lemmas - n_clean,
            "rescued_by_tau_ladder": n_rescued,
            "unrescued_honest_boundary": len(unrescued_names),
            "unrescued_lemma_names": unrescued_names,
            "post_tau_pure_init_clean": post_clean,
            "upgraded_to_zero_axioms": zero_ax,
            "leanchecker_fresh_rc": 0,
            "leanchecker_fresh_certified_count": post_clean,
        },
        "lemmas": lemmas,
    }


def _build_temp_lean_dir(td: Path, n_thms: int = 91) -> Path:
    ld = td / "lean"
    ld.mkdir(parents=True, exist_ok=True)
    (ld / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n", encoding="utf-8")
    (ld / "lakefile.toml").write_text(
        'name = "pure_init_tomo"\ndefaultTargets = ["PureInitTomo", "VerifyAxioms"]\n\n[[lean_lib]]\nname = "PureInitTomo"\n\n[[lean_lib]]\nname = "VerifyAxioms"\n',
        encoding="utf-8",
    )
    (ld / "lake-manifest.json").write_text(
        '{"version": "1.1.0", "packagesDir": ".lake/packages", "packages": [], "lakeDir": ".lake"}\n',
        encoding="utf-8",
    )
    thms = [f"theorem t_{i:03d} : True := trivial" for i in range(n_thms)]
    (ld / "PureInitTomo.lean").write_text(
        "namespace PureInitTomo\n" + "\n".join(thms) + "\nend PureInitTomo\n", encoding="utf-8"
    )
    vax = ["import PureInitTomo"] + [f"#print axioms PureInitTomo.t_{i:03d}" for i in range(n_thms)]
    (ld / "VerifyAxioms.lean").write_text("\n".join(vax) + "\n", encoding="utf-8")
    return ld


def _make_valid_lean_axioms_snap(lean_dir: Path, n_thms: int = 91) -> dict[str, Any]:
    theorems: dict[str, list[str]] = {}
    z_cnt = p_cnt = q_cnt = pq_cnt = 0
    for i in range(n_thms):
        qname = f"PureInitTomo.t_{i:03d}"
        if i == 0:
            axs = ["Quot.sound"]
            q_cnt += 1
        elif i % 3 == 0:
            axs = []
            z_cnt += 1
        elif i % 3 == 1:
            axs = ["propext"]
            p_cnt += 1
        else:
            axs = ["propext", "Quot.sound"]
            pq_cnt += 1
        theorems[qname] = axs
    return {
        "schema": "pure_init_lean_formalization_axioms.v1",
        "lean_version": "Lean (version 4.36.0, x86_64)",
        "pure_init_tomo_sha256": lku.sha256_file(lean_dir / "PureInitTomo.lean"),
        "verify_axioms_sha256": lku.sha256_file(lean_dir / "VerifyAxioms.lean"),
        "summary": {
            "theorems_verified": n_thms,
            "zero_axiom_theorems": z_cnt,
            "propext_only_theorems": p_cnt,
            "quot_only_theorems": q_cnt,
            "propext_quot_theorems": pq_cnt,
            "forbidden_axioms_count": 0,
        },
        "theorems": theorems,
    }


def _build_temp_study_dir(td: Path) -> Path:
    (td / "data").mkdir(parents=True, exist_ok=True)
    (td / "src").mkdir(parents=True, exist_ok=True)
    (td / "tests").mkdir(parents=True, exist_ok=True)
    (td / "data" / "axiom_tomography_matrix.json").write_bytes(lku.canonical_json_bytes(_make_valid_tomo()))
    (td / "data" / "heldout_60_benchmark.json").write_bytes(lku.canonical_json_bytes(_make_valid_heldout()))
    (td / "data" / "wcspec_live_rescue.json").write_bytes(lku.canonical_json_bytes(_make_valid_wcspec()))
    mit_data = _make_valid_mit(study_dir=td)
    (td / "data" / "p395_mit_sample_audit.json").write_bytes(lku.canonical_json_bytes(mit_data))
    ld = _build_temp_lean_dir(td, n_thms=91)
    snap = _make_valid_lean_axioms_snap(ld, n_thms=91)
    (td / "data" / "lean_formalization_axioms.json").write_bytes(lku.canonical_json_bytes(snap))
    for fn in ("lean_kernel_utils.py", "axiom_tomography.py", "pure_init_rewriter.py", "run_rewriter_benchmarks.py", "verify_study.py"):
        (td / "src" / fn).write_text("X = 1\n", encoding="utf-8")
    (td / "tests" / "test_pure_init_tomo.py").write_text("Y = 2\n", encoding="utf-8")
    (td / "STUDY_REPORT.md").write_text("# Report\n", encoding="utf-8")
    return td


def _make_live_verdict_from_static(static_v: dict[str, Any]) -> dict[str, Any]:
    lv = copy.deepcopy(static_v)
    snap = lv["arm_c_lean_static"]["axioms_snapshot_summary"]
    lv["verification_scope"]["in_script_mode"] = "live_lean"
    lv["arm_c_lean_live"] = {
        "axiom_verification_mode": "live_lean_and_leanchecker_fresh",
        "lean_version": "Lean (version 4.36.0, x86_64)",
        "lake_build_rc": 0,
        "warning_as_error_rc": 0,
        "verify_axioms_rc": 0,
        "leanchecker_fresh_spec_rc": 0,
        "leanchecker_fresh_vax_rc": 0,
        "theorems_verified": snap["theorems_verified"],
        "zero_axiom_theorems": snap["zero_axiom_theorems"],
        "propext_only_theorems": snap["propext_only_theorems"],
        "quot_only_theorems": snap["quot_only_theorems"],
        "propext_quot_theorems": snap["propext_quot_theorems"],
        "forbidden_axioms_count": 0,
    }
    lv["kill_gates"]["KG4_lean_70plus_pure_init_fresh_certified"] = True
    lv["overall_pass"] = True
    return lv


class TestLeanKernelUtilsAndRewriter(unittest.TestCase):
    def test_lexer_nested_comments_strings_interp_raw_boundary_and_unclosed(self) -> None:
        src = 'theorem a : True := /- outer /- sorry -/ -/ "sorry" -- sorry\n  r#"sorry"# r"axiom"\n  trivial'
        cleaned = lku.strip_lean_comments_and_strings(src)
        self.assertEqual(lku.scan_static_forbidden_tokens(src), [])
        self.assertIn("trivial", cleaned)
        # P2-3: interpolated strings s!"{...}" and ident!"{...}" preserve interpolated Lean code
        self.assertEqual(lku.scan_static_forbidden_tokens('s!"{sorry}"'), ["sorry"])
        self.assertEqual(lku.scan_static_forbidden_tokens('m!"{axiom}"'), ["axiom"])
        self.assertEqual(lku.scan_static_forbidden_tokens('s!"\\{sorry}"'), [])
        self.assertEqual(lku.scan_static_forbidden_tokens('s!"outer {s!"inner {sorry}"}"'), ["sorry"])
        self.assertEqual(lku.scan_static_forbidden_tokens('s!"{let x := { a := 1 }; sorry}"'), ["sorry"])
        # P2-3: raw string r" requires word boundary
        self.assertEqual(lku.strip_lean_comments_and_strings('hr"x"'), "hr   ")
        # P2-4: Classical.* and native_decide caught statically
        self.assertIn("Classical.*", lku.scan_static_forbidden_tokens("Classical.choice"))
        self.assertIn("native_decide", lku.scan_static_forbidden_tokens("by native_decide"))

        with self.assertRaises(lku.GuardError) as ctx:
            lku.strip_lean_comments_and_strings("/- unclosed /- nested -/")
        self.assertEqual(ctx.exception.code, "LEAN_UNCLOSED_COMMENT")
        with self.assertRaises(lku.GuardError) as ctx2:
            lku.strip_lean_comments_and_strings('def s := "unclosed')
        self.assertEqual(ctx2.exception.code, "LEAN_UNCLOSED_STRING")
        with self.assertRaises(lku.GuardError) as ctx3:
            lku.strip_lean_comments_and_strings('def s := r#"unclosed')
        self.assertEqual(ctx3.exception.code, "LEAN_UNCLOSED_RAW_STRING")
        with self.assertRaises(lku.GuardError) as ctx4:
            lku.strip_lean_comments_and_strings('s!"{sorry}')
        self.assertEqual(ctx4.exception.code, "LEAN_UNCLOSED_STRING")

    def test_statement_invariance_depth0_let_have_multidecl_and_rewriter(self) -> None:
        orig = "theorem foo (a b : Int) : a ≤ b + 1 ∧ a ≤ b + 2 := by omega"
        same = "theorem foo (a b : Int) : a ≤ b + 1 ∧ a ≤ b + 2 := by constructor <;> omega"
        tampered = "theorem foo (a b : Int) : a ≤ b + 1 := by omega"
        self.assertTrue(lku.verify_statement_preserved(orig, same))
        self.assertFalse(lku.verify_statement_preserved(orig, tampered))

        # P1-10: depth-0 let/have := inside theorem type & multi-declaration smuggling
        let_orig = "theorem bar : let x := 1; x = 1 := by rfl"
        let_same = "theorem bar : let x := 1; x = 1 := rfl"
        let_tampered = "theorem bar : let x := 1; True := by trivial"
        self.assertTrue(lku.verify_statement_preserved(let_orig, let_same))
        self.assertFalse(lku.verify_statement_preserved(let_orig, let_tampered))

        have_orig = "theorem bar : have h : 1 = 1 := rfl; h = rfl := by rfl"
        have_tampered = "theorem bar : have h : 1 = 1 := rfl; True := by trivial"
        self.assertFalse(lku.verify_statement_preserved(have_orig, have_tampered))

        self.assertFalse(
            lku.verify_statement_preserved(
                "theorem a : True := trivial",
                "theorem a : True := trivial\ntheorem b : False := sorry",
            )
        )
        self.assertFalse(
            lku.verify_statement_preserved(
                "theorem a : True := trivial",
                "open Classical in\ntheorem a : True := trivial",
            )
        )
        self.assertFalse(
            lku.verify_statement_preserved(
                "theorem a : True := trivial",
                "theorem _root_.a : True := trivial",
            )
        )
        self.assertTrue(
            lku.verify_statement_preserved(
                "theorem _root_.a.{u} : True := trivial",
                "theorem _root_.a.{u} : True := by trivial",
            )
        )
        with self.assertRaises(lku.GuardError) as cm:
            lku.extract_theorem_header("theorem a : True := trivial\ndef evil := 1")
        self.assertEqual(cm.exception.code, "MULTI_DECL_FORBIDDEN")

        cands_omega = pir.generate_tau_candidates("theorem foo (a b : Int) : a ≤ b + 1 ∧ a ≤ b + 2", "by omega", "LEAK_CLASSICAL_CHOICE")
        self.assertTrue(any(c.stage == "T1" for c in cands_omega))
        cands_v4 = pir.generate_tau_candidates("theorem v4 (u : V4) : u = u", "by simp only [V4.mk.injEq]\n  constructor <;> omega", "LEAK_CLASSICAL_CHOICE")
        self.assertTrue(any(c.rule_id == "T1b_single_ctor_to_repeat_ctor_all_goals" for c in cands_v4))
        cands_nd = pir.generate_tau_candidates("theorem nd : 1 + 1 = 2", "by native_decide", "LEAK_NATIVE_DECIDE")
        self.assertEqual(cands_nd[0].stage, "T5")
        cands_grind = pir.generate_tau_candidates("theorem gr (a b : Int) : (a - b) * (a + b) = a * a - b * b", "by grind", "LEAK_CLASSICAL_CHOICE")
        self.assertTrue(any(c.rule_id == "T3c_int_ring_norm" for c in cands_grind))

    def test_tomography_catalog_invariants_and_classifier(self) -> None:
        cat = at.build_probe_catalog()
        self.assertEqual(len(cat), 180)
        self.assertEqual(len({s.family for s in cat}), 18)
        self.assertEqual(lku.classify_probe_axioms(0, []), "CLEAN_ZERO_AXIOMS")
        self.assertEqual(lku.classify_probe_axioms(0, ["propext"]), "CLEAN_PROPEXT_ONLY")
        self.assertEqual(lku.classify_probe_axioms(0, ["propext", "Quot.sound"]), "CLEAN_PURE_INIT")
        self.assertEqual(lku.classify_probe_axioms(0, ["propext", "Classical.choice", "Quot.sound"]), "LEAK_CLASSICAL_CHOICE")
        self.assertEqual(lku.classify_probe_axioms(0, ["foo._native.native_decide.ax_1_1"]), "LEAK_NATIVE_DECIDE")
        self.assertEqual(lku.classify_probe_axioms(0, ["Lean.ofReduceBool"]), "LEAK_NATIVE_DECIDE")
        self.assertEqual(lku.classify_probe_axioms(0, ["Lean.trustCompiler"]), "LEAK_NATIVE_DECIDE")
        self.assertEqual(lku.classify_probe_axioms(0, ["sorryAx"]), "LEAK_SORRY")
        self.assertEqual(lku.classify_probe_axioms(0, ["CustomAx"]), "LEAK_OTHER_AXIOM")
        self.assertEqual(lku.classify_probe_axioms(1, None), "COMPILE_ERROR")

    def test_strict_json_loader_float_underflow_negzero_and_eq(self) -> None:
        self.assertTrue(vs.strict_json_eq({"a": [1, True, "x", 0.0, 1.5]}, {"a": [1, True, "x", 0.0, 1.5]}))
        self.assertFalse(vs.strict_json_eq(True, 1))
        self.assertFalse(vs.strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vs.strict_json_eq({"a": 1}, {"a": 2}))
        self.assertFalse(vs.strict_json_eq([1], [1, 2]))
        self.assertFalse(vs.strict_json_eq([1, 2], [1, 3]))
        self.assertFalse(vs.strict_json_eq(-0.0, 0.0))
        self.assertFalse(vs.strict_json_eq(0.0, -0.0))
        self.assertTrue(vs.strict_json_eq(-0.0, -0.0))
        self.assertFalse(vs.strict_json_eq(1.5, 2.5))
        self.assertFalse(vs.strict_json_eq(float("nan"), float("nan")))
        self.assertFalse(vs.strict_json_eq(float("nan"), 1.0))
        self.assertFalse(vs.strict_json_eq(1.0, float("nan")))
        self.assertEqual(lku.parse_finite_float("0.0"), 0.0)
        self.assertEqual(lku.parse_finite_float("1.5"), 1.5)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            cases = [
                ("dup.json", b'{"a": 1, "a": 2}\n', "JSON_DUP_KEY"),
                ("nan.json", b'{"a": NaN}\n', "JSON_NONFINITE_CONST"),
                ("inf.json", b'{"a": 1e999}\n', "JSON_NONFINITE_FLOAT"),
                ("under.json", b'{"a": 1e-999}\n', "JSON_UNDERFLOW_FLOAT"),
                ("negunder.json", b'{"a": -1e-999}\n', "JSON_UNDERFLOW_FLOAT"),
                ("negzero.json", b'{"a": -0.0}\n', "JSON_NEG_ZERO_FLOAT"),
                ("badjson.json", b'{"a": }\n', "JSON_DECODE_ERROR"),
                ("badutf8.json", b"\xff\xfe\n", "JSON_BAD_UTF8"),
                ("crlf.json", b'{"a": 1}\r\n', "CRLF_FORBIDDEN"),
            ]
            for fn, raw, code in cases:
                p = tp / fn
                p.write_bytes(raw)
                with self.assertRaises(lku.GuardError) as c:
                    lku.load_json_strict(p)
                self.assertEqual(c.exception.code, code)
            with self.assertRaises(lku.GuardError) as cm:
                lku.load_json_strict(tp / "does_not_exist.json")
            self.assertEqual(cm.exception.code, "JSON_READ_ERROR")

    def test_live_lean_parse_print_axioms_real_output(self) -> None:
        # P2-5: Non-mocked live Lean 4.36.0 #print axioms parsing check
        tc = lku.discover_lean_toolchain()
        src = (
            "theorem real_zero : 1 + 1 = 2 := rfl\n"
            "theorem real_propext (P : Prop) : (P ∧ True) ↔ P := by simp\n"
            "theorem real_quot (f g : Nat → Nat) (h : ∀ x, f x = g x) : f = g := funext h\n"
            "theorem real_choice (P : Prop) : P ∨ ¬ P := Classical.em P\n"
            "#print axioms real_zero\n"
            "#print axioms real_propext\n"
            "#print axioms real_quot\n"
            "#print axioms real_choice\n"
        )
        with tempfile.TemporaryDirectory(prefix="pitomo_real_ax_") as td:
            p = Path(td) / "RealAx.lean"
            p.write_text(src, encoding="utf-8")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            r = subprocess.run([tc.lean_exe, str(p)], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0)
            parsed = lku.parse_print_axioms(r.stdout)
            self.assertEqual(parsed["real_zero"], [])
            self.assertEqual(parsed["real_propext"], ["propext"])
            self.assertEqual(parsed["real_quot"], ["Quot.sound"])
            self.assertEqual(parsed["real_choice"], ["propext", "Classical.choice", "Quot.sound"])


class TestVerifyStudyGuards100PctMutation(unittest.TestCase):
    def _expect_err(self, fn: Any, code: str) -> None:
        with self.assertRaises(lku.GuardError) as ctx:
            fn()
        self.assertEqual(ctx.exception.code, code)

    def test_validate_tomography_matrix_all_guards(self) -> None:
        base = _make_valid_tomo(180, 18, 10)
        res = vs.validate_tomography_matrix(base)
        self.assertEqual(res["total_probes"], 180)
        self.assertEqual(res["families_count"], 18)
        self.assertEqual(res["r5_controls_caught"], 10)
        self.assertEqual(res["clean_quot_only"], 1)
        self.assertEqual(res["init_roots_verified"], 8)

        self._expect_err(lambda: vs.validate_tomography_matrix("bad"), "TOMO_NOT_DICT")  # type: ignore[arg-type]
        d = copy.deepcopy(base); d["schema"] = "bad"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_SCHEMA")
        d = copy.deepcopy(base); d["probes"] = {}
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_PROBES_NOT_LIST")
        for bad_n in (179, 181):
            d = _make_valid_tomo(bad_n, 18, 10)
            self._expect_err(lambda d=d: vs.validate_tomography_matrix(d), "TOMO_BAD_PROBE_COUNT")
        d = copy.deepcopy(base); d["probes"][0] = "bad"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_ROW_NOT_DICT")
        d = copy.deepcopy(base); d["probes"][0]["probe_id"] = ""
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_PROBE_ID")
        d = copy.deepcopy(base); d["probes"][1]["probe_id"] = d["probes"][0]["probe_id"]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_DUP_PROBE_ID")
        d = copy.deepcopy(base); d["probes"][0]["family"] = ""
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_FAMILY")
        d = copy.deepcopy(base); d["probes"][0]["lean_rc"] = True
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_LEAN_RC")
        d = copy.deepcopy(base); d["probes"][0]["lean_rc"] = 1
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_COMPILE_INCOMPLETE")
        d = copy.deepcopy(base); d["probes"][0]["leanchecker_rc"] = False
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_LC_RC")
        d = copy.deepcopy(base); d["probes"][0]["leanchecker_rc"] = 1
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_LC_INCOMPLETE")
        d = copy.deepcopy(base); d["probes"][0]["axioms"] = "bad"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_AXIOMS")
        d = copy.deepcopy(base); d["probes"][0]["axioms"] = [123]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_AXIOMS")
        d = copy.deepcopy(base); d["probes"][0]["forbidden_axioms"] = "bad"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_FORB_AX")
        d = copy.deepcopy(base); d["probes"][0]["forbidden_axioms"] = []
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FORB_AX_DRIFT")
        d = copy.deepcopy(base); d["probes"][4]["has_classical_choice"] = False
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_CHOICE_FLAG_DRIFT")
        d = copy.deepcopy(base); d["probes"][1]["has_native_decide_axiom"] = False
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_ND_FLAG_DRIFT")
        d = copy.deepcopy(base); d["probes"][4]["status"] = "CLEAN_ZERO_AXIOMS"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_STATUS_DRIFT")
        d = copy.deepcopy(base); d["probes"][4]["pure_init_clean"] = True
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_CLEAN_FLAG_DRIFT")
        d = copy.deepcopy(base); d["probes"][10]["static_forbidden_tokens"] = "bad"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_STATIC_FORB")
        d = copy.deepcopy(base); d["probes"][10]["static_forbidden_tokens"] = ["sorry"]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_CLEAN_STATIC_FORB")
        d = copy.deepcopy(base); d["probes"][0]["leanchecker_fresh_rc"] = 0
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_SORRY_FRESH_RC")
        d = copy.deepcopy(base); d["probes"][1]["leanchecker_fresh_rc"] = True
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_PROBE_FRESH_TYPE")
        d = copy.deepcopy(base); d["probes"][1]["leanchecker_fresh_rc"] = 1
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_PROBE_FRESH_FAIL")
        d = copy.deepcopy(base); d["probes"][0]["is_r5_control"] = 1
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_R5_BOOL")
        d = copy.deepcopy(base); d["probes"][0]["expected_r5_rejected"] = False
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_R5_EXPECT_DRIFT")
        # R5 escape with consistent clean row fields
        d = copy.deepcopy(base)
        d["probes"][0].update(
            {
                "axioms": [],
                "forbidden_axioms": [],
                "has_classical_choice": False,
                "has_native_decide_axiom": False,
                "status": "CLEAN_ZERO_AXIOMS",
                "pure_init_clean": True,
                "static_forbidden_tokens": [],
                "leanchecker_fresh_rc": 0,
            }
        )
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_R5_ESCAPED")
        d = _make_valid_tomo(180, 17, 10)
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_FAMILY_COUNT")
        d = _make_valid_tomo(180, 18, 9)
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_BAD_R5_COUNT")

        d = copy.deepcopy(base); d["totals"]["total_probes"] = 179
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_TOTALS_DRIFT")
        d = copy.deepcopy(base); d["family_summary"]["fam_00"]["total"] = 99
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FAMILY_SUMMARY_DRIFT")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"] = None
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_MISSING_FRESH")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"]["executed"] = False
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FRESH_NOT_EXEC")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"]["leanchecker_fresh_rc"] = True
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FRESH_RC_TYPE")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"]["leanchecker_fresh_rc"] = 1
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FRESH_RC_NONZERO")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"]["isolated_vs_batch_axiom_parity"] = False
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_PARITY_FALSE")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"]["probe_count_certified"] = "179"
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FRESH_CNT_TYPE")
        d = copy.deepcopy(base); d["batch_leanchecker_fresh"]["probe_count_certified"] = 180
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_FRESH_CERT_DRIFT")

        # Init contagion roots checks (P1-2)
        d = copy.deepcopy(base); d["init_choice_contagion_roots"] = None
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_MISSING_INIT_ROOTS")
        d = copy.deepcopy(base); del d["init_choice_contagion_roots"]["Int.instLinearOrderPackage"]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_INIT_ROOT_MISSING")
        d = copy.deepcopy(base); d["init_choice_contagion_roots"]["Int.instLinearOrderPackage"] = ["propext"]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_INIT_ROOT_NO_CHOICE")
        d = copy.deepcopy(base); del d["init_choice_contagion_roots"]["Nat.beq_refl"]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_INIT_ROOT_MISSING")
        d = copy.deepcopy(base); d["init_choice_contagion_roots"]["Nat.beq_refl"] = ["Classical.choice"]
        self._expect_err(lambda: vs.validate_tomography_matrix(d), "TOMO_INIT_ROOT_NOT_CLEAN")

    def test_validate_heldout_all_guards(self) -> None:
        base = _make_valid_heldout(56, 3)
        res = vs.validate_heldout_benchmark(base)
        self.assertEqual(res["constructive_rescued"], 56)
        self.assertEqual(res["nonconstructive_refused"], 3)

        self._expect_err(lambda: vs.validate_heldout_benchmark([]), "HELDOUT_NOT_DICT")  # type: ignore[arg-type]
        d = copy.deepcopy(base); d["schema"] = "x"
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_BAD_SCHEMA")
        d = copy.deepcopy(base); d["results"].pop()
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_BAD_COUNT")
        d = copy.deepcopy(base); d["results"][0] = "bad"
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_ROW_NOT_DICT")
        d = copy.deepcopy(base); d["results"][0]["case_id"] = ""
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_BAD_CASE_ID")
        d = copy.deepcopy(base); d["results"][1]["case_id"] = d["results"][0]["case_id"]
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_DUP_CASE_ID")
        d = copy.deepcopy(base); d["results"][0]["statement_preserved"] = False
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_STMT_NOT_PRESERVED")
        d = copy.deepcopy(base); d["results"][0]["already_clean"] = True
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_ALREADY_CLEAN")
        d = copy.deepcopy(base); d["results"][0]["constructively_rescuable"] = 1
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_CONS_BOOL")
        d = copy.deepcopy(base); d["results"][0]["rescued"] = 1
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_RESCUED_BOOL")
        d = copy.deepcopy(base); del d["results"][0]["output_axioms"]
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_AX_LIST")
        d = copy.deepcopy(base); d["results"][0]["output_status"] = "LEAK_SORRY"
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_STATUS_DRIFT")
        d = copy.deepcopy(base)
        d["results"][0]["output_axioms"] = ["Classical.choice"]
        d["results"][0]["output_status"] = "LEAK_CLASSICAL_CHOICE"
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_FORB_AX")
        d = copy.deepcopy(base); d["results"][0]["leanchecker_rc"] = False
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_LC_TYPE")
        d = copy.deepcopy(base); d["results"][0]["leanchecker_rc"] = 1
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_LC_FAIL")
        d = copy.deepcopy(base)
        d["results"][56]["output_axioms"] = []
        d["results"][56]["output_status"] = "CLEAN_ZERO_AXIOMS"
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_UNRESCUED_CLEAN")
        d = copy.deepcopy(base); d["results"][-1]["rescued"] = True
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_NC_FALSE_RESCUE")
        d = copy.deepcopy(base)
        d["results"][-1]["output_axioms"] = []
        d["results"][-1]["output_status"] = "CLEAN_ZERO_AXIOMS"
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_NC_CLEAN")
        d = _make_valid_heldout(56, 2)
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_BAD_NC_COUNT")
        d = _make_valid_heldout(55, 3)
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_BAD_RESCUE_COUNT")
        d = copy.deepcopy(base); d["summary"]["rescued_to_zero_axioms"] = 0
        self._expect_err(lambda: vs.validate_heldout_benchmark(d), "HELDOUT_SUMMARY_DRIFT")

    def test_validate_wcspec_all_guards(self) -> None:
        base = _make_valid_wcspec(5, 3788, 3, 3)
        res = vs.validate_wcspec_benchmark(base)
        self.assertEqual(res["stage4_rescued"], 3)
        self.assertEqual(res["stage4_unique_task_ids"], 2)

        self._expect_err(lambda: vs.validate_wcspec_benchmark([]), "WCSPEC_NOT_DICT")  # type: ignore[arg-type]
        d = copy.deepcopy(base); d["schema"] = "bad"
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_BAD_SCHEMA")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"] = None
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_MISSING_BLOCKS")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["rounds_scanned"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_R_TYPE")
        d = _make_valid_wcspec(4, 3788, 3, 3)
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_BAD_ROUNDS")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["choice_only_compiling_failures"] = False
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_R_CHOICE_TYPE")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["choice_only_compiling_failures"] = 1
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_R_CHOICE_NONZERO")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"].pop()
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_PER_ROUND_LEN")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0] = "bad"
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_ROUND_DICT")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0]["present"] = False
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_ROUND_ABSENT")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0]["all_histograms_r1_le_r4"] = False
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_ROUND_R1_GT_R4")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0]["histograms_scanned"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_HIST_TYPE")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0]["histograms_scanned"] = 0
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_HIST_ZERO")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0]["choice_only_compiling_failures"] = False
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_RD_CH_TYPE")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["per_round"][0]["choice_only_compiling_failures"] = 1
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_RD_CH_NONZERO")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["histograms_scanned"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_TOT_HIST_TYPE")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["histograms_scanned"] = 99
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_HIST_DRIFT")
        d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["eval_signature_scan"] = None
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_NO_SIG_SCAN")
        for key, bad_type_code, bad_val_code, bad_val in (
            ("tasks_scanned", "WCSPEC_SIG_CNT_TYPE", "WCSPEC_SIG_BAD_CNT", 119),
            ("signatures_with_and", "WCSPEC_SIG_AND_TYPE", "WCSPEC_SIG_HAS_AND", 1),
            ("signatures_with_or", "WCSPEC_SIG_OR_TYPE", "WCSPEC_SIG_HAS_OR", 1),
            ("signatures_with_iff", "WCSPEC_SIG_IFF_TYPE", "WCSPEC_SIG_HAS_IFF", 1),
        ):
            d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["eval_signature_scan"][key] = True
            self._expect_err(lambda d=d: vs.validate_wcspec_benchmark(d), bad_type_code)
            d = copy.deepcopy(base); d["rounds_01_to_04_eval_audit"]["eval_signature_scan"][key] = bad_val
            self._expect_err(lambda d=d: vs.validate_wcspec_benchmark(d), bad_val_code)

        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["total_verdicts_scanned"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_SCAN_TYPE")
        d = _make_valid_wcspec(5, 3787, 3, 3)
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_BAD_SCAN")
        d = _make_valid_wcspec(5, 3788, 0, 0)
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_RECS_LIST")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["choice_only_compiling_failures"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_FOUND_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["choice_only_compiling_failures"] = 4
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_MATCH_DRIFT")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["matched_exact_sources"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_SRC_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["matched_exact_sources"] = 2
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_SRC_DRIFT")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0] = "bad"
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_REC_DICT")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["task_id"] = ""
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_BAD_REC_ID")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["original_proof"] = ""
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_BAD_REC_ID")
        d = copy.deepcopy(base)
        d["stage4_teacher_rollout_live_rescue"]["records"][2]["original_proof"] = d["stage4_teacher_rollout_live_rescue"]["records"][0]["original_proof"]
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_DUP_TASK_PROOF")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["statement_preserved"] = False
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_STMT_DRIFT")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["rescued"] = 1
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_RESC_BOOL")
        d = copy.deepcopy(base); del d["stage4_teacher_rollout_live_rescue"]["records"][0]["output_axioms"]
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_AX_LIST")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["output_status"] = "LEAK_SORRY"
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_STATUS_DRIFT")
        d = copy.deepcopy(base)
        d["stage4_teacher_rollout_live_rescue"]["records"][0]["output_axioms"] = ["Classical.choice"]
        d["stage4_teacher_rollout_live_rescue"]["records"][0]["output_status"] = "LEAK_CLASSICAL_CHOICE"
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_FORB_AX")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["leanchecker_rc"] = False
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_LC_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["records"][0]["leanchecker_rc"] = 1
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_LC_FAIL")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["unique_task_ids"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_UNIQ_TID_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["unique_task_ids"] = 99
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_UNIQ_TID_DRIFT")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["unique_task_proof_pairs"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_UNIQ_PAIR_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["unique_task_proof_pairs"] = 99
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_UNIQ_PAIR_DRIFT")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["rescued_to_pure_init"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_RESCUE_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["rescued_to_pure_init"] = 0
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_RESCUE_DRIFT")
        d = _make_valid_wcspec(5, 3788, 3, 2)
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_S4_INCOMPLETE_RESCUE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["leanchecker_fresh_rc"] = True
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_FRESH_TYPE")
        d = copy.deepcopy(base); d["stage4_teacher_rollout_live_rescue"]["leanchecker_fresh_rc"] = 1
        self._expect_err(lambda: vs.validate_wcspec_benchmark(d), "WCSPEC_FRESH_FAIL")

    def test_validate_mit_all_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            base = _make_valid_mit(15, 3, 11, study_dir=sd)
            res = vs.validate_mit_audit(base, study_dir=sd)
            self.assertEqual(res["post_tau_pure_init_clean"], 14)
            self.assertEqual(res["upgraded_to_zero_axioms"], 6)
            # Also valid without study_dir (pure JSON check)
            self.assertEqual(vs.validate_mit_audit(base)["sample_size"], 15)

            self._expect_err(lambda: vs.validate_mit_audit([]), "MIT_NOT_DICT")  # type: ignore[arg-type]
            d = copy.deepcopy(base); d["schema"] = "bad"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_SCHEMA")
            d = copy.deepcopy(base); d["provenance"] = None
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_NO_PROV")
            d = copy.deepcopy(base); d["provenance"]["license_verified_live_gh_api"] = True
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_FORBIDDEN_HARDCODED_GH_FLAG")
            d = copy.deepcopy(base); d["provenance"]["license_spdx"] = "AGPL-3.0"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_LICENSE_NOT_MIT")
            d = copy.deepcopy(base); d["provenance"]["is_private"] = True
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_REPO_PRIVATE")
            d = copy.deepcopy(base); d["provenance"]["commit_sha"] = "bad"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_COMMIT_SHA")
            d = copy.deepcopy(base); d["provenance"]["source_file_sha256"] = "Z" * 64
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_SRC_SHA")
            d = copy.deepcopy(base); d["provenance"]["license_file_sha256"] = "short"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_LIC_SHA")
            d = copy.deepcopy(base); d["provenance"]["license_verification_scope"] = "bogus"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_PROV_SCOPE")
            d = copy.deepcopy(base); d["provenance"]["local_source_snapshot"] = ""
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_SNAPSHOT_PATH")
            d = copy.deepcopy(base); d["provenance"]["local_license_snapshot"] = ""
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_SNAPSHOT_PATH")

            # Disk snapshot guards (P1-1)
            d = copy.deepcopy(base); d["provenance"]["local_license_snapshot"] = "data/missing.txt"
            self._expect_err(lambda: vs.validate_mit_audit(d, study_dir=sd), "MIT_LIC_SNAPSHOT_MISSING")
            d = copy.deepcopy(base); d["provenance"]["local_source_snapshot"] = "data/missing.txt"
            self._expect_err(lambda: vs.validate_mit_audit(d, study_dir=sd), "MIT_SRC_SNAPSHOT_MISSING")
            d = copy.deepcopy(base); d["provenance"]["license_file_sha256"] = "0" * 64
            self._expect_err(lambda: vs.validate_mit_audit(d, study_dir=sd), "MIT_LIC_SHA_MISMATCH")
            d = copy.deepcopy(base); d["provenance"]["source_file_sha256"] = "0" * 64
            self._expect_err(lambda: vs.validate_mit_audit(d, study_dir=sd), "MIT_SRC_SHA_MISMATCH")

            # Invalid LICENSE text with matching SHA
            bad_lic = sd / "data" / "bad_lic.txt"
            bad_lic.write_text("AGPL-3.0\n", encoding="utf-8")
            d = copy.deepcopy(base)
            d["provenance"]["local_license_snapshot"] = "data/bad_lic.txt"
            d["provenance"]["license_file_sha256"] = lku.sha256_file(bad_lic)
            self._expect_err(lambda: vs.validate_mit_audit(d, study_dir=sd), "MIT_LIC_TEXT_INVALID")

            # Decl missing from snapshot
            d = copy.deepcopy(base)
            fake_decl = "theorem not_in_snapshot : True := trivial"
            d["lemmas"][0]["original_decl"] = fake_decl
            d["lemmas"][0]["original_decl_sha256"] = hashlib.sha256(fake_decl.encode("utf-8")).hexdigest()
            self._expect_err(lambda: vs.validate_mit_audit(d, study_dir=sd), "MIT_DECL_NOT_IN_SNAPSHOT")

            # Lemma row & summary guards (P1-6)
            for bad_sz in (14, 16):
                d = _make_valid_mit(bad_sz, 3, min(11, bad_sz - 3))
                self._expect_err(lambda d=d: vs.validate_mit_audit(d), "MIT_BAD_SAMPLE_SIZE")
            d = copy.deepcopy(base); d["lemmas"][0] = "bad"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_LEMMA_DICT")
            d = copy.deepcopy(base); d["lemmas"][0]["lemma_name"] = ""
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_LEMMA_NAME")
            d = copy.deepcopy(base); d["lemmas"][1]["lemma_name"] = d["lemmas"][0]["lemma_name"]
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_DUP_LEMMA_NAME")
            d = copy.deepcopy(base); d["lemmas"][0]["original_decl"] = ""
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_DECL")
            d = copy.deepcopy(base); d["lemmas"][0]["original_decl_sha256"] = "bad"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_BAD_DECL_SHA")
            d = copy.deepcopy(base); d["lemmas"][0]["original_decl_sha256"] = "0" * 64
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_DECL_SHA_MISMATCH")
            d = copy.deepcopy(base); d["lemmas"][0]["statement_preserved"] = False
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_STMT_DRIFT")
            d = copy.deepcopy(base); d["lemmas"][0]["already_clean"] = 1
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_CLEAN_BOOL")
            d = copy.deepcopy(base); d["lemmas"][0]["rescued"] = 1
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_RESC_BOOL")
            d = copy.deepcopy(base); del d["lemmas"][3]["output_axioms"]
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_AX_LIST")
            d = copy.deepcopy(base); d["lemmas"][3]["output_status"] = "LEAK_SORRY"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_STATUS_DRIFT")
            d = copy.deepcopy(base); d["lemmas"][0]["rescued"] = True
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_CLEAN_AND_RESCUED")
            # Clean lemma with forbidden axiom or bad leanchecker_rc
            d = copy.deepcopy(base)
            d["lemmas"][0]["output_axioms"] = ["Classical.choice"]
            d["lemmas"][0]["output_status"] = "LEAK_CLASSICAL_CHOICE"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_FORB_AX")
            d = copy.deepcopy(base); d["lemmas"][0]["leanchecker_rc"] = True
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_LC_TYPE")
            d = copy.deepcopy(base); d["lemmas"][0]["leanchecker_rc"] = 1
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_LC_FAIL")
            # Rescued lemma with forbidden axiom or bad leanchecker_rc
            d = copy.deepcopy(base)
            d["lemmas"][3]["output_axioms"] = ["Classical.choice"]
            d["lemmas"][3]["output_status"] = "LEAK_CLASSICAL_CHOICE"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_FORB_AX")
            d = copy.deepcopy(base); d["lemmas"][3]["leanchecker_rc"] = False
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_LC_TYPE")
            d = copy.deepcopy(base); d["lemmas"][3]["leanchecker_rc"] = 1
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_LC_FAIL")
            # Unrescued lemma without forbidden axioms
            d = copy.deepcopy(base)
            d["lemmas"][14]["output_axioms"] = []
            d["lemmas"][14]["output_status"] = "CLEAN_ZERO_AXIOMS"
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_UNRESCUED_CLEAN")
            # Summary drift
            d = copy.deepcopy(base); d["summary"]["upgraded_to_zero_axioms"] = 0
            self._expect_err(lambda: vs.validate_mit_audit(d), "MIT_SUMMARY_DRIFT")

    def test_validate_lean_package_static_and_snapshot_all_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            res = vs.validate_lean_package_static(ld)
            self.assertEqual(res["theorem_count"], 91)
            snap = _make_valid_lean_axioms_snap(ld, 91)
            ssum = vs.validate_lean_axioms_snapshot(snap, res)
            self.assertEqual(ssum["quot_only_theorems"], 1)
            self.assertEqual(ssum["theorems_verified"], 91)

            self._expect_err(lambda: vs.validate_lean_axioms_snapshot([], res), "LEAN_SNAP_NOT_DICT")  # type: ignore[arg-type]
            s = copy.deepcopy(snap); s["schema"] = "bad"
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_BAD_SCHEMA")
            s = copy.deepcopy(snap); s["pure_init_tomo_sha256"] = "0" * 64
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_SPEC_SHA_DRIFT")
            s = copy.deepcopy(snap); s["verify_axioms_sha256"] = "0" * 64
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_VAX_SHA_DRIFT")
            s = copy.deepcopy(snap); s["theorems"] = []
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_THMS_NOT_DICT")
            s = copy.deepcopy(snap); del s["theorems"]["PureInitTomo.t_000"]
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_KEYSET_DRIFT")
            s = copy.deepcopy(snap); s["theorems"]["PureInitTomo.t_000"] = "bad"
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_AX_LIST")
            s = copy.deepcopy(snap); s["theorems"]["PureInitTomo.t_000"] = ["Classical.choice"]
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_FORB_AX")
            s = copy.deepcopy(snap); s["summary"]["zero_axiom_theorems"] = 999
            self._expect_err(lambda: vs.validate_lean_axioms_snapshot(s, res), "LEAN_SNAP_SUMMARY_DRIFT")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            (ld / "VerifyAxioms.lean").unlink()
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LEAN_MISSING_FILE")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            (ld / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LEAN_BAD_TOOLCHAIN")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            (ld / "lakefile.toml").write_text('name = "x"\nweird = 1\n', encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LAKEFILE_FORBIDDEN_KEYS")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            (ld / "lake-manifest.json").write_text('{"packages": [{"name": "mathlib"}]}\n', encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "MANIFEST_NONEMPTY_PKGS")

        for extra, code in (
            ("theorem t : True := by sorry\n", "LEAN_SPEC_FORB_TOKEN"),
            ("theorem c (P : Prop) : P ∨ ¬P := Classical.em P\n", "LEAN_SPEC_FORB_TOKEN"),
            ("theorem nd : 1 = 1 := by native_decide\n", "LEAN_SPEC_FORB_TOKEN"),
        ):
            with tempfile.TemporaryDirectory() as td:
                ld = _build_temp_lean_dir(Path(td), 91)
                orig = (ld / "PureInitTomo.lean").read_text(encoding="utf-8")
                (ld / "PureInitTomo.lean").write_text(orig + "\n" + extra, encoding="utf-8")
                self._expect_err(lambda ld=ld: vs.validate_lean_package_static(ld), code)

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            (ld / "VerifyAxioms.lean").write_text("axiom bad : False\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LEAN_VAX_FORB_TOKEN")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            orig = (ld / "PureInitTomo.lean").read_text(encoding="utf-8")
            (ld / "PureInitTomo.lean").write_text("import Mathlib\n" + orig, encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LEAN_SPEC_HAS_IMPORT")

        for bad_n in (90, 92):
            with tempfile.TemporaryDirectory() as td:
                ld = _build_temp_lean_dir(Path(td), bad_n)
                self._expect_err(lambda ld=ld: vs.validate_lean_package_static(ld), "LEAN_BAD_THM_COUNT")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 90)
            orig = (ld / "PureInitTomo.lean").read_text(encoding="utf-8")
            (ld / "PureInitTomo.lean").write_text(orig + "\ntheorem t_000 : True := trivial\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LEAN_DUP_THMS")

        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 91)
            (ld / "VerifyAxioms.lean").write_text("import PureInitTomo\n#print axioms PureInitTomo.t_000\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_lean_package_static(ld), "LEAN_VAX_MISMATCH")

    def test_run_live_lean_certification_mocked_all_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = _build_temp_lean_dir(Path(td), 4)
            thms = ["t_000", "t_001", "t_002", "t_003"]
            ok_ax_out = (
                "'PureInitTomo.t_000' does not depend on any axioms\n"
                "'PureInitTomo.t_001' depends on axioms: [propext]\n"
                "'PureInitTomo.t_002' depends on axioms: [Quot.sound]\n"
                "'PureInitTomo.t_003' depends on axioms: [propext, Quot.sound]\n"
            )

            def make_runner(fail_step: str = "", ax_out: str = ok_ax_out, ver_out: str = "Lean (version 4.36.0, x86_64)\n"):
                def _run(cmd: Sequence[str], cwd: Path, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
                    s = " ".join(cmd)
                    if "--version" in s:
                        rc = 1 if fail_step == "ver" else 0
                        return subprocess.CompletedProcess(cmd, rc, ver_out, "")
                    if "build" in s:
                        rc = 1 if fail_step == "build" else 0
                        return subprocess.CompletedProcess(cmd, rc, "", "err" if rc else "")
                    if "-DwarningAsError=true" in s:
                        rc = 1 if fail_step == "warn" else 0
                        return subprocess.CompletedProcess(cmd, rc, "warn" if rc else "", "")
                    if "VerifyAxioms.lean" in s:
                        rc = 1 if fail_step == "vax" else 0
                        return subprocess.CompletedProcess(cmd, rc, ax_out, "err" if rc else "")
                    if "leanchecker" in s and "PureInitTomo" in s:
                        rc = 1 if fail_step == "lc1" else 0
                        return subprocess.CompletedProcess(cmd, rc, "", "")
                    if "leanchecker" in s and "VerifyAxioms" in s:
                        rc = 1 if fail_step == "lc2" else 0
                        return subprocess.CompletedProcess(cmd, rc, "", "")
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return _run

            dummy_tc = lku.LeanToolchain("lean", "lake", "leanchecker", "/lib", "Lean (version 4.36.0, x86_64)")
            ok, per_ax = vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner(), toolchain=dummy_tc)
            self.assertEqual(ok["zero_axiom_theorems"], 1)
            self.assertEqual(ok["propext_only_theorems"], 1)
            self.assertEqual(ok["quot_only_theorems"], 1)
            self.assertEqual(ok["propext_quot_theorems"], 1)
            self.assertEqual(ok["leanchecker_fresh_spec_rc"], 0)
            self.assertEqual(ok["leanchecker_fresh_vax_rc"], 0)
            self.assertEqual(per_ax["PureInitTomo.t_002"], ["Quot.sound"])

            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner("ver"), toolchain=dummy_tc), "LIVE_LEAN_VER_FAIL")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner(ver_out="Lean (version 4.35.0, x)\n"), toolchain=dummy_tc), "LIVE_LEAN_WRONG_VER")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner("build"), toolchain=dummy_tc), "LIVE_LAKE_BUILD_FAIL")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner("warn"), toolchain=dummy_tc), "LIVE_WARN_FAIL")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner("vax"), toolchain=dummy_tc), "LIVE_VAX_FAIL")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner(ax_out="'PureInitTomo.t_000' does not depend on any axioms\n"), toolchain=dummy_tc), "LIVE_VAX_MISSING_THMS")
            bad_ax = ok_ax_out.replace("[propext]", "[propext, Classical.choice]")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner(ax_out=bad_ax), toolchain=dummy_tc), "LIVE_FORBIDDEN_AXIOM")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner("lc1"), toolchain=dummy_tc), "LIVE_LC_FRESH_SPEC_FAIL")
            self._expect_err(lambda: vs.run_live_lean_certification(ld, thms, cmd_runner=make_runner("lc2"), toolchain=dummy_tc), "LIVE_LC_FRESH_VAX_FAIL")

    def test_compute_kill_gates_every_conjunct(self) -> None:
        tomo = {"total_probes": 180, "families_count": 18, "r5_controls_caught": 10, "r5_controls_total": 10, "batch_leanchecker_fresh_rc": 0}
        h60 = {"total_cases": 60, "constructive_rescued": 56, "nonconstructive_refused": 3, "nonconstructive_controls": 3, "leanchecker_fresh_rc": 0}
        wcs = {"rounds_01_04_scanned": 5, "rounds_01_04_choice_only": 0, "stage4_rescued": 15, "stage4_choice_only_found": 15}
        mit = {"license_spdx": "MIT", "leanchecker_fresh_rc": 0}
        lcert = {"leanchecker_fresh_spec_rc": 0, "leanchecker_fresh_vax_rc": 0, "forbidden_axioms_count": 0, "theorems_verified": 91}
        hyg = {"bare_assert_count": 0, "host_path_leaks": 0, "secret_leaks": 0, "crlf_files": 0, "banned_artifacts": 0}

        kg = vs.compute_kill_gates(tomo, h60, wcs, mit, lcert, hyg, run_live_lean=True)
        self.assertTrue(all(kg.values()))
        kg_s = vs.compute_kill_gates(tomo, h60, wcs, mit, lcert, hyg, run_live_lean=False)
        self.assertFalse(kg_s["KG4_lean_70plus_pure_init_fresh_certified"])

        for key, bad in (("total_probes", 179), ("families_count", 17), ("r5_controls_caught", 9), ("batch_leanchecker_fresh_rc", 1)):
            t2 = dict(tomo); t2[key] = bad
            self.assertFalse(vs.compute_kill_gates(t2, h60, wcs, mit, lcert, hyg, True)["KG1_tomography_150plus_live_r5_clean"])
        for key, bad in (("total_cases", 59), ("constructive_rescued", 55), ("nonconstructive_refused", 2), ("leanchecker_fresh_rc", 1)):
            h2 = dict(h60); h2[key] = bad
            self.assertFalse(vs.compute_kill_gates(tomo, h2, wcs, mit, lcert, hyg, True)["KG2_tau_rewriter_heldout60_sound"])
        for key, bad in (("rounds_01_04_scanned", 4), ("rounds_01_04_choice_only", 1), ("stage4_rescued", 14)):
            w2 = dict(wcs); w2[key] = bad
            self.assertFalse(vs.compute_kill_gates(tomo, h60, w2, mit, lcert, hyg, True)["KG3_wcspec_and_p395_mit_live_verified"])
        for key, bad in (("license_spdx", "AGPL"), ("leanchecker_fresh_rc", 1)):
            m2 = dict(mit); m2[key] = bad
            self.assertFalse(vs.compute_kill_gates(tomo, h60, wcs, m2, lcert, hyg, True)["KG3_wcspec_and_p395_mit_live_verified"])
        for key, bad in (("leanchecker_fresh_spec_rc", 1), ("leanchecker_fresh_vax_rc", 1), ("forbidden_axioms_count", 1), ("theorems_verified", 90)):
            l2 = dict(lcert); l2[key] = bad
            self.assertFalse(vs.compute_kill_gates(tomo, h60, wcs, mit, l2, hyg, True)["KG4_lean_70plus_pure_init_fresh_certified"])
        for key, bad in (("bare_assert_count", 1), ("host_path_leaks", 1), ("secret_leaks", 1), ("crlf_files", 1), ("banned_artifacts", 1)):
            hy2 = dict(hyg); hy2[key] = bad
            self.assertFalse(vs.compute_kill_gates(tomo, h60, wcs, mit, lcert, hy2, True)["KG5_hygiene_zero_bare_assert_zero_host_paths"])

    def test_validate_directory_hygiene_verdict_parity_and_cli_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sd = _build_temp_study_dir(Path(td))
            h = vs.validate_directory_hygiene(sd)
            self.assertEqual(h["bare_assert_count"], 0)
            self.assertEqual(h["secret_leaks"], 0)
            self.assertGreater(h["files_scanned"], 0)

            # Static mode MUST have KG4=False and overall_pass=False (P1-3)
            ev = vs.evaluate_study(sd, run_live_lean=False)
            self.assertFalse(ev["overall_pass"])
            self.assertFalse(ev["kill_gates"]["KG4_lean_70plus_pure_init_fresh_certified"])
            self.assertEqual(ev["verification_scope"]["in_script_mode"], "static_lean_only")
            self.assertIn("src/verify_study.py", ev["artifact_sha256"])
            self.assertIn("tests/test_pure_init_tomo.py", ev["artifact_sha256"])
            self.assertIn("STUDY_REPORT.md", ev["artifact_sha256"])
            self.assertNotIn("STAGE1_VERDICT.json", ev["artifact_sha256"])

            # CLI default return code in static mode is 1 (overall_pass=False)
            self.assertEqual(vs.main(["--study-dir", str(sd)]), 1)
            self._expect_err(lambda: vs.main(["--study-dir", str(sd), "--emit-verdict"]), "EMIT_REQUIRES_LIVE_LEAN")
            self._expect_err(lambda: vs.main(["--study-dir", str(sd), "--check"]), "VERDICT_MISSING")

            # Write valid static-mode verdict (note files_scanned increments by 1 once STAGE1_VERDICT.json exists!)
            ev_with_file = copy.deepcopy(ev)
            ev_with_file["arm_d_hygiene"]["files_scanned"] += 1
            (sd / "STAGE1_VERDICT.json").write_bytes(lku.canonical_json_bytes(ev_with_file))
            self.assertEqual(vs.main(["--study-dir", str(sd), "--check"]), 0)

            # R5 tamper test (P1-3): overall_pass=True with KG4=False MUST FAIL in static --check!
            bad_overall = copy.deepcopy(ev_with_file)
            bad_overall["overall_pass"] = True
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, bad_overall, False), "VERDICT_OVERALL_PASS_DRIFT")

            # Non-dict / missing key / static-key tamper tests (P1-3, P2-5)
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, [], False), "VERDICT_KEYSET_MISMATCH")
            d = copy.deepcopy(ev_with_file); del d["schema"]
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KEYSET_MISMATCH")
            for skey in vs._STATIC_VERDICT_KEYS:
                d = copy.deepcopy(ev_with_file)
                d[skey] = "TAMPERED"
                self._expect_err(lambda d=d: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_STATIC_MISMATCH")

            # verification_scope & kill_gates tamper tests
            d = copy.deepcopy(ev_with_file); d["verification_scope"] = {}
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_SCOPE_KEYS")
            d = copy.deepcopy(ev_with_file); d["verification_scope"]["mit_provenance_check"] = "bad"
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_SCOPE_MISMATCH")
            d = copy.deepcopy(ev_with_file); d["verification_scope"]["external_cli_gates_required"] = []
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_SCOPE_MISMATCH")
            d = copy.deepcopy(ev_with_file); d["verification_scope"]["in_script_mode"] = "bogus"
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_BAD_SCOPE_MODE")

            d = copy.deepcopy(ev_with_file); d["kill_gates"] = {}
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KG_KEYS")
            d = copy.deepcopy(ev_with_file); d["kill_gates"]["KG1_tomography_150plus_live_r5_clean"] = 1
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KG_BOOL")
            d = copy.deepcopy(ev_with_file); d["kill_gates"]["KG1_tomography_150plus_live_r5_clean"] = False
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KG_STATIC_MISMATCH")

            # Static mode trying to smuggle live arm_c_lean_live values (P1-8)
            d = copy.deepcopy(ev_with_file); d["arm_c_lean_live"] = {}
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_LIVE_KEYS")
            d = copy.deepcopy(ev_with_file); d["arm_c_lean_live"]["verify_axioms_rc"] = 0
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_STATIC_LIVE_MISMATCH")
            d = copy.deepcopy(ev_with_file); d["kill_gates"]["KG4_lean_70plus_pure_init_fresh_certified"] = True
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KG4_DRIFT")
            d = copy.deepcopy(ev_with_file); d["overall_pass"] = 0
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_OVERALL_BOOL")

            # Live-mode on-disk verdict validated under static --check (P1-3, P1-8)
            live_v = _make_live_verdict_from_static(ev_with_file)
            (sd / "STAGE1_VERDICT.json").write_bytes(lku.canonical_json_bytes(live_v))
            self.assertEqual(vs.main(["--study-dir", str(sd), "--check"]), 0)

            d = copy.deepcopy(live_v); d["arm_c_lean_live"]["axiom_verification_mode"] = "static_only_no_live_lean"
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_LIVE_MODE_BAD")
            d = copy.deepcopy(live_v); d["arm_c_lean_live"]["lean_version"] = "Lean (version 4.35.0)"
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_LIVE_VER_BAD")
            d = copy.deepcopy(live_v); d["arm_c_lean_live"]["lake_build_rc"] = False
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_LIVE_RC_TYPE")
            d = copy.deepcopy(live_v); d["arm_c_lean_live"]["zero_axiom_theorems"] = 999
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_LIVE_SNAP_MISMATCH")
            for rc_key in vs._LIVE_RC_KEYS:
                d = copy.deepcopy(live_v); d["arm_c_lean_live"][rc_key] = 1
                self._expect_err(lambda d=d: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KG4_DRIFT")
            d = copy.deepcopy(live_v); d["kill_gates"]["KG4_lean_70plus_pure_init_fresh_certified"] = False
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_KG4_DRIFT")
            d = copy.deepcopy(live_v); d["arm_c_lean_live"]["lake_build_rc"] = 1
            d["kill_gates"]["KG4_lean_70plus_pure_init_fresh_certified"] = False
            self._expect_err(lambda: vs.validate_on_disk_verdict(ev_with_file, d, False), "VERDICT_OVERALL_PASS_DRIFT")

            # Mocked live run_live_lean_certification through evaluate_study + --emit-verdict + --live-lean --check
            snap_data = lku.load_json_strict(sd / "data" / "lean_formalization_axioms.json")
            live_cert_mock = copy.deepcopy(live_v["arm_c_lean_live"])
            with mock.patch.object(vs, "run_live_lean_certification", return_value=(live_cert_mock, snap_data["theorems"])):
                ev_live = vs.evaluate_study(sd, run_live_lean=True)
                self.assertTrue(ev_live["overall_pass"])
                # Drift between live #print axioms and snapshot fails closed
                bad_per = copy.deepcopy(snap_data["theorems"])
                bad_per["PureInitTomo.t_000"] = []
                with mock.patch.object(vs, "run_live_lean_certification", return_value=(live_cert_mock, bad_per)):
                    self._expect_err(lambda: vs.evaluate_study(sd, run_live_lean=True), "LIVE_VS_SNAPSHOT_AXIOM_DRIFT")

                # Remove verdict to test fresh emit branch (files_scanned + 1)
                (sd / "STAGE1_VERDICT.json").unlink()
                self.assertEqual(vs.main(["--study-dir", str(sd), "--live-lean", "--emit-verdict"]), 0)
                self.assertEqual(vs.main(["--study-dir", str(sd), "--live-lean", "--check"]), 0)
                self.assertEqual(vs.main(["--study-dir", str(sd), "--live-lean"]), 0)

                # Tampered live verdict fails --live-lean --check
                bad_on_disk = lku.load_json_strict(sd / "STAGE1_VERDICT.json")
                bad_on_disk["overall_pass"] = False
                (sd / "STAGE1_VERDICT.json").write_bytes(lku.canonical_json_bytes(bad_on_disk))
                self._expect_err(lambda: vs.main(["--study-dir", str(sd), "--live-lean", "--check"]), "VERDICT_PARITY_MISMATCH")

            # Live emit & check refusal when overall_pass is False
            fail_live = copy.deepcopy(live_v); fail_live["overall_pass"] = False
            with mock.patch.object(vs, "run_live_lean_certification", return_value=(live_cert_mock, snap_data["theorems"])):
                with mock.patch.object(vs, "evaluate_study", return_value=fail_live):
                    self._expect_err(lambda: vs.main(["--study-dir", str(sd), "--live-lean", "--emit-verdict"]), "VERDICT_NOT_PASS")
                    (sd / "STAGE1_VERDICT.json").write_bytes(lku.canonical_json_bytes(fail_live))
                    self._expect_err(lambda: vs.main(["--study-dir", str(sd), "--live-lean", "--check"]), "VERDICT_NOT_PASS")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "__pycache__").mkdir()
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_BANNED_DIR")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "a.txt").write_text("x\n", encoding="utf-8"); (p / "link.txt").symlink_to(p / "a.txt")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_SYMLINK")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "bad.pyc").write_bytes(b"abc")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_BANNED_EXT")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "bin.dat").write_bytes(b"\x7fELF\x02")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_ELF_BINARY")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "cr.txt").write_bytes(b"hello\r\n")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_CRLF")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "leak.txt").write_text("path=" + "/ho" + "me/alice\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_HOST_PATH")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "sec.txt").write_text("tok=" + "gh" + "p_" + ("A" * 24) + "\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_SECRET_LEAK")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td); (p / "bad.py").write_text("assert True\n", encoding="utf-8")
            self._expect_err(lambda: vs.validate_directory_hygiene(p), "HYGIENE_BARE_ASSERT")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    unittest.main(verbosity=2)
