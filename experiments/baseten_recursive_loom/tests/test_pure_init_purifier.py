#!/usr/bin/env python3
"""Deterministic unit & mutation-hardened test suite for `src/pure_init_purifier.py`.

Zero bare `assert` statements, zero external dependencies, bit-identical across
`-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

STUDY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_ROOT / "src"
if (Path.cwd() / "pure_init_purifier.py").is_file():
    sys.path.insert(0, str(Path.cwd()))
if (Path.cwd() / "src" / "pure_init_purifier.py").is_file():
    sys.path.insert(0, str(Path.cwd() / "src"))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import loom_gate as lg
import pure_init_purifier as pip


class TestPureInitPurifier(unittest.TestCase):
    def test_parse_print_axioms_fail_closed_r5(self) -> None:
        # Explicit zero-axiom line is the ONLY case returning []
        self.assertEqual(
            pip.parse_print_axioms("'thm_ok' does not depend on any axioms\n", "thm_ok"),
            [],
        )
        # Explicit axiom list
        self.assertEqual(
            pip.parse_print_axioms("'thm_ok' depends on axioms: [propext, Quot.sound]\n", "thm_ok"),
            ["propext", "Quot.sound"],
        )
        # R5 fail-closed cases: empty stdout, missing line, wrong theorem name, wrapped line, empty []
        for bad_stdout in (
            "",
            "warning: unused variable",
            "'other_thm' does not depend on any axioms\n",
            "'thm_ok' depends on axioms: []\n",
            "'thm_ok' depends on axioms: [ , ]\n",
            "'thm_ok' depends on\n axioms: [propext]\n",
        ):
            parsed = pip.parse_print_axioms(bad_stdout, "thm_ok")
            self.assertEqual(parsed, [lg.AXIOMS_UNPARSED_SENTINEL])
            v = lg.evaluate_oracle_lock_verdict(
                lean_rc=0,
                leanchecker_rc=0,
                axioms=parsed,
                statement_preserved=True,
                proof_body="by rfl",
            )
            self.assertFalse(v.passed)
            self.assertEqual(v.status, "AXIOM_PARSE_FAILED")
            self.assertIn("AXIOM_GATE_AXIOM_PARSE_FAILED", v.refusal_codes)

        with self.assertRaises(lg.LoomGateError) as cm_s:
            pip.parse_print_axioms(123, "thm_ok")  # type: ignore[arg-type]
        self.assertEqual(cm_s.exception.code, "INVALID_STDOUT_TYPE")
        with self.assertRaises(lg.LoomGateError) as cm_t:
            pip.parse_print_axioms("", "   ")
        self.assertEqual(cm_t.exception.code, "INVALID_THEOREM_NAME")

    def test_verify_statement_preserved_p2_3(self) -> None:
        sig = "theorem foo (n : Nat) : n + 0 = n"
        self.assertTrue(pip.verify_statement_preserved(sig, f"{sig} := by omega"))
        self.assertTrue(pip.verify_statement_preserved(sig, f"{sig} :=\n  by omega"))
        # Signature containing `:=` default binder value
        sig_def = "theorem bar (k : Nat := 1) : k = k"
        self.assertTrue(pip.verify_statement_preserved(sig_def, f"{sig_def} := by rfl"))
        self.assertFalse(pip.verify_statement_preserved(sig_def, "theorem bar (k : Nat := 2) : k = k := by rfl"))
        # Type, empty, missing `:=`, mutated prefix, and glued token rejections
        self.assertFalse(pip.verify_statement_preserved(123, "theorem a : True := trivial"))  # type: ignore[arg-type]
        self.assertFalse(pip.verify_statement_preserved(sig, 123))  # type: ignore[arg-type]
        self.assertFalse(pip.verify_statement_preserved("", " := trivial"))
        self.assertFalse(pip.verify_statement_preserved(sig, sig))
        self.assertFalse(pip.verify_statement_preserved(sig, "theorem foo (n : Nat) : n = n := by rfl"))
        self.assertFalse(pip.verify_statement_preserved(sig, f"{sig} :=rfl"))

    def test_discover_lean_bins_missing_errors(self) -> None:
        with mock.patch("pure_init_purifier.shutil.which", return_value=None), mock.patch.object(
            Path, "is_file", return_value=False
        ):
            with self.assertRaises(FileNotFoundError) as cm_l:
                pip.discover_lean_bins()
            self.assertIn("lean binary not found", str(cm_l.exception))

        def _which_lean_only(name: str) -> str | None:
            return "/fake/bin/lean" if name == "lean" else None

        with mock.patch("pure_init_purifier.shutil.which", side_effect=_which_lean_only), mock.patch.object(
            Path, "is_file", return_value=False
        ):
            with self.assertRaises(FileNotFoundError) as cm_lc:
                pip.discover_lean_bins()
            self.assertIn("leanchecker binary not found", str(cm_lc.exception))

    def test_verify_and_bundle_fail_closed_mocked(self) -> None:
        # Empty bundle MUST fail closed (non-vacuous)
        empty_res = pip.certify_bundle_leanchecker_fresh([], lean_bin="/bin/true", leanchecker_bin="/bin/true")
        self.assertFalse(empty_res["all_pure_init"])
        self.assertEqual(empty_res["lean_rc"], 1)

        entry = {
            "prelude": "",
            "signature": "theorem t_ok : 1 = 1",
            "theorem_name": "t_ok",
            "proof_body": "by rfl",
        }

        # Compile error in bundle MUST return early without invoking leanchecker
        p_fail = subprocess.CompletedProcess(args=["lean"], returncode=1, stdout="", stderr="err")
        with mock.patch("pure_init_purifier.subprocess.run", side_effect=[p_fail]) as m_run:
            b_fail = pip.certify_bundle_leanchecker_fresh([entry], lean_bin="/bin/lean", leanchecker_bin="/bin/lc")
            self.assertFalse(b_fail["all_pure_init"])
            self.assertEqual(b_fail["lean_rc"], 1)
            self.assertEqual(m_run.call_count, 1)

        # Boundary: p1.returncode == 0 with empty stdout MUST fail closed via AXIOMS_UNPARSED_SENTINEL!
        p_empty = subprocess.CompletedProcess(args=["lean"], returncode=0, stdout="", stderr="")
        p_lc_ok = subprocess.CompletedProcess(args=["lc"], returncode=0, stdout="", stderr="")
        with mock.patch("pure_init_purifier.subprocess.run", side_effect=[p_empty, p_lc_ok]):
            b_unp = pip.certify_bundle_leanchecker_fresh([entry], lean_bin="/bin/lean", leanchecker_bin="/bin/lc")
            self.assertFalse(b_unp["all_pure_init"])
            self.assertEqual(b_unp["bad_axioms_count"], 1)

        # Clean explicit zero-axiom bundle passes
        p_ok = subprocess.CompletedProcess(
            args=["lean"], returncode=0, stdout="'t_ok' does not depend on any axioms\n", stderr=""
        )
        with mock.patch("pure_init_purifier.subprocess.run", side_effect=[p_ok, p_lc_ok]):
            b_ok = pip.certify_bundle_leanchecker_fresh([entry], lean_bin="/bin/lean", leanchecker_bin="/bin/lc")
            self.assertTrue(b_ok["all_pure_init"])
            self.assertEqual(b_ok["bad_axioms_count"], 0)

        # verify_lean_proof_hardened: empty stdout on lean_rc=0 fails closed
        with mock.patch("pure_init_purifier.subprocess.run", return_value=p_empty):
            r_unp = pip.verify_lean_proof_hardened(
                prelude="",
                signature="theorem t_ok : 1 = 1",
                theorem_name="t_ok",
                proof_body="by rfl",
                lean_bin="/bin/lean",
                leanchecker_bin="/bin/lc",
                run_leanchecker=False,
            )
            self.assertFalse(r_unp.passed)
            self.assertEqual(r_unp.status, "AXIOM_PARSE_FAILED")

    def test_generate_candidates_and_purify_paths(self) -> None:
        c1 = pip.generate_choice_elimination_candidates(
            "theorem v (u : V4) : True",
            "by constructor <;> omega",
        )
        r1 = [r for r, _ in c1]
        self.assertIn("T1a_ctor_to_exact_pair_omega", r1)
        self.assertIn("T1e_v4_cases_exact_quad", r1)
        c1_t5 = pip.generate_choice_elimination_candidates("theorem p : True", "by omega")
        self.assertIn("T5a_direct_pair_omega", [r for r, _ in c1_t5])
        self.assertIn("T5a_direct_pair_omega", pip.BENCHMARK_COUPLED_TEMPLATE_RULES)

        c2 = pip.generate_choice_elimination_candidates(
            "theorem v (v : Vec2) (x : Int) : 0 ≤ (x - 3) * (x - 3)",
            "by by_cases h : x >= 3",
        )
        r2 = [r for r, _ in c2]
        self.assertIn("T2c_int_le_total_sq", r2)
        self.assertIn("T5c_vec2_cases_exact_pair", r2)

        c3 = pip.generate_choice_elimination_candidates("theorem t : 1 = 1", "by native_decide")
        self.assertIn("T3a_native_to_decide", [r for r, _ in c3])
        c4 = pip.generate_choice_elimination_candidates("theorem t : 1 = 1", "by grind")
        self.assertIn("T3c_grind_to_omega", [r for r, _ in c4])
        c5 = pip.generate_choice_elimination_candidates("theorem t : 1 = 1", "by exact Classical.em")
        self.assertIn("T4a_drop_classical_omega", [r for r, _ in c5])

        sig = "theorem thm_p (a b : Int) : a = a ∧ b = b"
        clean_res = pip.LeanCheckResult(
            theorem_name="thm_p",
            lean_rc=0,
            leanchecker_rc=0,
            axioms=[],
            status="CLEAN_ZERO_AXIOMS",
            passed=True,
            tau_rank=0,
            tau_score_x100=300,
            refusal_codes=[],
            diagnostic="",
            decl_sha256="a" * 64,
        )
        # Already clean path
        r_clean = pip.purify_choice_leaking_proof(
            prelude="", signature=sig, theorem_name="thm_p", raw_proof="by exact ⟨rfl, rfl⟩", raw_check=clean_res
        )
        self.assertFalse(r_clean["rescued"])
        self.assertTrue(r_clean["already_clean"])
        self.assertEqual(r_clean["winning_rule_id"], "T0_ALREADY_CLEAN")

        # Non-rescuable paths: compile error and sorry leak
        err_res = pip.LeanCheckResult(
            theorem_name="thm_p",
            lean_rc=1,
            leanchecker_rc=1,
            axioms=[lg.AXIOMS_UNPARSED_SENTINEL],
            status="COMPILE_ERROR",
            passed=False,
            tau_rank=7,
            tau_score_x100=-1000,
            refusal_codes=["LEAN_COMPILE_FAILED"],
            diagnostic="err",
            decl_sha256="b" * 64,
        )
        r_err = pip.purify_choice_leaking_proof(
            prelude="", signature=sig, theorem_name="thm_p", raw_proof="by bad", raw_check=err_res
        )
        self.assertEqual(r_err["winning_rule_id"], "T0_NON_RESCUABLE")

        sorry_res = pip.LeanCheckResult(
            theorem_name="thm_p",
            lean_rc=0,
            leanchecker_rc=0,
            axioms=["sorryAx"],
            status="LEAK_SORRY",
            passed=False,
            tau_rank=6,
            tau_score_x100=-900,
            refusal_codes=["AXIOM_GATE_LEAK_SORRY"],
            diagnostic="",
            decl_sha256="c" * 64,
        )
        r_sorry = pip.purify_choice_leaking_proof(
            prelude="", signature=sig, theorem_name="thm_p", raw_proof="by sorry", raw_check=sorry_res
        )
        self.assertEqual(r_sorry["winning_rule_id"], "T0_NON_RESCUABLE")

        # Rescued choice leak path
        choice_res = pip.LeanCheckResult(
            theorem_name="thm_p",
            lean_rc=0,
            leanchecker_rc=0,
            axioms=["propext", "Classical.choice", "Quot.sound"],
            status="LEAK_CLASSICAL_CHOICE",
            passed=False,
            tau_rank=3,
            tau_score_x100=-500,
            refusal_codes=["AXIOM_GATE_LEAK_CLASSICAL_CHOICE"],
            diagnostic="",
            decl_sha256="d" * 64,
        )
        with mock.patch("pure_init_purifier.verify_lean_proof_hardened", return_value=clean_res):
            r_resc = pip.purify_choice_leaking_proof(
                prelude="",
                signature=sig,
                theorem_name="thm_p",
                raw_proof="by constructor <;> omega",
                raw_check=choice_res,
            )
            self.assertTrue(r_resc["rescued"])
            self.assertEqual(r_resc["rule_scope"], "syntax_local_rewrite")
            self.assertIsNotNone(r_resc["delta_cert"])

        # Unrescued path when all candidates fail
        with mock.patch("pure_init_purifier.verify_lean_proof_hardened", return_value=err_res):
            r_unr = pip.purify_choice_leaking_proof(
                prelude="",
                signature=sig,
                theorem_name="thm_p",
                raw_proof="by constructor <;> omega",
                raw_check=choice_res,
            )
            self.assertFalse(r_unr["rescued"])
            self.assertEqual(r_unr["winning_rule_id"], "UNRESCUED")


def run_deterministic_summary() -> dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPureInitPurifier)
    result = unittest.TestResult()
    suite.run(result)
    payload = {
        "schema": "pure_init_purifier_test_summary.v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    payload["summary_sha256"] = digest
    return payload


if __name__ == "__main__":
    if "--json" in sys.argv:
        summary = run_deterministic_summary()
        print(json.dumps(summary, sort_keys=True, indent=2))
        sys.exit(0 if summary["ok"] else 1)
    unittest.main(verbosity=1)
