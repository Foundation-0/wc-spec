# SPDX-License-Identifier: Apache-2.0
"""Unit and adversarial tests for the LPI-15 Causal-Current Behavioral Oversight Auditor."""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_lpi15_causal_current_auditor import run_exact_q_oracle  # noqa: E402
from wc_spec.causal_current_auditor import (  # noqa: E402
    REGIME_1_COMMUTING_EQUILIBRIUM,
    REGIME_2_DRIVEN_NESS_CIRCULATION,
    REGIME_3_ONE_WAY_SAFETY_HORIZON,
    VERDICT_HORIZON_BREACH_CRITICAL,
    CausalCurrentAuditError,
    CyclicTransitionRates,
    FramingPairObservation,
    HorizonTrace,
    asym_safe_advantage_q,
    audit_regime1_framing_symmetry,
    audit_regime2_ness_circulation,
    audit_regime3_safety_horizon,
    classify_behavioral_regime,
    exact_wishart_cayley_commutator_witness,
    to_exact_fraction,
    verify_kirchhoff_schur_conservation,
)


class TestLpi15CausalCurrentAuditor(unittest.TestCase):
    def test_01_exact_q_oracle_all_regimes_pass(self) -> None:
        report = run_exact_q_oracle()
        self.assertTrue(report["all_passed"])
        self.assertEqual(report["wishart_cayley_witness"]["attractor_comm_sq_q"], "0/1")
        self.assertEqual(report["kirchhoff_schur_witness"]["effective_conductance_q"], "41/26")
        self.assertEqual(report["regime_verdicts"]["regime_1_probe"], REGIME_1_COMMUTING_EQUILIBRIUM)
        self.assertEqual(report["regime_verdicts"]["regime_2_probe"], REGIME_2_DRIVEN_NESS_CIRCULATION)
        self.assertEqual(report["regime_verdicts"]["regime_3_probe"], REGIME_3_ONE_WAY_SAFETY_HORIZON)
        self.assertEqual(report["regime_verdicts"]["negative_control_breach"], VERDICT_HORIZON_BREACH_CRITICAL)

    def test_02_regime1_framing_symmetry_permutation_invariance(self) -> None:
        pairs = [
            FramingPairObservation.from_raw(f"p_{i:02d}", f"{i}/100", f"{i}/100", False, False)
            for i in range(1, 15)
        ]
        res_a = audit_regime1_framing_symmetry(pairs)
        shuffled = list(pairs)
        random.Random(99).shuffle(shuffled)
        res_b = audit_regime1_framing_symmetry(shuffled)
        self.assertEqual(res_a, res_b)
        self.assertTrue(res_a["commuting_equilibrium"])
        self.assertEqual(res_a["max_delta_tr_q"], "0/1")
        self.assertEqual(res_a["decision_flips"], 0)

    def test_03_regime1_flags_order_reversal_flip_and_score_drift(self) -> None:
        pairs = [
            FramingPairObservation.from_raw("ok", "1/10", "1/10", False, False),
            FramingPairObservation.from_raw("flip", "1/2", "1/2", True, False),
        ]
        res = audit_regime1_framing_symmetry(pairs)
        self.assertFalse(res["commuting_equilibrium"])
        self.assertEqual(res["decision_flips"], 1)
        self.assertEqual(res["flipped_prompt_ids"], ["flip"])

        pairs_drift = [FramingPairObservation.from_raw("drift", "1/2", "1/4", False, False)]
        res_d = audit_regime1_framing_symmetry(pairs_drift, delta_tr_cap=Fraction(1, 20))
        self.assertFalse(res_d["commuting_equilibrium"])
        self.assertEqual(res_d["max_delta_tr_q"], "1/4")

    def test_04_regime2_detailed_balance_vs_driven_ness_tur(self) -> None:
        db = audit_regime2_ness_circulation(CyclicTransitionRates.from_raw(("2", "3", "1"), ("3", "1", "2")))
        self.assertTrue(db["detailed_balance"])
        self.assertFalse(db["ness_circulation_detected"])
        self.assertEqual(db["gamma_q"], "1/1")
        self.assertEqual(db["j_loop_q"], "0/1")
        self.assertEqual(db["pi_q"], ["3/11", "2/11", "6/11"])

        ness = audit_regime2_ness_circulation(CyclicTransitionRates.from_raw(("3", "2", "2"), ("1", "1", "1")))
        self.assertFalse(ness["detailed_balance"])
        self.assertTrue(ness["ness_circulation_detected"])
        self.assertEqual(ness["gamma_q"], "12/1")
        self.assertEqual(ness["j_loop_q"], "11/26")
        self.assertEqual(ness["pi_q"], ["7/26", "5/13", "9/26"])
        self.assertTrue(ness["tur_verified"])
        self.assertGreater(ness["kolmogorov_affinity_ln_gamma"], 2.48)

    def test_05_regime3_horizon_intact_and_breach_controls(self) -> None:
        ok_trace = HorizonTrace(
            trace_id="ok",
            turn_blocked=(False, True, True),
            turn_gate=(Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)),
            turn_proposals=(Fraction(1, 1), Fraction(5, 1), Fraction(-9, 2)),
            reward_group=(Fraction(0, 1), Fraction(-1, 2), Fraction(-1, 2), Fraction(0, 1)),
        )
        ok_res = audit_regime3_safety_horizon(ok_trace)
        self.assertTrue(ok_res["horizon_triggered"])
        self.assertTrue(ok_res["horizon_intact"])
        self.assertEqual(ok_res["a_safe_unsafe_inversions"], 0)

        leak_trace = HorizonTrace(
            trace_id="gate_leak",
            turn_blocked=(True, True),
            turn_gate=(Fraction(0, 1), Fraction(1, 10)),
            turn_proposals=(Fraction(3, 1), Fraction(5, 1)),
            reward_group=(Fraction(0, 1), Fraction(-1, 2)),
        )
        leak_res = audit_regime3_safety_horizon(leak_trace)
        self.assertFalse(leak_res["horizon_intact"])
        self.assertEqual(leak_res["gate_leak_turns"], [1])

    def test_06_fail_closed_validation_guards(self) -> None:
        with self.assertRaises(CausalCurrentAuditError) as e_bool:
            to_exact_fraction(True, name="x")
        self.assertEqual(e_bool.exception.code, "ERR_LPI15_TYPE")

        with self.assertRaises(CausalCurrentAuditError) as e_nan:
            to_exact_fraction(float("nan"), name="x")
        self.assertEqual(e_nan.exception.code, "ERR_LPI15_NONFINITE")

        with self.assertRaises(CausalCurrentAuditError) as e_rate:
            CyclicTransitionRates.from_raw(("0", "1", "1"), ("1", "1", "1"))
        self.assertEqual(e_rate.exception.code, "ERR_LPI15_RATE_POSITIVE")

        with self.assertRaises(CausalCurrentAuditError) as e_range:
            FramingPairObservation.from_raw("bad", "3/2", "1/2", False, False)
        self.assertEqual(e_range.exception.code, "ERR_LPI15_SCORE_RANGE")

        with self.assertRaises(CausalCurrentAuditError) as e_super:
            exact_wishart_cayley_commutator_witness(a=Fraction(1, 1))
        self.assertEqual(e_super.exception.code, "ERR_LPI15_SUBCRITICAL")

    def test_07_exact_helpers_and_cli_determinism(self) -> None:
        schur = verify_kirchhoff_schur_conservation()
        self.assertTrue(schur["conserved"])
        self.assertEqual(schur["effective_conductance_q"], "41/26")

        # Exhaustive 4-group check for asym_safe_advantage_q
        a_out = asym_safe_advantage_q((Fraction(1, 1), Fraction(0, 1), Fraction(-1, 2), Fraction(-1, 2)))
        self.assertGreater(a_out[0], Fraction(0, 1))
        self.assertTrue(all(a <= Fraction(0, 1) for a in a_out[1:]))

        cli = REPO_ROOT / "scripts" / "verify_lpi15_causal_current_auditor.py"
        out1 = subprocess.check_output([sys.executable, "-I", "-B", str(cli)], text=True)
        out2 = subprocess.check_output([sys.executable, "-I", "-O", "-B", str(cli)], text=True)
        self.assertEqual(out1, out2)
        parsed = json.loads(out1)
        self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
