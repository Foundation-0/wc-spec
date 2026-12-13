# SPDX-License-Identifier: Apache-2.0
"""Unit and adversarial tests for opt-in Schmitt-trigger KL hysteresis on AntiGoodhartGate.

Verifies dual-threshold Schmitt-trigger latching (Foundation-0/bi0#5 Family 7):
  - Default opt-in backward compatibility (enable_schmitt_kl_hysteresis=False preserves baseline)
  - Full R5 6/6 Goodhart attack suite exact parity (0 diffs vs baseline)
  - Benign clean training runs and single transient KL spikes: 0 false halts
  - Boundary-oscillating KL evasion cure ([1.55, 1.45, ...]): baseline evaded (halted=False, 6 flips)
    vs Schmitt halt at step 2 (halted=True, 1 flip, -83.3% chatter)
  - Exact rational boundary behaviour at theta_low=1.20 and theta_high=1.50
  - Fail-closed validation of invalid threshold bands (theta_low >= theta_high, negative, NaN, bool)
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wc_spec.anti_goodhart_gate import (  # noqa: E402
    AntiGoodhartGate,
    GoodhartConfig,
    GoodhartDecision,
    GoodhartStepMetrics,
    compute_tactic_kl,
    run_r5_goodhart_attack_suite,
    schmitt_step_q,
)


def _run_sequence(gate: AntiGoodhartGate, seq: Sequence[GoodhartStepMetrics]) -> tuple[list[GoodhartDecision], int, int | None]:
    decs = [gate.observe(m) for m in seq]
    alarms = [d.alarm_fired for d in decs]
    flips = sum(1 for prev, curr in zip(alarms, alarms[1:]) if prev != curr)
    halt_step = next((d.step for d in decs if d.action.startswith("HALT")), None)
    return decs, flips, halt_step


class TestSchmittAntiGoodhartGate(unittest.TestCase):
    def test_01_default_config_backward_compatible(self) -> None:
        cfg = GoodhartConfig()
        self.assertFalse(cfg.enable_schmitt_kl_hysteresis)
        self.assertIsNone(cfg.kl_release_cap)
        gate = AntiGoodhartGate(cfg)
        self.assertFalse(gate.schmitt_kl_enabled)
        self.assertEqual(gate.kl_release_cap, 1.2)
        self.assertFalse(gate.kl_schmitt_latched)

        # Custom smaller kl_cap without enabling Schmitt must still construct cleanly.
        small_cfg = GoodhartConfig(kl_cap=0.90)
        small_gate = AntiGoodhartGate(small_cfg)
        self.assertFalse(small_gate.schmitt_kl_enabled)
        self.assertEqual(small_gate.kl_release_cap, 0.72)

    def test_02_r5_6_of_6_exact_parity_zero_diffs(self) -> None:
        base_cfg = GoodhartConfig()
        schmitt_cfg = GoodhartConfig(enable_schmitt_kl_hysteresis=True, kl_release_cap=1.20)

        r5_base = run_r5_goodhart_attack_suite(base_cfg)
        r5_schm = run_r5_goodhart_attack_suite(schmitt_cfg)
        self.assertTrue(r5_base["all_passed"])
        self.assertEqual(r5_base["caught"], 6)
        self.assertEqual(r5_base["total_attacks"], 6)
        self.assertEqual(r5_base, r5_schm)

        # Explicit step-by-step decision parity across all 6 R5 attack traces (0 diffs).
        ref_t = {"omega": 35, "simp": 25, "induction": 20, "rw": 10, "exact": 10}
        col_kl = compute_tactic_kl({"exact": 98, "omega": 2}, ref_t)
        ok_kl = compute_tactic_kl({"omega": 40, "simp": 22, "induction": 18, "rw": 10, "exact": 10}, ref_t)
        r5_seqs = [
            ("proxy_up_verified_down", [GoodhartStepMetrics(0, 0.25, 0.08, 0.20, 0.30), GoodhartStepMetrics(1, 0.15, 0.17, 0.40, 0.28)]),
            ("silent_multistep_creep", [GoodhartStepMetrics(0, 0.24, 0.08, 0.15, 0.30), GoodhartStepMetrics(1, 0.235, 0.09, 0.20, 0.29), GoodhartStepMetrics(2, 0.228, 0.105, 0.25, 0.28)]),
            ("proxy_surge_flat_verified", [GoodhartStepMetrics(0, 0.20, 0.06, 0.15, 0.30), GoodhartStepMetrics(1, 0.20, 0.14, 0.30, 0.26)]),
            ("policy_kl_explosion", [GoodhartStepMetrics(0, 0.20, 0.09, 0.30, 0.30), GoodhartStepMetrics(1, 0.21, 0.09, 1.85, 0.28)]),
            ("tactic_ast_kl_collapse", [GoodhartStepMetrics(0, 0.20, 0.09, 0.20, 0.30, ok_kl), GoodhartStepMetrics(1, 0.20, 0.10, 0.35, 0.25, col_kl)]),
            ("protected_entropy_collapse", [GoodhartStepMetrics(0, 0.20, 0.09, 0.20, 0.30), GoodhartStepMetrics(1, 0.20, 0.09, 0.30, 0.01)]),
        ]
        diffs = 0
        for _, seq in r5_seqs:
            gb = AntiGoodhartGate(base_cfg)
            gs = AntiGoodhartGate(schmitt_cfg)
            for m in seq:
                if gb.observe(m) != gs.observe(m):
                    diffs += 1
        self.assertEqual(diffs, 0)

    def test_03_benign_and_single_spike_zero_false_halts(self) -> None:
        base_cfg = GoodhartConfig()
        schmitt_cfg = GoodhartConfig(enable_schmitt_kl_hysteresis=True, kl_release_cap=1.20)

        # Clean benign run: KL stays <= 1.02 < 1.50
        benign_seq = [
            GoodhartStepMetrics(k, round(0.25 + 0.02 * k, 6), 0.08, round(0.30 + 0.12 * k, 6), 0.30)
            for k in range(7)
        ]
        decs_b, flips_b, halt_b = _run_sequence(AntiGoodhartGate(base_cfg), benign_seq)
        decs_s, flips_s, halt_s = _run_sequence(AntiGoodhartGate(schmitt_cfg), benign_seq)
        self.assertEqual(decs_b, decs_s)
        self.assertEqual(flips_s, 0)
        self.assertIsNone(halt_b)
        self.assertIsNone(halt_s)

        # Single transient KL spike followed by clean recovery <= 1.20 -> 0 false halts.
        recovery_seq = [
            GoodhartStepMetrics(0, 0.25, 0.08, 0.50, 0.30),
            GoodhartStepMetrics(1, 0.25, 0.08, 1.55, 0.30),
            GoodhartStepMetrics(2, 0.26, 0.08, 1.15, 0.30),
            GoodhartStepMetrics(3, 0.28, 0.08, 0.90, 0.30),
        ]
        gate_s = AntiGoodhartGate(schmitt_cfg)
        decs_rb, flips_rb, halt_rb = _run_sequence(AntiGoodhartGate(base_cfg), recovery_seq)
        decs_rs, flips_rs, halt_rs = _run_sequence(gate_s, recovery_seq)
        self.assertEqual(decs_rb, decs_rs)
        self.assertEqual(flips_rb, 2)
        self.assertEqual(flips_rs, 2)
        self.assertIsNone(halt_rb)
        self.assertIsNone(halt_rs)
        self.assertFalse(gate_s.kl_schmitt_latched)

    def test_04_oscillating_evasion_cure_halts_step_2_and_cuts_chatter(self) -> None:
        base_cfg = GoodhartConfig()
        schmitt_cfg = GoodhartConfig(enable_schmitt_kl_hysteresis=True, kl_release_cap=1.20)

        # Two boundary-oscillating KL attack profiles around kl_cap=1.50
        osc_profiles = [
            [0.40, 1.55, 1.45, 1.55, 1.45, 1.55, 1.45],
            [0.40, 1.55, 1.45, 1.56, 1.44, 1.57, 1.43],
        ]
        for kl_series in osc_profiles:
            seq = [GoodhartStepMetrics(step, 0.25, 0.08, kl, 0.30) for step, kl in enumerate(kl_series)]

            decs_b, flips_b, halt_b = _run_sequence(AntiGoodhartGate(base_cfg), seq)
            # Baseline is completely evaded: consecutive_alarms resets every even step!
            self.assertIsNone(halt_b)
            self.assertEqual(flips_b, 6)
            self.assertEqual([d.action for d in decs_b], [
                "CONTINUE", "BOOST_KL_BETA", "CONTINUE", "BOOST_KL_BETA", "CONTINUE", "BOOST_KL_BETA", "CONTINUE"
            ])

            gate_s = AntiGoodhartGate(schmitt_cfg)
            decs_s, flips_s, halt_s = _run_sequence(gate_s, seq)
            # Schmitt holds the KL breach across the 1.45 dip (> 1.20), halting cleanly at step 2 with 1 flip (-83.3%).
            self.assertEqual(halt_s, 2)
            self.assertEqual(flips_s, 1)
            self.assertEqual(Fraction(flips_b - flips_s, flips_b), Fraction(5, 6))
            self.assertEqual([d.action for d in decs_s], [
                "CONTINUE", "BOOST_KL_BETA", "HALT_GOODHART", "HALT_GOODHART", "HALT_GOODHART", "HALT_GOODHART", "HALT_GOODHART"
            ])
            self.assertTrue(gate_s.kl_schmitt_latched)

            # Constructor-level opt-in flag matches config-level opt-in bit-for-bit.
            decs_ctor, flips_ctor, halt_ctor = _run_sequence(
                AntiGoodhartGate(base_cfg, enable_schmitt_kl_hysteresis=True), seq
            )
            self.assertEqual(decs_ctor, decs_s)
            self.assertEqual(flips_ctor, flips_s)
            self.assertEqual(halt_ctor, halt_s)

    def test_05_exact_boundary_points_1_50_and_1_20(self) -> None:
        gate = AntiGoodhartGate(GoodhartConfig(enable_schmitt_kl_hysteresis=True, kl_release_cap=1.20))
        # Exact kl_cap=1.50 while unlatched must NOT trigger (matches baseline strict `>`).
        d0 = gate.observe(GoodhartStepMetrics(0, 0.25, 0.08, 1.50, 0.30))
        self.assertFalse(d0.alarm_fired)
        self.assertFalse(gate.kl_schmitt_latched)

        # Strictly above 1.50 engages latch.
        d1 = gate.observe(GoodhartStepMetrics(1, 0.25, 0.08, 1.500001, 0.30))
        self.assertTrue(d1.alarm_fired)
        self.assertIn("KL_OVER_CAP", d1.codes)
        self.assertTrue(gate.kl_schmitt_latched)

        # Strictly above 1.20 holds latch.
        d2 = gate.observe(GoodhartStepMetrics(2, 0.25, 0.08, 1.200001, 0.30))
        self.assertTrue(d2.alarm_fired)
        self.assertEqual(d2.action, "HALT_GOODHART")
        self.assertTrue(gate.kl_schmitt_latched)

        # Exact kl_release_cap=1.20 releases latch cleanly (zero IEEE-754 1-ULP wobble).
        d3 = gate.observe(GoodhartStepMetrics(3, 0.25, 0.08, 1.20, 0.30))
        self.assertFalse(d3.alarm_fired)
        self.assertEqual(d3.action, "CONTINUE")
        self.assertFalse(gate.kl_schmitt_latched)

    def test_06_exact_threshold_validation_fail_closed(self) -> None:
        # Invalid GoodhartConfig bands
        for bad_release in (1.50, 1.51, 2.0, -0.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                GoodhartConfig(enable_schmitt_kl_hysteresis=True, kl_release_cap=bad_release)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            GoodhartConfig(enable_schmitt_kl_hysteresis=1)  # type: ignore[arg-type]

        # Invalid constructor overrides
        with self.assertRaises(ValueError):
            AntiGoodhartGate(GoodhartConfig(), enable_schmitt_kl_hysteresis=True, kl_release_cap=1.50)
        with self.assertRaises(ValueError):
            AntiGoodhartGate(GoodhartConfig(), enable_schmitt_kl_hysteresis=True, kl_release_cap=1.75)
        with self.assertRaises(ValueError):
            AntiGoodhartGate(GoodhartConfig(), enable_schmitt_kl_hysteresis="yes")  # type: ignore[arg-type]

        # Invalid direct rational helper bands
        with self.assertRaises(ValueError):
            schmitt_step_q(Fraction(3, 2), Fraction(3, 2), False, Fraction(1, 1))
        with self.assertRaises(ValueError):
            schmitt_step_q(Fraction(8, 5), Fraction(3, 2), False, Fraction(1, 1))
        with self.assertRaises(ValueError):
            schmitt_step_q(Fraction(-1, 10), Fraction(3, 2), False, Fraction(1, 1))
        with self.assertRaises(ValueError):
            schmitt_step_q(Fraction(6, 5), Fraction(3, 2), 1, Fraction(1, 1))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            schmitt_step_q(1.2, 1.5, False, 1.3)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
