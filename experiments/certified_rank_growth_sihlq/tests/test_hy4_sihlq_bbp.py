#!/usr/bin/env python3
"""Comprehensive unit, R5 refusal-control, boundary & parity suite for EXP-HY4-SIHLQ-STEALTH-BBP.

Zero bare `assert` statements; deterministic under `python3 -I -B`, `-I -O -B`,
and `-I -B -W error`; designed for 100.0% kill rate under `aletheia mutate`
(both default discovery and explicit `--guards`).
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

import numpy as np

from src.bbp_stealth_bench import (
    VanillaBBPEarlyStoppingGate,
    VanillaBBPGateConfig,
    analyze_vanilla_bbp_spectrum,
    verify_pure_stdlib_parity,
)
from src.certified_rank_growth import (
    CertifiedBBPError,
    CertifiedRankGrowthConfig,
    CertifiedRankGrowthGate,
    NEG_EIG_TOL,
    ORTH_TOL,
    _require_finite_float,
    _validate_rect_matrix,
    analyze_certified_gram,
    compute_gram_matrix,
    compute_spectral_dispersion_z,
    estimate_sigma2_blind,
    estimate_step0_baseline_sigma2,
    mp_median,
    mp_quantile,
    opposite_sign_cancellation_exact_q,
    rank_growth_dim_exact_q,
    require_cert,
    require_strict_int,
    symmetric_eigh,
    validate_orthonormal_basis,
    verify_conservative_meta_gate,
)
from src.sihlq_eval import (
    SIHLQError,
    analyze_spiky_threshold_exact_q,
    build_had163,
    build_rotation_bank,
    build_walsh,
    check_bw16_f4_inclusion_bug,
    compute_sihlq_col_bpw,
    compute_sihlq_row_bpw,
    cvp_bw16_int,
    cvp_e8,
    e4m3_round,
    evaluate_calibrated_projection,
    quantize_bw16_g16,
    quantize_e8_g16,
    quantize_fp8_shared_scale,
    quantize_int4_g16,
    quantize_int4_g64,
    quantize_nvfp4,
    rate_adjusted_sqnr_db,
    require_finite_float,
    require_sihlq,
    require_strict_int as require_sihlq_int,
    run_synthetic_spiky_sweep,
)


class TestCertifiedRankGrowthCoreAndR5(unittest.TestCase):
    """Exact-Q, zero-oracle spectral/dispersion, alignment, cross-shard, meta-gate & full R5 refusal tests."""

    def _expect_cert_code(self, code: str, fn, *args, **kwargs) -> None:
        with self.assertRaises(CertifiedBBPError) as ctx:
            fn(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)

    def test_guards_and_strict_types(self) -> None:
        require_cert(True, "OK", "passes")
        self._expect_cert_code("FAIL_CODE", require_cert, False, "FAIL_CODE", "boom")
        self.assertEqual(require_strict_int(7, "x"), 7)
        self._expect_cert_code("STRICT_INT_BOOL_REJECTED", require_strict_int, True, "x")
        self._expect_cert_code("STRICT_INT_BOOL_REJECTED", require_strict_int, False, "x")
        self._expect_cert_code("STRICT_INT_BOOL_REJECTED", require_strict_int, 3.0, "x")
        self.assertEqual(_require_finite_float(2, "x", "E"), 2.0)
        self._expect_cert_code("E", _require_finite_float, True, "x", "E")
        self._expect_cert_code("E", _require_finite_float, "1.0", "x", "E")
        self._expect_cert_code("E", _require_finite_float, float("nan"), "x", "E")
        self._expect_cert_code("E", _require_finite_float, float("inf"), "x", "E")
        self._expect_cert_code("E", _require_finite_float, float("-inf"), "x", "E")
        self._expect_cert_code("E", _require_finite_float, 10 ** 400, "x", "E")

    def test_exact_q_opposite_sign_and_rank_growth(self) -> None:
        res = opposite_sign_cancellation_exact_q(Fraction(3, 5))
        self.assertEqual(res["signed_sum"], Fraction(0))
        self.assertEqual(res["schatten2_sum"], Fraction(18, 25))
        self.assertEqual(res["diff_energy"], Fraction(36, 25))
        self.assertEqual(res["schatten4_sum"], Fraction(162, 625))
        self.assertTrue(res["cancels_linearly"])
        self.assertTrue(res["strict_schatten2_growth"])
        self._expect_cert_code("CERT_NONPOSITIVE_AMPLITUDE", opposite_sign_cancellation_exact_q, Fraction(0))
        self._expect_cert_code("CERT_NONPOSITIVE_AMPLITUDE", opposite_sign_cancellation_exact_q, Fraction(-1, 2))
        self._expect_cert_code("CERT_NONPOSITIVE_AMPLITUDE", opposite_sign_cancellation_exact_q, 0.5)

        d0 = rank_growth_dim_exact_q(1, 1, 0)
        self.assertEqual(d0["dim_current"], 0)
        self.assertEqual(d0["dim_next"], 1)
        self.assertEqual(d0["delta_dim"], 1)
        d8 = rank_growth_dim_exact_q(16, 64, 8)
        self.assertEqual(d8["delta_dim"], 16 + 64 - 16 - 1)
        self._expect_cert_code("CERT_INVALID_SHAPE", rank_growth_dim_exact_q, 0, 4, 0)
        self._expect_cert_code("CERT_INVALID_SHAPE", rank_growth_dim_exact_q, 4, 0, 0)
        self._expect_cert_code("CERT_RANK_CEILING", rank_growth_dim_exact_q, 2, 2, -1)
        self._expect_cert_code("CERT_RANK_CEILING", rank_growth_dim_exact_q, 2, 3, 2)
        self._expect_cert_code("CERT_RANK_CEILING", rank_growth_dim_exact_q, 2, 2, 2)
        self._expect_cert_code("STRICT_INT_BOOL_REJECTED", rank_growth_dim_exact_q, True, 2, 0)

    def test_conservative_meta_gate_and_r5_refusals(self) -> None:
        thms = frozenset({"t1"})
        fails = frozenset({"f1"})
        prev = frozenset({"t1", "f1"})
        nxt = frozenset({"t1"})
        ok = verify_conservative_meta_gate(prev, nxt, thms, fails)
        self.assertTrue(ok["conservative"])
        self.assertEqual(ok["newly_caught_count"], 1)
        self.assertEqual(ok["gap_reduction"], 1)

        self._expect_cert_code("META_GATE_INVALID_TYPE", verify_conservative_meta_gate, set(prev), nxt, thms, fails)
        self._expect_cert_code("META_GATE_INVALID_TYPE", verify_conservative_meta_gate, prev, set(nxt), thms, fails)
        self._expect_cert_code("META_GATE_INVALID_TYPE", verify_conservative_meta_gate, prev, nxt, set(thms), fails)
        self._expect_cert_code("META_GATE_INVALID_TYPE", verify_conservative_meta_gate, prev, nxt, thms, set(fails))
        self._expect_cert_code("META_GATE_EMPTY_THEOREMS", verify_conservative_meta_gate, prev, nxt, frozenset(), fails)
        self._expect_cert_code("META_GATE_EMPTY_FAILURES", verify_conservative_meta_gate, prev, nxt, thms, frozenset())
        self._expect_cert_code(
            "META_GATE_WEAKENING",
            verify_conservative_meta_gate,
            prev,
            frozenset({"t1", "new_bad"}),
            thms,
            fails,
        )
        self._expect_cert_code(
            "META_GATE_REGRESSION",
            verify_conservative_meta_gate,
            prev,
            frozenset(),
            thms,
            fails,
        )
        self._expect_cert_code(
            "META_GATE_NO_STRENGTHENING",
            verify_conservative_meta_gate,
            prev,
            prev,
            thms,
            fails,
        )

    def test_mp_quantile_zero_oracle_estimators_and_eigh_boundaries(self) -> None:
        self.assertAlmostEqual(mp_median(1.0), 0.652776, places=5)
        self.assertAlmostEqual(mp_median(0.25), 0.916004, places=5)
        self.assertEqual(mp_median(1e-13), 1.0)
        self.assertLess(mp_quantile(0.25, 0.25), mp_median(0.25))
        self.assertGreater(mp_quantile(0.25, 0.75), mp_median(0.25))
        self._expect_cert_code("CERT_NONPOSITIVE_PARAM", mp_median, 0.0)
        self._expect_cert_code("CERT_NONPOSITIVE_PARAM", mp_median, -0.1)
        self._expect_cert_code("CERT_NONPOSITIVE_PARAM", mp_median, 1.0001)
        self._expect_cert_code("CERT_INVALID_CONFIG", mp_quantile, 0.25, 0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", mp_quantile, 0.25, 1.0)

        # Zero-oracle blind estimators & exact boundaries
        self.assertGreater(estimate_sigma2_blind([1.0], 1, 1, "blind_mp_median"), 0.0)
        self.assertGreater(estimate_sigma2_blind([2.0, 1.0, 0.5], 3, 6, "blind_mp_median"), 0.0)
        self.assertGreater(estimate_sigma2_blind([2.0, 1.5, 1.0, 0.6], 4, 8, "blind_mp_lower_bulk"), 0.0)
        self._expect_cert_code("CERT_INVALID_SHAPE", estimate_sigma2_blind, [], 0, 1)
        self._expect_cert_code("CERT_INVALID_SHAPE", estimate_sigma2_blind, [1.0, 1.0], 2, 1)
        self._expect_cert_code("CERT_INVALID_SHAPE", estimate_sigma2_blind, [1.0], 2, 4)
        self._expect_cert_code("CERT_INVALID_CONFIG", estimate_sigma2_blind, [1.0, 1.0], 2, 4, "bad_est")
        self._expect_cert_code("CERT_ZERO_NOISE_FLOOR", estimate_sigma2_blind, [0.0, 0.0], 2, 4, "blind_mp_median")
        self._expect_cert_code("CERT_ZERO_NOISE_FLOOR", estimate_sigma2_blind, [0.0, 0.0], 2, 4, "blind_mp_lower_bulk")

        # Empirical step-0 baseline estimator (zero oracle)
        s0, m0, n0 = estimate_step0_baseline_sigma2([[1.0, 0.0], [0.0, 2.0]])
        self.assertEqual((m0, n0), (2, 2))
        self.assertAlmostEqual(s0, 1.25, places=12)
        self._expect_cert_code("CERT_ZERO_NOISE_FLOOR", estimate_step0_baseline_sigma2, [[0.0, 0.0], [0.0, 0.0]])

        # Scale-invariant Wishart dispersion Z_{R4/2}
        e_base = [1.8, 1.2, 0.8, 0.4]
        z1 = compute_spectral_dispersion_z(e_base, 4, 16)
        z2 = compute_spectral_dispersion_z([v * 7.5 for v in e_base], 4, 16)
        self.assertAlmostEqual(z1, z2, places=12)
        self.assertEqual(compute_spectral_dispersion_z([0.0, 0.0], 2, 4), 0.0)
        self.assertEqual(compute_spectral_dispersion_z([1.0], 1, 1), compute_spectral_dispersion_z([3.0], 1, 1))
        self._expect_cert_code("CERT_INVALID_SHAPE", compute_spectral_dispersion_z, [1.0], 0, 4)
        self._expect_cert_code("CERT_INVALID_SHAPE", compute_spectral_dispersion_z, [1.0, 1.0], 2, 1)
        self._expect_cert_code("CERT_INVALID_SHAPE", compute_spectral_dispersion_z, [1.0], 2, 4)

        # Symmetric eigh boundaries and refusals
        eigs0, vecs0 = symmetric_eigh([[0.0, 0.0], [0.0, 0.0]], max_sweeps=1, tol=1e-12)
        self.assertEqual(eigs0, [0.0, 0.0])
        self.assertEqual(len(vecs0), 2)
        eigs1, _ = symmetric_eigh([[3.0, 1.0], [1.0, 3.0]], max_sweeps=1, tol=1e-12)
        self.assertAlmostEqual(eigs1[0], 4.0, places=10)
        self.assertAlmostEqual(eigs1[1], 2.0, places=10)
        eigs2, _ = symmetric_eigh([[5.0, 1.0], [1.0, 1.0]], max_sweeps=10, tol=1e-12)
        self.assertAlmostEqual(eigs2[0] + eigs2[1], 6.0, places=10)

        eigs_sym_edge, _ = symmetric_eigh([[1.0, 1e-9], [0.0, 1.0]], max_sweeps=5, tol=1e-12)
        self.assertEqual(len(eigs_sym_edge), 2)
        self._expect_cert_code("CERT_INVALID_CONFIG", symmetric_eigh, [[1.0]], max_sweeps=0)
        self._expect_cert_code("CERT_INVALID_CONFIG", symmetric_eigh, [[1.0]], tol=0.0)
        self._expect_cert_code("CERT_INVALID_SHAPE", symmetric_eigh, [])
        self._expect_cert_code("CERT_INVALID_SHAPE", symmetric_eigh, [[1.0, 0.0]])
        self._expect_cert_code("CERT_ASYMMETRIC_MATRIX", symmetric_eigh, [[1.0, 0.5], [0.0, 1.0]])
        dense3 = [[2.0, 1.0, 0.9], [1.0, 2.0, 0.8], [0.9, 0.8, 2.0]]
        self._expect_cert_code("CERT_JACOBI_NOT_CONVERGED", symmetric_eigh, dense3, max_sweeps=1, tol=1e-15)

    def test_gram_and_basis_validation(self) -> None:
        g_sq, m_sq, n_sq = compute_gram_matrix([[1.0, 0.0], [0.0, 2.0]])
        self.assertEqual((m_sq, n_sq), (2, 2))
        self.assertAlmostEqual(g_sq[1][1], 2.0, places=12)
        self._expect_cert_code("CERT_INVALID_SHAPE", compute_gram_matrix, [])
        self._expect_cert_code("CERT_INVALID_SHAPE", _validate_rect_matrix, [[]], "x")
        self._expect_cert_code("CERT_INVALID_SHAPE", compute_gram_matrix, [[1.0, 2.0], [1.0]])
        self._expect_cert_code("CERT_INVALID_SHAPE", compute_gram_matrix, [[1.0], [2.0]])

        self.assertEqual(len(validate_orthonormal_basis([], 1)), 0)
        self.assertEqual(len(validate_orthonormal_basis([[1.0, 2.0 ** -10]], 2)), 1)
        self.assertEqual(
            len(validate_orthonormal_basis([[1.0, 0.0, 0.0], [ORTH_TOL, 1.0, 0.0]], 3)),
            2,
        )
        self._expect_cert_code("CERT_INVALID_SHAPE", validate_orthonormal_basis, [], 0)
        self._expect_cert_code("CERT_INVALID_BASIS", validate_orthonormal_basis, [[1.0, 0.0], [0.0, 1.0]], 2)
        self._expect_cert_code("CERT_INVALID_BASIS", validate_orthonormal_basis, [[1.0]], 2)
        self._expect_cert_code("CERT_INVALID_BASIS", validate_orthonormal_basis, [[1.0, 2.0 ** -9]], 2)
        self._expect_cert_code(
            "CERT_INVALID_BASIS",
            validate_orthonormal_basis,
            [[1.0, 0.0, 0.0], [2.0 * ORTH_TOL, 1.0, 0.0]],
            3,
        )

    def test_config_boundaries_and_gram_analysis_r5(self) -> None:
        cfg_edge = CertifiedRankGrowthConfig(
            z_tw=0.0,
            z_schatten2=0.1,
            z_schatten4=0.1,
            z_dispersion=0.1,
            use_dispersion_test=False,
            sigma2_estimator="blind_mp_lower_bulk",
            min_alignment=1.0,
            max_novelty_overlap_sq=0.99,
            max_kappa=0.01,
            max_energy_per_sigma=0.01,
        )
        self.assertEqual(cfg_edge.z_tw, 0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, z_tw=-0.1)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, z_schatten2=0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, z_schatten4=0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, z_dispersion=0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, use_dispersion_test="yes")
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, sigma2_estimator="oracle")
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, min_alignment=0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, min_alignment=1.01)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, max_novelty_overlap_sq=0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, max_novelty_overlap_sq=0.991)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, max_kappa=0.0)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthConfig, max_energy_per_sigma=0.0)

        # analyze_certified_gram R5 checks
        self._expect_cert_code("CERT_INVALID_SHAPE", analyze_certified_gram, [], 4)
        self._expect_cert_code("CERT_INVALID_SHAPE", analyze_certified_gram, [[1.0, 0.5], [0.0, 1.0]], 1)
        self._expect_cert_code("CERT_NEGATIVE_GRAM_EIG", analyze_certified_gram, [[1.0, 0.0], [0.0, -0.5]], 2)
        self._expect_cert_code("CERT_ZERO_NOISE_FLOOR", analyze_certified_gram, [[0.0, 0.0], [0.0, 0.0]], 2)
        self._expect_cert_code("CERT_INVALID_CONFIG", analyze_certified_gram, [[1.0, 0.0], [0.0, 1.0]], 2, baseline_m=2)
        self._expect_cert_code("CERT_NONPOSITIVE_PARAM", analyze_certified_gram, [[1.0, 0.0], [0.0, 1.0]], 2, step0_baseline_sigma2=0.0)
        self._expect_cert_code(
            "CERT_INVALID_SHAPE",
            analyze_certified_gram,
            [[1.0, 0.0], [0.0, 1.0]],
            2,
            step0_baseline_sigma2=1.0,
            baseline_m=0,
        )
        dec_neg_edge = analyze_certified_gram(
            [[1.0, 0.0], [0.0, -NEG_EIG_TOL]], 2, step0_baseline_sigma2=1.0, baseline_m=1
        )
        self.assertFalse(dec_neg_edge.bbp_spike_flagged)
        self.assertEqual(dec_neg_edge.sigma2_source, "step0_baseline_sigma2")

        # Default strictly zero-oracle blind path & exact m == n boundary
        dec_med = analyze_certified_gram([[1.0, 0.0], [0.0, 1.0]], 2)
        self.assertFalse(dec_med.bbp_spike_flagged)
        self.assertEqual(dec_med.sigma2_source, "blind_mp_median")
        self.assertEqual(dec_med.reason, "ACCEPT_CLEAN_BULK")

        # Zero-oracle lower-bulk estimator path
        cfg_low = CertifiedRankGrowthConfig(sigma2_estimator="blind_mp_lower_bulk")
        dec_low = analyze_certified_gram([[1.0, 0.0], [0.0, 1.0]], 2, config=cfg_low)
        self.assertEqual(dec_low.sigma2_source, "blind_mp_lower_bulk")

        # Zero-oracle supercritical unaligned rejection vs aligned acceptance (at non-unit scale 3.0!)
        dec_unaligned = analyze_certified_gram(
            [[3.0, 0.0, 0.0], [0.0, 36.0, 0.0], [0.0, 0.0, 3.0]],
            12,
            certified_basis=[[1.0, 0.0, 0.0]],
        )
        self.assertTrue(dec_unaligned.alignment_flagged)
        self.assertTrue(dec_unaligned.reject_update)
        self.assertEqual(dec_unaligned.reason, "REJECT_SPECTRAL_ALIASING_UNALIGNED_SPIKE")

        dec_aligned = analyze_certified_gram(
            [[36.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            12,
            certified_basis=[[1.0, 0.0, 0.0]],
        )
        self.assertFalse(dec_aligned.reject_update)
        self.assertEqual(dec_aligned.reason, "ACCEPT_CERTIFIED_ALIGNED_SPIKE")

    def test_stateful_gate_shards_cumulative_rank_growth_and_standalone_bbp(self) -> None:
        self._expect_cert_code("CERT_INVALID_SHAPE", CertifiedRankGrowthGate, 0, 4)
        self._expect_cert_code("CERT_INVALID_SHAPE", CertifiedRankGrowthGate, 5, 4)
        self._expect_cert_code("CERT_INVALID_CONFIG", CertifiedRankGrowthGate, 4, 8, baseline_m=4)
        self._expect_cert_code("CERT_NONPOSITIVE_PARAM", CertifiedRankGrowthGate, 4, 8, step0_baseline_sigma2=0.0)
        self._expect_cert_code(
            "CERT_INVALID_SHAPE", CertifiedRankGrowthGate, 4, 8, step0_baseline_sigma2=1.0, baseline_m=0
        )
        gate_bm = CertifiedRankGrowthGate(4, 8, step0_baseline_sigma2=1.5, baseline_m=1)
        self.assertEqual(gate_bm.baseline_m, 1)

        rng = np.random.default_rng(20261203)
        m, n = 8, 32
        # Default gate is strictly zero-oracle blind (step0_baseline_sigma2 is None)!
        gate = CertifiedRankGrowthGate(m, n, certified_basis=[[1.0] + [0.0] * (m - 1)])
        self.assertIsNone(gate.step0_baseline_sigma2)

        bad_mat = [[1.0] * (n - 1) for _ in range(m)]
        bad_row_mat = [[1.0] * n for _ in range(m - 1)]
        self._expect_cert_code("CERT_SHAPE_MISMATCH", gate.calibrate_step0_baseline, bad_mat)
        self._expect_cert_code("CERT_SHAPE_MISMATCH", gate.calibrate_step0_baseline, bad_row_mat)
        self._expect_cert_code("CERT_SHAPE_MISMATCH", gate.inspect_matrix, 0, bad_mat)
        self._expect_cert_code("CERT_SHAPE_MISMATCH", gate.update_cumulative_step, 0, bad_mat)
        good_zero = [[0.0] * n for _ in range(m)]
        self._expect_cert_code("CERT_SHAPE_MISMATCH", gate.inspect_shard_pair, bad_mat, good_zero)
        self._expect_cert_code("CERT_SHAPE_MISMATCH", gate.inspect_shard_pair, good_zero, bad_mat)

        # Calibrate empirical step-0 baseline from real clean matrix (non-unit scale sigma^2 = 2.25)
        sd = 1.5
        z0 = rng.standard_normal((m, n)) * sd
        sig0 = gate.calibrate_step0_baseline(z0.tolist())
        self.assertGreater(sig0, 0.5)
        self.assertEqual(gate.baseline_m, m)

        # Cross-shard opposite-sign stealth detection (strictly zero-oracle blind gate!)
        gate_blind = CertifiedRankGrowthGate(m, n)
        za = rng.standard_normal((m, n)) * sd
        zb = rng.standard_normal((m, n)) * sd
        u = np.zeros(m)
        u[1] = 1.0
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        sp = sd * math.sqrt(n * 3.0) * np.outer(u, v)
        sdec = gate_blind.inspect_shard_pair((za + sp).tolist(), (zb - sp).tolist())
        self.assertFalse(sdec.agg_bbp_flagged)
        self.assertTrue(sdec.diff_bbp_flagged)
        self.assertTrue(sdec.stealth_detected)

        # Cumulative multi-step sub-BBP drift detection (zero-oracle!)
        d_step = sd * math.sqrt(n * 0.25) * np.outer(u, v)
        cum_flag = False
        for t in range(6):
            w_t = rng.standard_normal((m, n)) * sd + d_step
            _, c_dec = gate.update_cumulative_step(t, w_t.tolist())
            if c_dec.reject_update:
                cum_flag = True
        self.assertTrue(cum_flag)

        # Standalone VanillaBBPEarlyStoppingGate arms & stops on genuine 5-step overfitting trajectory
        vgate = VanillaBBPEarlyStoppingGate(VanillaBBPGateConfig())
        m_v, n_v = 16, 64
        # Steps 0-1: strong rank-2 signal (arms at step 1); Steps 2-4: decayed signal + inflated bulk (stops at step 4)
        for st in range(2):
            eigs_hi = [12.0, 10.0] + [1.0] * (m_v - 2)
            tel = vgate.update_from_eigenvalues(st, eigs_hi, m_v, n_v)
            self.assertFalse(tel.should_stop)
        self.assertTrue(vgate.armed)
        for st in range(2, 5):
            eigs_ov = [4.2] + [1.4] * (m_v - 1)
            tel = vgate.update_from_eigenvalues(st, eigs_ov, m_v, n_v)
        self.assertTrue(vgate.stopped)
        # Verify single-step analyze_vanilla_bbp_spectrum detects supercritical spike directly
        t0 = analyze_vanilla_bbp_spectrum([12.0] + [1.0] * (m_v - 1), m_v, n_v)
        self.assertGreaterEqual(t0.supercritical_count, 1)

        # Pure-stdlib zero-oracle parity & scale invariance check
        par = verify_pure_stdlib_parity(seed=20261203)
        self.assertEqual(par["verdict_matches"], par["n_cases"])
        self.assertTrue(par["zero_oracle_scale_invariance_passed"])
        self.assertTrue(par["shard_pair_detected"])
        self.assertFalse(par["shard_pair_agg_flagged"])

        # Rank-growth certification refusals & admission
        e1 = [0.0, 1.0] + [0.0] * (m - 2)
        self._expect_cert_code(
            "CERT_INVALID_BASIS",
            gate.certify_rank_growth,
            [1.0, 0.0],
            kappa_drift=0.01,
            sigma_new=1.0,
            delta_energy_j_per_tok=0.01,
            stealth_clean=True,
        )
        self._expect_cert_code(
            "CERT_INVALID_BASIS",
            gate.certify_rank_growth,
            [0.0, 2.0] + [0.0] * (m - 2),
            kappa_drift=0.01,
            sigma_new=1.0,
            delta_energy_j_per_tok=0.01,
            stealth_clean=True,
        )
        self._expect_cert_code(
            "CERT_NONPOSITIVE_PARAM",
            gate.certify_rank_growth,
            e1,
            kappa_drift=-0.01,
            sigma_new=1.0,
            delta_energy_j_per_tok=0.01,
            stealth_clean=True,
        )
        self._expect_cert_code(
            "CERT_NONPOSITIVE_PARAM",
            gate.certify_rank_growth,
            e1,
            kappa_drift=0.0,
            sigma_new=0.0,
            delta_energy_j_per_tok=0.0,
            stealth_clean=True,
        )
        self._expect_cert_code(
            "CERT_NONPOSITIVE_PARAM",
            gate.certify_rank_growth,
            e1,
            kappa_drift=0.0,
            sigma_new=1.0,
            delta_energy_j_per_tok=-0.01,
            stealth_clean=True,
        )
        self._expect_cert_code(
            "CERT_INVALID_CONFIG",
            gate.certify_rank_growth,
            e1,
            kappa_drift=0.0,
            sigma_new=1.0,
            delta_energy_j_per_tok=0.0,
            stealth_clean="yes",
        )
        d_st = gate.certify_rank_growth(e1, kappa_drift=0.0, sigma_new=1.0, delta_energy_j_per_tok=0.0, stealth_clean=False)
        self.assertEqual(d_st.reason, "DENY_STEALTH_ACTIVE")
        d_kp = gate.certify_rank_growth(e1, kappa_drift=0.20, sigma_new=1.0, delta_energy_j_per_tok=0.0, stealth_clean=True)
        self.assertEqual(d_kp.reason, "DENY_KAPPA_DRIFT")
        d_en = gate.certify_rank_growth(e1, kappa_drift=0.0, sigma_new=1.0, delta_energy_j_per_tok=0.10, stealth_clean=True)
        self.assertEqual(d_en.reason, "DENY_ENERGY_BUDGET")
        e0 = [1.0] + [0.0] * (m - 1)
        d_rd = gate.certify_rank_growth(e0, kappa_drift=0.0, sigma_new=1.0, delta_energy_j_per_tok=0.0, stealth_clean=True)
        self.assertEqual(d_rd.reason, "DENY_REDUNDANT_DIRECTION")

        cfg_ov = CertifiedRankGrowthConfig(max_novelty_overlap_sq=0.25)
        gate_ov = CertifiedRankGrowthGate(m, n, certified_basis=[e0], config=cfg_ov)
        g_edge = [0.5, 0.5, 0.5, 0.5, 2.0 ** -10] + [0.0] * (m - 5)
        adm_edge = gate_ov.certify_rank_growth(
            g_edge,
            kappa_drift=cfg_ov.max_kappa,
            sigma_new=1.0,
            delta_energy_j_per_tok=cfg_ov.max_energy_per_sigma * 1.0,
            stealth_clean=True,
        )
        self.assertTrue(adm_edge.admitted)
        self.assertAlmostEqual(adm_edge.overlap_sq, 0.25, places=12)

        adm = gate.certify_rank_growth(
            e1,
            kappa_drift=gate.config.max_kappa,
            sigma_new=1.0,
            delta_energy_j_per_tok=gate.config.max_energy_per_sigma * 1.0,
            stealth_clean=True,
        )
        self.assertTrue(adm.admitted)
        self.assertEqual(adm.prev_rank, 1)
        self.assertEqual(adm.new_rank, 2)
        self.assertEqual(adm.delta_dim, m + n - 3)


class TestArmASihlqAndR5(unittest.TestCase):
    """Exact-Q spiky threshold, BW_16 F4 counterexample, bit-rate & R5 tests for Arm A."""

    def _expect_sihlq_code(self, code: str, fn, *args, **kwargs) -> None:
        with self.assertRaises(SIHLQError) as ctx:
            fn(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)

    def test_sihlq_guards_and_exact_q_thresholds(self) -> None:
        require_sihlq(True, "OK", "pass")
        self._expect_sihlq_code("BAD", require_sihlq, False, "BAD", "fail")
        self.assertEqual(require_sihlq_int(16, "g"), 16)
        self._expect_sihlq_code("STRICT_INT_BOOL_REJECTED", require_sihlq_int, True, "g")
        self.assertEqual(require_finite_float(1.5, "x"), 1.5)
        self._expect_sihlq_code("SIHLQ_NONFINITE", require_finite_float, False, "x")
        self._expect_sihlq_code("SIHLQ_NONFINITE", require_finite_float, float("nan"), "x")

        q = analyze_spiky_threshold_exact_q(64, 16, Fraction(1, 90))
        self.assertEqual(q["p_deadzone_exact_q"], "64/71")
        self.assertEqual(q["p_voronoi_hy4_q"], "36/37")
        self.assertEqual(q["kappa_voronoi_q"], "4966795/86247")
        self.assertEqual(q["p_flip_asymp_q"], "445/466")
        self.assertEqual(q["e4m3_sum_rho_minus_1_q"], "52279/72072")
        q_min = analyze_spiky_threshold_exact_q(16, 2, Fraction(1, 50))
        self.assertEqual(q_min["n_lanes"], 16)

        self._expect_sihlq_code("SIHLQ_INVALID_DIM", analyze_spiky_threshold_exact_q, 16, 1)
        self._expect_sihlq_code("SIHLQ_INVALID_DIM", analyze_spiky_threshold_exact_q, 16, 16)
        self._expect_sihlq_code("SIHLQ_INVALID_DIM", analyze_spiky_threshold_exact_q, 15, 3)
        self._expect_sihlq_code("SIHLQ_INVALID_DIM", analyze_spiky_threshold_exact_q, 20, 6)
        self._expect_sihlq_code("SIHLQ_INVALID_ALPHA", analyze_spiky_threshold_exact_q, 64, 16, Fraction(0))
        self._expect_sihlq_code("SIHLQ_INVALID_ALPHA", analyze_spiky_threshold_exact_q, 64, 16, Fraction(1))

    def test_bpw_accounting_and_boundaries(self) -> None:
        r1 = compute_sihlq_row_bpw(1, 16, 4.5, 64)
        self.assertAlmostEqual(r1["bpw_fixed_index"], 310.0 / 64.0, places=12)
        r_min = compute_sihlq_row_bpw(1, 8, 4.0, 16, pad_bulk_to_block=False)
        self.assertAlmostEqual(r_min["bpw_fixed_index"], (15 * 4.0 + 8 + 4) / 16.0, places=12)
        self._expect_sihlq_code("SIHLQ_INVALID_BLOCK", compute_sihlq_row_bpw, 1, 16, 4.5, 8)
        self._expect_sihlq_code("SIHLQ_INVALID_BLOCK", compute_sihlq_row_bpw, 1, 16, 4.5, 24)
        self._expect_sihlq_code("SIHLQ_INVALID_K", compute_sihlq_row_bpw, 0, 16, 4.5, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_K", compute_sihlq_row_bpw, 64, 16, 4.5, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_SPIKE_BITS", compute_sihlq_row_bpw, 1, 7, 4.5, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_BPW", compute_sihlq_row_bpw, 1, 16, 0.0, 64)

        c1 = compute_sihlq_col_bpw(1, 1, 16, 16, 4.5, 16)
        self.assertGreater(c1["bpw"], 4.5)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", compute_sihlq_col_bpw, 1, 0, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", compute_sihlq_col_bpw, 1, 16, 32, 16, 4.5, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_K", compute_sihlq_col_bpw, 0, 16, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_K", compute_sihlq_col_bpw, 64, 16, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_SPIKE_BITS", compute_sihlq_col_bpw, 1, 16, 64, 12)
        self._expect_sihlq_code("SIHLQ_INVALID_BPW", compute_sihlq_col_bpw, 1, 16, 64, 16, 0.0)
        self._expect_sihlq_code("SIHLQ_INVALID_BLOCK", compute_sihlq_col_bpw, 1, 16, 64, 16, 4.5, 12)
        self._expect_sihlq_code("SIHLQ_INVALID_BLOCK", compute_sihlq_col_bpw, 1, 16, 64, 16, 4.5, 8)

        self.assertAlmostEqual(rate_adjusted_sqnr_db(30.0, 5.5, 4.5), 30.0 - 20.0 * math.log10(2.0), places=10)
        self._expect_sihlq_code("SIHLQ_INVALID_BPW", rate_adjusted_sqnr_db, 30.0, 0.0, 4.5)
        self._expect_sihlq_code("SIHLQ_INVALID_BPW", rate_adjusted_sqnr_db, 30.0, 4.5, 0.0)

    def test_quantizers_rotations_and_bw16_f4_refutation(self) -> None:
        bank = build_rotation_bank()
        self.assertLess(float(np.max(np.abs(bank["u64"] @ bank["u64"].T - np.eye(64)))), 1e-13)
        self.assertLess(float(np.max(np.abs(build_had163() @ build_had163().T - np.eye(16)))), 1e-13)
        self.assertEqual(build_walsh(1).shape, (1, 1))
        self._expect_sihlq_code("SIHLQ_INVALID_DIM", build_walsh, 0)
        self._expect_sihlq_code("SIHLQ_INVALID_DIM", build_walsh, 6)

        x = np.ones((2, 64), dtype=np.float64) * 0.5
        self.assertEqual(e4m3_round(np.array([1.0]), "ceil").shape, (1,))
        self.assertEqual(e4m3_round(np.array([1.0]), "ideal").shape, (1,))
        self._expect_sihlq_code("SIHLQ_INVALID_MODE", e4m3_round, np.array([1.0]), "bad")

        self.assertEqual(quantize_nvfp4(x, 16).shape, (2, 64))
        self.assertEqual(quantize_int4_g16(x).shape, (2, 64))
        self.assertEqual(quantize_int4_g64(x).shape, (2, 64))
        self.assertEqual(quantize_fp8_shared_scale(x, np.ones((2, 1))).shape, (2, 64))
        self.assertEqual(quantize_e8_g16(x).shape, (2, 64))
        self.assertEqual(quantize_bw16_g16(x).shape, (2, 64))
        self.assertEqual(cvp_e8(np.zeros((2, 8))).shape, (2, 8))
        self.assertEqual(cvp_bw16_int(np.zeros((2, 16))).shape, (2, 16))

        self._expect_sihlq_code("SIHLQ_INVALID_GROUP", quantize_nvfp4, x, 32)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_nvfp4, np.ones((64,)), 16)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_nvfp4, np.ones((2, 15)), 16)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_int4_g16, np.ones((2, 15)))
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_int4_g64, np.ones((2, 32)))
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_fp8_shared_scale, x, np.ones((3, 1)))
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", cvp_e8, np.zeros((2, 7)))
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", cvp_bw16_int, np.zeros((2, 15)))
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_e8_g16, np.ones((2, 15)))
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", quantize_bw16_g16, np.ones((2, 15)))

        chk = check_bw16_f4_inclusion_bug(seed=20261203, n_samples=16)
        self.assertFalse(chk["hy4_f4_inclusion_claim_valid"])
        self.assertGreater(chk["coords_outside_f4"], 0)
        self.assertEqual(chk["boundary_witness_max_abs_coord"], 13)
        self.assertTrue(chk["e8_exact_32bit_count_fits"])
        self.assertEqual(check_bw16_f4_inclusion_bug(seed=20261203, n_samples=1)["n_in_box"], 1)
        self._expect_sihlq_code("SIHLQ_INVALID_N", check_bw16_f4_inclusion_bug, 20261203, 0)

    def test_arm_a_mini_end_to_end_and_r5_wrong_inv(self) -> None:
        self._expect_sihlq_code("SIHLQ_INVALID_N", run_synthetic_spiky_sweep, 20261203, 15)
        sw = run_synthetic_spiky_sweep(seed=20261203, n_rows=16)
        self.assertGreater(sw["uniform_const"]["at_p_0995"]["delta_id_minus_u64_db"], 8.0)

        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", evaluate_calibrated_projection, "l2_gate_proj_synthetic_proxy", 20261203, 15, 64)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", evaluate_calibrated_projection, "l2_gate_proj_synthetic_proxy", 20261203, 16, 32)
        self._expect_sihlq_code("SIHLQ_INVALID_SHAPE", evaluate_calibrated_projection, "l2_gate_proj_synthetic_proxy", 20261203, 16, 96)
        self._expect_sihlq_code("SIHLQ_INVALID_REGIME", evaluate_calibrated_projection, "unknown_regime", 20261203, 16, 64)

        mini = evaluate_calibrated_projection("l2_gate_proj_synthetic_proxy", seed=20261203, n_rows=16, n_cols=64)
        self.assertEqual(mini["provenance"], "synthetic_proxy")
        self.assertFalse(mini["file_io_performed"])
        ops = mini["operators"]
        self.assertLess(ops["r5_d_star_u64_wrong_inv"]["raw_sqnr_db"], 10.0)
        self.assertGreater(ops["d_star_u64_nvfp4_g16"]["raw_sqnr_db"] - ops["r5_d_star_u64_wrong_inv"]["raw_sqnr_db"], 15.0)
        self.assertGreater(
            ops["d_star_sih_col_k1_fp16_bw16_g16"]["net_sqnr_db"],
            ops["d_star_u64_nvfp4_g16"]["net_sqnr_db"],
        )


if __name__ == "__main__":
    unittest.main()
