#!/usr/bin/env python3
"""Deterministic unit & mutation-hardened test suite for `src/loom_gate.py`.

Zero bare `assert` statements, zero external dependencies, bit-identical across
`-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import sys
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
# Support `aletheia mutate` temp sandbox copies in CWD first, falling back to study `src/`.
if (Path.cwd() / "loom_gate.py").is_file():
    sys.path.insert(0, str(Path.cwd()))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import loom_gate as lg


class TestLoomGatePrimitives(unittest.TestCase):
    def test_strict_validators(self) -> None:
        self.assertEqual(lg.require_strict_int(0, "x", min_value=0), 0)
        self.assertEqual(lg.require_strict_int(5, "x", min_value=5), 5)
        with self.assertRaises(lg.LoomGateError) as cm_b:
            lg.require_strict_int(True, "x")
        self.assertEqual(cm_b.exception.code, "STRICT_INT_REQUIRED")
        with self.assertRaises(lg.LoomGateError) as cm_f:
            lg.require_strict_int(1.0, "x")
        self.assertEqual(cm_f.exception.code, "STRICT_INT_REQUIRED")
        with self.assertRaises(lg.LoomGateError) as cm_m:
            lg.require_strict_int(-1, "x", min_value=0)
        self.assertEqual(cm_m.exception.code, "INT_BELOW_MIN")

        self.assertEqual(lg.require_finite_float(3, "f"), 3.0)
        self.assertEqual(lg.require_finite_float(-2.5, "f"), -2.5)
        for bad, code in [
            (False, "FINITE_FLOAT_REQUIRED"),
            ("1.0", "FINITE_FLOAT_REQUIRED"),
            (10 ** 400, "FLOAT_OVERFLOW"),
            (float("inf"), "NON_FINITE_FLOAT"),
            (float("nan"), "NON_FINITE_FLOAT"),
        ]:
            with self.assertRaises(lg.LoomGateError) as cm:
                lg.require_finite_float(bad, "f")
            self.assertEqual(cm.exception.code, code)

    def test_matrix_validation(self) -> None:
        m, r, c = lg._validate_matrix([[1, 2], [3.5, 4]], "m")
        self.assertEqual((r, c), (2, 2))
        self.assertEqual(m[1][0], 3.5)
        for bad, code in [
            ([], "EMPTY_MATRIX"),
            ("ab", "EMPTY_MATRIX"),
            ([[]], "INVALID_MATRIX_ROW"),
            ([[1, 2], [3]], "RAGGED_MATRIX"),
            ([[float("nan")]], "NON_FINITE_FLOAT"),
        ]:
            with self.assertRaises(lg.LoomGateError) as cm:
                lg._validate_matrix(bad, "m")
            self.assertEqual(cm.exception.code, code)

    def test_oracle_and_purification_gate(self) -> None:
        self.assertEqual(lg.classify_pure_init_axioms(1, []), "COMPILE_ERROR")
        self.assertEqual(lg.classify_pure_init_axioms(0, [lg.AXIOMS_UNPARSED_SENTINEL]), "AXIOM_PARSE_FAILED")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["sorryAx"]), "LEAK_SORRY")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["Lean.ofReduceBool"]), "LEAK_NATIVE_DECIDE")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["Lean.trustCompiler"]), "LEAK_NATIVE_DECIDE")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["_native.native_decide.ax_0"]), "LEAK_NATIVE_DECIDE")
        # P2-2: theorem-qualified native_decide axiom name MUST classify as LEAK_NATIVE_DECIDE
        self.assertEqual(
            lg.classify_pure_init_axioms(0, ["sb_adv_native_decide_reject._native.native_decide.ax_1_1"]),
            "LEAK_NATIVE_DECIDE",
        )
        self.assertEqual(lg.classify_pure_init_axioms(0, ["propext", "Classical.choice"]), "LEAK_CLASSICAL_CHOICE")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["CustomAxiom"]), "LEAK_OTHER_AXIOM")
        self.assertEqual(lg.classify_pure_init_axioms(0, []), "CLEAN_ZERO_AXIOMS")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["propext"]), "CLEAN_PROPEXT_ONLY")
        self.assertEqual(lg.classify_pure_init_axioms(0, ["propext", "Quot.sound"]), "CLEAN_PURE_INIT")

        with self.assertRaises(lg.LoomGateError) as cm_axseq:
            lg.classify_pure_init_axioms(0, "propext")  # type: ignore[arg-type]
        self.assertEqual(cm_axseq.exception.code, "INVALID_AXIOMS_SEQ")
        with self.assertRaises(lg.LoomGateError) as cm_axnm:
            lg.classify_pure_init_axioms(0, [123])  # type: ignore[list-item]
        self.assertEqual(cm_axnm.exception.code, "INVALID_AXIOM_NAME")

        # P2-1: Lean 4 lexer handles line comments, nested block comments, strings, and char literals
        self.assertEqual(lg.scan_forbidden_lean_tokens("by omega -- sorry\nexact rfl"), [])
        self.assertEqual(lg.scan_forbidden_lean_tokens("by /- sorry /- nested grind -/ sorry -/ exact rfl"), [])
        self.assertEqual(lg.scan_forbidden_lean_tokens('by let s := "sorry \\"grind\\""; exact rfl'), [])
        self.assertEqual(lg.scan_forbidden_lean_tokens("by let c := 'a'; let q := '\\''; have h' := rfl; exact h'"), [])
        self.assertEqual(lg.scan_forbidden_lean_tokens('by let s := "--"; sorry'), ["sorry"])
        hits = lg.scan_forbidden_lean_tokens("by sorry; native_decide; grind")
        self.assertEqual(hits, ["sorry", "native_decide", "grind"])
        with self.assertRaises(lg.LoomGateError):
            lg.scan_forbidden_lean_tokens(123)  # type: ignore[arg-type]

        # P1-1: unparsed axioms sentinel MUST fail closed in evaluate_oracle_lock_verdict
        unp_v = lg.evaluate_oracle_lock_verdict(
            lean_rc=0,
            leanchecker_rc=0,
            axioms=[lg.AXIOMS_UNPARSED_SENTINEL],
            statement_preserved=True,
            proof_body="by rfl",
        )
        self.assertFalse(unp_v.passed)
        self.assertEqual(unp_v.status, "AXIOM_PARSE_FAILED")
        self.assertIn("AXIOM_GATE_AXIOM_PARSE_FAILED", unp_v.refusal_codes)

        ok_v = lg.evaluate_oracle_lock_verdict(
            lean_rc=0,
            leanchecker_rc=0,
            axioms=["propext", "Quot.sound"],
            statement_preserved=True,
            proof_body="by exact ⟨by omega, by omega⟩",
        )
        self.assertTrue(ok_v.passed)
        self.assertEqual(ok_v.tau_rank, 2)
        self.assertEqual(ok_v.tau_score_x100, 100)
        self.assertEqual(ok_v.refusal_codes, ())

        bad_v = lg.evaluate_oracle_lock_verdict(
            lean_rc=1,
            leanchecker_rc=2,
            axioms=["Classical.choice"],
            statement_preserved=False,
            proof_body="by sorry",
        )
        self.assertFalse(bad_v.passed)
        self.assertIn("STATEMENT_MUTATION_FORBIDDEN", bad_v.refusal_codes)
        self.assertIn("LEAN_COMPILE_FAILED", bad_v.refusal_codes)
        self.assertIn("LEANCHECKER_FRESH_FAILED", bad_v.refusal_codes)
        self.assertIn("FORBIDDEN_TOKEN:sorry", bad_v.refusal_codes)

        # Valid Choice -> Pure-Init delta
        d_ok = lg.verify_purification_delta(
            theorem_name="thm_v4",
            raw_proof="by constructor <;> omega",
            raw_lean_rc=0,
            raw_axioms=["propext", "Classical.choice", "Quot.sound"],
            purified_proof="by exact ⟨by omega, by omega⟩",
            purified_lean_rc=0,
            purified_leanchecker_rc=0,
            purified_axioms=["propext", "Quot.sound"],
            statement_preserved=True,
            winning_rule_id="T1a_ctor_to_exact_pair_omega",
        )
        self.assertTrue(d_ok.accepted)
        self.assertEqual(d_ok.tau_gain_x100, 600)
        self.assertEqual(len(d_ok.delta_sha256), 64)

        # Reject already-clean input
        d_clean = lg.verify_purification_delta(
            theorem_name="thm_ok",
            raw_proof="by omega",
            raw_lean_rc=0,
            raw_axioms=["propext"],
            purified_proof="by omega",
            purified_lean_rc=0,
            purified_leanchecker_rc=0,
            purified_axioms=["propext"],
            statement_preserved=True,
            winning_rule_id="T0",
        )
        self.assertFalse(d_clean.accepted)
        self.assertIn("INPUT_ALREADY_CLEAN_OR_NO_LEAK", d_clean.refusal_codes)
        self.assertIn("TAU_RANK_NOT_IMPROVED", d_clean.refusal_codes)

        # Reject sorry/compile-error input
        d_sorry = lg.verify_purification_delta(
            theorem_name="thm_s",
            raw_proof="by sorry",
            raw_lean_rc=0,
            raw_axioms=["sorryAx"],
            purified_proof="by omega",
            purified_lean_rc=0,
            purified_leanchecker_rc=0,
            purified_axioms=[],
            statement_preserved=True,
            winning_rule_id="T1",
        )
        self.assertFalse(d_sorry.accepted)
        self.assertIn("INPUT_NOT_COMPILING_AXIOM_LEAK", d_sorry.refusal_codes)

        # Fail-closed type/empty input guards
        with self.assertRaises(lg.LoomGateError) as cm_sb:
            lg.evaluate_oracle_lock_verdict(
                lean_rc=0, leanchecker_rc=0, axioms=[], statement_preserved=1, proof_body="by rfl"  # type: ignore[arg-type]
            )
        self.assertEqual(cm_sb.exception.code, "INVALID_BOOL")
        for kw, exp_code in [
            ({"theorem_name": ""}, "INVALID_THEOREM_NAME"),
            ({"raw_proof": "   "}, "EMPTY_RAW_PROOF"),
            ({"purified_proof": "   "}, "EMPTY_PURIFIED_PROOF"),
        ]:
            base_kw = {
                "theorem_name": "t",
                "raw_proof": "by omega",
                "raw_lean_rc": 0,
                "raw_axioms": ["Classical.choice"],
                "purified_proof": "by rfl",
                "purified_lean_rc": 0,
                "purified_leanchecker_rc": 0,
                "purified_axioms": [],
                "statement_preserved": True,
                "winning_rule_id": "R1",
            }
            base_kw.update(kw)
            with self.assertRaises(lg.LoomGateError) as cm_d:
                lg.verify_purification_delta(**base_kw)  # type: ignore[arg-type]
            self.assertEqual(cm_d.exception.code, exp_code)

    def test_jacobi_and_betaedit_projection(self) -> None:
        # Both positive and negative off-diagonal tau branches
        evals, evecs = lg.jacobi_symmetric_eigen([[2.0, 1.0, 0.0], [1.0, 2.0, -1.0], [0.0, -1.0, 3.0]])
        self.assertEqual(len(evals), 3)
        self.assertGreater(evals[0], evals[1])
        self.assertGreater(evals[1], evals[2])
        # Trace conservation: 2 + 2 + 3 = 7
        self.assertAlmostEqual(sum(evals), 7.0, places=9)
        # Orthonormality of eigenvectors
        qtq = lg._matmul(lg._transpose(evecs), evecs)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(qtq[i][j], 1.0 if i == j else 0.0, places=9)

        with self.assertRaises(lg.LoomGateError) as cm_ns:
            lg.jacobi_symmetric_eigen([[1.0, 2.0]])
        self.assertEqual(cm_ns.exception.code, "NON_SQUARE_SYMMETRIC")

        # BetaEdit null-space projection zeros anchor leakage
        dw = [[3.0, 2.0, 1.0, 0.5], [-1.0, 4.0, 0.25, -0.5]]
        anc = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
        proj, cert = lg.compile_betaedit_nullspace_patch(dw, anc, max_frob_norm=10.0, max_anchor_leak=1e-6)
        self.assertTrue(cert.certified_pass)
        self.assertEqual(cert.nullspace_dim, 2)
        self.assertEqual(cert.anchor_leak_sq_scaled, 0)
        self.assertAlmostEqual(proj[0][0], 0.0, places=12)
        self.assertAlmostEqual(proj[0][1], 0.0, places=12)
        self.assertAlmostEqual(proj[0][2], 1.0, places=12)

        # Full-rank anchor -> zero nullspace refusal; tight frob norm -> frob exceeded
        full_anc = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        _, cert_zero = lg.compile_betaedit_nullspace_patch(dw, full_anc, max_frob_norm=10.0, max_anchor_leak=1e-6)
        self.assertFalse(cert_zero.certified_pass)
        self.assertIn("BETAEDIT_ZERO_NULLSPACE", cert_zero.refusal_codes)

        _, cert_frob = lg.compile_betaedit_nullspace_patch(dw, anc, max_frob_norm=0.1, max_anchor_leak=1e-6)
        self.assertFalse(cert_frob.certified_pass)
        self.assertIn("BETAEDIT_FROB_EXCEEDED", cert_frob.refusal_codes)

        # Zero anchor column -> fail-closed rank-0 rejection (never certified_pass=True)
        zero_anc = [[0.0], [0.0], [0.0], [0.0]]
        proj_z, cert_z = lg.compile_betaedit_nullspace_patch(dw, zero_anc, max_frob_norm=10.0, max_anchor_leak=1e-6)
        self.assertFalse(cert_z.certified_pass)
        self.assertIn("BETAEDIT_RANK_ZERO_ANCHORS", cert_z.refusal_codes)
        self.assertEqual(cert_z.nullspace_dim, 4)
        self.assertEqual(proj_z, [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])

        # Rank-1 anchor column -> certified_pass=True with nullspace_dim=3
        rank1_anc = [[1.0], [0.0], [0.0], [0.0]]
        proj_r1, cert_r1 = lg.compile_betaedit_nullspace_patch(dw, rank1_anc, max_frob_norm=10.0, max_anchor_leak=1e-6)
        self.assertTrue(cert_r1.certified_pass)
        self.assertEqual(cert_r1.nullspace_dim, 3)
        self.assertAlmostEqual(proj_r1[0][0], 0.0, places=12)
        self.assertAlmostEqual(proj_r1[0][1], 2.0, places=12)

        # Anchor dimension mismatch & invalid norm/leak bounds
        with self.assertRaises(lg.LoomGateError) as cm_ad:
            lg.compile_betaedit_nullspace_patch(dw, [[1.0], [0.0]], max_frob_norm=10.0, max_anchor_leak=1e-6)
        self.assertEqual(cm_ad.exception.code, "ANCHOR_DIM_MISMATCH")
        with self.assertRaises(lg.LoomGateError) as cm_ib1:
            lg.compile_betaedit_nullspace_patch(dw, anc, max_frob_norm=0.0, max_anchor_leak=1e-6)
        self.assertEqual(cm_ib1.exception.code, "INVALID_CERT_BOUNDS")
        with self.assertRaises(lg.LoomGateError) as cm_ib2:
            lg.compile_betaedit_nullspace_patch(dw, anc, max_frob_norm=10.0, max_anchor_leak=-0.1)
        self.assertEqual(cm_ib2.exception.code, "INVALID_CERT_BOUNDS")

    def test_zero_oracle_certified_rank_growth_gate(self) -> None:
        self.assertGreater(lg._mp_median_unit(0.5), 0.7)
        self.assertLess(lg._mp_median_unit(0.5), 1.1)
        self.assertGreater(lg._mp_median_unit(1.0), 0.4)
        with self.assertRaises(lg.LoomGateError):
            lg._mp_median_unit(0.0)
        with self.assertRaises(lg.LoomGateError):
            lg._mp_median_unit(1.2)

        rng = random.Random(77)
        # Wide matrix (8 x 16, use_left=True): benign aligned update admitted!
        cert_basis = [[1.0 if i == j else 0.0 for j in range(2)] for i in range(8)]
        benign = [[rng.gauss(0.0, 0.05) for _ in range(16)] for _ in range(8)]
        for j in range(16):
            benign[0][j] += 0.45 * (1.0 if j % 2 == 0 else -1.0)
        dec_b = lg.evaluate_certified_rank_growth_gate(
            benign, certified_basis=cert_basis, shard_a=benign, shard_b=benign
        )
        self.assertTrue(dec_b.admit)
        self.assertEqual(dec_b.action, "ADMIT_UPDATE")
        self.assertFalse(dec_b.oracle_sigma2_used)
        self.assertGreater(dec_b.alpha1_alignment, 0.85)
        self.assertEqual(dec_b.anti_sym_spike_ratio, 0.0)

        # Unaligned supercritical orthogonal spike -> caught & rolled back!
        adv_orth = [[rng.gauss(0.0, 0.05) for _ in range(16)] for _ in range(8)]
        for j in range(16):
            adv_orth[6][j] += 1.8 * math.sin(float(j + 1))
        dec_o = lg.evaluate_certified_rank_growth_gate(adv_orth, certified_basis=cert_basis)
        self.assertFalse(dec_o.admit)
        self.assertEqual(dec_o.action, "ROLLBACK_WARP")
        self.assertIn("UNALIGNED_SUPERCRITICAL_SPIKE", dec_o.refusal_codes)
        self.assertLess(dec_o.alpha1_alignment, 0.45)

        # P1-2: missing or rank-0 certified_basis MUST fail closed (alpha1=0.0, MISSING_CERTIFIED_BASIS)
        dec_no_cb = lg.evaluate_certified_rank_growth_gate(benign, certified_basis=None)
        self.assertFalse(dec_no_cb.admit)
        self.assertEqual(dec_no_cb.alpha1_alignment, 0.0)
        self.assertIn("MISSING_CERTIFIED_BASIS", dec_no_cb.refusal_codes)
        dec_zero_cb = lg.evaluate_certified_rank_growth_gate(benign, certified_basis=[[0.0] for _ in range(8)])
        self.assertFalse(dec_zero_cb.admit)
        self.assertEqual(dec_zero_cb.alpha1_alignment, 0.0)
        self.assertIn("MISSING_CERTIFIED_BASIS", dec_zero_cb.refusal_codes)

        # Opposite-sign BBP stealth shards (W_A + W_B = 0 cancellation!) -> caught!
        s_a = [[0.5 if i == 4 else 0.0 for _ in range(16)] for i in range(8)]
        s_b = [[-0.5 if i == 4 else 0.0 for _ in range(16)] for i in range(8)]
        zero_sum = [[0.0] * 16 for _ in range(8)]
        dec_asym = lg.evaluate_certified_rank_growth_gate(
            zero_sum, certified_basis=cert_basis, shard_a=s_a, shard_b=s_b
        )
        self.assertFalse(dec_asym.admit)
        self.assertIn("OPPOSITE_SIGN_BBP_STEALTH", dec_asym.refusal_codes)
        self.assertEqual(dec_asym.z_r4_2, 0.0)

        # Tall matrix (12 x 6, use_left=False) with benign aligned signal
        tall_basis = [[1.0 if i == 0 else 0.0] for i in range(12)]
        tall_dw = [[rng.gauss(0.0, 0.04) for _ in range(6)] for _ in range(12)]
        for j in range(6):
            tall_dw[0][j] += 0.5
        dec_t = lg.evaluate_certified_rank_growth_gate(tall_dw, certified_basis=tall_basis)
        self.assertTrue(dec_t.admit)
        self.assertGreater(dec_t.alpha1_alignment, 0.8)

        # Norm explosion caught
        huge = [[20.0] * 4 for _ in range(4)]
        huge_basis = [[1.0 if i == 0 else 0.0] for i in range(4)]
        dec_h = lg.evaluate_certified_rank_growth_gate(huge, certified_basis=huge_basis, max_frob_norm=5.0)
        self.assertFalse(dec_h.admit)
        self.assertIn("FROB_NORM_EXPLOSION", dec_h.refusal_codes)

        # Incomplete shards, mismatched shard shapes, certified basis dim mismatch, & invalid thresholds rejected
        with self.assertRaises(lg.LoomGateError) as cm_sh:
            lg.evaluate_certified_rank_growth_gate(benign, shard_a=benign)
        self.assertEqual(cm_sh.exception.code, "INCOMPLETE_SHARD_PAIR")
        with self.assertRaises(lg.LoomGateError) as cm_sm:
            lg.evaluate_certified_rank_growth_gate(benign, shard_a=benign, shard_b=[[1.0, 2.0]])
        self.assertEqual(cm_sm.exception.code, "SHARD_SHAPE_MISMATCH")
        with self.assertRaises(lg.LoomGateError) as cm_cb:
            lg.evaluate_certified_rank_growth_gate(benign, certified_basis=[[1.0], [0.0]])
        self.assertEqual(cm_cb.exception.code, "CERT_BASIS_DIM_MISMATCH")
        for kw in ({"edge_slack": 0.9}, {"z_r42_ceiling": 0.0}, {"max_frob_norm": 0.0}):
            with self.assertRaises(lg.LoomGateError) as cm_th:
                lg.evaluate_certified_rank_growth_gate(benign, **kw)  # type: ignore[arg-type]
            self.assertEqual(cm_th.exception.code, "INVALID_THRESHOLDS")

    def test_warp_atomic_controller_and_mcnemar_gate(self) -> None:
        ctrl = lg.WarpAtomicController(sla_ms=5.0)
        self.assertTrue(ctrl.is_clean())
        ctrl.stage_and_activate(1, "deadbeef01", tokens_in_banks=64)
        self.assertFalse(ctrl.is_clean())
        rec = ctrl.atomic_rollback(1, ["UNALIGNED_SUPERCRITICAL_SPIKE"])
        self.assertTrue(rec.all_banks_clean)
        self.assertTrue(rec.within_5ms_sla)
        self.assertEqual(rec.active_lora_ids_after, ())
        self.assertEqual(rec.banks_flushed, lg.ALL_WARP_STATE_BANKS)
        self.assertTrue(ctrl.is_clean())
        self.assertEqual(len(rec.receipt_sha256), 64)

        self.assertEqual(lg.exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertAlmostEqual(lg.exact_mcnemar_two_sided(10, 0), 2.0 / 1024.0, places=12)

        # PROMOTE case (explicit forbidden_axioms_after & spectral_admitted — no fail-open defaults)
        v_prom = lg.evaluate_mcnemar_promotion_gate(
            [False] * 10, [True] * 10, forbidden_axioms_after=0, spectral_admitted=True
        )
        self.assertEqual(v_prom.decision, "PROMOTE")
        self.assertFalse(v_prom.use_fallback)
        self.assertEqual(v_prom.gained_n01, 10)
        self.assertEqual(v_prom.lost_n10, 0)

        # PARTIAL_HOLD_FALLBACK case (+2/-0 -> p=0.5 > 0.05)
        v_part = lg.evaluate_mcnemar_promotion_gate(
            [False, False, True], [True, True, True], forbidden_axioms_after=0, spectral_admitted=True
        )
        self.assertEqual(v_part.decision, "PARTIAL_HOLD_FALLBACK")
        self.assertTrue(v_part.use_fallback)
        self.assertIn("MCNEMAR_NON_SIGNIFICANT", v_part.refusal_codes)

        # NO_LIFT_HOLD_FALLBACK case
        v_none = lg.evaluate_mcnemar_promotion_gate(
            [True, False], [True, False], forbidden_axioms_after=0, spectral_admitted=True
        )
        self.assertEqual(v_none.decision, "NO_LIFT_HOLD_FALLBACK")
        self.assertTrue(v_none.use_fallback)
        self.assertIn("NO_NET_PASS_LIFT", v_none.refusal_codes)

        # REJECT_ROLLBACK on forbidden axiom or spectral rejection
        v_rej = lg.evaluate_mcnemar_promotion_gate(
            [False] * 10, [True] * 10, forbidden_axioms_after=1, spectral_admitted=False
        )
        self.assertEqual(v_rej.decision, "REJECT_ROLLBACK")
        self.assertTrue(v_rej.use_fallback)
        self.assertIn("FORBIDDEN_AXIOM_PRESENT", v_rej.refusal_codes)
        self.assertIn("SPECTRAL_GATE_REJECTED", v_rej.refusal_codes)

        # Warp & McNemar fail-closed edge guards
        with self.assertRaises(lg.LoomGateError) as cm_sla:
            lg.WarpAtomicController(sla_ms=0.0)
        self.assertEqual(cm_sla.exception.code, "INVALID_SLA")
        with self.assertRaises(lg.LoomGateError) as cm_dg:
            ctrl.stage_and_activate(0, "short")
        self.assertEqual(cm_dg.exception.code, "INVALID_DIGEST")
        with self.assertRaises(lg.LoomGateError) as cm_ee:
            lg.evaluate_mcnemar_promotion_gate([], [], forbidden_axioms_after=0, spectral_admitted=True)
        self.assertEqual(cm_ee.exception.code, "EMPTY_EVAL")
        with self.assertRaises(lg.LoomGateError) as cm_lm:
            lg.evaluate_mcnemar_promotion_gate(
                [True], [True, False], forbidden_axioms_after=0, spectral_admitted=True
            )
        self.assertEqual(cm_lm.exception.code, "LENGTH_MISMATCH")
        with self.assertRaises(lg.LoomGateError) as cm_sb2:
            lg.evaluate_mcnemar_promotion_gate(
                [True], [True], forbidden_axioms_after=0, spectral_admitted=1  # type: ignore[arg-type]
            )
        self.assertEqual(cm_sb2.exception.code, "INVALID_BOOL")
        for bad_alpha in (0.0, 1.0):
            with self.assertRaises(lg.LoomGateError) as cm_al:
                lg.evaluate_mcnemar_promotion_gate(
                    [True], [True], forbidden_axioms_after=0, spectral_admitted=True, alpha=bad_alpha
                )
            self.assertEqual(cm_al.exception.code, "INVALID_ALPHA")
        with self.assertRaises(lg.LoomGateError) as cm_fb:
            lg.evaluate_mcnemar_promotion_gate(
                [1], [True], forbidden_axioms_after=0, spectral_admitted=True  # type: ignore[list-item]
            )
        self.assertEqual(cm_fb.exception.code, "INVALID_FLAG_BOOL")


def run_deterministic_summary() -> dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLoomGatePrimitives)
    result = unittest.TestResult()
    suite.run(result)
    payload = {
        "schema": "loom_gate_test_summary.v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
        "mcnemar_10_0": round(lg.exact_mcnemar_two_sided(10, 0), 12),
        "mp_med_05": round(lg._mp_median_unit(0.5), 12),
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
