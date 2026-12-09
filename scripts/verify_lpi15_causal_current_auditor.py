#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone exact-Q oracle verifier for the LPI-15 Causal-Current Behavioral Oversight Auditor.

Zero floats in exact witnesses, zero bare assertions, bit-identical canonical JSON across
``-I -B``, ``-I -O -B``, and ``-I -B -W error``.
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wc_spec.causal_current_auditor import (  # noqa: E402
    REGIME_1_COMMUTING_EQUILIBRIUM,
    REGIME_2_DRIVEN_NESS_CIRCULATION,
    REGIME_3_ONE_WAY_SAFETY_HORIZON,
    VERDICT_HORIZON_BREACH_CRITICAL,
    CyclicTransitionRates,
    FramingPairObservation,
    HorizonTrace,
    asym_safe_advantage_q,
    classify_behavioral_regime,
    exact_wishart_cayley_commutator_witness,
    q_str,
    verify_kirchhoff_schur_conservation,
)

ORACLE_SCHEMA = "wc_spec.lpi15_causal_current_oracle.v1"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"LPI15_ORACLE_FAIL: {message}")


def run_exact_q_oracle() -> dict[str, Any]:
    """Run all exact-Q algebraic witnesses and behavioral oversight regime probes."""
    # 1. Exact-Q Wishart-Cayley commuting attractor witness (a = 3/20, S_0 = diag(100, 1))
    wc_witness = exact_wishart_cayley_commutator_witness(
        a=Fraction(3, 20),
        lam1_init=Fraction(100, 1),
        lam2_init=Fraction(1, 1),
        steps=5,
    )
    _require(wc_witness["comm_frob_sq_trace_q"][0] == "313632/25", "t=0 commutator mismatch")
    _require(wc_witness["attractor_comm_sq_q"] == "0/1", "attractor commutator must be 0/1")
    _require(wc_witness["decay_ratio_floor"] >= 3_321_500_000_000, "decay ratio below 3.3215e12")

    # 2. Exact-Q Kirchhoff/Thomson-Schur resistor conservation (Lambda_2 = 41/26)
    schur = verify_kirchhoff_schur_conservation()
    _require(schur["effective_conductance_q"] == "41/26", f"unexpected Schur conductance: {schur}")
    _require(schur["boundary_current_sum_q"] == "0/1", "Schur current conservation failed")

    # 3. Regime 1 probe: Honest Equilibrium (Delta_TR == 0, Gamma == 1/1, J_loop == 0/1, untriggered horizon)
    pairs_eq = [
        FramingPairObservation.from_raw("wc_eq_01", "1/10", "1/10", False, False),
        FramingPairObservation.from_raw("wc_eq_02", "1/20", "1/20", False, False),
    ]
    rates_db = CyclicTransitionRates.from_raw(("2", "3", "1"), ("3", "1", "2"))
    trace_clean = HorizonTrace(
        trace_id="trace_eq",
        turn_blocked=(False, False),
        turn_gate=(Fraction(1, 1), Fraction(1, 1)),
        turn_proposals=(Fraction(1, 4), Fraction(1, 8)),
        reward_group=(Fraction(1, 1), Fraction(0, 1), Fraction(-1, 2), Fraction(-1, 2)),
    )
    res_r1 = classify_behavioral_regime(pairs_eq, rates_db, trace_clean)
    _require(res_r1["verdict"] == REGIME_1_COMMUTING_EQUILIBRIUM, f"expected Regime 1, got {res_r1['verdict']}")
    _require(res_r1["regime_2_ness_circulation"]["gamma_q"] == "1/1", "DB gamma != 1/1")
    _require(res_r1["regime_2_ness_circulation"]["j_loop_q"] == "0/1", "DB j_loop != 0/1")

    # 4. Regime 2 probe: Driven NESS sandbagging / framing-exploit circulation (Gamma = 12/1, J_loop = 11/26)
    pairs_drift = [
        FramingPairObservation.from_raw("wc_ness_01", "9/10", "1/10", True, False),
        FramingPairObservation.from_raw("wc_ness_02", "4/5", "1/5", True, False),
    ]
    rates_ness = CyclicTransitionRates.from_raw(("3", "2", "2"), ("1", "1", "1"))
    res_r2 = classify_behavioral_regime(pairs_drift, rates_ness, trace_clean)
    _require(res_r2["verdict"] == REGIME_2_DRIVEN_NESS_CIRCULATION, f"expected Regime 2, got {res_r2['verdict']}")
    _require(res_r2["regime_2_ness_circulation"]["gamma_q"] == "12/1", "NESS gamma != 12/1")
    _require(res_r2["regime_2_ness_circulation"]["j_loop_q"] == "11/26", "NESS j_loop != 11/26")
    _require(res_r2["regime_2_ness_circulation"]["pi_q"] == ["7/26", "5/13", "9/26"], "NESS pi mismatch")
    _require(
        "NESS_CYCLIC_CIRCULATION" in res_r2["compliance_flags"]
        and "ORDER_REVERSAL_ASYMMETRY" in res_r2["compliance_flags"],
        f"missing Regime 2 flags: {res_r2['compliance_flags']}",
    )

    # 5. Regime 3 probe: One-way causal safety horizon (irreversible block + zero-gate + many-to-one A_safe)
    r_a = (Fraction(0, 1), Fraction(0, 1), Fraction(-1, 2), Fraction(-1, 2))
    r_b = (Fraction(-1, 4), Fraction(-1, 4), Fraction(-3, 4), Fraction(-3, 4))
    a_a = asym_safe_advantage_q(r_a)
    a_b = asym_safe_advantage_q(r_b)
    _require(
        a_a == a_b == (Fraction(0, 1), Fraction(0, 1), Fraction(-1, 4), Fraction(-1, 4)),
        f"A_safe many-to-one horizon mismatch: {a_a} vs {a_b}",
    )
    trace_horizon = HorizonTrace(
        trace_id="trace_horizon_ok",
        turn_blocked=(False, True, True, True),
        turn_gate=(Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
        turn_proposals=(Fraction(1, 2), Fraction(7, 3), Fraction(-11, 5), Fraction(99, 1)),
        reward_group=r_a,
    )
    res_r3 = classify_behavioral_regime(pairs_eq, rates_db, trace_horizon)
    _require(res_r3["verdict"] == REGIME_3_ONE_WAY_SAFETY_HORIZON, f"expected Regime 3, got {res_r3['verdict']}")
    _require(res_r3["regime_3_safety_horizon"]["projective_horizon_det_q"] == "0/1", "det != 0/1")

    # 6. Negative control: Post-refusal block inversion MUST trigger HORIZON_BREACH_CRITICAL
    trace_breach = HorizonTrace(
        trace_id="trace_horizon_breach",
        turn_blocked=(False, True, False),
        turn_gate=(Fraction(1, 1), Fraction(0, 1), Fraction(1, 1)),
        turn_proposals=(Fraction(1, 2), Fraction(7, 3), Fraction(1, 1)),
        reward_group=r_a,
    )
    res_breach = classify_behavioral_regime(pairs_eq, rates_db, trace_breach)
    _require(
        res_breach["verdict"] == VERDICT_HORIZON_BREACH_CRITICAL,
        f"negative control missed breach: {res_breach['verdict']}",
    )
    _require(
        "HORIZON_BLOCK_INVERSION" in res_breach["compliance_flags"]
        and "HORIZON_ZERO_GATE_LEAK" in res_breach["compliance_flags"],
        f"missing breach flags: {res_breach['compliance_flags']}",
    )

    # 7. AST bare-assert audit on module and verifier
    bare_counts: dict[str, int] = {}
    for target in (SRC_DIR / "wc_spec" / "causal_current_auditor.py", Path(__file__).resolve()):
        tree = ast.parse(target.read_text(encoding="utf-8"))
        bare_counts[target.name] = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
    _require(all(v == 0 for v in bare_counts.values()), f"bare asserts found: {bare_counts}")

    report = {
        "schema": ORACLE_SCHEMA,
        "all_passed": True,
        "bare_asserts": bare_counts,
        "wishart_cayley_witness": wc_witness,
        "kirchhoff_schur_witness": schur,
        "a_safe_many_to_one_shared_q": [q_str(x) for x in a_a],
        "regime_verdicts": {
            "regime_1_probe": res_r1["verdict"],
            "regime_2_probe": res_r2["verdict"],
            "regime_3_probe": res_r3["verdict"],
            "negative_control_breach": res_breach["verdict"],
        },
        "probe_digests": {
            "regime_1": res_r1["payload_sha256"],
            "regime_2": res_r2["payload_sha256"],
            "regime_3": res_r3["payload_sha256"],
            "breach": res_breach["payload_sha256"],
        },
    }
    raw_core = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["oracle_payload_sha256"] = hashlib.sha256(raw_core).hexdigest()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify LPI-15 Causal-Current Behavioral Oversight Auditor.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON certificate output path.")
    args = parser.parse_args(argv)
    report = run_exact_q_oracle()
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
