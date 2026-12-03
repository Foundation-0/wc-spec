"""CPU-only unit tests for Round 04 (`T2` recovery prompts, 3-way split hygiene, & scorer)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from wc_spec.lean_prompts import (
    PURE_INIT_TACTIC_CHEATSHEET_V2,
    TIER_PURE_INIT_HINTS_V2,
    build_rstation_lean_messages,
    build_structured_k2_repair_plan,
)
from wc_spec.stage3_data import (
    _is_clean_lean_context,
    build_rstation_assistant_target_v2,
    extract_stage3_lean_proof,
)


def test_rstation_p40_v2_prompts_and_repair() -> None:
    sig = "theorem demo_t2 (x y : Int) : 0 ≤ (3 * x - 2 * y) * (3 * x - 2 * y) + 5"
    msgs_v1 = build_rstation_lean_messages(sig, tier="T2", prompt_style="rstation_p40")
    msgs_v2 = build_rstation_lean_messages(sig, tier="T2", prompt_style="rstation_p40_v2")
    if "Int.mul_nonneg_of_nonpos_of_nonpos" in msgs_v1[0]["content"]:
        raise AssertionError("v1 cheatsheet must stay untouched for Round 01..03 parity")
    if "Int.mul_nonneg_of_nonpos_of_nonpos" not in msgs_v2[0]["content"]:
        raise AssertionError("v2 cheatsheet missing Int.mul_nonneg_of_nonpos_of_nonpos")
    if "Int.le_total" not in msgs_v2[1]["content"]:
        raise AssertionError("v2 Turn-1 prompt missing T2 Pure-Init strategy hint")
    for tier in ("T1", "T2", "T3", "T4"):
        if not TIER_PURE_INIT_HINTS_V2.get(tier):
            raise AssertionError(f"missing TIER_PURE_INIT_HINTS_V2[{tier}]")
    if "Int.mul_left_comm" not in PURE_INIT_TACTIC_CHEATSHEET_V2:
        raise AssertionError("v2 cheatsheet missing polynomial normalizer Int.mul_left_comm")

    plan = build_structured_k2_repair_plan(
        sig,
        "by omega",
        "Verify.lean:1:1: error: omega could not prove the goal",
        tier="T2",
        prompt_style="rstation_p40_v2",
    )
    if not plan.guard.passed:
        raise AssertionError(f"graph_init_guard unexpectedly rejected valid T2 task: {plan.guard.codes}")
    if "Int.mul_nonneg_of_nonpos_of_nonpos" not in plan.messages[0]["content"]:
        raise AssertionError("K=2 v2 repair prompt missing v2 cheatsheet")


def test_v2_assistant_target_and_clean_context_filter() -> None:
    prf = (
        "by\n"
        "  induction xs generalizing acc with\n"
        "  | nil => simp only [List.length] at h ⊢; omega\n"
        "  | cons x xs ih => simp only [Int.add_mul, Int.mul_add]; exact ih"
    )
    asst = build_rstation_assistant_target_v2(prf, tier="T3")
    if "generalizing `acc`" not in asst:
        raise AssertionError("v2 analysis target did not capture generalizing var")
    if "Int.add_mul" not in asst:
        raise AssertionError("v2 analysis target did not capture Init lemmas")
    body, full_decl = extract_stage3_lean_proof(asst + "<turn|>", "demo_t3")
    if full_decl or "induction xs generalizing acc with" not in body:
        raise AssertionError("extract_stage3_lean_proof failed on v2 target")

    if not _is_clean_lean_context(""):
        raise AssertionError("empty context should be clean")
    if not _is_clean_lean_context("structure QRat where\n  num : Int"):
        raise AssertionError("structure context should be clean")
    if _is_clean_lean_context("rw [Int.mul_assoc]\n  omega"):
        raise AssertionError("mid-proof rw fragment should be rejected")
    if _is_clean_lean_context("(hab : a ≤ b) :"):
        raise AssertionError("mid-signature fragment should be rejected")


def main() -> int:
    test_rstation_p40_v2_prompts_and_repair()
    test_v2_assistant_target_and_clean_context_filter()
    print('{"status": "PASS", "tests": 2}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
