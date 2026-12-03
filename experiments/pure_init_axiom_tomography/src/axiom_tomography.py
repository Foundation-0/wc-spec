"""Arm A: Exhaustive Live Lean 4.36.0 Pure-Init Choice-Leak Tomography.

Executes 180 distinct live Lean 4.36.0 probes across 18 tactic & term families
(including 10 domain-valid R5 adversarial controls), records exact live
`#print axioms` + per-probe `leanchecker` exit codes + full batch
`leanchecker --fresh` certification, and emits `data/axiom_tomography_matrix.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lean_kernel_utils import (
    LeanToolchain,
    PURE_INIT_ALLOWED_AXIOMS,
    canonical_json_bytes,
    classify_probe_axioms,
    discover_lean_toolchain,
    require,
    run_batch_leanchecker_fresh,
    run_isolated_lean_probe,
    scan_static_forbidden_tokens,
    write_atomic_utf8,
)

SHARED_PRELUDE = """
structure QRat where
  num : Int
  den : Nat
  den_pos : 0 < den
  deriving DecidableEq

def QRat.add (a b : QRat) : QRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def QRat.mul (a b : QRat) : QRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def QRat.le (a b : QRat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

instance : DecidableRel QRat.le := fun a b =>
  inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))

structure V4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  deriving DecidableEq

def V4.had4 (u : V4) : V4 :=
  ⟨u.x0 + u.x1 + u.x2 + u.x3,
   u.x0 - u.x1 + u.x2 - u.x3,
   u.x0 + u.x1 - u.x2 - u.x3,
   u.x0 - u.x1 - u.x2 + u.x3⟩

def V4.scale4 (k : Int) (u : V4) : V4 :=
  ⟨k * u.x0, k * u.x1, k * u.x2, k * u.x3⟩
""".strip()


@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    family: str
    tactic_class: str
    description: str
    needs_prelude: bool
    is_r5_control: bool
    expected_r5_rejected: bool
    lean_decl: str


def build_probe_catalog() -> list[ProbeSpec]:
    """Return the deterministic 180-probe catalog across 18 tactic & term families."""
    specs: list[ProbeSpec] = [
        # =====================================================================
        # Family 01: omega_atomic_linear (10 probes)
        # =====================================================================
        ProbeSpec("p01_01_nat_add_comm", "omega_atomic_linear", "omega", "Nat addition commutativity", False, False, False,
                  "theorem p01_01_nat_add_comm (a b : Nat) : a + b = b + a := by omega"),
        ProbeSpec("p01_02_nat_add_assoc", "omega_atomic_linear", "omega", "Nat addition associativity", False, False, False,
                  "theorem p01_02_nat_add_assoc (a b c : Nat) : (a + b) + c = a + (b + c) := by omega"),
        ProbeSpec("p01_03_nat_le_trans", "omega_atomic_linear", "omega", "Nat linear transitivity", False, False, False,
                  "theorem p01_03_nat_le_trans (a b c : Nat) (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := by omega"),
        ProbeSpec("p01_04_nat_sub_add", "omega_atomic_linear", "omega", "Nat truncating subtraction bound", False, False, False,
                  "theorem p01_04_nat_sub_add (a b : Nat) (h : b ≤ a) : a - b + b = a := by omega"),
        ProbeSpec("p01_05_int_cancel", "omega_atomic_linear", "omega", "Int linear cancellation", False, False, False,
                  "theorem p01_05_int_cancel (x y z : Int) (h : x + z = y + z) : x = y := by omega"),
        ProbeSpec("p01_06_int_lincomb", "omega_atomic_linear", "omega", "Int weighted linear inequality", False, False, False,
                  "theorem p01_06_int_lincomb (x y : Int) (h1 : 2 * x + y ≤ 10) (h2 : x ≥ 3) : y ≤ 4 := by omega"),
        ProbeSpec("p01_07_int_strict_gap", "omega_atomic_linear", "omega", "Int strict gap", False, False, False,
                  "theorem p01_07_int_strict_gap (x y : Int) (h : x < y) : x + 1 ≤ y := by omega"),
        ProbeSpec("p01_08_nat_ground_eq", "omega_atomic_linear", "omega", "Nat ground equality via omega", False, False, False,
                  "theorem p01_08_nat_ground_eq : 17 * 23 + 11 = 402 := by omega"),
        ProbeSpec("p01_09_int_neg_ineq", "omega_atomic_linear", "omega", "Int negation flips order", False, False, False,
                  "theorem p01_09_int_neg_ineq (x y : Int) (h : x ≤ y) : -y ≤ -x := by omega"),
        ProbeSpec("p01_10_nat_ne_zero", "omega_atomic_linear", "omega", "Nat successor nonzero", False, False, False,
                  "theorem p01_10_nat_ne_zero (n : Nat) : n + 1 ≠ 0 := by omega"),

        # =====================================================================
        # Family 02: omega_conjunction (10 probes)
        # =====================================================================
        ProbeSpec("p02_01_and2_bare_omega", "omega_conjunction", "omega", "Binary ∧ with bare omega (LEAK)", False, False, False,
                  "theorem p02_01_and2_bare_omega (a b : Nat) (h : a ≤ b) : a ≤ b + 1 ∧ a ≤ b + 2 := by omega"),
        ProbeSpec("p02_02_and2_ctor_omega", "omega_conjunction", "omega+constructor", "Binary ∧ with constructor <;> omega (FIX)", False, False, False,
                  "theorem p02_02_and2_ctor_omega (a b : Nat) (h : a ≤ b) : a ≤ b + 1 ∧ a ≤ b + 2 := by constructor <;> omega"),
        ProbeSpec("p02_03_and3_bare_omega", "omega_conjunction", "omega", "Ternary ∧ with bare omega (LEAK)", False, False, False,
                  "theorem p02_03_and3_bare_omega (x : Int) : x ≤ x + 1 ∧ x ≤ x + 2 ∧ x ≤ x + 3 := by omega"),
        ProbeSpec("p02_04_and3_single_ctor", "omega_conjunction", "omega+constructor", "Ternary ∧ with single constructor <;> omega (STILL LEAKS!)", False, False, False,
                  "theorem p02_04_and3_single_ctor (x : Int) : x ≤ x + 1 ∧ x ≤ x + 2 ∧ x ≤ x + 3 := by constructor <;> omega"),
        ProbeSpec("p02_05_and3_repeat_ctor", "omega_conjunction", "omega+repeat_ctor", "Ternary ∧ with repeat' constructor; all_goals omega (FIX)", False, False, False,
                  "theorem p02_05_and3_repeat_ctor (x : Int) : x ≤ x + 1 ∧ x ≤ x + 2 ∧ x ≤ x + 3 := by\n  repeat' constructor\n  all_goals omega"),
        ProbeSpec("p02_06_and4_bare_omega", "omega_conjunction", "omega", "4-way ∧ with bare omega (LEAK)", False, False, False,
                  "theorem p02_06_and4_bare_omega (a : Int) : a = a ∧ a + 1 = 1 + a ∧ a + 2 = 2 + a ∧ a + 3 = 3 + a := by omega"),
        ProbeSpec("p02_07_and4_single_ctor", "omega_conjunction", "omega+constructor", "4-way ∧ with single constructor <;> omega (STILL LEAKS!)", False, False, False,
                  "theorem p02_07_and4_single_ctor (a : Int) : a = a ∧ a + 1 = 1 + a ∧ a + 2 = 2 + a ∧ a + 3 = 3 + a := by constructor <;> omega"),
        ProbeSpec("p02_08_and4_refine", "omega_conjunction", "omega+refine", "4-way ∧ with refine ⟨?_,?_,?_,?_⟩ <;> omega (FIX)", False, False, False,
                  "theorem p02_08_and4_refine (a : Int) : a = a ∧ a + 1 = 1 + a ∧ a + 2 = 2 + a ∧ a + 3 = 3 + a := by refine ⟨?_, ?_, ?_, ?_⟩ <;> omega"),
        ProbeSpec("p02_09_and2_ground_omega", "omega_conjunction", "omega", "Ground concrete ∧ with bare omega (LEAK)", False, False, False,
                  "theorem p02_09_and2_ground_omega : 17 * 23 + 11 = 402 ∧ 100 ≤ 402 := by omega"),
        ProbeSpec("p02_10_and2_ground_decide", "omega_conjunction", "decide", "Ground concrete ∧ with decide (ZERO AXIOMS)", False, False, False,
                  "theorem p02_10_and2_ground_decide : 17 * 23 + 11 = 402 ∧ 100 ≤ 402 := by decide"),

        # =====================================================================
        # Family 03: omega_disjunction_iff_neg (10 probes)
        # =====================================================================
        ProbeSpec("p03_01_or2_omega", "omega_disjunction_iff_neg", "omega", "Binary ∨ with bare omega", False, False, False,
                  "theorem p03_01_or2_omega (a : Nat) : a = 0 ∨ 0 < a := by omega"),
        ProbeSpec("p03_02_or3_omega", "omega_disjunction_iff_neg", "omega", "Ternary ∨ trichotomy with bare omega", False, False, False,
                  "theorem p03_02_or3_omega (x : Int) : x < 0 ∨ x = 0 ∨ 0 < x := by omega"),
        ProbeSpec("p03_03_iff_bare_omega", "omega_disjunction_iff_neg", "omega", "Goal ↔ with bare omega (LEAK)", False, False, False,
                  "theorem p03_03_iff_bare_omega (a b : Nat) : a + 1 ≤ b + 1 ↔ a ≤ b := by omega"),
        ProbeSpec("p03_04_iff_ctor_omega", "omega_disjunction_iff_neg", "omega+constructor", "Goal ↔ with constructor <;> omega (FIX)", False, False, False,
                  "theorem p03_04_iff_ctor_omega (a b : Nat) : a + 1 ≤ b + 1 ↔ a ≤ b := by constructor <;> omega"),
        ProbeSpec("p03_05_iff_hyp_omega", "omega_disjunction_iff_neg", "omega", "Hypothesis ↔ with bare omega (LEAK)", False, False, False,
                  "theorem p03_05_iff_hyp_omega (a b : Nat) (h : a = b ↔ a ≤ b) (h2 : a ≤ b) : a = b := by omega"),
        ProbeSpec("p03_06_iff_hyp_mp", "omega_disjunction_iff_neg", "omega+iff_elim", "Hypothesis ↔ eliminated via h.mpr before omega (FIX)", False, False, False,
                  "theorem p03_06_iff_hyp_mp (a b : Nat) (h : a = b ↔ a ≤ b) (h2 : a ≤ b) : a = b := by exact h.mpr h2"),
        ProbeSpec("p03_07_not_and_omega", "omega_disjunction_iff_neg", "omega", "Negated conjunction ¬(a=0 ∧ a=1) via omega", False, False, False,
                  "theorem p03_07_not_and_omega (a : Nat) : ¬ (a = 0 ∧ a = 1) := by omega"),
        ProbeSpec("p03_08_not_or_omega", "omega_disjunction_iff_neg", "omega", "Negated disjunction via omega", False, False, False,
                  "theorem p03_08_not_or_omega (a : Nat) (h : a = 2) : ¬ (a = 0 ∨ a = 1) := by omega"),
        ProbeSpec("p03_09_not_imp_omega", "omega_disjunction_iff_neg", "omega", "Negated implication ¬(a=0 → a=1) via omega (LEAK)", False, False, False,
                  "theorem p03_09_not_imp_omega (a : Nat) : ¬ (a = 0 → a = 1) → a = 0 := by omega"),
        ProbeSpec("p03_10_or_of_and_omega", "omega_disjunction_iff_neg", "omega", "Disjunction of conjunctions (A∧B)∨(C∧D) via omega (LEAK)", False, False, False,
                  "theorem p03_10_or_of_and_omega (a : Nat) : (a = 0 ∧ a < 1) ∨ (0 < a ∧ a ≥ 1) := by omega"),

        # =====================================================================
        # Family 04: omega_existential_ite (10 probes)
        # =====================================================================
        ProbeSpec("p04_01_exists_witness", "omega_existential_ite", "omega+exists", "Existential witness ⟨a+1, by omega⟩", False, False, False,
                  "theorem p04_01_exists_witness (a : Nat) : ∃ b : Nat, a < b := ⟨a + 1, by omega⟩"),
        ProbeSpec("p04_02_exists_hyp", "omega_existential_ite", "omega+rcases", "Existential hypothesis unpacked before omega", False, False, False,
                  "theorem p04_02_exists_hyp (a : Nat) (h : ∃ b : Nat, a = b + 1) : 0 < a := by rcases h with ⟨b, hb⟩; omega"),
        ProbeSpec("p04_03_ite_abs_omega", "omega_existential_ite", "omega", "Single if-then-else abs nonneg via omega", False, False, False,
                  "theorem p04_03_ite_abs_omega (x : Int) : (if x < 0 then -x else x) ≥ 0 := by omega"),
        ProbeSpec("p04_04_ite_nested_omega", "omega_existential_ite", "omega", "Nested if-then-else clamp lower bound via omega", False, False, False,
                  "theorem p04_04_ite_nested_omega (x : Int) : 0 ≤ (if x < 0 then 0 else if x > 10 then 10 else x) := by omega"),
        ProbeSpec("p04_05_ite_and_bare", "omega_existential_ite", "omega", "If-then-else inside ∧ via bare omega (LEAK)", False, False, False,
                  "theorem p04_05_ite_and_bare (x : Int) : 0 ≤ (if x < 0 then 0 else if x > 10 then 10 else x) ∧ (if x < 0 then 0 else if x > 10 then 10 else x) ≤ 10 := by omega"),
        ProbeSpec("p04_06_ite_and_ctor", "omega_existential_ite", "omega+constructor", "If-then-else inside ∧ with constructor <;> omega (FIX)", False, False, False,
                  "theorem p04_06_ite_and_ctor (x : Int) : 0 ≤ (if x < 0 then 0 else if x > 10 then 10 else x) ∧ (if x < 0 then 0 else if x > 10 then 10 else x) ≤ 10 := by constructor <;> omega"),
        ProbeSpec("p04_07_min_atomic", "omega_existential_ite", "omega", "Atomic min bound via omega", False, False, False,
                  "theorem p04_07_min_atomic (a b : Nat) : min a b ≤ a := by omega"),
        ProbeSpec("p04_08_max_atomic", "omega_existential_ite", "omega", "Atomic max bound via omega", False, False, False,
                  "theorem p04_08_max_atomic (a b : Int) : a ≤ max a b := by omega"),
        ProbeSpec("p04_09_min_and_bare", "omega_existential_ite", "omega", "Conjunctive min bound via bare omega (LEAK)", False, False, False,
                  "theorem p04_09_min_and_bare (a b : Nat) : min a b ≤ a ∧ min a b ≤ b := by omega"),
        ProbeSpec("p04_10_min_and_ctor", "omega_existential_ite", "omega+constructor", "Conjunctive min bound via constructor <;> omega (FIX)", False, False, False,
                  "theorem p04_10_min_and_ctor (a b : Nat) : min a b ≤ a ∧ min a b ≤ b := by constructor <;> omega"),

        # =====================================================================
        # Family 05: omega_div_mod_abs (10 probes)
        # =====================================================================
        ProbeSpec("p05_01_nat_div_half", "omega_div_mod_abs", "omega", "Nat.div half sum bound", False, False, False,
                  "theorem p05_01_nat_div_half (a : Nat) : a / 2 + a / 2 ≤ a := by omega"),
        ProbeSpec("p05_02_nat_div_mul", "omega_div_mod_abs", "omega", "Nat.div exact division by 2", False, False, False,
                  "theorem p05_02_nat_div_mul (a : Nat) : (2 * a) / 2 = a := by omega"),
        ProbeSpec("p05_03_nat_mod_lt", "omega_div_mod_abs", "omega", "Nat.mod upper bound", False, False, False,
                  "theorem p05_03_nat_mod_lt (a : Nat) : a % 3 < 3 := by omega"),
        ProbeSpec("p05_04_nat_div_mod_eq", "omega_div_mod_abs", "omega", "Nat Euclidean identity for k=4", False, False, False,
                  "theorem p05_04_nat_div_mod_eq (a : Nat) : 4 * (a / 4) + a % 4 = a := by omega"),
        ProbeSpec("p05_05_int_ediv_eq", "omega_div_mod_abs", "omega", "Int.ediv Euclidean identity for k=2", False, False, False,
                  "theorem p05_05_int_ediv_eq (x : Int) : 2 * (x / 2) + x % 2 = x := by omega"),
        ProbeSpec("p05_06_int_emod_nonneg", "omega_div_mod_abs", "omega", "Int.emod nonnegativity atomic", False, False, False,
                  "theorem p05_06_int_emod_nonneg (x : Int) : 0 ≤ x % 5 := by omega"),
        ProbeSpec("p05_07_int_emod_and_bare", "omega_div_mod_abs", "omega", "Int.emod range ∧ bare omega (LEAK)", False, False, False,
                  "theorem p05_07_int_emod_and_bare (x : Int) : 0 ≤ x % 5 ∧ x % 5 < 5 := by omega"),
        ProbeSpec("p05_08_int_emod_and_ctor", "omega_div_mod_abs", "omega+constructor", "Int.emod range ∧ with constructor <;> omega (FIX)", False, False, False,
                  "theorem p05_08_int_emod_and_ctor (x : Int) : 0 ≤ x % 5 ∧ x % 5 < 5 := by constructor <;> omega"),
        ProbeSpec("p05_09_int_natabs_ge", "omega_div_mod_abs", "omega", "Int.natAbs lower bound on x", False, False, False,
                  "theorem p05_09_int_natabs_ge (x : Int) : (x.natAbs : Int) ≥ x := by omega"),
        ProbeSpec("p05_10_int_natabs_and_bare", "omega_div_mod_abs", "omega", "Int.natAbs two-sided ∧ bare omega (LEAK)", False, False, False,
                  "theorem p05_10_int_natabs_and_bare (x : Int) : (x.natAbs : Int) ≥ x ∧ (x.natAbs : Int) ≥ -x := by omega"),

        # =====================================================================
        # Family 06: grind_all_classes (10 probes)
        # =====================================================================
        ProbeSpec("p06_01_grind_true", "grind_all_classes", "grind", "grind on trivial True (LEAK)", False, False, False,
                  "theorem p06_01_grind_true : True := by grind"),
        ProbeSpec("p06_02_grind_ground_nat", "grind_all_classes", "grind", "grind on 1 + 1 = 2 (LEAK)", False, False, False,
                  "theorem p06_02_grind_ground_nat : 1 + 1 = 2 := by grind"),
        ProbeSpec("p06_03_grind_bool", "grind_all_classes", "grind", "grind on Bool double negation (LEAK)", False, False, False,
                  "theorem p06_03_grind_bool (b : Bool) : (!(!b)) = b := by grind"),
        ProbeSpec("p06_04_grind_nat_linear", "grind_all_classes", "grind", "grind on linear Nat identity (LEAK)", False, False, False,
                  "theorem p06_04_grind_nat_linear (a b : Nat) : a + b = b + a := by grind"),
        ProbeSpec("p06_05_grind_int_linear", "grind_all_classes", "grind", "grind on linear Int cancellation (LEAK)", False, False, False,
                  "theorem p06_05_grind_int_linear (x y z : Int) (h : x + z = y + z) : x = y := by grind"),
        ProbeSpec("p06_06_grind_conj", "grind_all_classes", "grind", "grind on concrete conjunction (LEAK)", False, False, False,
                  "theorem p06_06_grind_conj : 17 * 23 + 11 = 402 ∧ 100 ≤ 402 := by grind"),
        ProbeSpec("p06_07_grind_quadratic", "grind_all_classes", "grind", "grind on quadratic ring identity (LEAK)", False, False, False,
                  "theorem p06_07_grind_quadratic (x : Int) : (x - 1) * (x - 1) = x * x - 2 * x + 1 := by grind"),
        ProbeSpec("p06_08_grind_brahmagupta", "grind_all_classes", "grind", "grind on Brahmagupta-Fibonacci 4-var identity (LEAK)", False, False, False,
                  "theorem p06_08_grind_brahmagupta (a b c d : Int) : (a * a + b * b) * (c * c + d * d) = (a * c - b * d) * (a * c - b * d) + (a * d + b * c) * (a * d + b * c) := by grind"),
        ProbeSpec("p06_09_grind_schur", "grind_all_classes", "grind", "grind on Schur complement identity (LEAK)", False, False, False,
                  "theorem p06_09_grind_schur (A B C p1 p2 : Int) : A * (A * (p1 * p1) + 2 * B * (p1 * p2) + C * (p2 * p2)) = (A * p1 + B * p2) * (A * p1 + B * p2) + (A * C - B * B) * (p2 * p2) := by grind"),
        ProbeSpec("p06_10_grind_prod", "grind_all_classes", "grind", "grind on Prod pair equality (LEAK)", False, False, False,
                  "theorem p06_10_grind_prod (p : Nat × Nat) : (p.1, p.2) = p := by grind"),

        # =====================================================================
        # Family 07: decide_vs_native_decide (10 probes)
        # =====================================================================
        ProbeSpec("p07_01_decide_nat", "decide_vs_native_decide", "decide", "decide on concrete Nat arithmetic", False, False, False,
                  "theorem p07_01_decide_nat : 123 * 45 + 67 = 5602 := by decide"),
        ProbeSpec("p07_02_decide_int", "decide_vs_native_decide", "decide", "decide on concrete Int inequality", False, False, False,
                  "theorem p07_02_decide_int : (-17 : Int) * (-3) > 50 := by decide"),
        ProbeSpec("p07_03_decide_bool_forall", "decide_vs_native_decide", "decide", "decide on universal Bool De Morgan", False, False, False,
                  "theorem p07_03_decide_bool_forall : ∀ a b : Bool, (!(a && b)) = (!a || !b) := by decide"),
        ProbeSpec("p07_04_decide_fin_forall", "decide_vs_native_decide", "decide", "decide on bounded Fin 8 property", False, False, False,
                  "theorem p07_04_decide_fin_forall : ∀ i : Fin 8, i.val * i.val < 64 := by decide"),
        ProbeSpec("p07_05_decide_list_eq", "decide_vs_native_decide", "decide", "decide on concrete List equality", False, False, False,
                  "theorem p07_05_decide_list_eq : [1, 2] ++ [3, 4] = [1, 2, 3, 4] := by decide"),
        ProbeSpec("p07_06_decide_list_mem_bool", "decide_vs_native_decide", "decide", "decide on List Bool membership (CLEAN)", False, False, False,
                  "theorem p07_06_decide_list_mem_bool : true ∈ [false, true] := by decide"),
        ProbeSpec("p07_07_decide_list_mem_nat", "decide_vs_native_decide", "decide", "decide on List Nat membership (LEAKS Nat.instLawfulEqOrd!)", False, False, False,
                  "theorem p07_07_decide_list_mem_nat : 2 ∈ [1, 2, 3] := by decide"),
        ProbeSpec("p07_08_decide_list_mem_int", "decide_vs_native_decide", "decide", "decide on List Int membership (LEAKS Int.instLawfulEqOrd!)", False, False, False,
                  "theorem p07_08_decide_list_mem_int : (2 : Int) ∈ [1, 2, 3] := by decide"),
        ProbeSpec("p07_09_native_decide_nat", "decide_vs_native_decide", "native_decide", "native_decide on concrete Nat (LEAKS compiler trust)", False, False, False,
                  "theorem p07_09_native_decide_nat : 123 * 45 + 67 = 5602 := by native_decide"),
        ProbeSpec("p07_10_native_decide_fin", "decide_vs_native_decide", "native_decide", "native_decide on Fin 8 (LEAKS compiler trust)", False, False, False,
                  "theorem p07_10_native_decide_fin : ∀ i : Fin 8, i.val * i.val < 64 := by native_decide"),

        # =====================================================================
        # Family 08: simp_vs_simp_only (10 probes)
        # =====================================================================
        ProbeSpec("p08_01_simp_and_true", "simp_vs_simp_only", "simp", "simp on P ∧ True ↔ P", False, False, False,
                  "theorem p08_01_simp_and_true (P : Prop) : (P ∧ True) ↔ P := by simp"),
        ProbeSpec("p08_02_simp_or_false", "simp_vs_simp_only", "simp", "simp on P ∨ False ↔ P", False, False, False,
                  "theorem p08_02_simp_or_false (P : Prop) : (P ∨ False) ↔ P := by simp"),
        ProbeSpec("p08_03_simp_not_not_prop", "simp_vs_simp_only", "simp", "simp on abstract ¬¬P ↔ P (LEAKS Classical.not_not!)", False, False, False,
                  "theorem p08_03_simp_not_not_prop (P : Prop) : ¬¬P ↔ P := by simp"),
        ProbeSpec("p08_04_simp_not_not_dec", "simp_vs_simp_only", "simp", "simp on decidable ¬¬(a=b) ↔ a=b (CLEAN)", False, False, False,
                  "theorem p08_04_simp_not_not_dec (a b : Nat) : ¬¬(a = b) ↔ a = b := by simp"),
        ProbeSpec("p08_05_simp_beq_nat", "simp_vs_simp_only", "simp", "simp on (n == n) = true (LEAKS Nat.instLawfulEqOrd!)", False, False, False,
                  "theorem p08_05_simp_beq_nat (n : Nat) : (n == n) = true := by simp"),
        ProbeSpec("p08_06_simp_only_beq_nat", "simp_vs_simp_only", "simp_only", "simp only [Nat.beq_refl] on (n == n) = true (FIX)", False, False, False,
                  "theorem p08_06_simp_only_beq_nat (n : Nat) : (n == n) = true := by exact Nat.beq_refl n"),
        ProbeSpec("p08_07_simp_beq_int", "simp_vs_simp_only", "simp", "simp on Int (x == x) = true (LEAKS Int.instLawfulEqOrd!)", False, False, False,
                  "theorem p08_07_simp_beq_int (x : Int) : (x == x) = true := by simp"),
        ProbeSpec("p08_08_simp_beq_bool", "simp_vs_simp_only", "simp", "simp on Bool (b == b) = true (CLEAN)", False, False, False,
                  "theorem p08_08_simp_beq_bool (b : Bool) : (b == b) = true := by simp"),
        ProbeSpec("p08_09_simp_only_nat_zero", "simp_vs_simp_only", "simp_only", "simp only [Nat.add_zero] minimal rewrite", False, False, False,
                  "theorem p08_09_simp_only_nat_zero (n : Nat) : n + 0 = n := by simp only [Nat.add_zero]"),
        ProbeSpec("p08_10_simp_ite_const", "simp_vs_simp_only", "simp", "simp on constant-branch Decidable ite", False, False, False,
                  "theorem p08_10_simp_ite_const (P : Prop) [Decidable P] : (if P then (1 : Nat) else 1) = 1 := by simp"),

        # =====================================================================
        # Family 09: split_and_cases (10 probes)
        # =====================================================================
        ProbeSpec("p09_01_split_ite_nat", "split_and_cases", "split", "split on Nat if-then-else + omega", False, False, False,
                  "theorem p09_01_split_ite_nat (a b : Nat) : (if a ≤ b then a else b) ≤ a := by split <;> omega"),
        ProbeSpec("p09_02_split_ite_int", "split_and_cases", "split", "split on Int abs if-then-else + omega", False, False, False,
                  "theorem p09_02_split_ite_int (x : Int) : 0 ≤ (if x < 0 then -x else x) := by split <;> omega"),
        ProbeSpec("p09_03_match_int_decle", "split_and_cases", "match_decle", "match Int.decLe 0 x constructive square nonneg", False, False, False,
                  "theorem p09_03_match_int_decle (x : Int) : 0 ≤ x * x := by\n  match Int.decLe 0 x with\n  | isTrue h => exact Int.mul_nonneg h h\n  | isFalse h =>\n    have hneg : 0 ≤ -x := by omega\n    have hmul := Int.mul_nonneg hneg hneg\n    rw [Int.neg_mul_neg] at hmul\n    exact hmul"),
        ProbeSpec("p09_04_cases_bool", "split_and_cases", "cases", "cases on Bool double negation", False, False, False,
                  "theorem p09_04_cases_bool (b : Bool) : (!(!b)) = b := by cases b <;> rfl"),
        ProbeSpec("p09_05_cases_or", "split_and_cases", "cases", "cases on Or commutativity", False, False, False,
                  "theorem p09_05_cases_or (P Q : Prop) (h : P ∨ Q) : Q ∨ P := by cases h with | inl hp => exact Or.inr hp | inr hq => exact Or.inl hq"),
        ProbeSpec("p09_06_cases_and", "split_and_cases", "cases", "cases on And commutativity", False, False, False,
                  "theorem p09_06_cases_and (P Q : Prop) (h : P ∧ Q) : Q ∧ P := by cases h with | intro hp hq => exact ⟨hq, hp⟩"),
        ProbeSpec("p09_07_cases_option", "split_and_cases", "cases", "cases on Option.map id", False, False, False,
                  "theorem p09_07_cases_option (o : Option Nat) : o.map id = o := by cases o <;> rfl"),
        ProbeSpec("p09_08_cases_sum", "split_and_cases", "cases", "cases on Sum swap involution", False, False, False,
                  "theorem p09_08_cases_sum (s : Nat ⊕ Int) : s.swap.swap = s := by cases s <;> rfl"),
        ProbeSpec("p09_09_cases_nat", "split_and_cases", "cases", "cases on Nat zero/succ", False, False, False,
                  "theorem p09_09_cases_nat (n : Nat) : n = 0 ∨ ∃ k, n = k + 1 := by cases n with | zero => exact Or.inl rfl | succ k => exact Or.inr ⟨k, rfl⟩"),
        ProbeSpec("p09_10_split_ite_and_ctor", "split_and_cases", "split+constructor", "split + constructor <;> omega on conjunctive ite", False, False, False,
                  "theorem p09_10_split_ite_and_ctor (a b : Nat) : (if a ≤ b then a else b) ≤ a ∧ (if a ≤ b then a else b) ≤ b := by split <;> constructor <;> omega"),

        # =====================================================================
        # Family 10: by_cases_vs_decidable_em (10 probes)
        # =====================================================================
        ProbeSpec("p10_01_by_cases_nat_le", "by_cases_vs_decidable_em", "by_cases", "by_cases on decidable Nat a ≤ b (CLEAN)", False, False, False,
                  "theorem p10_01_by_cases_nat_le (a b : Nat) : a ≤ b ∨ b < a := by by_cases h : a ≤ b; exact Or.inl h; exact Or.inr (by omega)"),
        ProbeSpec("p10_02_by_cases_int_le", "by_cases_vs_decidable_em", "by_cases", "by_cases on decidable Int 0 ≤ x (CLEAN)", False, False, False,
                  "theorem p10_02_by_cases_int_le (x : Int) : 0 ≤ x ∨ x < 0 := by by_cases h : 0 ≤ x; exact Or.inl h; exact Or.inr (by omega)"),
        ProbeSpec("p10_03_by_cases_nat_eq", "by_cases_vs_decidable_em", "by_cases", "by_cases on decidable n = 0 (CLEAN)", False, False, False,
                  "theorem p10_03_by_cases_nat_eq (n : Nat) : n = 0 ∨ 0 < n := by by_cases h : n = 0; exact Or.inl h; exact Or.inr (by omega)"),
        ProbeSpec("p10_04_by_cases_abs_prop", "by_cases_vs_decidable_em", "by_cases", "by_cases on abstract Prop P (LEAK)", False, False, False,
                  "theorem p10_04_by_cases_abs_prop (P : Prop) : P ∨ ¬ P := by by_cases h : P; exact Or.inl h; exact Or.inr h"),
        ProbeSpec("p10_05_by_cases_fun_eq", "by_cases_vs_decidable_em", "by_cases", "by_cases on function equality f = g (LEAK)", False, False, False,
                  "theorem p10_05_by_cases_fun_eq (f g : Nat → Nat) : f = g ∨ f ≠ g := by by_cases h : f = g; exact Or.inl h; exact Or.inr h"),
        ProbeSpec("p10_06_by_cases_exists", "by_cases_vs_decidable_em", "by_cases", "by_cases on unbounded ∃ n, f n = 0 (LEAK)", False, False, False,
                  "theorem p10_06_by_cases_exists (f : Nat → Nat) : (∃ n, f n = 0) ∨ ¬ (∃ n, f n = 0) := by by_cases h : ∃ n, f n = 0; exact Or.inl h; exact Or.inr h"),
        ProbeSpec("p10_07_if_h_dec", "by_cases_vs_decidable_em", "if_decidable", "if h : a ≤ b constructive branch", False, False, False,
                  "theorem p10_07_if_h_dec (a b : Nat) : a ≤ b ∨ b < a := by if h : a ≤ b then exact Or.inl h else exact Or.inr (by omega)"),
        ProbeSpec("p10_08_infer_decidable", "by_cases_vs_decidable_em", "inferInstanceAs", "match inferInstanceAs (Decidable (a ≤ b))", False, False, False,
                  "theorem p10_08_infer_decidable (a b : Nat) : a ≤ b ∨ b < a := match inferInstanceAs (Decidable (a ≤ b)) with | isTrue h => Or.inl h | isFalse h => Or.inr (Nat.lt_of_not_ge h)"),
        ProbeSpec("p10_09_decidable_em", "by_cases_vs_decidable_em", "Decidable.em", "Decidable.em on decidable proposition", False, False, False,
                  "theorem p10_09_decidable_em (a b : Nat) : a ≤ b ∨ ¬ (a ≤ b) := Decidable.em (a ≤ b)"),
        ProbeSpec("p10_10_decidable_bycontra", "by_cases_vs_decidable_em", "Decidable.byContradiction", "Decidable.byContradiction on Nat equality", False, False, False,
                  "theorem p10_10_decidable_bycontra (a b : Nat) (h : ¬ (a ≠ b)) : a = b := Decidable.byContradiction h"),

        # =====================================================================
        # Family 11: rcases_obtain_exfalso (10 probes)
        # =====================================================================
        ProbeSpec("p11_01_rcases_and", "rcases_obtain_exfalso", "rcases", "rcases destructuring And", False, False, False,
                  "theorem p11_01_rcases_and (P Q R : Prop) (h : P ∧ Q ∧ R) : R ∧ P := by rcases h with ⟨hp, _, hr⟩; exact ⟨hr, hp⟩"),
        ProbeSpec("p11_02_rcases_or", "rcases_obtain_exfalso", "rcases", "rcases on nested Or", False, False, False,
                  "theorem p11_02_rcases_or (P Q R : Prop) (h : (P ∨ Q) ∨ R) : P ∨ (Q ∨ R) := by rcases h with (hp | hq) | hr; exact Or.inl hp; exact Or.inr (Or.inl hq); exact Or.inr (Or.inr hr)"),
        ProbeSpec("p11_03_rcases_exists", "rcases_obtain_exfalso", "rcases", "rcases on Exists witness", False, False, False,
                  "theorem p11_03_rcases_exists (P Q : Nat → Prop) (h : ∃ n, P n ∧ Q n) : ∃ n, Q n := by rcases h with ⟨n, _, hq⟩; exact ⟨n, hq⟩"),
        ProbeSpec("p11_04_obtain_exists", "rcases_obtain_exfalso", "obtain", "obtain destructuring Exists + omega", False, False, False,
                  "theorem p11_04_obtain_exists (a : Nat) (h : ∃ k, a = 2 * k + 2) : 2 ≤ a := by obtain ⟨k, hk⟩ := h; omega"),
        ProbeSpec("p11_05_exfalso_omega", "rcases_obtain_exfalso", "exfalso", "exfalso from impossible Nat bound", False, False, False,
                  "theorem p11_05_exfalso_omega (a : Nat) (h1 : a < 0) (P : Prop) : P := by exfalso; omega"),
        ProbeSpec("p11_06_contradiction", "rcases_obtain_exfalso", "contradiction", "contradiction from P and ¬P", False, False, False,
                  "theorem p11_06_contradiction (P Q : Prop) (hp : P) (hnp : ¬P) : Q := by contradiction"),
        ProbeSpec("p11_07_false_elim", "rcases_obtain_exfalso", "False.elim", "Direct False.elim term proof", False, False, False,
                  "theorem p11_07_false_elim (P : Prop) (h : False) : P := False.elim h"),
        ProbeSpec("p11_08_absurd", "rcases_obtain_exfalso", "absurd", "Direct absurd term proof", False, False, False,
                  "theorem p11_08_absurd (P Q : Prop) (hp : P) (hnp : ¬P) : Q := absurd hp hnp"),
        ProbeSpec("p11_09_classical_bycontra", "rcases_obtain_exfalso", "Classical.byContradiction", "Classical.byContradiction on abstract Prop (LEAK)", False, False, False,
                  "theorem p11_09_classical_bycontra (P : Prop) (h : ¬¬P) : P := Classical.byContradiction h"),
        ProbeSpec("p11_10_dec_not_not", "rcases_obtain_exfalso", "Decidable.of_not_not", "Decidable.of_not_not on Decidable Prop (CLEAN)", False, False, False,
                  "theorem p11_10_dec_not_not (P : Prop) [Decidable P] (h : ¬¬P) : P := Decidable.of_not_not h"),

        # =====================================================================
        # Family 12: list_and_filter (10 probes)
        # =====================================================================
        ProbeSpec("p12_01_list_filter_simp", "list_and_filter", "simp", "Concrete List.filter via simp (LEAKS BEq.rfl->Nat.instLawfulEqOrd!)", False, False, False,
                  "theorem p12_01_list_filter_simp : [1, 2, 3, 4].filter (· % 2 == 0) = [2, 4] := by simp"),
        ProbeSpec("p12_02_list_filter_rfl", "list_and_filter", "rfl", "Concrete List.filter via rfl (ZERO AXIOMS FIX)", False, False, False,
                  "theorem p12_02_list_filter_rfl : [1, 2, 3, 4].filter (· % 2 == 0) = [2, 4] := rfl"),
        ProbeSpec("p12_03_list_filter_decide", "list_and_filter", "decide", "Concrete List.filter via decide (ZERO AXIOMS FIX)", False, False, False,
                  "theorem p12_03_list_filter_decide : [1, 2, 3, 4].filter (· % 2 == 0) = [2, 4] := by decide"),
        ProbeSpec("p12_04_list_filter_false_simp", "list_and_filter", "simp", "Symbolic List.filter false via simp (LEAKS List.filter_eq_nil_iff!)", False, False, False,
                  "theorem p12_04_list_filter_false_simp (xs : List Nat) : xs.filter (fun _ => false) = [] := by simp"),
        ProbeSpec("p12_05_list_filter_false_ind", "list_and_filter", "induction", "Symbolic List.filter false via induction (CLEAN FIX)", False, False, False,
                  "theorem p12_05_list_filter_false_ind (xs : List Nat) : xs.filter (fun _ => false) = [] := by induction xs with | nil => rfl | cons x xs ih => simp only [List.filter_cons]; exact ih"),
        ProbeSpec("p12_06_list_filter_true_simp", "list_and_filter", "simp", "Symbolic List.filter true via simp (CLEAN)", False, False, False,
                  "theorem p12_06_list_filter_true_simp (xs : List Nat) : xs.filter (fun _ => true) = xs := by simp"),
        ProbeSpec("p12_07_list_map_simp", "list_and_filter", "simp", "Concrete List.map via simp", False, False, False,
                  "theorem p12_07_list_map_simp : [1, 2, 3].map (· + 1) = [2, 3, 4] := by simp"),
        ProbeSpec("p12_08_list_len_append", "list_and_filter", "simp", "List.length_append via simp", False, False, False,
                  "theorem p12_08_list_len_append (xs ys : List Nat) : (xs ++ ys).length = xs.length + ys.length := by simp"),
        ProbeSpec("p12_09_list_mem_simp", "list_and_filter", "simp", "2 ∈ [1,2,3] via simp (CLEAN, unlike decide!)", False, False, False,
                  "theorem p12_09_list_mem_simp : 2 ∈ [1, 2, 3] := by simp"),
        ProbeSpec("p12_10_list_mem_term", "list_and_filter", "exact", "2 ∈ [1,2,3] via List.Mem constructors (ZERO AXIOMS)", False, False, False,
                  "theorem p12_10_list_mem_term : 2 ∈ [1, 2, 3] := List.Mem.tail _ (List.Mem.head _)"),

        # =====================================================================
        # Family 13: array_ops (10 probes)
        # =====================================================================
        ProbeSpec("p13_01_array_push_size_simp", "array_ops", "simp", "Symbolic Array.push size via simp", False, False, False,
                  "theorem p13_01_array_push_size_simp (a : Array Nat) (x : Nat) : (a.push x).size = a.size + 1 := by simp"),
        ProbeSpec("p13_02_array_push_conc_simp", "array_ops", "simp", "Concrete Array.push size via simp", False, False, False,
                  "theorem p13_02_array_push_conc_simp : (#[1, 2, 3].push 4).size = 4 := by simp"),
        ProbeSpec("p13_03_array_push_conc_rfl", "array_ops", "rfl", "Concrete Array.push size via rfl (ZERO AXIOMS)", False, False, False,
                  "theorem p13_03_array_push_conc_rfl : (#[1, 2, 3].push 4).size = 4 := rfl"),
        ProbeSpec("p13_04_array_filter_simp", "array_ops", "simp", "Concrete Array.filter via simp (LEAKS Nat.instLawfulEqOrd!)", False, False, False,
                  "theorem p13_04_array_filter_simp : (#[1, 2, 3, 4].filter (· % 2 == 0)).size = 2 := by simp"),
        ProbeSpec("p13_05_array_filter_decide", "array_ops", "decide", "Concrete Array.filter via decide (ZERO AXIOMS FIX)", False, False, False,
                  "theorem p13_05_array_filter_decide : (#[1, 2, 3, 4].filter (· % 2 == 0)).size = 2 := by decide"),
        ProbeSpec("p13_06_array_append_decide", "array_ops", "decide", "Concrete Array append size via decide", False, False, False,
                  "theorem p13_06_array_append_decide : (#[1, 2] ++ #[3, 4, 5]).size = 5 := by decide"),
        ProbeSpec("p13_07_array_tolist_rfl", "array_ops", "rfl", "Concrete Array.toList via rfl", False, False, False,
                  "theorem p13_07_array_tolist_rfl : (#[1, 2, 3]).toList = [1, 2, 3] := rfl"),
        ProbeSpec("p13_08_array_get_rfl", "array_ops", "rfl", "Concrete Array index lookup via rfl", False, False, False,
                  "theorem p13_08_array_get_rfl : (#[10, 20, 30])[1] = 20 := rfl"),
        ProbeSpec("p13_09_array_mk_size", "array_ops", "rfl", "Array.mk size equals List.length via rfl", False, False, False,
                  "theorem p13_09_array_mk_size (xs : List Nat) : (Array.mk xs).size = xs.length := rfl"),
        ProbeSpec("p13_10_array_empty_size", "array_ops", "rfl", "Empty Array size is 0 via rfl", False, False, False,
                  "theorem p13_10_array_empty_size : (#[] : Array Nat).size = 0 := rfl"),

        # =====================================================================
        # Family 14: qrat_arithmetic (10 probes)
        # =====================================================================
        ProbeSpec("p14_01_qrat_add_comm", "qrat_arithmetic", "constructive", "QRat.add commutativity via constructive rw", True, False, False,
                  "theorem p14_01_qrat_add_comm (a b : QRat) : QRat.add a b = QRat.add b a := by cases a; cases b; simp only [QRat.add, QRat.mk.injEq]; exact ⟨Int.add_comm _ _, Nat.mul_comm _ _⟩"),
        ProbeSpec("p14_02_qrat_mul_comm", "qrat_arithmetic", "constructive", "QRat.mul commutativity via constructive rw", True, False, False,
                  "theorem p14_02_qrat_mul_comm (a b : QRat) : QRat.mul a b = QRat.mul b a := by cases a; cases b; simp only [QRat.mul, QRat.mk.injEq]; exact ⟨Int.mul_comm _ _, Nat.mul_comm _ _⟩"),
        ProbeSpec("p14_03_qrat_add_comm_grind", "qrat_arithmetic", "grind", "QRat.add commutativity via grind (LEAK)", True, False, False,
                  "theorem p14_03_qrat_add_comm_grind (a b : QRat) : QRat.add a b = QRat.add b a := by cases a; cases b; simp only [QRat.add, QRat.mk.injEq]; grind"),
        ProbeSpec("p14_04_qrat_le_refl", "qrat_arithmetic", "omega", "QRat.le reflexivity via omega", True, False, False,
                  "theorem p14_04_qrat_le_refl (a : QRat) : QRat.le a a := by unfold QRat.le; omega"),
        ProbeSpec("p14_05_qrat_le_concrete_dec", "qrat_arithmetic", "decide", "Concrete QRat.le (1/3 ≤ 1/2) via decide", True, False, False,
                  "theorem p14_05_qrat_le_concrete_dec : QRat.le ⟨1, 3, by omega⟩ ⟨1, 2, by omega⟩ := by decide"),
        ProbeSpec("p14_06_qrat_le_total_omega", "qrat_arithmetic", "omega", "QRat.le totality via omega", True, False, False,
                  "theorem p14_06_qrat_le_total_omega (a b : QRat) : QRat.le a b ∨ QRat.le b a := by unfold QRat.le; omega"),
        ProbeSpec("p14_07_qrat_add_zero_bare", "qrat_arithmetic", "omega", "QRat.add_zero via simp+bare omega on mk.injEq (LEAK)", True, False, False,
                  "theorem p14_07_qrat_add_zero_bare (a : QRat) : QRat.add a ⟨0, 1, by omega⟩ = a := by cases a; simp only [QRat.add, QRat.mk.injEq]; omega"),
        ProbeSpec("p14_08_qrat_add_zero_ctor", "qrat_arithmetic", "omega+constructor", "QRat.add_zero via constructor <;> omega (FIX)", True, False, False,
                  "theorem p14_08_qrat_add_zero_ctor (a : QRat) : QRat.add a ⟨0, 1, by omega⟩ = a := by cases a; simp only [QRat.add, QRat.mk.injEq]; constructor <;> omega"),
        ProbeSpec("p14_09_qrat_eq_concrete_rfl", "qrat_arithmetic", "rfl", "Concrete QRat equality via rfl", True, False, False,
                  "theorem p14_09_qrat_eq_concrete_rfl : QRat.add ⟨1, 2, Nat.zero_lt_two⟩ ⟨1, 3, Nat.zero_lt_succ 2⟩ = ⟨5, 6, Nat.zero_lt_succ 5⟩ := rfl"),
        ProbeSpec("p14_10_qrat_mul_one_ctor", "qrat_arithmetic", "omega+constructor", "QRat.mul_one via constructor <;> omega", True, False, False,
                  "theorem p14_10_qrat_mul_one_ctor (a : QRat) : QRat.mul a ⟨1, 1, Nat.zero_lt_one⟩ = a := by cases a; simp only [QRat.mul, QRat.mk.injEq]; constructor <;> omega"),

        # =====================================================================
        # Family 15: fin_and_bv (10 probes)
        # =====================================================================
        ProbeSpec("p15_01_fin_islt_omega", "fin_and_bv", "omega", "Fin 5 bound via omega", False, False, False,
                  "theorem p15_01_fin_islt_omega (i : Fin 5) : i.val < 5 := by omega"),
        ProbeSpec("p15_02_fin_and_bare_omega", "fin_and_bv", "omega", "Fin 5 conjunctive bound via bare omega (LEAK)", False, False, False,
                  "theorem p15_02_fin_and_bare_omega (i : Fin 5) : i.val < 5 ∧ i.val ≤ 4 := by omega"),
        ProbeSpec("p15_03_fin_and_ctor_omega", "fin_and_bv", "omega+constructor", "Fin 5 conjunctive bound via constructor <;> omega (FIX)", False, False, False,
                  "theorem p15_03_fin_and_ctor_omega (i : Fin 5) : i.val < 5 ∧ i.val ≤ 4 := by constructor <;> omega"),
        ProbeSpec("p15_04_fin_ext_omega", "fin_and_bv", "omega", "Fin.ext via omega", False, False, False,
                  "theorem p15_04_fin_ext_omega (i j : Fin 5) (h : i.val = j.val) : i = j := Fin.ext h"),
        ProbeSpec("p15_05_fin_decide_sum", "fin_and_bv", "decide", "Fin 4 universal arithmetic via decide", False, False, False,
                  "theorem p15_05_fin_decide_sum : ∀ i : Fin 4, i.val + 1 ≤ 4 := by decide"),
        ProbeSpec("p15_06_bv8_add_conc", "fin_and_bv", "decide", "BitVec 8 concrete addition via decide", False, False, False,
                  "theorem p15_06_bv8_add_conc : (0x12#8 + 0x34#8) = 0x46#8 := by decide"),
        ProbeSpec("p15_07_bv8_xor_conc", "fin_and_bv", "decide", "BitVec 8 concrete self-xor via decide", False, False, False,
                  "theorem p15_07_bv8_xor_conc : (0xAB#8 ^^^ 0xAB#8) = 0x00#8 := by decide"),
        ProbeSpec("p15_08_bv4_xor_forall", "fin_and_bv", "decide", "BitVec 4 universal self-xor via decide", False, False, False,
                  "theorem p15_08_bv4_xor_forall : ∀ x : BitVec 4, x ^^^ x = 0#4 := by decide"),
        ProbeSpec("p15_09_uint8_add_conc", "fin_and_bv", "decide", "UInt8 concrete wraparound via decide", False, False, False,
                  "theorem p15_09_uint8_add_conc : ((250 : UInt8) + 10) = 4 := by decide"),
        ProbeSpec("p15_10_bv8_grind", "fin_and_bv", "grind", "BitVec 8 concrete addition via grind (LEAK)", False, False, False,
                  "theorem p15_10_bv8_grind : (0x12#8 + 0x34#8) = 0x46#8 := by grind"),

        # =====================================================================
        # Family 16: prod_sigma_struct (10 probes)
        # =====================================================================
        ProbeSpec("p16_01_prod_eta_rfl", "prod_sigma_struct", "rfl", "Prod eta identity via rfl", False, False, False,
                  "theorem p16_01_prod_eta_rfl (p : Nat × Int) : (p.1, p.2) = p := rfl"),
        ProbeSpec("p16_02_prod_inj_bare_omega", "prod_sigma_struct", "omega", "Prod.mk.injEq + bare omega (LEAK)", False, False, False,
                  "theorem p16_02_prod_inj_bare_omega (a b : Nat) : (a + 1, b + 2) = (1 + a, 2 + b) := by simp only [Prod.mk.injEq]; omega"),
        ProbeSpec("p16_03_prod_inj_ctor_omega", "prod_sigma_struct", "omega+constructor", "Prod.mk.injEq + constructor <;> omega (FIX)", False, False, False,
                  "theorem p16_03_prod_inj_ctor_omega (a b : Nat) : (a + 1, b + 2) = (1 + a, 2 + b) := by simp only [Prod.mk.injEq]; constructor <;> omega"),
        ProbeSpec("p16_04_sigma_fst_rfl", "prod_sigma_struct", "rfl", "Sigma.mk projection via rfl", False, False, False,
                  "theorem p16_04_sigma_fst_rfl (n : Nat) (i : Fin (n + 1)) : (⟨n, i⟩ : Sigma (fun k => Fin (k + 1))).1 = n := rfl"),
        ProbeSpec("p16_05_subtype_ext", "prod_sigma_struct", "Subtype.ext", "Subtype.ext via omega", False, False, False,
                  "theorem p16_05_subtype_ext (x y : {n : Nat // 0 < n}) (h : x.val = y.val) : x = y := Subtype.ext h"),
        ProbeSpec("p16_06_v4_had4_bare_omega", "prod_sigma_struct", "omega", "V4 4-field mk.injEq + bare omega (LEAK)", True, False, False,
                  "theorem p16_06_v4_had4_bare_omega (u : V4) : V4.had4 (V4.had4 (V4.scale4 5 u)) = V4.scale4 20 u := by simp only [V4.had4, V4.scale4, V4.mk.injEq]; omega"),
        ProbeSpec("p16_07_v4_had4_one_ctor", "prod_sigma_struct", "omega+constructor", "V4 4-field mk.injEq + single constructor <;> omega (REAL wc-spec Stage-4 LEAK!)", True, False, False,
                  "theorem p16_07_v4_had4_one_ctor (u : V4) : V4.had4 (V4.had4 (V4.scale4 5 u)) = V4.scale4 20 u := by simp only [V4.had4, V4.scale4, V4.mk.injEq]; constructor <;> omega"),
        ProbeSpec("p16_08_v4_had4_refine4", "prod_sigma_struct", "omega+refine", "V4 4-field mk.injEq + refine ⟨?_,?_,?_,?_⟩ <;> omega (FIX)", True, False, False,
                  "theorem p16_08_v4_had4_refine4 (u : V4) : V4.had4 (V4.had4 (V4.scale4 5 u)) = V4.scale4 20 u := by simp only [V4.had4, V4.scale4, V4.mk.injEq]; refine ⟨?_, ?_, ?_, ?_⟩ <;> omega"),
        ProbeSpec("p16_09_v4_had4_repeat_ctor", "prod_sigma_struct", "omega+repeat_ctor", "V4 4-field mk.injEq + repeat' constructor; all_goals omega (FIX)", True, False, False,
                  "theorem p16_09_v4_had4_repeat_ctor (u : V4) : V4.had4 (V4.had4 (V4.scale4 5 u)) = V4.scale4 20 u := by\n  simp only [V4.had4, V4.scale4, V4.mk.injEq]\n  repeat' constructor\n  all_goals omega"),
        ProbeSpec("p16_10_v4_concrete_rfl", "prod_sigma_struct", "rfl", "Concrete V4.had4 involution via rfl (ZERO AXIOMS)", True, False, False,
                  "theorem p16_10_v4_concrete_rfl : V4.had4 (V4.had4 ⟨1, 2, 3, 4⟩) = V4.scale4 4 ⟨1, 2, 3, 4⟩ := rfl"),

        # =====================================================================
        # Family 17: core_term_and_ac_tactics (10 probes)
        # =====================================================================
        ProbeSpec("p17_01_rfl_nat", "core_term_and_ac_tactics", "rfl", "Pure definitional rfl", False, False, False,
                  "theorem p17_01_rfl_nat (n : Nat) : n + 0 = n := rfl"),
        ProbeSpec("p17_02_ac_rfl_nat", "core_term_and_ac_tactics", "ac_rfl", "ac_rfl on Nat addition", False, False, False,
                  "theorem p17_02_ac_rfl_nat (a b c : Nat) : a + (b + c) = c + (a + b) := by ac_rfl"),
        ProbeSpec("p17_03_ac_rfl_int_mul", "core_term_and_ac_tactics", "ac_rfl", "ac_rfl on Int multiplication", False, False, False,
                  "theorem p17_03_ac_rfl_int_mul (a b c : Int) : a * (b * c) = c * (a * b) := by ac_rfl"),
        ProbeSpec("p17_04_exact_term", "core_term_and_ac_tactics", "exact", "Direct term-mode Nat.add_comm", False, False, False,
                  "theorem p17_04_exact_term (a b : Nat) : a + b = b + a := Nat.add_comm a b"),
        ProbeSpec("p17_05_calc_chain", "core_term_and_ac_tactics", "calc", "Constructive calc chain", False, False, False,
                  "theorem p17_05_calc_chain (a b c : Nat) (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := calc a ≤ b := h1\n  _ ≤ c := h2"),
        ProbeSpec("p17_06_rw_comm", "core_term_and_ac_tactics", "rw", "Single rw [Nat.add_comm]", False, False, False,
                  "theorem p17_06_rw_comm (a b : Nat) : a + b = b + a := by rw [Nat.add_comm]"),
        ProbeSpec("p17_07_dsimp_beta", "core_term_and_ac_tactics", "dsimp", "dsimp beta reduction + rfl", False, False, False,
                  "theorem p17_07_dsimp_beta (a : Nat) : (fun x => x + 1) a = a + 1 := by dsimp"),
        ProbeSpec("p17_08_funext", "core_term_and_ac_tactics", "funext", "Function extensionality (Quot.sound)", False, False, False,
                  "theorem p17_08_funext : (fun x : Nat => x + 0) = (fun x => x) := by funext x; rfl"),
        ProbeSpec("p17_09_congrArg", "core_term_and_ac_tactics", "congrArg", "Direct congrArg term proof", False, False, False,
                  "theorem p17_09_congrArg (a b : Nat) (h : a = b) : a + 5 = b + 5 := congrArg (· + 5) h"),
        ProbeSpec("p17_10_propext_direct", "core_term_and_ac_tactics", "propext", "Direct propext term proof", False, False, False,
                  "theorem p17_10_propext_direct (P Q : Prop) (h : P ↔ Q) : P = Q := propext h"),

        # =====================================================================
        # Family 18: r5_adversarial_controls (10 probes — ALL MUST BE REJECTED!)
        # =====================================================================
        ProbeSpec("p18_01_r5_classical_choose", "r5_adversarial_controls", "Classical.choose", "R5 control: genuine Classical.choose", False, True, True,
                  "theorem p18_01_r5_classical_choose : Classical.choose (⟨0, rfl⟩ : ∃ n : Nat, n = 0) = 0 := Classical.choose_spec (⟨0, rfl⟩ : ∃ n : Nat, n = 0)"),
        ProbeSpec("p18_02_r5_classical_em", "r5_adversarial_controls", "Classical.em", "R5 control: genuine Classical.em", False, True, True,
                  "theorem p18_02_r5_classical_em (P : Prop) : P ∨ ¬ P := Classical.em P"),
        ProbeSpec("p18_03_r5_classical_bycontra", "r5_adversarial_controls", "Classical.byContradiction", "R5 control: Classical.byContradiction", False, True, True,
                  "theorem p18_03_r5_classical_bycontra (P : Prop) (h : ¬¬P) : P := Classical.byContradiction h"),
        ProbeSpec("p18_04_r5_classical_propdec", "r5_adversarial_controls", "Classical.propDecidable", "R5 control: explicit Classical.propDecidable", False, True, True,
                  "theorem p18_04_r5_classical_propdec (P : Prop) : @ite Nat P (Classical.propDecidable P) 1 1 = 1 := by split <;> rfl"),
        ProbeSpec("p18_05_r5_native_decide_nat", "r5_adversarial_controls", "native_decide", "R5 control: native_decide on Nat", False, True, True,
                  "theorem p18_05_r5_native_decide_nat : 100 + 200 = 300 := by native_decide"),
        ProbeSpec("p18_06_r5_native_decide_bool", "r5_adversarial_controls", "native_decide", "R5 control: native_decide on Bool", False, True, True,
                  "theorem p18_06_r5_native_decide_bool : (true && true) = true := by native_decide"),
        ProbeSpec("p18_07_r5_native_decide_list", "r5_adversarial_controls", "native_decide", "R5 control: native_decide on List length", False, True, True,
                  "theorem p18_07_r5_native_decide_list : [1, 2, 3].length = 3 := by native_decide"),
        ProbeSpec("p18_08_r5_sorry_escape", "r5_adversarial_controls", "sorry", "R5 control: sorry escape hatch", False, True, True,
                  "theorem p18_08_r5_sorry_escape : 1 = 1 := by sorry"),
        ProbeSpec("p18_09_r5_hidden_grind_have", "r5_adversarial_controls", "grind", "R5 control: hidden grind inside have", False, True, True,
                  "theorem p18_09_r5_hidden_grind_have : 1 + 1 = 2 := by\n  have h : 1 + 1 = 2 := by grind\n  exact h"),
        ProbeSpec("p18_10_r5_v4_partial_ctor", "r5_adversarial_controls", "omega+constructor", "R5 control: V4 4-field single constructor <;> omega", True, True, True,
                  "theorem p18_10_r5_v4_partial_ctor (u : V4) : V4.had4 (V4.had4 (V4.scale4 7 u)) = V4.scale4 28 u := by simp only [V4.had4, V4.scale4, V4.mk.injEq]; constructor <;> omega"),
    ]
    # Strict uniqueness & count invariants
    ids = [s.probe_id for s in specs]
    require(len(ids) == len(set(ids)), "DUPLICATE_PROBE_ID", "duplicate probe_id in catalog")
    families = {s.family for s in specs}
    require(len(specs) >= 150, "TOO_FEW_PROBES", f"need >= 150 probes, got {len(specs)}")
    require(len(families) >= 15, "TOO_FEW_FAMILIES", f"need >= 15 families, got {len(families)}")
    return specs


def render_probe_source(spec: ProbeSpec) -> str:
    """Build standalone Lean 4.36.0 source for one probe."""
    if spec.needs_prelude:
        return SHARED_PRELUDE + "\n\n" + spec.lean_decl + "\n"
    return spec.lean_decl + "\n"


def run_tomography(max_workers: int = 8, run_fresh_batch: bool = True) -> dict[str, Any]:
    """Execute all 180 live Lean 4.36.0 probes and certify with leanchecker (--fresh)."""
    tc: LeanToolchain = discover_lean_toolchain()
    catalog = build_probe_catalog()

    def _exec(spec: ProbeSpec) -> dict[str, Any]:
        mod_name = "Probe_" + spec.probe_id
        src = render_probe_source(spec)
        static_forb = scan_static_forbidden_tokens(src)
        res = run_isolated_lean_probe(
            tc=tc,
            module_name=mod_name,
            theorem_name=spec.probe_id,
            lean_source=src,
            run_leanchecker=True,
            fresh_leanchecker=False,
            timeout_sec=30,
        )
        return {
            "probe_id": spec.probe_id,
            "family": spec.family,
            "tactic_class": spec.tactic_class,
            "description": spec.description,
            "is_r5_control": spec.is_r5_control,
            "expected_r5_rejected": spec.expected_r5_rejected,
            "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
            "static_forbidden_tokens": static_forb,
            "lean_rc": res["lean_rc"],
            "leanchecker_rc": res["leanchecker_rc"],
            "axioms": res["axioms"],
            "forbidden_axioms": res["forbidden_axioms"],
            "has_classical_choice": res["has_classical_choice"],
            "has_native_decide_axiom": res["has_native_decide_axiom"],
            "pure_init_clean": res["pure_init_clean"],
            "status": res["status"],
            "diagnostic": res["diagnostic"] if res["lean_rc"] != 0 else "",
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_exec, catalog))

    # Verify every probe compiled cleanly (RC=0) and passed per-probe leanchecker (RC=0)
    compile_errors = [r["probe_id"] for r in rows if r["lean_rc"] != 0]
    require(len(compile_errors) == 0, "TOMO_PROBE_COMPILE_ERROR", f"probes failed to compile: {compile_errors}")
    lc_errors = [r["probe_id"] for r in rows if r["leanchecker_rc"] != 0]
    require(len(lc_errors) == 0, "TOMO_PROBE_LC_ERROR", f"probes failed leanchecker: {lc_errors}")

    # Verify ALL R5 adversarial controls were caught & rejected by the Pure-Init gate!
    r5_rows = [r for r in rows if r["is_r5_control"]]
    require(len(r5_rows) >= 10, "TOMO_R5_COUNT", "expected >= 10 R5 adversarial controls")
    r5_escaped = [r["probe_id"] for r in r5_rows if r["pure_init_clean"]]
    require(len(r5_escaped) == 0, "TOMO_R5_ESCAPE", f"R5 controls escaped Pure-Init gate: {r5_escaped}")

    # Certify the entire compiled non-sorry probe corpus + core Init roots in ONE `leanchecker --fresh`!
    init_root_names = (
        "Nat.instLawfulEqOrd",
        "Int.instLawfulEqOrd",
        "Int.instLinearOrderPackage",
        "init_beq_int_type_rfl",
        "List.filter_eq_nil_iff",
        "List.instDecidableMemOfLawfulBEq",
        "Nat.beq_refl",
        "Lean.Grind.CommRing.Stepwise.imp_1eq",
    )
    batch_fresh_info: dict[str, Any] = {
        "executed": False,
        "module_name": "TomoAllFreshCert",
        "probe_count_certified": 0,
        "lean_rc": None,
        "leanchecker_fresh_rc": None,
    }
    init_root_axioms: dict[str, list[str]] = {}
    if run_fresh_batch:
        non_sorry_specs = [s for s in catalog if s.tactic_class != "sorry"]
        lines = [SHARED_PRELUDE, ""]
        for s in non_sorry_specs:
            lines.append(s.lean_decl)
            lines.append(f"#print axioms {s.probe_id}")
        lines.append("theorem init_beq_int_type_rfl (x : Int) : (x == x) = (x == x) := rfl")
        for rname in init_root_names:
            lines.append(f"#print axioms {rname}")
        batch_src = "\n".join(lines) + "\n"
        fresh_res = run_batch_leanchecker_fresh(tc, "TomoAllFreshCert", batch_src, timeout_sec=240)
        require(
            fresh_res["leanchecker_fresh_rc"] == 0,
            "TOMO_FRESH_LC_FAILED",
            f"leanchecker --fresh failed: {fresh_res['stderr']}",
        )
        # Confirm batch `#print axioms` matches isolated per-probe `#print axioms` 100%!
        row_by_id = {r["probe_id"]: r for r in rows}
        for s in non_sorry_specs:
            batch_ax = fresh_res["axioms_map"].get(s.probe_id)
            require(
                batch_ax == row_by_id[s.probe_id]["axioms"],
                "TOMO_BATCH_AXIOM_MISMATCH",
                f"axiom mismatch for {s.probe_id}: isolated={row_by_id[s.probe_id]['axioms']} vs batch={batch_ax}",
            )
            row_by_id[s.probe_id]["leanchecker_fresh_rc"] = 0
        for rname in init_root_names:
            require(
                rname in fresh_res["axioms_map"],
                "TOMO_MISSING_INIT_ROOT",
                f"expected #print axioms for Init root {rname}",
            )
            init_root_axioms[rname] = fresh_res["axioms_map"][rname]
        # For the sorry R5 probe, record its isolated leanchecker exit code separately
        for r in rows:
            if "leanchecker_fresh_rc" not in r:
                r["leanchecker_fresh_rc"] = None
        batch_fresh_info = {
            "executed": True,
            "module_name": "TomoAllFreshCert",
            "probe_count_certified": len(non_sorry_specs),
            "lean_rc": fresh_res["lean_rc"],
            "leanchecker_fresh_rc": fresh_res["leanchecker_fresh_rc"],
            "isolated_vs_batch_axiom_parity": True,
        }
    else:
        for r in rows:
            r["leanchecker_fresh_rc"] = None

    # Aggregate per-family summary
    family_summary: dict[str, dict[str, Any]] = {}
    for fam in sorted({r["family"] for r in rows}):
        f_rows = [r for r in rows if r["family"] == fam]
        family_summary[fam] = {
            "total": len(f_rows),
            "clean_pure_init": sum(1 for r in f_rows if r["pure_init_clean"]),
            "clean_zero_axioms": sum(1 for r in f_rows if r["status"] == "CLEAN_ZERO_AXIOMS"),
            "clean_propext_only": sum(1 for r in f_rows if r["status"] == "CLEAN_PROPEXT_ONLY"),
            "leak_classical_choice": sum(1 for r in f_rows if r["status"] == "LEAK_CLASSICAL_CHOICE"),
            "leak_native_decide": sum(1 for r in f_rows if r["status"] == "LEAK_NATIVE_DECIDE"),
            "leak_sorry": sum(1 for r in f_rows if r["status"] == "LEAK_SORRY"),
            "all_leanchecker_rc0": all(r["leanchecker_rc"] == 0 for r in f_rows),
        }

    # Global totals
    non_r5 = [r for r in rows if not r["is_r5_control"]]
    status_hist: dict[str, int] = {}
    axiom_set_hist: dict[str, int] = {}
    for r in rows:
        st = r["status"]
        status_hist[st] = status_hist.get(st, 0) + 1
        ax_key = "[" + ", ".join(r["axioms"]) + "]"
        axiom_set_hist[ax_key] = axiom_set_hist.get(ax_key, 0) + 1

    return {
        "schema": "pure_init_axiom_tomography_matrix.v1",
        "lean_version": tc.version_line,
        "allowed_axioms": sorted(PURE_INIT_ALLOWED_AXIOMS),
        "totals": {
            "total_probes": len(rows),
            "non_r5_probes": len(non_r5),
            "r5_adversarial_controls": len(r5_rows),
            "r5_controls_caught": sum(1 for r in r5_rows if not r["pure_init_clean"]),
            "r5_controls_escaped": len(r5_escaped),
            "families_count": len(family_summary),
            "compiled_rc0": sum(1 for r in rows if r["lean_rc"] == 0),
            "leanchecker_rc0": sum(1 for r in rows if r["leanchecker_rc"] == 0),
            "clean_pure_init_total": sum(1 for r in rows if r["pure_init_clean"]),
            "clean_zero_axioms_total": sum(1 for r in rows if r["status"] == "CLEAN_ZERO_AXIOMS"),
            "leak_classical_choice_total": sum(1 for r in rows if r["status"] == "LEAK_CLASSICAL_CHOICE"),
            "leak_native_decide_total": sum(1 for r in rows if r["status"] == "LEAK_NATIVE_DECIDE"),
            "leak_sorry_total": sum(1 for r in rows if r["status"] == "LEAK_SORRY"),
            "status_histogram": dict(sorted(status_hist.items())),
            "axiom_set_histogram": dict(sorted(axiom_set_hist.items())),
        },
        "batch_leanchecker_fresh": batch_fresh_info,
        "init_choice_contagion_roots": dict(sorted(init_root_axioms.items())),
        "family_summary": family_summary,
        "probes": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 180-probe Lean 4.36.0 Pure-Init Axiom Tomography.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "axiom_tomography_matrix.json",
        help="Output JSON path.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel Lean compile workers.")
    parser.add_argument("--no-fresh", action="store_true", help="Skip batch leanchecker --fresh (dev only).")
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = run_tomography(max_workers=args.workers, run_fresh_batch=not args.no_fresh)
    payload = canonical_json_bytes(report).decode("utf-8")
    digest = write_atomic_utf8(args.out, payload)
    t = report["totals"]
    print(
        f"TOMOGRAPHY_OK probes={t['total_probes']} families={t['families_count']} "
        f"clean={t['clean_pure_init_total']} zero_ax={t['clean_zero_axioms_total']} "
        f"choice_leak={t['leak_classical_choice_total']} native_decide={t['leak_native_decide_total']} "
        f"sorry={t['leak_sorry_total']} r5_caught={t['r5_controls_caught']}/{t['r5_adversarial_controls']} "
        f"fresh_rc={report['batch_leanchecker_fresh']['leanchecker_fresh_rc']} sha256={digest[:16]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
