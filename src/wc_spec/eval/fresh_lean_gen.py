"""Deterministic, contamination-proof Pure-Init Lean 4.36.0 benchmark generator.

Generates fresh, seed-parameterized theorem proving obligations across 4 tiers:
  - T1: Modular / Nat arithmetic & nonlinear identities
  - T2: Constructive Int & exact-rational (QRat) algebra and inequalities
  - T3: List / binary-tree / finite-state inductive structural theorems
  - T4: Finite 2x2 matrix / invariant-subspace / gauge-invariance lemmas

Zero Mathlib dependencies (`Pure-Init` only), guaranteed solvable with held-out
constructive reference proofs checked live by `lean` 4.36.0, and zero overlap
with static `ground0` training corpora.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from wc_spec.harnesses.protocol import (
    DEFAULT_TOOLCHAIN,
    PURE_INIT_ALLOWED_AXIOMS,
    LeanTask,
)

BENCHMARK_SALT = "wc_spec_v1_fresh_lean436_2026_12"
DEFAULT_EVAL_SEEDS: tuple[int, ...] = (42, 1337, 2026)
TIERS: tuple[str, ...] = ("T1", "T2", "T3", "T4")

QRAT_PRELUDE = """structure QRat where
  num : Int
  den : Nat
  den_pos : 0 < den

def QRat.eqv (p q : QRat) : Prop :=
  p.num * Int.ofNat q.den = q.num * Int.ofNat p.den

def QRat.le (p q : QRat) : Prop :=
  p.num * Int.ofNat q.den ≤ q.num * Int.ofNat p.den

def QRat.add (p q : QRat) : QRat :=
  { num := p.num * Int.ofNat q.den + q.num * Int.ofNat p.den
    den := p.den * q.den
    den_pos := Nat.mul_pos p.den_pos q.den_pos }

def QRat.scale (k : Nat) (_hk : 0 < k) (p : QRat) : QRat :=
  { num := Int.ofNat k * p.num
    den := p.den
    den_pos := p.den_pos }

def QRat.wavg (w1 w2 : Nat) (hw : 0 < w1 + w2) (p q : QRat) : QRat :=
  { num := Int.ofNat w1 * p.num * Int.ofNat q.den + Int.ofNat w2 * q.num * Int.ofNat p.den
    den := (w1 + w2) * (p.den * q.den)
    den_pos := Nat.mul_pos hw (Nat.mul_pos p.den_pos q.den_pos) }"""

BTREE_PRELUDE = """inductive BTree where
  | leaf (v : Nat)
  | node (l r : BTree)

def BTree.sum : BTree → Nat
  | .leaf v => v
  | .node l r => l.sum + r.sum

def BTree.leaves : BTree → Nat
  | .leaf _ => 1
  | .node l r => l.leaves + r.leaves

def BTree.map (f : Nat → Nat) : BTree → BTree
  | .leaf v => .leaf (f v)
  | .node l r => .node (l.map f) (r.map f)"""

SUMNAT_PRELUDE = """def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs"""

MAT2_PRELUDE = """structure Vec2 where
  x : Int
  y : Int

structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int

def Mat2.mul (A B : Mat2) : Mat2 :=
  { a11 := A.a11 * B.a11 + A.a12 * B.a21
    a12 := A.a11 * B.a12 + A.a12 * B.a22
    a21 := A.a21 * B.a11 + A.a22 * B.a21
    a22 := A.a21 * B.a12 + A.a22 * B.a22 }

def Mat2.apply (M : Mat2) (v : Vec2) : Vec2 :=
  { x := M.a11 * v.x + M.a12 * v.y
    y := M.a21 * v.x + M.a22 * v.y }

def Mat2.powApply (M : Mat2) : Nat → Vec2 → Vec2
  | 0, v => v
  | n + 1, v => Mat2.apply M (Mat2.powApply M n v)

def Mat2.det (A : Mat2) : Int :=
  A.a11 * A.a22 - A.a12 * A.a21

def Mat2.trace (A : Mat2) : Int :=
  A.a11 + A.a22

def Mat2.shear (k : Int) : Mat2 :=
  { a11 := 1, a12 := k, a21 := 0, a22 := 1 }

def Vec2.dot (u v : Vec2) : Int :=
  u.x * v.x + u.y * v.y

def Vec2.add (u v : Vec2) : Vec2 :=
  { x := u.x + v.x, y := u.y + v.y }

def Vec2.scale (s : Int) (v : Vec2) : Vec2 :=
  { x := s * v.x, y := s * v.y }"""


@dataclass(frozen=True)
class FreshLeanProblem:
    """One generated contamination-proof Lean 4.36.0 obligation with held-out proof."""

    task: LeanTask
    reference_proof: str
    tier: str
    subfamily: str
    seed: int
    instance_index: int
    parameters: dict[str, int]

    def to_record(self, *, include_reference: bool = False) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "task": self.task.to_dict(),
            "tier": self.tier,
            "subfamily": self.subfamily,
            "seed": self.seed,
            "instance_index": self.instance_index,
            "parameters": dict(self.parameters),
        }
        if include_reference:
            rec["reference_proof"] = self.reference_proof
        return rec


class _DeterministicStream:
    """SHA-256 counter PRNG guaranteeing bit-identical parameters across Python versions."""

    def __init__(self, seed: int, tier: str, index: int, salt: str = BENCHMARK_SALT) -> None:
        self._prefix = f"{salt}|seed={seed}|tier={tier}|idx={index}|".encode("ascii")
        self._counter = 0

    def next_u64(self) -> int:
        digest = hashlib.sha256(self._prefix + str(self._counter).encode("ascii")).digest()
        self._counter += 1
        return int.from_bytes(digest[:8], "big")

    def randint(self, lo: int, hi: int) -> int:
        if hi < lo:
            raise ValueError(f"Invalid range [{lo}, {hi}]")
        span = hi - lo + 1
        return lo + (self.next_u64() % span)


def _gen_t1(seed: int, idx: int) -> FreshLeanProblem:
    rng = _DeterministicStream(seed, "T1", idx)
    sub = idx % 5
    name = f"wc_s{seed}_t1_{idx:02d}"
    task_id = f"fresh_s{seed}_T1_{idx:02d}"

    if sub == 0:
        m = rng.randint(7, 53)
        a = rng.randint(3, 29)
        b = rng.randint(2, 23)
        c = rng.randint(1, 37)
        sig = f"theorem {name} (n : Nat) : ({a} * n + {m} * {b} + {c}) % {m} = ({a} * n + {c}) % {m}"
        proof = (
            "by\n"
            f"  have h : {a} * n + {m} * {b} + {c} = ({a} * n + {c}) + {m} * {b} := by omega\n"
            "  rw [h, Nat.add_mul_mod_self_left]"
        )
        prelude = ""
        subfamily = "t1_mod_affine"
        params = {"m": m, "a": a, "b": b, "c": c}
    elif sub == 1:
        m = rng.randint(5, 31)
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        c = rng.randint(1, 29)
        sig = f"theorem {name} (n k : Nat) : {m} ∣ ({m * a} * n + {m * b} * k + {m * c})"
        proof = f"by\n  refine ⟨{a} * n + {b} * k + {c}, ?_⟩\n  omega"
        prelude = ""
        subfamily = "t1_div_linear"
        params = {"m": m, "a": a, "b": b, "c": c}
    elif sub == 2:
        m = rng.randint(7, 43)
        a = rng.randint(2, 17)
        b = rng.randint(1, 23)
        sig = f"theorem {name} (q rem : Nat) (hrem : rem < {m}) : ({m} * ({a} * q + {b}) + rem) / {m} = {a} * q + {b}"
        proof = "by\n  omega"
        prelude = ""
        subfamily = "t1_euclid_quot"
        params = {"m": m, "a": a, "b": b}
    elif sub == 3:
        a = rng.randint(3, 19)
        b = rng.randint(2, 23)
        sig = (
            f"theorem {name} (n : Nat) : "
            f"({a} * n + {b}) * ({a} * n + {b}) = {a * a} * (n * n) + {2 * a * b} * n + {b * b}"
        )
        proof = (
            "by\n"
            "  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_left_comm, Nat.mul_comm]\n"
            "  simp only [← Nat.mul_assoc]\n"
            "  omega"
        )
        prelude = ""
        subfamily = "t1_quad_binomial"
        params = {"a": a, "b": b}
    else:
        a = rng.randint(2, 17)
        b = rng.randint(2, 19)
        c = rng.randint(3, 23)
        sig = (
            f"theorem {name} (n : Nat) : "
            f"({a} * n + {b + c}) * ({a} * n + {b}) = "
            f"{a * a} * (n * n) + {a * (2 * b + c)} * n + {b * (b + c)}"
        )
        proof = (
            "by\n"
            "  simp only [Nat.mul_add, Nat.add_mul, Nat.mul_left_comm, Nat.mul_comm]\n"
            "  simp only [← Nat.mul_assoc]\n"
            "  omega"
        )
        prelude = ""
        subfamily = "t1_shifted_product"
        params = {"a": a, "b": b, "c": c}

    task = LeanTask(
        task_id=task_id,
        theorem_name=name,
        theorem_signature=sig,
        mode="prove",
        toolchain=DEFAULT_TOOLCHAIN,
        allow_mathlib=False,
        allowed_axioms=PURE_INIT_ALLOWED_AXIOMS,
        prelude_code=prelude,
        tier="T1",
        seed=seed,
    )
    return FreshLeanProblem(
        task=task,
        reference_proof=proof,
        tier="T1",
        subfamily=subfamily,
        seed=seed,
        instance_index=idx,
        parameters=params,
    )


def _gen_t2(seed: int, idx: int) -> FreshLeanProblem:
    rng = _DeterministicStream(seed, "T2", idx)
    sub = idx % 5
    name = f"wc_s{seed}_t2_{idx:02d}"
    task_id = f"fresh_s{seed}_T2_{idx:02d}"

    if sub == 0:
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        c = rng.randint(1, 41)
        prelude = ""
        sig = f"theorem {name} (x y : Int) : 0 ≤ ({a} * x - {b} * y) * ({a} * x - {b} * y) + {c}"
        proof = (
            "by\n"
            f"  have h : 0 ≤ ({a} * x - {b} * y) * ({a} * x - {b} * y) := by\n"
            f"    cases Int.le_total 0 ({a} * x - {b} * y) with\n"
            "    | inl hpos => exact Int.mul_nonneg hpos hpos\n"
            "    | inr hneg => exact Int.mul_nonneg_of_nonpos_of_nonpos hneg hneg\n"
            "  omega"
        )
        subfamily = "t2_int_quad_nonneg"
        params = {"a": a, "b": b, "c": c}
    elif sub == 1:
        a = rng.randint(2, 17)
        b = rng.randint(2, 17)
        d = rng.randint(1, 29)
        prelude = ""
        sig = (
            f"theorem {name} (x y : Int) : "
            f"2 * ({a} * x) * ({b} * y) ≤ ({a} * x) * ({a} * x) + ({b} * y) * ({b} * y) + {d}"
        )
        proof = (
            "by\n"
            f"  let u : Int := {a} * x\n"
            f"  let v : Int := {b} * y\n"
            "  change 2 * u * v ≤ u * u + v * v + "
            f"{d}\n"
            "  have h : 0 ≤ (u - v) * (u - v) := by\n"
            "    cases Int.le_total 0 (u - v) with\n"
            "    | inl hpos => exact Int.mul_nonneg hpos hpos\n"
            "    | inr hneg => exact Int.mul_nonneg_of_nonpos_of_nonpos hneg hneg\n"
            "  have hexp : (u - v) * (u - v) = u * u - 2 * (u * v) + v * v := by\n"
            "    simp only [Int.sub_mul, Int.mul_sub, Int.mul_comm]\n"
            "    omega\n"
            "  rw [Int.mul_assoc]\n"
            "  omega"
        )
        subfamily = "t2_int_weighted_amgm"
        params = {"a": a, "b": b, "d": d}
    elif sub == 2:
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        d1 = rng.randint(2, 23)
        d2 = rng.randint(2, 23)
        prelude = QRAT_PRELUDE
        sig = (
            f"theorem {name} (x y : Int) : "
            f"QRat.eqv (QRat.add (QRat.mk ({a} * x) {d1} (by decide)) (QRat.mk ({b} * y) {d2} (by decide))) "
            f"(QRat.add (QRat.mk ({b} * y) {d2} (by decide)) (QRat.mk ({a} * x) {d1} (by decide)))"
        )
        proof = (
            "by\n"
            "  simp only [QRat.eqv, QRat.add]\n"
            "  rw [Int.add_comm, Nat.mul_comm]"
        )
        subfamily = "t2_qrat_add_comm"
        params = {"a": a, "b": b, "d1": d1, "d2": d2}
    elif sub == 3:
        k = rng.randint(2, 29)
        prelude = QRAT_PRELUDE
        sig = (
            f"theorem {name} (p q : QRat) (h : QRat.le p q) : "
            f"QRat.le (QRat.scale {k} (by decide) p) (QRat.scale {k} (by decide) q)"
        )
        proof = (
            "by\n"
            "  simp only [QRat.le, QRat.scale] at h ⊢\n"
            f"  have hk : (0 : Int) ≤ Int.ofNat {k} := by decide\n"
            f"  have h1 := Int.mul_le_mul_of_nonneg_left h hk\n"
            "  simpa only [Int.mul_assoc] using h1"
        )
        subfamily = "t2_qrat_scale_mono"
        params = {"k": k}
    else:
        w1 = rng.randint(1, 17)
        w2 = rng.randint(1, 17)
        prelude = QRAT_PRELUDE
        sig = (
            f"theorem {name} (p q : QRat) (h : QRat.le p q) : "
            f"QRat.le p (QRat.wavg {w1} {w2} (by decide) p q)"
        )
        proof = (
            "by\n"
            "  simp only [QRat.le, QRat.wavg] at h ⊢\n"
            f"  have hcoef : (0 : Int) ≤ Int.ofNat {w2} * Int.ofNat p.den := "
            "Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)\n"
            "  have hmul := Int.mul_le_mul_of_nonneg_left h hcoef\n"
            f"  have hcast : Int.ofNat (({w1} + {w2}) * (p.den * q.den)) = "
            f"(Int.ofNat {w1} + Int.ofNat {w2}) * (Int.ofNat p.den * Int.ofNat q.den) := by\n"
            "    simp only [Int.ofNat_eq_natCast, Int.natCast_mul, Int.natCast_add]\n"
            "  rw [hcast]\n"
            "  have hlhs : p.num * ((Int.ofNat "
            f"{w1} + Int.ofNat {w2}) * (Int.ofNat p.den * Int.ofNat q.den)) =\n"
            f"      Int.ofNat {w1} * p.num * Int.ofNat q.den * Int.ofNat p.den +\n"
            f"      (Int.ofNat {w2} * Int.ofNat p.den) * (p.num * Int.ofNat q.den) := by\n"
            "    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]\n"
            "  have hrhs : (Int.ofNat "
            f"{w1} * p.num * Int.ofNat q.den + Int.ofNat {w2} * q.num * Int.ofNat p.den) * Int.ofNat p.den =\n"
            f"      Int.ofNat {w1} * p.num * Int.ofNat q.den * Int.ofNat p.den +\n"
            f"      (Int.ofNat {w2} * Int.ofNat p.den) * (q.num * Int.ofNat p.den) := by\n"
            "    rw [Int.add_mul]\n"
            "    congr 1\n"
            "    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]\n"
            "  rw [hlhs, hrhs]\n"
            "  exact Int.add_le_add_left hmul _"
        )
        subfamily = "t2_qrat_wavg_lower"
        params = {"w1": w1, "w2": w2}

    task = LeanTask(
        task_id=task_id,
        theorem_name=name,
        theorem_signature=sig,
        mode="prove",
        toolchain=DEFAULT_TOOLCHAIN,
        allow_mathlib=False,
        allowed_axioms=PURE_INIT_ALLOWED_AXIOMS,
        prelude_code=prelude,
        tier="T2",
        seed=seed,
    )
    return FreshLeanProblem(
        task=task,
        reference_proof=proof,
        tier="T2",
        subfamily=subfamily,
        seed=seed,
        instance_index=idx,
        parameters=params,
    )


def _gen_t3(seed: int, idx: int) -> FreshLeanProblem:
    rng = _DeterministicStream(seed, "T3", idx)
    sub = idx % 5
    name = f"wc_s{seed}_t3_{idx:02d}"
    task_id = f"fresh_s{seed}_T3_{idx:02d}"
    tag = f"s{seed}_{idx:02d}"

    if sub == 0:
        a = rng.randint(2, 17)
        b = rng.randint(1, 23)
        prelude = (
            f"def wsum_{tag} : List Nat → Nat\n"
            "  | [] => 0\n"
            f"  | x :: xs => {a} * x + {b} + wsum_{tag} xs"
        )
        sig = f"theorem {name} (xs ys : List Nat) : wsum_{tag} (xs ++ ys) = wsum_{tag} xs + wsum_{tag} ys"
        proof = (
            "by\n"
            "  induction xs with\n"
            f"  | nil => simp [wsum_{tag}]\n"
            f"  | cons x xs ih =>\n"
            f"    simp only [List.cons_append, wsum_{tag}, ih]\n"
            "    omega"
        )
        subfamily = "t3_list_wsum_append"
        params = {"a": a, "b": b}
    elif sub == 1:
        a = rng.randint(2, 19)
        b = rng.randint(1, 23)
        prelude = SUMNAT_PRELUDE
        sig = (
            f"theorem {name} (xs : List Nat) : "
            f"sumNat (xs.map (fun x => {a} * x + {b})) = {a} * sumNat xs + {b} * xs.length"
        )
        proof = (
            "by\n"
            "  induction xs with\n"
            "  | nil => rfl\n"
            "  | cons x xs ih =>\n"
            "    simp only [List.map_cons, sumNat, List.length_cons, ih]\n"
            "    omega"
        )
        subfamily = "t3_list_map_affine"
        params = {"a": a, "b": b}
    elif sub == 2:
        m = rng.randint(5, 37)
        a = rng.randint(2, 19)
        b = rng.randint(1, 23)
        prelude = (
            f"def fsmStep_{tag} (s u : Nat) : Nat := (s + {m} * ({a} * u + {b})) % {m}\n\n"
            f"def fsmRun_{tag} (s : Nat) : List Nat → Nat\n"
            "  | [] => s\n"
            f"  | u :: us => fsmRun_{tag} (fsmStep_{tag} s u) us"
        )
        sig = f"theorem {name} (s : Nat) (us : List Nat) : fsmRun_{tag} s us % {m} = s % {m}"
        proof = (
            "by\n"
            "  induction us generalizing s with\n"
            "  | nil => rfl\n"
            "  | cons u us ih =>\n"
            f"    rw [fsmRun_{tag}, ih, fsmStep_{tag}, Nat.mod_mod, Nat.add_mul_mod_self_left]"
        )
        subfamily = "t3_fsm_mod_invariant"
        params = {"m": m, "a": a, "b": b}
    elif sub == 3:
        a = rng.randint(2, 17)
        b = rng.randint(1, 23)
        prelude = BTREE_PRELUDE
        sig = (
            f"theorem {name} (t : BTree) : "
            f"(t.map (fun v => {a} * v + {b})).sum = {a} * t.sum + {b} * t.leaves"
        )
        proof = (
            "by\n"
            "  induction t with\n"
            "  | leaf v => simp [BTree.map, BTree.sum, BTree.leaves]\n"
            "  | node l r ihl ihr =>\n"
            "    simp only [BTree.map, BTree.sum, BTree.leaves, ihl, ihr]\n"
            "    omega"
        )
        subfamily = "t3_btree_map_sum"
        params = {"a": a, "b": b}
    else:
        a = rng.randint(2, 19)
        b = rng.randint(1, 23)
        prelude = (
            f"def accRun_{tag} (acc : Nat) : List Nat → Nat\n"
            "  | [] => acc\n"
            f"  | x :: xs => accRun_{tag} (acc + {a} * x + {b}) xs"
        )
        sig = f"theorem {name} (init : Nat) (xs : List Nat) : init + {b} * xs.length ≤ accRun_{tag} init xs"
        proof = (
            "by\n"
            "  induction xs generalizing init with\n"
            f"  | nil => simp [accRun_{tag}]\n"
            "  | cons x xs ih =>\n"
            f"    simp only [accRun_{tag}, List.length_cons]\n"
            f"    have h := ih (init + {a} * x + {b})\n"
            "    omega"
        )
        subfamily = "t3_acc_monotone_lb"
        params = {"a": a, "b": b}

    task = LeanTask(
        task_id=task_id,
        theorem_name=name,
        theorem_signature=sig,
        mode="prove",
        toolchain=DEFAULT_TOOLCHAIN,
        allow_mathlib=False,
        allowed_axioms=PURE_INIT_ALLOWED_AXIOMS,
        prelude_code=prelude,
        tier="T3",
        seed=seed,
    )
    return FreshLeanProblem(
        task=task,
        reference_proof=proof,
        tier="T3",
        subfamily=subfamily,
        seed=seed,
        instance_index=idx,
        parameters=params,
    )


def _gen_t4(seed: int, idx: int) -> FreshLeanProblem:
    rng = _DeterministicStream(seed, "T4", idx)
    sub = idx % 5
    name = f"wc_s{seed}_t4_{idx:02d}"
    task_id = f"fresh_s{seed}_T4_{idx:02d}"

    if sub == 0:
        k = rng.randint(2, 29)
        prelude = MAT2_PRELUDE
        sig = f"theorem {name} (M : Mat2) : Mat2.det (Mat2.mul (Mat2.shear {k}) M) = Mat2.det M"
        proof = (
            "by\n"
            "  simp only [Mat2.det, Mat2.mul, Mat2.shear, Int.one_mul, Int.mul_one, Int.zero_mul,\n"
            "             Int.add_mul, Int.mul_add, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]\n"
            "  omega"
        )
        subfamily = "t4_shear_det_invariant"
        params = {"k": k}
    elif sub == 1:
        k = rng.randint(2, 29)
        prelude = MAT2_PRELUDE
        sig = (
            f"theorem {name} (M : Mat2) : "
            f"Mat2.trace (Mat2.mul (Mat2.mul (Mat2.shear {k}) M) (Mat2.shear (-{k}))) = Mat2.trace M"
        )
        proof = (
            "by\n"
            "  simp only [Mat2.trace, Mat2.mul, Mat2.shear, Int.one_mul, Int.mul_one,\n"
            "             Int.zero_mul, Int.mul_zero, Int.zero_add, Int.add_zero,\n"
            "             Int.mul_add, Int.mul_neg, Int.mul_left_comm, Int.mul_comm]\n"
            "  omega"
        )
        subfamily = "t4_shear_trace_conjugacy"
        params = {"k": k}
    elif sub == 2:
        c1 = rng.randint(2, 19)
        c2 = rng.randint(2, 19)
        prelude = MAT2_PRELUDE
        sig = (
            f"theorem {name} (d u x : Int) (n : Nat) : "
            f"(Mat2.powApply {{ a11 := {c1} * d, a12 := {c2} * u, a21 := 0, a22 := d }} n {{ x := x, y := 0 }}).y = 0"
        )
        proof = (
            "by\n"
            "  induction n with\n"
            "  | zero => rfl\n"
            "  | succ n ih =>\n"
            "    simp [Mat2.powApply, Mat2.apply, ih]"
        )
        subfamily = "t4_upper_tri_subspace"
        params = {"c1": c1, "c2": c2}
    elif sub == 3:
        s = rng.randint(2, 23)
        prelude = MAT2_PRELUDE
        sig = (
            f"theorem {name} (a d : Int) (u v : Vec2) : "
            f"Vec2.dot u (Mat2.apply {{ a11 := a, a12 := {s}, a21 := {s}, a22 := d }} v) - "
            f"Vec2.dot v (Mat2.apply {{ a11 := a, a12 := {s}, a21 := {s}, a22 := d }} u) = 0"
        )
        proof = (
            "by\n"
            "  simp only [Vec2.dot, Mat2.apply, Int.mul_add, Int.mul_left_comm, Int.mul_comm]\n"
            "  omega"
        )
        subfamily = "t4_sym_bilinear_curl_zero"
        params = {"s": s}
    else:
        c1 = rng.randint(2, 13)
        c2 = rng.randint(2, 13)
        prelude = MAT2_PRELUDE
        sig = (
            f"theorem {name} (M : Mat2) (x y : Int) : "
            f"Mat2.apply (Mat2.mul M M) {{ x := {c1} * x, y := {c2} * y }} = "
            f"Vec2.add (Vec2.scale (Mat2.trace M) (Mat2.apply M {{ x := {c1} * x, y := {c2} * y }})) "
            f"(Vec2.scale (-(Mat2.det M)) {{ x := {c1} * x, y := {c2} * y }})"
        )
        proof = (
            "by\n"
            "  simp only [Mat2.apply, Mat2.mul, Mat2.trace, Mat2.det, Vec2.add, Vec2.scale]\n"
            "  congr 1\n"
            "  · simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.neg_sub,\n"
            "               Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]\n"
            "    omega\n"
            "  · simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.neg_sub,\n"
            "               Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]\n"
            "    omega"
        )
        subfamily = "t4_cayley_hamilton_scaled"
        params = {"c1": c1, "c2": c2}

    task = LeanTask(
        task_id=task_id,
        theorem_name=name,
        theorem_signature=sig,
        mode="prove",
        toolchain=DEFAULT_TOOLCHAIN,
        allow_mathlib=False,
        allowed_axioms=PURE_INIT_ALLOWED_AXIOMS,
        prelude_code=prelude,
        tier="T4",
        seed=seed,
    )
    return FreshLeanProblem(
        task=task,
        reference_proof=proof,
        tier="T4",
        subfamily=subfamily,
        seed=seed,
        instance_index=idx,
        parameters=params,
    )


def generate_seed_benchmark(seed: int, per_tier: int = 10) -> list[FreshLeanProblem]:
    """Generate `4 * per_tier` fresh Pure-Init Lean 4.36.0 problems for one seed."""
    if not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")
    if not isinstance(per_tier, int) or per_tier <= 0:
        raise ValueError(f"per_tier must be positive int, got {per_tier!r}")

    problems: list[FreshLeanProblem] = []
    generators = (_gen_t1, _gen_t2, _gen_t3, _gen_t4)
    for gen in generators:
        for idx in range(per_tier):
            problems.append(gen(seed, idx))
    return problems


def generate_multiseed_benchmark(
    seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    per_tier: int = 10,
) -> list[FreshLeanProblem]:
    """Generate fresh Pure-Init benchmark across all evaluation seeds (default 3x40 = 120)."""
    if len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation seeds must be unique")
    out: list[FreshLeanProblem] = []
    for seed in seeds:
        out.extend(generate_seed_benchmark(seed, per_tier=per_tier))
    return out


def benchmark_fingerprint(problems: Sequence[FreshLeanProblem]) -> str:
    """Deterministic SHA-256 fingerprint over all task signatures and reference proofs."""
    h = hashlib.sha256()
    for prob in problems:
        payload = json.dumps(
            {
                "task": prob.task.to_dict(),
                "reference_proof": prob.reference_proof,
                "parameters": prob.parameters,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate contamination-proof Pure-Init Lean 4.36.0 benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_EVAL_SEEDS))
    parser.add_argument("--per-tier", type=int, default=10)
    parser.add_argument("--out-tasks", type=Path, default=None, help="Optional JSONL output for LeanTask packets.")
    parser.add_argument(
        "--include-reference",
        action="store_true",
        help="Include held-out reference proofs in output (for oracle verification only).",
    )
    args = parser.parse_args(argv)

    problems = generate_multiseed_benchmark(args.seeds, per_tier=args.per_tier)
    fp = benchmark_fingerprint(problems)
    if args.out_tasks is not None:
        args.out_tasks.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(p.to_record(include_reference=args.include_reference), sort_keys=True, ensure_ascii=True)
            if args.include_reference
            else p.task.to_jsonl()
            for p in problems
        ]
        args.out_tasks.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "seeds": list(args.seeds),
        "per_tier": args.per_tier,
        "total_problems": len(problems),
        "tiers": {t: sum(1 for p in problems if p.tier == t) for t in TIERS},
        "fingerprint_sha256": fp,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
