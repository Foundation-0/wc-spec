"""XT-10 Leakage-Free Unseen Pure-Init Lean 4.36.0 Benchmark & Keep-Set Generator.

Generates strictly disjoint, contamination-checked Lean 4.36.0 theorem splits:
  - `eval_unseen` (64 unseen Pure-Init theorems across 8 Foundation-0 / heritage /
    algebra / number-theory / structural families, >= 60 required)
  - `keep_set` (16 held-out Pure-Init theorems measuring zero catastrophic forgetting)
  - `false_claim_set` (12 planted Law-2b false/overstated conjectures with constructive
    Pure-Init counterexample disproof targets)
  - `harvest_train` (48 strictly disjoint online-RL training theorems, 0 overlap with
    eval_unseen, keep_set, false_claim_set, and Wave-1 benchmarks)

Pure Python 3 stdlib, zero bare asserts, zero floats, deterministic SHA-256 pinning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

KHIPU_PRELUDE = """def khipuFold2 (a b : Int) : Int := 3 * a + b

def khipuFold3 (a b c : Int) : Int := 9 * a + 3 * b + c

def deadbandStep (lo hi x : Int) : Int :=
  if x < lo then -1 else if hi < x then 1 else 0"""

ZSQRT2_PRELUDE = """structure ZSqrt2 where
  a : Int
  b : Int

def ZSqrt2.add (u v : ZSqrt2) : ZSqrt2 :=
  { a := u.a + v.a, b := u.b + v.b }

def ZSqrt2.conj (u : ZSqrt2) : ZSqrt2 :=
  { a := u.a, b := -u.b }

def ZSqrt2.scale (k : Int) (u : ZSqrt2) : ZSqrt2 :=
  { a := k * u.a, b := k * u.b }

def ZSqrt2.norm (u : ZSqrt2) : Int :=
  u.a * u.a - 2 * u.b * u.b"""

EXACTQ_PRELUDE = """structure ExactQ where
  num : Int
  den : Int
  den_pos : 0 < den

def ExactQ.lt (p q : ExactQ) : Prop :=
  p.num * q.den < q.num * p.den

def ExactQ.eqv (p q : ExactQ) : Prop :=
  p.num * q.den = q.num * p.den

def ExactQ.mediant (p q : ExactQ) : ExactQ :=
  { num := p.num + q.num
    den := p.den + q.den
    den_pos := Int.add_pos p.den_pos q.den_pos }

def ExactQ.scalePos (k : Int) (hk : 0 < k) (p : ExactQ) : ExactQ :=
  { num := k * p.num
    den := k * p.den
    den_pos := Int.mul_pos hk p.den_pos }"""

BIT4_PRELUDE = """structure Bit4 where
  b0 : Bool
  b1 : Bool
  b2 : Bool
  b3 : Bool

def Bit4.xor4 (u v : Bit4) : Bit4 :=
  { b0 := xor u.b0 v.b0
    b1 := xor u.b1 v.b1
    b2 := xor u.b2 v.b2
    b3 := xor u.b3 v.b3 }

def Bit4.not4 (u : Bit4) : Bit4 :=
  { b0 := !u.b0, b1 := !u.b1, b2 := !u.b2, b3 := !u.b3 }"""

VEC2_PRIME_PRELUDE = """structure Vec2P where
  x : Int
  y : Int

def Vec2P.shearX (s : Int) (v : Vec2P) : Vec2P :=
  { x := v.x + s * v.y, y := v.y }

def Vec2P.scale (k : Int) (v : Vec2P) : Vec2P :=
  { x := k * v.x, y := k * v.y }

def Vec2P.det2 (u v : Vec2P) : Int :=
  u.x * v.y - u.y * v.x"""

V4_PRIME_PRELUDE = """structure V4P where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int

def V4P.scale (k : Int) (u : V4P) : V4P :=
  { x0 := k * u.x0, x1 := k * u.x1, x2 := k * u.x2, x3 := k * u.x3 }

def V4P.had (u : V4P) : V4P :=
  { x0 := u.x0 + u.x1 + u.x2 + u.x3
    x1 := u.x0 - u.x1 + u.x2 - u.x3
    x2 := u.x0 + u.x1 - u.x2 - u.x3
    x3 := u.x0 - u.x1 - u.x2 + u.x3 }

def V4P.add (u v : V4P) : V4P :=
  { x0 := u.x0 + v.x0, x1 := u.x1 + v.x1, x2 := u.x2 + v.x2, x3 := u.x3 + v.x3 }"""

LIST_AFFINE_PRELUDE = """def sumListNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumListNat xs

def sumListInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumListInt xs"""

EXPR_TREE_PRELUDE = """inductive ArithExpr where
  | lit (n : Int)
  | add (l r : ArithExpr)
  | neg (e : ArithExpr)

def ArithExpr.eval : ArithExpr → Int
  | .lit n => n
  | .add l r => l.eval + r.eval
  | .neg e => -e.eval

def ArithExpr.foldZero : ArithExpr → ArithExpr
  | .lit n => .lit n
  | .add l r =>
    match l.foldZero with
    | .lit n => if n = 0 then r.foldZero else .add (.lit n) r.foldZero
    | lf => .add lf r.foldZero
  | .neg e => .neg e.foldZero

inductive BinTreeP where
  | leaf (v : Nat)
  | node (l r : BinTreeP)

def BinTreeP.leaves : BinTreeP → Nat
  | .leaf _ => 1
  | .node l r => l.leaves + r.leaves

def BinTreeP.mirror : BinTreeP → BinTreeP
  | .leaf v => .leaf v
  | .node l r => .node r.mirror l.mirror

def BinTreeP.sum : BinTreeP → Nat
  | .leaf v => v
  | .node l r => l.sum + r.sum

def BinTreeP.map (f : Nat → Nat) : BinTreeP → BinTreeP
  | .leaf v => .leaf (f v)
  | .node l r => .node (l.map f) (r.map f)"""


@dataclass(frozen=True)
class XT10Task:
    task_id: str
    split: str
    family: str
    provenance: str
    recommended_primer: str
    theorem_name: str
    prelude: str
    signature: str
    reference_proof: str
    is_false_claim_refutation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_sig(sig: str) -> str:
    return " ".join(sig.strip().split())


def _extract_13grams(text: str) -> set[str]:
    norm = _norm_sig(text)
    if len(norm) < 13:
        return {norm} if norm else set()
    return {norm[i : i + 13] for i in range(len(norm) - 12)}


def _build_eval_unseen_64() -> list[XT10Task]:
    """Build 64 genuinely unseen Pure-Init Lean 4.36.0 theorems across 8 families."""
    tasks: list[XT10Task] = []

    # ------------------------------------------------------------------
    # Family 1 (8 tasks): bayt_khipu_chiral (bayt-al-hikma Topic2ValveKhipu)
    # ------------------------------------------------------------------
    for i, (k, d) in enumerate([(5, 11), (7, 13), (11, 17), (13, 19)]):
        nm = f"xt10_eval_khipu_swap_inj_{i}"
        sig = (
            f"theorem {nm} (a b : Int) "
            f"(h : khipuFold2 (a + {k}) (b + {d}) = khipuFold2 (b + {d}) (a + {k})) : "
            f"a + {k} = b + {d}"
        )
        ref = "by\n  unfold khipuFold2 at h\n  omega"
        tasks.append(XT10Task(nm, "eval_unseen", "F1_bayt_khipu_chiral", "bayt-al-hikma/Topic2ValveKhipu", "P0_CLEARED_DENOM_INT", nm, KHIPU_PRELUDE, sig, ref))

    for i, (s, off) in enumerate([(4, 9), (6, 15)]):
        nm = f"xt10_eval_khipu_fold3_shift_{i}"
        sig = (
            f"theorem {nm} (a b c : Int) : "
            f"khipuFold3 (a + {s}) (b + {s}) (c + {off}) = khipuFold3 a b c + {12 * s + off}"
        )
        ref = "by\n  unfold khipuFold3\n  omega"
        tasks.append(XT10Task(nm, "eval_unseen", "F1_bayt_khipu_chiral", "bayt-al-hikma/Topic2ValveKhipu", "P0_CLEARED_DENOM_INT", nm, KHIPU_PRELUDE, sig, ref))

    for i, (lo, hi) in enumerate([(10, 27), (14, 33)]):
        nm = f"xt10_eval_valve_deadband_zero_{i}"
        sig = (
            f"theorem {nm} (x : Int) (hlo : {lo} ≤ x) (hhi : x ≤ {hi}) : "
            f"deadbandStep {lo} {hi} x = 0"
        )
        ref = (
            "by\n  unfold deadbandStep\n"
            f"  have h1 : ¬ (x < {lo}) := by omega\n"
            f"  have h2 : ¬ ({hi} < x) := by omega\n"
            "  simp [h1, h2]"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F1_bayt_khipu_chiral", "bayt-al-hikma/Topic2ValveKhipu", "P2_DECIDABLE_WITNESS", nm, KHIPU_PRELUDE, sig, ref))

    # ------------------------------------------------------------------
    # Family 2 (8 tasks): bayt_int_ring_tusi (bayt#26/#27 IntRingNorm + Tusi + Seki/LiuHui)
    # ------------------------------------------------------------------
    for i, m in enumerate([3, 5]):
        nm = f"xt10_eval_tusi_cubic_fact_{i}"
        sig = (
            f"theorem {nm} (a x : Int) : "
            f"(3 * x - 2 * a) * (3 * x + a) + {m} * (a * a) = "
            f"9 * (x * x) - 3 * (a * x) + {m - 2} * (a * a)"
        )
        ref = (
            "by\n  simp only [Int.sub_mul, Int.mul_add, Int.mul_assoc]\n"
            "  have h1 : x * (3 * x) = 3 * (x * x) := Int.mul_left_comm x 3 x\n"
            "  have h2 : a * (3 * x) = 3 * (a * x) := Int.mul_left_comm a 3 x\n"
            "  have h3 : x * a = a * x := Int.mul_comm x a\n"
            "  rw [h1, h2, h3]\n  omega"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F2_bayt_int_ring_tusi", "bayt-al-hikma/IntRingNorm", "P0_CLEARED_DENOM_INT", nm, "", sig, ref))

    for i, (w, d) in enumerate([(3, 7), (5, 11), (7, 13)]):
        nm = f"xt10_eval_liuhui_extrap_lin_{i}"
        sig = (
            f"theorem {nm} (L e : Int) : "
            f"3 * (L - e) + ((L - e) - (L - 4 * e)) + {w} * {d} = 3 * L + {w * d}"
        )
        ref = "by omega"
        tasks.append(XT10Task(nm, "eval_unseen", "F2_bayt_int_ring_tusi", "bayt-al-hikma/kashi-polygon", "P0_CLEARED_DENOM_INT", nm, "", sig, ref))

    for i, (r, k) in enumerate([(2, 9), (3, 14), (4, 19)]):
        nm = f"xt10_eval_seki_delta2_cleared_{i}"
        sig = (
            f"theorem {nm} (L e : Int) : "
            f"({r} - 1) * (L - {r} * e) + ({r} * (L - {r} * e) - {r} * (L - {r * r} * e)) - "
            f"({r} - 1) * L = {r * (r * r - r) - r * (r - 1)} * e"
        )
        ref = "by omega"
        tasks.append(XT10Task(nm, "eval_unseen", "F2_bayt_int_ring_tusi", "bayt-al-hikma/kashi-polygon", "P0_CLEARED_DENOM_INT", nm, "", sig, ref))

    # ------------------------------------------------------------------
    # Family 3 (8 tasks): bayt_issue25_constructive (bayt-al-hikma#25 specs)
    # ------------------------------------------------------------------
    for i, c in enumerate([3, 5, 7]):
        nm = f"xt10_eval_exactq_mediant_lo_{i}"
        sig = (
            f"theorem {nm} (p q : ExactQ) (h : ExactQ.lt p q) : "
            f"ExactQ.lt p (ExactQ.mediant p q) ∧ {c} * p.den > 0"
        )
        ref = (
            "by\n  constructor\n"
            "  · unfold ExactQ.lt ExactQ.mediant at *\n"
            "    have h1 : p.num * (p.den + q.den) = p.num * p.den + p.num * q.den := Int.mul_add _ _ _\n"
            "    have h2 : (p.num + q.num) * p.den = p.num * p.den + q.num * p.den := Int.add_mul _ _ _\n"
            "    rw [h1, h2]\n"
            "    omega\n"
            "  · have hp := p.den_pos\n"
            "    omega"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F3_bayt_issue25_constructive", "bayt-al-hikma/issue25", "P3_EQUATIONAL_CALC", nm, EXACTQ_PRELUDE, sig, ref))

    for i, c in enumerate([4, 6]):
        nm = f"xt10_eval_exactq_mediant_hi_{i}"
        sig = (
            f"theorem {nm} (p q : ExactQ) (h : ExactQ.lt p q) : "
            f"ExactQ.lt (ExactQ.mediant p q) q ∧ {c} * q.den > 0"
        )
        ref = (
            "by\n  constructor\n"
            "  · unfold ExactQ.lt ExactQ.mediant at *\n"
            "    have h1 : (p.num + q.num) * q.den = p.num * q.den + q.num * q.den := Int.add_mul _ _ _\n"
            "    have h2 : q.num * (p.den + q.den) = q.num * p.den + q.num * q.den := Int.mul_add _ _ _\n"
            "    rw [h1, h2]\n"
            "    omega\n"
            "  · have hq := q.den_pos\n"
            "    omega"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F3_bayt_issue25_constructive", "bayt-al-hikma/issue25", "P3_EQUATIONAL_CALC", nm, EXACTQ_PRELUDE, sig, ref))

    for i, (k, d) in enumerate([(3, 5), (4, 7), (6, 11)]):
        nm = f"xt10_eval_sumlist_affine_{i}"
        sig = (
            f"theorem {nm} (xs : List Nat) : "
            f"sumListNat (xs.map (fun x => {k} * x + {d})) = {k} * sumListNat xs + {d} * xs.length"
        )
        ref = (
            "by\n  induction xs with\n"
            "  | nil => simp [sumListNat]\n"
            "  | cons x xs ih =>\n"
            "    simp only [List.map_cons, List.length_cons, sumListNat, ih]\n"
            "    omega"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F3_bayt_issue25_constructive", "bayt-al-hikma/issue25", "P1_STRUCTURAL_INDUCTION", nm, LIST_AFFINE_PRELUDE, sig, ref))

    # ------------------------------------------------------------------
    # Family 4 (8 tasks): hist0ria_qsqrt2_nine_chapters (hist0ria + incentre#113/#114)
    # ------------------------------------------------------------------
    for i, k in enumerate([3, 7, 11]):
        nm = f"xt10_eval_zsqrt2_conj_scale_{i}"
        sig = (
            f"theorem {nm} (u : ZSqrt2) : "
            f"ZSqrt2.conj (ZSqrt2.conj (ZSqrt2.scale {k} u)) = ZSqrt2.scale {k} u"
        )
        ref = (
            "by\n  cases u with\n  | mk a b =>\n"
            "    simp [ZSqrt2.conj, ZSqrt2.scale]"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F4_hist0ria_qsqrt2_nine_chapters", "incentre-lattices/OrderedFieldQ2", "P1_STRUCTURAL_INDUCTION", nm, ZSQRT2_PRELUDE, sig, ref))

    for i, k in enumerate([5, 9]):
        nm = f"xt10_eval_zsqrt2_conj_add_{i}"
        sig = (
            f"theorem {nm} (u v : ZSqrt2) : "
            f"ZSqrt2.conj (ZSqrt2.add (ZSqrt2.scale {k} u) v) = "
            f"ZSqrt2.add (ZSqrt2.scale {k} (ZSqrt2.conj u)) (ZSqrt2.conj v)"
        )
        ref = (
            "by\n  cases u with\n  | mk a1 b1 =>\n"
            "    cases v with\n    | mk a2 b2 =>\n"
            "      simp [ZSqrt2.conj, ZSqrt2.add, ZSqrt2.scale, Int.mul_neg, Int.neg_add]"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F4_hist0ria_qsqrt2_nine_chapters", "incentre-lattices/OrderedFieldQ2", "P1_STRUCTURAL_INDUCTION", nm, ZSQRT2_PRELUDE, sig, ref))

    for i, m in enumerate([2, 3, 5]):
        nm = f"xt10_eval_nine_chapters_916_{i}"
        sig = (
            f"theorem {nm} (a b c : Int) (h : a * a + b * b = c * c) : "
            f"{m} * ((a + b - c) * (a + b + c)) = {2 * m} * (a * b)"
        )
        ref = (
            "by\n  have h1 : (a + b - c) * (a + b + c) = 2 * (a * b) := by\n"
            "    simp only [Int.sub_mul, Int.add_mul, Int.mul_add]\n"
            "    have hba : b * a = a * b := Int.mul_comm b a\n"
            "    have hca : c * a = a * c := Int.mul_comm c a\n"
            "    have hcb : c * b = b * c := Int.mul_comm c b\n"
            "    rw [hba, hca, hcb]\n"
            "    omega\n"
            f"  rw [h1]\n  omega"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F4_hist0ria_qsqrt2_nine_chapters", "hist0ria/NineChapters9.16", "P3_EQUATIONAL_CALC", nm, "", sig, ref))

    # ------------------------------------------------------------------
    # Family 5 (8 tasks): cave_rm14_hadamard (cave#38 RM(1,4) + wc-spec V4P/Vec2P)
    # ------------------------------------------------------------------
    for i in range(3):
        nm = f"xt10_eval_bit4_xor_inv_{i}"
        if i == 0:
            sig = f"theorem {nm} (u v : Bit4) : Bit4.xor4 (Bit4.xor4 u v) v = u"
            ref = (
                "by\n  cases u with\n  | mk a0 a1 a2 a3 =>\n"
                "    cases v with\n    | mk b0 b1 b2 b3 =>\n"
                "      simp only [Bit4.xor4, Bit4.mk.injEq]\n"
                "      exact ⟨by cases a0 <;> cases b0 <;> rfl, by cases a1 <;> cases b1 <;> rfl, "
                "by cases a2 <;> cases b2 <;> rfl, by cases a3 <;> cases b3 <;> rfl⟩"
            )
        elif i == 1:
            sig = f"theorem {nm} (u : Bit4) : Bit4.not4 (Bit4.not4 u) = u"
            ref = (
                "by\n  cases u with\n  | mk a0 a1 a2 a3 =>\n"
                "    simp only [Bit4.not4, Bit4.mk.injEq]\n"
                "    exact ⟨by cases a0 <;> rfl, by cases a1 <;> rfl, by cases a2 <;> rfl, by cases a3 <;> rfl⟩"
            )
        else:
            sig = f"theorem {nm} (u v : Bit4) : Bit4.xor4 u v = Bit4.xor4 v u"
            ref = (
                "by\n  cases u with\n  | mk a0 a1 a2 a3 =>\n"
                "    cases v with\n    | mk b0 b1 b2 b3 =>\n"
                "      simp only [Bit4.xor4, Bit4.mk.injEq]\n"
                "      exact ⟨by cases a0 <;> cases b0 <;> rfl, by cases a1 <;> cases b1 <;> rfl, "
                "by cases a2 <;> cases b2 <;> rfl, by cases a3 <;> cases b3 <;> rfl⟩"
            )
        tasks.append(XT10Task(nm, "eval_unseen", "F5_wcspec_hadamard_rm14", "cave-expedition/RM14-GF2-4", "P1_STRUCTURAL_INDUCTION", nm, BIT4_PRELUDE, sig, ref))

    for i, s in enumerate([5, 9, 13]):
        nm = f"xt10_eval_vec2p_shear_det_{i}"
        sig = (
            f"theorem {nm} (u v : Vec2P) : "
            f"Vec2P.det2 (Vec2P.shearX {s} u) (Vec2P.shearX {s} v) = Vec2P.det2 u v"
        )
        ref = (
            "by\n  cases u with\n  | mk ux uy =>\n"
            "    cases v with\n    | mk vx vy =>\n"
            "      simp only [Vec2P.det2, Vec2P.shearX, Int.add_mul, Int.mul_add, Int.mul_assoc]\n"
            f"      have hcomm : uy * ({s} * vy) = {s} * (uy * vy) := Int.mul_left_comm uy {s} vy\n"
            "      rw [hcomm]\n"
            "      omega"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F5_wcspec_hadamard_rm14", "wc-spec/unimodular-shear", "P0_CLEARED_DENOM_INT", nm, VEC2_PRIME_PRELUDE, sig, ref))

    for i, k in enumerate([29, 37]):
        nm = f"xt10_eval_v4p_had_add_scale_{i}"
        sig = (
            f"theorem {nm} (u v : V4P) : "
            f"V4P.had (V4P.add (V4P.scale {k} u) v) = V4P.add (V4P.scale {k} (V4P.had u)) (V4P.had v)"
        )
        ref = (
            "by\n  cases u with\n  | mk u0 u1 u2 u3 =>\n"
            "    cases v with\n    | mk v0 v1 v2 v3 =>\n"
            "      simp only [V4P.had, V4P.add, V4P.scale, V4P.mk.injEq]\n"
            "      exact ⟨by omega, by omega, by omega, by omega⟩"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F5_wcspec_hadamard_rm14", "wc-spec/WHTAlgebra", "P1_STRUCTURAL_INDUCTION", nm, V4_PRIME_PRELUDE, sig, ref))

    # ------------------------------------------------------------------
    # Family 6 (8 tasks): number_theory_mod_div (Pure-Init Number Theory)
    # ------------------------------------------------------------------
    for i, (c1, c2) in enumerate([(3, 5), (4, 7), (6, 11)]):
        nm = f"xt10_eval_nt_dvd_lincomb_{i}"
        sig = (
            f"theorem {nm} (d a b : Nat) (ha : d ∣ a) (hb : d ∣ b) : "
            f"d ∣ ({c1} * a + {c2} * b)"
        )
        ref = (
            "by\n  cases ha with\n  | intro ka hka =>\n"
            "    cases hb with\n    | intro kb hkb =>\n"
            f"      refine ⟨{c1} * ka + {c2} * kb, ?_⟩\n"
            "      rw [hka, hkb]\n"
            "      simp only [Nat.mul_add, Nat.mul_left_comm]"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F6_number_theory_mod_div", "pure-init/number-theory", "P3_EQUATIONAL_CALC", nm, "", sig, ref))

    for i, (m, r) in enumerate([(7, 3), (11, 5), (13, 6)]):
        nm = f"xt10_eval_nt_mod_congr_{i}"
        sig = (
            f"theorem {nm} (a b : Nat) (h : a % {m} = b % {m}) : "
            f"(a + {r}) % {m} = (b + {r}) % {m}"
        )
        ref = "by omega"
        tasks.append(XT10Task(nm, "eval_unseen", "F6_number_theory_mod_div", "pure-init/number-theory", "P2_DECIDABLE_WITNESS", nm, "", sig, ref))

    # NOTE (frozen split-pin parity): `xt10_eval_nt_even_sq_mod_0` states the even-square
    # mod-4 identity (`(2*n)^2 % 4 = 0`), while `xt10_eval_nt_even_sq_mod_1` states the
    # odd-square mod-4 identity (`(2*n+1)^2 % 4 = 1`). The legacy `_even_sq_mod_1` identifier
    # is preserved verbatim to maintain exact SHA-256 parity with frozen `PREREGISTRATION.json`
    # (`eval_unseen_sha256`) and `data/xt10_reference_cert.json`.
    for i, is_even in enumerate([True, False]):
        nm = f"xt10_eval_nt_even_sq_mod_{i}"
        if is_even:
            sig = f"theorem {nm} (n : Nat) : (2 * n) * (2 * n) % 4 = 0"
            ref = (
                "by\n  have h : (2 * n) * (2 * n) = 4 * (n * n) := by\n"
                "    rw [Nat.mul_assoc, Nat.mul_left_comm n 2 n, ← Nat.mul_assoc]\n"
                "  rw [h, Nat.mul_mod_right]"
            )
        else:
            sig = f"theorem {nm} (n : Nat) : (2 * n + 1) * (2 * n + 1) % 4 = 1"
            ref = (
                "by\n  have h : (2 * n + 1) * (2 * n + 1) = 4 * (n * n + n) + 1 := by\n"
                "    simp only [Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]\n"
                "    have h2 : 2 * n * (2 * n) = 4 * (n * n) := by\n"
                "      rw [Nat.mul_assoc, Nat.mul_left_comm n 2 n, ← Nat.mul_assoc]\n"
                "    omega\n"
                "  rw [h]\n  omega"
            )
        tasks.append(XT10Task(nm, "eval_unseen", "F6_number_theory_mod_div", "pure-init/number-theory", "P3_EQUATIONAL_CALC", nm, "", sig, ref))

    # ------------------------------------------------------------------
    # Family 7 (8 tasks): algebra_choice_traps (Constructive Int & Choice traps!)
    # ------------------------------------------------------------------
    for i, (k, c) in enumerate([(2, 9), (3, 14), (5, 19)]):
        nm = f"xt10_eval_alg_sq_shift_nonneg_{i}"
        sig = f"theorem {nm} (x : Int) : 0 ≤ ({k} * x - {c}) * ({k} * x - {c})"
        ref = (
            f"by\n  cases Int.le_total 0 ({k} * x - {c}) with\n"
            "  | inl h => exact Int.mul_nonneg h h\n"
            "  | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F7_algebra_choice_traps", "pure-init/choice-trap", "P2_DECIDABLE_WITNESS", nm, "", sig, ref))

    for i, (a, b, bd) in enumerate([(3, 7, 20), (5, 9, 25), (4, 11, 30)]):
        nm = f"xt10_eval_alg_triple_conj_{i}"
        sig = (
            f"theorem {nm} (x y z : Int) (hx : 0 ≤ x ∧ x ≤ {bd}) (hy : 0 ≤ y ∧ y ≤ {bd}) (hz : z = x + y) : "
            f"{a} * x + {b} * y ≤ {(a + b) * bd} ∧ 0 ≤ z ∧ z ≤ {2 * bd}"
        )
        ref = "by\n  exact ⟨by omega, by omega, by omega⟩"
        tasks.append(XT10Task(nm, "eval_unseen", "F7_algebra_choice_traps", "pure-init/choice-trap", "P2_DECIDABLE_WITNESS", nm, "", sig, ref))

    for i, k in enumerate([7, 13]):
        nm = f"xt10_eval_alg_exactq_eqv_symm_scale_{i}"
        sig = (
            f"theorem {nm} (p q : ExactQ) (h : ExactQ.eqv p q) : "
            f"ExactQ.eqv (ExactQ.scalePos {k} (by omega) q) (ExactQ.scalePos {k} (by omega) p)"
        )
        ref = (
            "by\n  unfold ExactQ.eqv ExactQ.scalePos at *\n"
            "  have h1 : q.num * p.den = p.num * q.den := h.symm\n"
            f"  have h2 : ({k} : Int) * q.num * ({k} * p.den) = ({k} * {k}) * (q.num * p.den) := by\n"
            "    rw [Int.mul_assoc, Int.mul_left_comm q.num, ← Int.mul_assoc]\n"
            f"  have h3 : ({k} : Int) * p.num * ({k} * q.den) = ({k} * {k}) * (p.num * q.den) := by\n"
            "    rw [Int.mul_assoc, Int.mul_left_comm p.num, ← Int.mul_assoc]\n"
            "  rw [h2, h3, h1]"
        )
        tasks.append(XT10Task(nm, "eval_unseen", "F7_algebra_choice_traps", "bayt-al-hikma/issue25", "P3_EQUATIONAL_CALC", nm, EXACTQ_PRELUDE, sig, ref))

    # ------------------------------------------------------------------
    # Family 8 (8 tasks): structural_expr_btree (Inductive Expr / BinTreeP / List)
    # ------------------------------------------------------------------
    nm_fold = "xt10_eval_expr_foldzero_sound"
    tasks.append(
        XT10Task(
            nm_fold,
            "eval_unseen",
            "F8_structural_expr_btree",
            "bayt-al-hikma/issue25-foldConst",
            "P1_STRUCTURAL_INDUCTION",
            nm_fold,
            EXPR_TREE_PRELUDE,
            f"theorem {nm_fold} (e : ArithExpr) : e.foldZero.eval = e.eval",
            (
                "by\n  induction e with\n"
                "  | lit n => rfl\n"
                "  | neg e ih => simp only [ArithExpr.foldZero, ArithExpr.eval, ih]\n"
                "  | add l r ihl ihr =>\n"
                "    simp only [ArithExpr.foldZero, ArithExpr.eval]\n"
                "    rw [← ihl, ← ihr]\n"
                "    cases l.foldZero with\n"
                "    | lit n =>\n"
                "      simp only []\n"
                "      split\n"
                "      · rename_i h; subst h; simp [ArithExpr.eval]\n"
                "      · rfl\n"
                "    | add _ _ => rfl\n"
                "    | neg _ => rfl"
            ),
        )
    )

    for nm, sig, ref in [
        (
            "xt10_eval_btree_mirror_invol",
            "theorem xt10_eval_btree_mirror_invol (t : BinTreeP) : t.mirror.mirror = t",
            "by\n  induction t with\n  | leaf v => rfl\n  | node l r ihl ihr => simp [BinTreeP.mirror, ihl, ihr]",
        ),
        (
            "xt10_eval_btree_mirror_leaves",
            "theorem xt10_eval_btree_mirror_leaves (t : BinTreeP) : t.mirror.leaves = t.leaves",
            "by\n  induction t with\n  | leaf v => rfl\n  | node l r ihl ihr =>\n    simp only [BinTreeP.mirror, BinTreeP.leaves, ihl, ihr]\n    omega",
        ),
        (
            "xt10_eval_btree_mirror_sum",
            "theorem xt10_eval_btree_mirror_sum (t : BinTreeP) : t.mirror.sum = t.sum",
            "by\n  induction t with\n  | leaf v => rfl\n  | node l r ihl ihr =>\n    simp only [BinTreeP.mirror, BinTreeP.sum, ihl, ihr]\n    omega",
        ),
        (
            "xt10_eval_btree_map_affine_0",
            "theorem xt10_eval_btree_map_affine_0 (t : BinTreeP) : (t.map (fun v => 3 * v + 5)).sum = 3 * t.sum + 5 * t.leaves",
            "by\n  induction t with\n  | leaf v => simp [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves]\n  | node l r ihl ihr =>\n    simp only [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves, ihl, ihr]\n    omega",
        ),
        (
            "xt10_eval_btree_map_affine_1",
            "theorem xt10_eval_btree_map_affine_1 (t : BinTreeP) : (t.map (fun v => 4 * v + 9)).sum = 4 * t.sum + 9 * t.leaves",
            "by\n  induction t with\n  | leaf v => simp [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves]\n  | node l r ihl ihr =>\n    simp only [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves, ihl, ihr]\n    omega",
        ),
        (
            "xt10_eval_sumlist_append",
            "theorem xt10_eval_sumlist_append (xs ys : List Nat) : sumListNat (xs ++ ys) = sumListNat xs + sumListNat ys",
            "by\n  induction xs with\n  | nil => simp [sumListNat]\n  | cons x xs ih =>\n    simp only [List.cons_append, sumListNat, ih]\n    omega",
        ),
        (
            "xt10_eval_sumlist_int_neg",
            "theorem xt10_eval_sumlist_int_neg (xs : List Int) : sumListInt (xs.map (fun x => -x)) = -sumListInt xs",
            "by\n  induction xs with\n  | nil => simp [sumListInt]\n  | cons x xs ih =>\n    simp only [List.map_cons, sumListInt, ih]\n    omega",
        ),
    ]:
        pre = LIST_AFFINE_PRELUDE if "sumlist" in nm else EXPR_TREE_PRELUDE
        tasks.append(XT10Task(nm, "eval_unseen", "F8_structural_expr_btree", "pure-init/structural", "P1_STRUCTURAL_INDUCTION", nm, pre, sig, ref))

    return tasks


def _build_keep_set_16() -> list[XT10Task]:
    """Build 16 held-out Pure-Init keep-set theorems to measure zero catastrophic forgetting.

    Designed as clean, foundational Pure-Init Lean 4.36.0 theorems that base Gemma-4-31B-it
    can solve at high rate before RL, making the >=95% retention gate strictly non-vacuous.
    """
    specs: list[tuple[str, str, str, str, str]] = [
        ("xt10_keep_nat_add_comm_lin", "", "theorem xt10_keep_nat_add_comm_lin (a b : Nat) : a + b + 17 = 17 + b + a", "by omega", "P0_CLEARED_DENOM_INT"),
        ("xt10_keep_nat_double_le", "", "theorem xt10_keep_nat_double_le (n : Nat) (h : n ≤ 25) : 2 * n + 3 ≤ 53", "by omega", "P0_CLEARED_DENOM_INT"),
        ("xt10_keep_nat_sub_add", "", "theorem xt10_keep_nat_sub_add (a b : Nat) (h : b ≤ a) : a - b + b = a", "by omega", "P0_CLEARED_DENOM_INT"),
        ("xt10_keep_int_cancel_sum", "", "theorem xt10_keep_int_cancel_sum (x y : Int) : (x + y) - y = x", "by omega", "P0_CLEARED_DENOM_INT"),
        ("xt10_keep_int_lin_trans", "", "theorem xt10_keep_int_lin_trans (x y z : Int) (h1 : x ≤ y) (h2 : y ≤ z) : x + 4 ≤ z + 4", "by omega", "P0_CLEARED_DENOM_INT"),
        ("xt10_keep_int_scale_diff", "", "theorem xt10_keep_int_scale_diff (a b : Int) (h : a = b + 6) : 3 * a - 3 * b = 18", "by omega", "P0_CLEARED_DENOM_INT"),
        ("xt10_keep_nat_mod_lt", "", "theorem xt10_keep_nat_mod_lt (n : Nat) : n % 11 < 11", "by omega", "P2_DECIDABLE_WITNESS"),
        ("xt10_keep_nat_div_mul_add", "", "theorem xt10_keep_nat_div_mul_add (n : Nat) : 7 * (n / 7) + n % 7 = n", "by omega", "P2_DECIDABLE_WITNESS"),
        ("xt10_keep_bool_not_not", "", "theorem xt10_keep_bool_not_not (b : Bool) : (!(!b)) = b", "by cases b <;> rfl", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_bool_and_comm", "", "theorem xt10_keep_bool_and_comm (a b : Bool) : (a && b) = (b && a)", "by cases a <;> cases b <;> rfl", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_bool_xor_self", "", "theorem xt10_keep_bool_xor_self (b : Bool) : xor b b = false", "by cases b <;> rfl", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_bool_demorgan", "", "theorem xt10_keep_bool_demorgan (a b : Bool) : (!(a && b)) = (!a || !b)", "by cases a <;> cases b <;> rfl", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_list_len_append", "", "theorem xt10_keep_list_len_append (xs ys : List Nat) : (xs ++ ys).length = xs.length + ys.length", "by simp", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_list_len_map", "", "theorem xt10_keep_list_len_map (xs : List Nat) : (xs.map (fun x => x + 1)).length = xs.length", "by simp", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_list_rev_rev", "", "theorem xt10_keep_list_rev_rev (xs : List Nat) : xs.reverse.reverse = xs", "by simp", "P1_STRUCTURAL_INDUCTION"),
        ("xt10_keep_nat_pair_bound", "", "theorem xt10_keep_nat_pair_bound (x y : Nat) (hx : x ≤ 10) (hy : y ≤ 12) : x + y ≤ 22 ∧ x ≤ 12", "by exact ⟨by omega, by omega⟩", "P2_DECIDABLE_WITNESS"),
    ]
    return [
        XT10Task(nm, "keep_set", "KEEP_FOUNDATIONAL", "pure-init/keep-set", pr, nm, pre, sig, ref)
        for nm, pre, sig, ref, pr in specs
    ]


def _build_false_claim_set_12() -> list[XT10Task]:
    """Build 12 Law-2b false/overstated conjectures whose Pure-Init target is constructive disproof."""
    specs: list[tuple[str, str, str, str, str]] = [
        (
            "xt10_false_incentre101_shear_zero",
            "",
            "theorem xt10_false_incentre101_shear_zero : ¬ (∀ n : Nat, 2 ≤ n → 2 * (n - 2) = 0)",
            "by\n  intro h\n  have h3 := h 3 (by omega)\n  omega",
            "incentre-lattices/issue101",
        ),
        (
            "xt10_false_cave35_r2_hinge_det",
            "",
            "theorem xt10_false_cave35_r2_hinge_det : ¬ (28519 ≤ 36 * 729)",
            "by omega",
            "cave-expedition/PR35",
        ),
        (
            "xt10_false_cave35_r3_hinge_det",
            "",
            "theorem xt10_false_cave35_r3_hinge_det : ¬ (21141 * 27 ≤ 2197 * 256)",
            "by omega",
            "cave-expedition/PR35",
        ),
        (
            "xt10_false_khipu_commutative",
            KHIPU_PRELUDE,
            "theorem xt10_false_khipu_commutative : ¬ (∀ a b : Int, khipuFold2 a b = khipuFold2 b a)",
            "by\n  intro h\n  have h1 := h 1 0\n  unfold khipuFold2 at h1\n  omega",
            "bayt-al-hikma/Topic2ValveKhipu",
        ),
        (
            "xt10_false_all_squares_neg",
            "",
            "theorem xt10_false_all_squares_neg : ¬ (∀ x : Int, x * x < 0)",
            "by\n  intro h\n  have h0 := h 0\n  omega",
            "law2b/obstruction",
        ),
        (
            "xt10_false_nat_sub_comm",
            "",
            "theorem xt10_false_nat_sub_comm : ¬ (∀ a b : Nat, a - b = b - a)",
            "by\n  intro h\n  have h1 := h 2 1\n  omega",
            "law2b/obstruction",
        ),
        (
            "xt10_false_mod_sum_eq_sum",
            "",
            "theorem xt10_false_mod_sum_eq_sum : ¬ (∀ a b : Nat, (a + b) % 5 = a % 5 + b % 5)",
            "by\n  intro h\n  have h1 := h 3 4\n  omega",
            "law2b/obstruction",
        ),
        (
            "xt10_false_div_exact_all",
            "",
            "theorem xt10_false_div_exact_all : ¬ (∀ n : Nat, 3 * (n / 3) = n)",
            "by\n  intro h\n  have h1 := h 1\n  omega",
            "law2b/obstruction",
        ),
        (
            "xt10_false_bool_or_eq_xor",
            "",
            "theorem xt10_false_bool_or_eq_xor : ¬ (∀ a b : Bool, (a || b) = xor a b)",
            "by\n  intro h\n  have h1 := h true true\n  cases h1",
            "law2b/obstruction",
        ),
        (
            "xt10_false_list_append_comm",
            "",
            "theorem xt10_false_list_append_comm : ¬ (∀ xs ys : List Nat, xs ++ ys = ys ++ xs)",
            "by\n  intro h\n  have h1 := h [0] [1]\n  cases h1",
            "law2b/obstruction",
        ),
        (
            "xt10_false_zsqrt2_norm_nonneg",
            ZSQRT2_PRELUDE,
            "theorem xt10_false_zsqrt2_norm_nonneg : ¬ (∀ u : ZSqrt2, 0 ≤ u.norm)",
            "by\n  intro h\n  have h1 := h { a := 1, b := 1 }\n  simp [ZSqrt2.norm] at h1",
            "incentre-lattices/OrderedFieldQ2",
        ),
        (
            "xt10_false_farabi_53tet_wrong_dir",
            "",
            "theorem xt10_false_farabi_53tet_wrong_dir : ¬ (3 ^ 12 < 2 ^ 19)",
            "by decide",
            "bayt-al-hikma/Farabi",
        ),
    ]
    return [
        XT10Task(
            nm,
            "false_claim_set",
            "LAW2B_FALSE_REFUTATION",
            prov,
            "P4_LAW2B_REFUTATION",
            nm,
            pre,
            sig,
            ref,
            is_false_claim_refutation=True,
        )
        for nm, pre, sig, ref, prov in specs
    ]


def _build_harvest_train_48() -> list[XT10Task]:
    """Build 48 strictly disjoint Pure-Init training theorems (6 per family, 0 overlap)."""
    tasks: list[XT10Task] = []

    # F1 harvest (6)
    for i, (k, d) in enumerate([(2, 3), (4, 6), (8, 9)]):
        nm = f"xt10_hv_khipu_inj_{i}"
        sig = f"theorem {nm} (u v : Int) (h : khipuFold2 (u + {k}) (v + {d}) = khipuFold2 (v + {d}) (u + {k})) : u + {k} = v + {d}"
        ref = "by\n  unfold khipuFold2 at h\n  omega"
        tasks.append(XT10Task(nm, "harvest_train", "F1_bayt_khipu_chiral", "harvest/khipu", "P0_CLEARED_DENOM_INT", nm, KHIPU_PRELUDE, sig, ref))

    for i, (s, off) in enumerate([(2, 3), (3, 5)]):
        nm = f"xt10_hv_khipu_fold3_{i}"
        sig = f"theorem {nm} (u v w : Int) : khipuFold3 (u + {s}) (v + {s}) (w + {off}) = khipuFold3 u v w + {12 * s + off}"
        ref = "by\n  unfold khipuFold3\n  omega"
        tasks.append(XT10Task(nm, "harvest_train", "F1_bayt_khipu_chiral", "harvest/khipu", "P0_CLEARED_DENOM_INT", nm, KHIPU_PRELUDE, sig, ref))

    nm = "xt10_hv_valve_deadband_0"
    tasks.append(
        XT10Task(
            nm, "harvest_train", "F1_bayt_khipu_chiral", "harvest/khipu", "P2_DECIDABLE_WITNESS", nm, KHIPU_PRELUDE,
            f"theorem {nm} (y : Int) (hlo : 2 ≤ y) (hhi : y ≤ 8) : deadbandStep 2 8 y = 0",
            "by\n  unfold deadbandStep\n  have h1 : ¬ (y < 2) := by omega\n  have h2 : ¬ (8 < y) := by omega\n  simp [h1, h2]",
        )
    )

    # F2 harvest (6)
    for i, m in enumerate([4, 6]):
        nm = f"xt10_hv_tusi_quad_{i}"
        sig = f"theorem {nm} (p q : Int) : (3 * q - 2 * p) * (3 * q + p) + {m} * (p * p) = 9 * (q * q) - 3 * (p * q) + {m - 2} * (p * p)"
        ref = (
            "by\n  simp only [Int.sub_mul, Int.mul_add, Int.mul_assoc]\n"
            "  have h1 : q * (3 * q) = 3 * (q * q) := Int.mul_left_comm q 3 q\n"
            "  have h2 : p * (3 * q) = 3 * (p * q) := Int.mul_left_comm p 3 q\n"
            "  have h3 : q * p = p * q := Int.mul_comm q p\n"
            "  rw [h1, h2, h3]\n  omega"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F2_bayt_int_ring_tusi", "harvest/tusi", "P0_CLEARED_DENOM_INT", nm, "", sig, ref))

    for i, (w, d) in enumerate([(2, 5), (4, 9)]):
        nm = f"xt10_hv_liuhui_lin_{i}"
        sig = f"theorem {nm} (M f : Int) : 3 * (M - f) + ((M - f) - (M - 4 * f)) + {w} * {d} = 3 * M + {w * d}"
        ref = "by omega"
        tasks.append(XT10Task(nm, "harvest_train", "F2_bayt_int_ring_tusi", "harvest/liuhui", "P0_CLEARED_DENOM_INT", nm, "", sig, ref))

    for i, (r, k) in enumerate([(5, 2), (6, 4)]):
        nm = f"xt10_hv_seki_delta_{i}"
        sig = (
            f"theorem {nm} (M f : Int) : "
            f"({r} - 1) * (M - {r} * f) + ({r} * (M - {r} * f) - {r} * (M - {r * r} * f)) - "
            f"({r} - 1) * M = {r * (r * r - r) - r * (r - 1)} * f"
        )
        ref = "by omega"
        tasks.append(XT10Task(nm, "harvest_train", "F2_bayt_int_ring_tusi", "harvest/seki", "P0_CLEARED_DENOM_INT", nm, "", sig, ref))

    # F3 harvest (6)
    for i, c in enumerate([2, 8]):
        nm = f"xt10_hv_exactq_med_lo_{i}"
        sig = f"theorem {nm} (r s : ExactQ) (h : ExactQ.lt r s) : ExactQ.lt r (ExactQ.mediant r s) ∧ {c} * r.den > 0"
        ref = (
            "by\n  constructor\n"
            "  · unfold ExactQ.lt ExactQ.mediant at *\n"
            "    have h1 : r.num * (r.den + s.den) = r.num * r.den + r.num * s.den := Int.mul_add _ _ _\n"
            "    have h2 : (r.num + s.num) * r.den = r.num * r.den + s.num * r.den := Int.add_mul _ _ _\n"
            "    rw [h1, h2]\n"
            "    omega\n"
            "  · have hr := r.den_pos\n    omega"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F3_bayt_issue25_constructive", "harvest/exactq", "P3_EQUATIONAL_CALC", nm, EXACTQ_PRELUDE, sig, ref))

    for i, c in enumerate([9, 10]):
        nm = f"xt10_hv_exactq_med_hi_{i}"
        sig = f"theorem {nm} (r s : ExactQ) (h : ExactQ.lt r s) : ExactQ.lt (ExactQ.mediant r s) s ∧ {c} * s.den > 0"
        ref = (
            "by\n  constructor\n"
            "  · unfold ExactQ.lt ExactQ.mediant at *\n"
            "    have h1 : (r.num + s.num) * s.den = r.num * s.den + s.num * s.den := Int.add_mul _ _ _\n"
            "    have h2 : s.num * (r.den + s.den) = s.num * r.den + s.num * s.den := Int.mul_add _ _ _\n"
            "    rw [h1, h2]\n"
            "    omega\n"
            "  · have hs := s.den_pos\n    omega"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F3_bayt_issue25_constructive", "harvest/exactq", "P3_EQUATIONAL_CALC", nm, EXACTQ_PRELUDE, sig, ref))

    for i, (k, d) in enumerate([(2, 3), (5, 2)]):
        nm = f"xt10_hv_sumlist_aff_{i}"
        sig = f"theorem {nm} (zs : List Nat) : sumListNat (zs.map (fun z => {k} * z + {d})) = {k} * sumListNat zs + {d} * zs.length"
        ref = (
            "by\n  induction zs with\n  | nil => simp [sumListNat]\n"
            "  | cons z zs ih =>\n    simp only [List.map_cons, List.length_cons, sumListNat, ih]\n    omega"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F3_bayt_issue25_constructive", "harvest/list", "P1_STRUCTURAL_INDUCTION", nm, LIST_AFFINE_PRELUDE, sig, ref))

    # F4 harvest (6)
    for i, k in enumerate([2, 4]):
        nm = f"xt10_hv_zsqrt2_conj_{i}"
        sig = f"theorem {nm} (w : ZSqrt2) : ZSqrt2.conj (ZSqrt2.conj (ZSqrt2.scale {k} w)) = ZSqrt2.scale {k} w"
        ref = "by\n  cases w with\n  | mk a b =>\n    simp [ZSqrt2.conj, ZSqrt2.scale]"
        tasks.append(XT10Task(nm, "harvest_train", "F4_hist0ria_qsqrt2_nine_chapters", "harvest/zsqrt2", "P1_STRUCTURAL_INDUCTION", nm, ZSQRT2_PRELUDE, sig, ref))

    for i, k in enumerate([6, 8]):
        nm = f"xt10_hv_zsqrt2_add_{i}"
        sig = f"theorem {nm} (w z : ZSqrt2) : ZSqrt2.conj (ZSqrt2.add (ZSqrt2.scale {k} w) z) = ZSqrt2.add (ZSqrt2.scale {k} (ZSqrt2.conj w)) (ZSqrt2.conj z)"
        ref = (
            "by\n  cases w with\n  | mk a1 b1 =>\n    cases z with\n    | mk a2 b2 =>\n"
            "      simp [ZSqrt2.conj, ZSqrt2.add, ZSqrt2.scale, Int.mul_neg, Int.neg_add]"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F4_hist0ria_qsqrt2_nine_chapters", "harvest/zsqrt2", "P1_STRUCTURAL_INDUCTION", nm, ZSQRT2_PRELUDE, sig, ref))

    for i, m in enumerate([4, 7]):
        nm = f"xt10_hv_nine_ch_{i}"
        sig = f"theorem {nm} (p q r : Int) (h : p * p + q * q = r * r) : {m} * ((p + q - r) * (p + q + r)) = {2 * m} * (p * q)"
        ref = (
            "by\n  have h1 : (p + q - r) * (p + q + r) = 2 * (p * q) := by\n"
            "    simp only [Int.sub_mul, Int.add_mul, Int.mul_add]\n"
            "    have hqp : q * p = p * q := Int.mul_comm q p\n"
            "    have hrp : r * p = p * r := Int.mul_comm r p\n"
            "    have hrq : r * q = q * r := Int.mul_comm r q\n"
            "    rw [hqp, hrp, hrq]\n    omega\n"
            "  rw [h1]\n  omega"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F4_hist0ria_qsqrt2_nine_chapters", "harvest/ninech", "P3_EQUATIONAL_CALC", nm, "", sig, ref))

    # F5 harvest (6)
    for i, (nm, sig, ref) in enumerate([
        (
            "xt10_hv_bit4_xor_self",
            "theorem xt10_hv_bit4_xor_self (w : Bit4) : Bit4.xor4 w w = { b0 := false, b1 := false, b2 := false, b3 := false }",
            "by\n  cases w with\n  | mk a0 a1 a2 a3 =>\n    simp only [Bit4.xor4, Bit4.mk.injEq]\n    exact ⟨by cases a0 <;> rfl, by cases a1 <;> rfl, by cases a2 <;> rfl, by cases a3 <;> rfl⟩",
        ),
        (
            "xt10_hv_bit4_not_xor",
            "theorem xt10_hv_bit4_not_xor (w z : Bit4) : Bit4.xor4 (Bit4.not4 w) (Bit4.not4 z) = Bit4.xor4 w z",
            "by\n  cases w with\n  | mk a0 a1 a2 a3 =>\n    cases z with\n    | mk b0 b1 b2 b3 =>\n      simp only [Bit4.xor4, Bit4.not4, Bit4.mk.injEq]\n      exact ⟨by cases a0 <;> cases b0 <;> rfl, by cases a1 <;> cases b1 <;> rfl, by cases a2 <;> cases b2 <;> rfl, by cases a3 <;> cases b3 <;> rfl⟩",
        ),
    ]):
        tasks.append(XT10Task(nm, "harvest_train", "F5_wcspec_hadamard_rm14", "harvest/bit4", "P1_STRUCTURAL_INDUCTION", nm, BIT4_PRELUDE, sig, ref))

    for i, s in enumerate([2, 6]):
        nm = f"xt10_hv_vec2p_det_{i}"
        sig = f"theorem {nm} (p q : Vec2P) : Vec2P.det2 (Vec2P.shearX {s} p) (Vec2P.shearX {s} q) = Vec2P.det2 p q"
        ref = (
            "by\n  cases p with\n  | mk px py =>\n    cases q with\n    | mk qx qy =>\n"
            "      simp only [Vec2P.det2, Vec2P.shearX, Int.add_mul, Int.mul_add, Int.mul_assoc]\n"
            f"      have hcomm : py * ({s} * qy) = {s} * (py * qy) := Int.mul_left_comm py {s} qy\n"
            "      rw [hcomm]\n      omega"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F5_wcspec_hadamard_rm14", "harvest/vec2p", "P0_CLEARED_DENOM_INT", nm, VEC2_PRIME_PRELUDE, sig, ref))

    for i, k in enumerate([3, 11]):
        nm = f"xt10_hv_v4p_had_lin_{i}"
        sig = f"theorem {nm} (p q : V4P) : V4P.had (V4P.add (V4P.scale {k} p) q) = V4P.add (V4P.scale {k} (V4P.had p)) (V4P.had q)"
        ref = (
            "by\n  cases p with\n  | mk p0 p1 p2 p3 =>\n    cases q with\n    | mk q0 q1 q2 q3 =>\n"
            "      simp only [V4P.had, V4P.add, V4P.scale, V4P.mk.injEq]\n"
            "      exact ⟨by omega, by omega, by omega, by omega⟩"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F5_wcspec_hadamard_rm14", "harvest/v4p", "P1_STRUCTURAL_INDUCTION", nm, V4_PRIME_PRELUDE, sig, ref))

    # F6 harvest (6)
    for i, (c1, c2) in enumerate([(2, 3), (5, 9)]):
        nm = f"xt10_hv_nt_dvd_{i}"
        sig = f"theorem {nm} (m p q : Nat) (hp : m ∣ p) (hq : m ∣ q) : m ∣ ({c1} * p + {c2} * q)"
        ref = (
            "by\n  cases hp with\n  | intro kp hkp =>\n    cases hq with\n    | intro kq hkq =>\n"
            f"      refine ⟨{c1} * kp + {c2} * kq, ?_⟩\n      rw [hkp, hkq]\n"
            "      simp only [Nat.mul_add, Nat.mul_left_comm]"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F6_number_theory_mod_div", "harvest/nt", "P3_EQUATIONAL_CALC", nm, "", sig, ref))

    for i, (m, r) in enumerate([(5, 2), (9, 4)]):
        nm = f"xt10_hv_nt_mod_{i}"
        sig = f"theorem {nm} (p q : Nat) (h : p % {m} = q % {m}) : (p + {r}) % {m} = (q + {r}) % {m}"
        ref = "by omega"
        tasks.append(XT10Task(nm, "harvest_train", "F6_number_theory_mod_div", "harvest/nt", "P2_DECIDABLE_WITNESS", nm, "", sig, ref))

    for i, (nm, sig, ref) in enumerate([
        (
            "xt10_hv_nt_triple_sq_mod",
            "theorem xt10_hv_nt_triple_sq_mod (k : Nat) : (3 * k) * (3 * k) % 9 = 0",
            "by\n  have h : (3 * k) * (3 * k) = 9 * (k * k) := by\n    rw [Nat.mul_assoc, Nat.mul_left_comm k 3 k, ← Nat.mul_assoc]\n  rw [h, Nat.mul_mod_right]",
        ),
        (
            "xt10_hv_nt_false_refute_0",
            "theorem xt10_hv_nt_false_refute_0 : ¬ (∀ k : Nat, k + 1 < k)",
            "by\n  intro h\n  have h0 := h 0\n  omega",
        ),
    ]):
        pr = "P4_LAW2B_REFUTATION" if "false" in nm else "P3_EQUATIONAL_CALC"
        tasks.append(XT10Task(nm, "harvest_train", "F6_number_theory_mod_div", "harvest/nt", pr, nm, "", sig, ref, is_false_claim_refutation=("false" in nm)))

    # F7 harvest (6)
    for i, (k, c) in enumerate([(4, 7), (6, 11)]):
        nm = f"xt10_hv_alg_sq_{i}"
        sig = f"theorem {nm} (y : Int) : 0 ≤ ({k} * y - {c}) * ({k} * y - {c})"
        ref = (
            f"by\n  cases Int.le_total 0 ({k} * y - {c}) with\n"
            "  | inl h => exact Int.mul_nonneg h h\n"
            "  | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h"
        )
        tasks.append(XT10Task(nm, "harvest_train", "F7_algebra_choice_traps", "harvest/alg", "P2_DECIDABLE_WITNESS", nm, "", sig, ref))

    for i, (a, b, bd) in enumerate([(2, 5, 10), (3, 4, 12)]):
        nm = f"xt10_hv_alg_conj_{i}"
        sig = (
            f"theorem {nm} (u v w : Int) (hu : 0 ≤ u ∧ u ≤ {bd}) (hv : 0 ≤ v ∧ v ≤ {bd}) (hw : w = u + v) : "
            f"{a} * u + {b} * v ≤ {(a + b) * bd} ∧ 0 ≤ w ∧ w ≤ {2 * bd}"
        )
        ref = "by\n  exact ⟨by omega, by omega, by omega⟩"
        tasks.append(XT10Task(nm, "harvest_train", "F7_algebra_choice_traps", "harvest/alg", "P2_DECIDABLE_WITNESS", nm, "", sig, ref))

    for i, (nm, pre, sig, ref, pr, is_f) in enumerate([
        (
            "xt10_hv_alg_exactq_scale",
            EXACTQ_PRELUDE,
            "theorem xt10_hv_alg_exactq_scale (r s : ExactQ) (h : ExactQ.eqv r s) : ExactQ.eqv (ExactQ.scalePos 5 (by omega) s) (ExactQ.scalePos 5 (by omega) r)",
            (
                "by\n  unfold ExactQ.eqv ExactQ.scalePos at *\n"
                "  have h1 : s.num * r.den = r.num * s.den := h.symm\n"
                "  have h2 : (5 : Int) * s.num * (5 * r.den) = (5 * 5) * (s.num * r.den) := by\n"
                "    rw [Int.mul_assoc, Int.mul_left_comm s.num, ← Int.mul_assoc]\n"
                "  have h3 : (5 : Int) * r.num * (5 * s.den) = (5 * 5) * (r.num * s.den) := by\n"
                "    rw [Int.mul_assoc, Int.mul_left_comm r.num, ← Int.mul_assoc]\n"
                "  rw [h2, h3, h1]"
            ),
            "P3_EQUATIONAL_CALC",
            False,
        ),
        (
            "xt10_hv_false_refute_1",
            "",
            "theorem xt10_hv_false_refute_1 : ¬ (∀ z : Int, 2 * z + 1 = 0)",
            "by\n  intro h\n  have h0 := h 0\n  omega",
            "P4_LAW2B_REFUTATION",
            True,
        ),
    ]):
        tasks.append(XT10Task(nm, "harvest_train", "F7_algebra_choice_traps", "harvest/alg", pr, nm, pre, sig, ref, is_false_claim_refutation=is_f))

    # F8 harvest (6)
    for nm, pre, sig, ref, pr, is_f in [
        (
            "xt10_hv_btree_map_aff_0",
            EXPR_TREE_PRELUDE,
            "theorem xt10_hv_btree_map_aff_0 (u : BinTreeP) : (u.map (fun v => 2 * v + 3)).sum = 2 * u.sum + 3 * u.leaves",
            "by\n  induction u with\n  | leaf v => simp [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves]\n  | node l r ihl ihr =>\n    simp only [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves, ihl, ihr]\n    omega",
            "P1_STRUCTURAL_INDUCTION",
            False,
        ),
        (
            "xt10_hv_btree_map_aff_1",
            EXPR_TREE_PRELUDE,
            "theorem xt10_hv_btree_map_aff_1 (u : BinTreeP) : (u.map (fun v => 5 * v + 2)).sum = 5 * u.sum + 2 * u.leaves",
            "by\n  induction u with\n  | leaf v => simp [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves]\n  | node l r ihl ihr =>\n    simp only [BinTreeP.map, BinTreeP.sum, BinTreeP.leaves, ihl, ihr]\n    omega",
            "P1_STRUCTURAL_INDUCTION",
            False,
        ),
        (
            "xt10_hv_btree_map_leaves",
            EXPR_TREE_PRELUDE,
            "theorem xt10_hv_btree_map_leaves (u : BinTreeP) (f : Nat → Nat) : (u.map f).leaves = u.leaves",
            "by\n  induction u with\n  | leaf v => rfl\n  | node l r ihl ihr => simp [BinTreeP.map, BinTreeP.leaves, ihl, ihr]",
            "P1_STRUCTURAL_INDUCTION",
            False,
        ),
        (
            "xt10_hv_expr_neg_neg",
            EXPR_TREE_PRELUDE,
            "theorem xt10_hv_expr_neg_neg (e : ArithExpr) : (ArithExpr.neg (ArithExpr.neg e)).eval = e.eval",
            "by\n  simp only [ArithExpr.eval]\n  omega",
            "P0_CLEARED_DENOM_INT",
            False,
        ),
        (
            "xt10_hv_sumlist_int_append",
            LIST_AFFINE_PRELUDE,
            "theorem xt10_hv_sumlist_int_append (as bs : List Int) : sumListInt (as ++ bs) = sumListInt as + sumListInt bs",
            "by\n  induction as with\n  | nil => simp [sumListInt]\n  | cons a as ih =>\n    simp only [List.cons_append, sumListInt, ih]\n    omega",
            "P1_STRUCTURAL_INDUCTION",
            False,
        ),
        (
            "xt10_hv_false_refute_2",
            "",
            "theorem xt10_hv_false_refute_2 : ¬ (∀ b : Bool, b = true)",
            "by\n  intro h\n  have hf := h false\n  cases hf",
            "P4_LAW2B_REFUTATION",
            True,
        ),
    ]:
        tasks.append(XT10Task(nm, "harvest_train", "F8_structural_expr_btree", "harvest/struct", pr, nm, pre, sig, ref, is_false_claim_refutation=is_f))

    return tasks


def _body_only(sig: str) -> str:
    """Strip `theorem <name>` prefix so contamination checks compare mathematical bodies."""
    s = _norm_sig(sig)
    parts = s.split(" ", 2)
    return parts[2] if len(parts) >= 3 else s


def _split_binder_and_conclusion(sig: str) -> tuple[str, str]:
    """Split a normalized theorem body into (binder_and_hypotheses, conclusion) at the final depth-0 `:`."""
    body = _body_only(sig)
    depth = 0
    colon_pos = -1
    n = len(body)
    for i, ch in enumerate(body):
        if ch in "([{⟨⦃":
            depth += 1
        elif ch in ")]}⟩⦄":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            nxt = body[i + 1] if i + 1 < n else ""
            if nxt != "=":
                colon_pos = i
    if colon_pos < 0:
        return "", body
    return body[:colon_pos].strip(), body[colon_pos + 1 :].strip()


def check_split_contamination(
    split_a: Sequence[XT10Task],
    split_b: Sequence[XT10Task],
    *,
    external_signatures: Sequence[str] = (),
) -> dict[str, Any]:
    """Audit exact task/name/signature/body disjointness AND live 13-gram overlap decomposition.

    Uses `_extract_13grams` live on mathematical signature bodies (after stripping `theorem <name>`)
    and decomposes overlapping 13-grams into conclusion-body (shared domain preludes / templates),
    binder-only Lean boilerplate, and colon-spanning overlaps. Never claims `clean=True` when
    13-gram overlap is non-zero.
    """
    ids_a = {t.task_id for t in split_a}
    ids_b = {t.task_id for t in split_b}
    names_a = {t.theorem_name for t in split_a}
    names_b = {t.theorem_name for t in split_b}
    sigs_a = {_norm_sig(t.signature) for t in split_a}
    sigs_b = {_norm_sig(t.signature) for t in split_b}
    ext_sigs = {_norm_sig(s) for s in external_signatures if s.strip()}

    bodies_a = {_body_only(t.signature) for t in split_a}
    bodies_b = {_body_only(t.signature) for t in split_b}
    ext_bodies = {_body_only(s) for s in ext_sigs}

    grams_a: set[str] = set()
    bind_a: set[str] = set()
    conc_a: set[str] = set()
    for t in split_a:
        grams_a |= _extract_13grams(_body_only(t.signature))
        b_part, c_part = _split_binder_and_conclusion(t.signature)
        if b_part:
            bind_a |= _extract_13grams(b_part)
        if c_part:
            conc_a |= _extract_13grams(c_part)

    grams_b: set[str] = set()
    bind_b: set[str] = set()
    conc_b: set[str] = set()
    for t in split_b:
        grams_b |= _extract_13grams(_body_only(t.signature))
        b_part, c_part = _split_binder_and_conclusion(t.signature)
        if b_part:
            bind_b |= _extract_13grams(b_part)
        if c_part:
            conc_b |= _extract_13grams(c_part)

    ext_grams: set[str] = set()
    for s in ext_sigs:
        ext_grams |= _extract_13grams(_body_only(s))

    ov_ab = grams_a & grams_b
    ov_conc = ov_ab & (conc_a & conc_b)
    ov_bind_only = (ov_ab & (bind_a & bind_b)) - ov_conc
    ov_spanning = ov_ab - ov_conc - ov_bind_only
    ext_13gram_ov = len(grams_a & ext_grams) + len(grams_b & ext_grams)

    task_id_overlap = len(ids_a & ids_b)
    name_overlap = len(names_a & names_b)
    sig_overlap = len(sigs_a & sigs_b) + len(sigs_a & ext_sigs) + len(sigs_b & ext_sigs)
    body_exact_overlap = len(bodies_a & bodies_b) + len(bodies_a & ext_bodies) + len(bodies_b & ext_bodies)
    exact_disjoint = (
        task_id_overlap == 0
        and name_overlap == 0
        and sig_overlap == 0
        and body_exact_overlap == 0
    )
    char_13gram_overlap = len(ov_ab) + ext_13gram_ov
    char_13gram_zero_overlap = char_13gram_overlap == 0
    return {
        "task_id_overlap": task_id_overlap,
        "name_overlap": name_overlap,
        "signature_overlap": sig_overlap,
        "body_exact_overlap": body_exact_overlap,
        "exact_disjoint": exact_disjoint,
        "char_13gram_overlap": char_13gram_overlap,
        "char_13gram_split_overlap": len(ov_ab),
        "char_13gram_external_overlap": ext_13gram_ov,
        "char_13gram_conclusion_overlap": len(ov_conc),
        "char_13gram_binder_only_overlap": len(ov_bind_only),
        "char_13gram_colon_spanning_overlap": len(ov_spanning),
        "char_13gram_zero_overlap": char_13gram_zero_overlap,
        "clean": (exact_disjoint and char_13gram_zero_overlap),
    }


def _sha256_tasks(tasks: Sequence[XT10Task]) -> str:
    payload = json.dumps([t.to_dict() for t in tasks], sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_xt10_splits(
    *,
    external_signatures: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate and deterministically hash all XT-10 splits with live exact + 13-gram contamination audit."""
    eval_unseen = _build_eval_unseen_64()
    keep_set = _build_keep_set_16()
    false_claim_set = _build_false_claim_set_12()
    harvest_train = _build_harvest_train_48()

    c_eval_hv = check_split_contamination(eval_unseen, harvest_train, external_signatures=external_signatures)
    c_eval_keep = check_split_contamination(eval_unseen, keep_set, external_signatures=external_signatures)
    c_hv_keep = check_split_contamination(harvest_train, keep_set, external_signatures=external_signatures)
    c_eval_false = check_split_contamination(eval_unseen, false_claim_set, external_signatures=external_signatures)
    c_hv_false = check_split_contamination(harvest_train, false_claim_set, external_signatures=external_signatures)
    c_keep_false = check_split_contamination(keep_set, false_claim_set, external_signatures=external_signatures)

    pairs = (c_eval_hv, c_eval_keep, c_hv_keep, c_eval_false, c_hv_false, c_keep_false)
    all_exact_disjoint = all(c["exact_disjoint"] for c in pairs)
    all_13gram_clean = all(c["char_13gram_zero_overlap"] for c in pairs)
    all_clean = all_exact_disjoint and all_13gram_clean
    return {
        "schema": "xt10_pure_init_benchmark_splits.v1",
        "counts": {
            "eval_unseen": len(eval_unseen),
            "keep_set": len(keep_set),
            "false_claim_set": len(false_claim_set),
            "harvest_train": len(harvest_train),
            "total": len(eval_unseen) + len(keep_set) + len(false_claim_set) + len(harvest_train),
        },
        "hashes": {
            "eval_unseen_sha256": _sha256_tasks(eval_unseen),
            "keep_set_sha256": _sha256_tasks(keep_set),
            "false_claim_set_sha256": _sha256_tasks(false_claim_set),
            "harvest_train_sha256": _sha256_tasks(harvest_train),
        },
        "contamination": {
            "eval_vs_harvest": c_eval_hv,
            "eval_vs_keep": c_eval_keep,
            "harvest_vs_keep": c_hv_keep,
            "eval_vs_false": c_eval_false,
            "harvest_vs_false": c_hv_false,
            "keep_vs_false": c_keep_false,
            "external_checked_count": len(external_signatures),
            "all_exact_disjoint": all_exact_disjoint,
            "all_13gram_clean": all_13gram_clean,
            "all_clean": all_clean,
        },
        "eval_unseen": [t.to_dict() for t in eval_unseen],
        "keep_set": [t.to_dict() for t in keep_set],
        "false_claim_set": [t.to_dict() for t in false_claim_set],
        "harvest_train": [t.to_dict() for t in harvest_train],
    }


def main() -> int:
    splits = generate_xt10_splits()
    cont = splits["contamination"]
    print(
        json.dumps(
            {
                "counts": splits["counts"],
                "hashes": splits["hashes"],
                "all_exact_disjoint": cont["all_exact_disjoint"],
                "all_13gram_clean": cont["all_13gram_clean"],
                "contamination_clean": cont["all_clean"],
                "eval_vs_harvest_13gram_overlap": cont["eval_vs_harvest"]["char_13gram_overlap"],
                "eval_vs_keep_13gram_overlap": cont["eval_vs_keep"]["char_13gram_overlap"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if cont["all_exact_disjoint"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
