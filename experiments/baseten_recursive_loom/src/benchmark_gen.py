"""Deterministic, contamination-checked Pure-Init Lean 4.36.0 Benchmark & Harvest Generator.

Generates two strictly parameter-disjoint theorem suites (`eval_48` and `harvest_48`, zero
theorem-name, zero signature, and zero 13-gram overlap with each other and checked against
`wcspec_live_rescue.json` when loaded), spanning four tiers (`12` shared parameterized
algebraic templates with disjoint constants; cross-family novel Lean templates are
explicitly `NEXT_WAVE_SCOPE`):
  - T1: Modular / Nat arithmetic & linear/nonlinear identities
  - T2: Constructive Int & exact-rational (QRat) algebra and sign-split inequalities
  - T3: List & BTree inductive structural theorems
  - T4: V4 / Vec2 struct & multi-conjunction invariants (Classical.choice trap family)

Zero bare asserts, zero floats, pure Python stdlib.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Sequence

V4_PRELUDE = """structure V4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int

def V4.scale4 (k : Int) (u : V4) : V4 :=
  { x0 := k * u.x0, x1 := k * u.x1, x2 := k * u.x2, x3 := k * u.x3 }

def V4.had4 (u : V4) : V4 :=
  { x0 := u.x0 + u.x1 + u.x2 + u.x3
    x1 := u.x0 - u.x1 + u.x2 - u.x3
    x2 := u.x0 + u.x1 - u.x2 - u.x3
    x3 := u.x0 - u.x1 - u.x2 + u.x3 }

def V4.add4 (u v : V4) : V4 :=
  { x0 := u.x0 + v.x0, x1 := u.x1 + v.x1, x2 := u.x2 + v.x2, x3 := u.x3 + v.x3 }"""

VEC2_PRELUDE = """structure Vec2 where
  x : Int
  y : Int

def Vec2.scale (k : Int) (v : Vec2) : Vec2 :=
  { x := k * v.x, y := k * v.y }

def Vec2.shear (s : Int) (v : Vec2) : Vec2 :=
  { x := v.x + s * v.y, y := v.y }

def Vec2.add (u v : Vec2) : Vec2 :=
  { x := u.x + v.x, y := u.y + v.y }"""

QRAT_PRELUDE = """structure QRat where
  num : Int
  den : Nat
  den_pos : 0 < den

def QRat.eqv (p q : QRat) : Prop :=
  p.num * Int.ofNat q.den = q.num * Int.ofNat p.den

def QRat.add (p q : QRat) : QRat :=
  { num := p.num * Int.ofNat q.den + q.num * Int.ofNat p.den
    den := p.den * q.den
    den_pos := Nat.mul_pos p.den_pos q.den_pos }

def QRat.scale (k : Nat) (_hk : 0 < k) (p : QRat) : QRat :=
  { num := Int.ofNat k * p.num
    den := p.den
    den_pos := p.den_pos }"""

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


@dataclass(frozen=True)
class LoomLeanTask:
    task_id: str
    split: str
    tier: str
    family: str
    theorem_name: str
    prelude: str
    signature: str
    reference_proof: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _generate_split(split_name: str, seed: int, tag: str, *, is_eval: bool) -> list[LoomLeanTask]:
    rng = random.Random(seed)
    tasks: list[LoomLeanTask] = []
    # Strictly disjoint parameter spaces between eval and harvest splits by construction.
    mod_pool = [7, 13, 19, 29] if is_eval else [5, 11, 17, 23]
    c_small_vals = [12, 14, 16, 18] if is_eval else [3, 5, 7, 9]
    k_vals = [15, 17, 19, 21] if is_eval else [4, 6, 8, 10]
    sq_vals = [11, 13, 17, 23] if is_eval else [2, 4, 6, 8]
    qrat_vals = [14, 16, 20, 22] if is_eval else [3, 5, 7, 9]
    sumnat_vals = [12, 15, 18, 21] if is_eval else [2, 4, 6, 8]
    bt_shift_vals = [13, 17, 21, 25] if is_eval else [2, 5, 8, 11]
    bt_scale_vals = [11, 13, 17, 19] if is_eval else [2, 4, 6, 8]
    v4_inv_vals = [61, 67, 73, 79] if is_eval else [15, 23, 31, 39]
    v4_add_vals = [24, 28, 32, 36] if is_eval else [5, 9, 13, 17]
    vec2_s_vals = [16, 20, 24, 28] if is_eval else [3, 7, 11, 15]
    vec2_k_vals = [13, 17, 19, 23] if is_eval else [2, 4, 6, 8]

    # --- Tier T1 (12 tasks): Nat arithmetic, modular identities, and linear conjunctions ---
    for i in range(4):
        m = mod_pool[i]
        a = c_small_vals[i]
        b = rng.randint(25, 45) if is_eval else rng.randint(1, 20)
        name = f"loom_{tag}_t1_mod_{i}"
        sig = f"theorem {name} (n : Nat) : ({a} * n + {b} + {m} * n) % {m} = ({a} * n + {b}) % {m}"
        ref = "by\n  have h : {a} * n + {b} + {m} * n = ({a} * n + {b}) + n * {m} := by omega\n  rw [h, Nat.add_mul_mod_self_right]".format(
            a=a, b=b, m=m
        )
        tasks.append(LoomLeanTask(name, split_name, "T1", "nat_mod_linear", name, "", sig, ref))

    for i in range(4):
        c1 = c_small_vals[i]
        c2 = k_vals[i]
        d1 = (31 + 4 * i) if is_eval else (7 + 4 * i)
        name = f"loom_{tag}_t1_and_{i}"
        sig = (
            f"theorem {name} (x y : Nat) (hx : x ≤ {d1}) (hy : y ≤ {d1}) : "
            f"{c1} * x + {c2} * y ≤ {c1 * d1 + c2 * d1} ∧ x + y ≤ {2 * d1}"
        )
        ref = "by\n  exact ⟨by omega, by omega⟩"
        tasks.append(LoomLeanTask(name, split_name, "T1", "nat_conj_bound", name, "", sig, ref))

    for i in range(4):
        k = k_vals[i]
        off = (19 + 3 * i) if is_eval else (2 + 3 * i)
        name = f"loom_{tag}_t1_div_{i}"
        sig = f"theorem {name} (n : Nat) : ({k} * n + {k * off}) / {k} = n + {off}"
        ref = f"by\n  have h : {k} * n + {k * off} = {k} * (n + {off}) := by omega\n  rw [h]\n  exact Nat.mul_div_right (n + {off}) (by omega)"
        tasks.append(LoomLeanTask(name, split_name, "T1", "nat_exact_div", name, "", sig, ref))

    # --- Tier T2 (12 tasks): Constructive Int sign-splits, bounds, and QRat invariants ---
    for i in range(4):
        c = c_small_vals[i]
        b = (21 + 3 * i) if is_eval else (2 + 3 * i)
        name = f"loom_{tag}_t2_int_conj_{i}"
        sig = (
            f"theorem {name} (a b : Int) (h : a - b = {b}) : "
            f"{c} * a - {c} * b = {c * b} ∧ a + b = 2 * b + {b}"
        )
        ref = "by\n  exact ⟨by omega, by omega⟩"
        tasks.append(LoomLeanTask(name, split_name, "T2", "int_conj_lin", name, "", sig, ref))

    for i in range(4):
        c = sq_vals[i]
        name = f"loom_{tag}_t2_int_sq_{i}"
        sig = f"theorem {name} (x : Int) : 0 ≤ (x - {c}) * (x - {c})"
        ref = (
            f"by\n  cases Int.le_total 0 (x - {c}) with\n"
            "  | inl h => exact Int.mul_nonneg h h\n"
            "  | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h"
        )
        tasks.append(LoomLeanTask(name, split_name, "T2", "int_sq_nonneg", name, "", sig, ref))

    for i in range(4):
        k = qrat_vals[i]
        name = f"loom_{tag}_t2_qrat_scale_{i}"
        sig = f"theorem {name} (p q : QRat) (h : QRat.eqv p q) : QRat.eqv (QRat.scale {k} (by omega) p) (QRat.scale {k} (by omega) q)"
        ref = (
            "by\n  unfold QRat.eqv QRat.scale at *\n"
            "  simp only [Int.mul_assoc]\n"
            "  exact congrArg (Int.ofNat _ * ·) h"
        )
        tasks.append(LoomLeanTask(name, split_name, "T2", "qrat_scale_eqv", name, QRAT_PRELUDE, sig, ref))

    # --- Tier T3 (12 tasks): List & BTree inductive proofs ---
    for i in range(4):
        c = sumnat_vals[i]
        name = f"loom_{tag}_t3_sumnat_scale_{i}"
        sig = f"theorem {name} (xs : List Nat) : sumNat (xs.map (fun x => {c} * x)) = {c} * sumNat xs"
        ref = (
            "by\n  induction xs with\n"
            "  | nil => simp [sumNat]\n"
            "  | cons x xs ih =>\n"
            "    simp only [List.map_cons, sumNat, ih]\n"
            "    omega"
        )
        tasks.append(LoomLeanTask(name, split_name, "T3", "sumnat_map_scale", name, SUMNAT_PRELUDE, sig, ref))

    for i in range(4):
        c = bt_shift_vals[i]
        name = f"loom_{tag}_t3_btree_shift_{i}"
        sig = f"theorem {name} (t : BTree) : (t.map (fun v => v + {c})).sum = t.sum + {c} * t.leaves"
        ref = (
            "by\n  induction t with\n"
            "  | leaf v => simp [BTree.map, BTree.sum, BTree.leaves]\n"
            "  | node l r ihl ihr =>\n"
            "    simp only [BTree.map, BTree.sum, BTree.leaves, ihl, ihr]\n"
            "    omega"
        )
        tasks.append(LoomLeanTask(name, split_name, "T3", "btree_map_shift", name, BTREE_PRELUDE, sig, ref))

    for i in range(4):
        c = bt_scale_vals[i]
        name = f"loom_{tag}_t3_btree_scale_{i}"
        sig = f"theorem {name} (t : BTree) : (t.map (fun v => {c} * v)).sum = {c} * t.sum"
        ref = (
            "by\n  induction t with\n"
            "  | leaf v => simp [BTree.map, BTree.sum]\n"
            "  | node l r ihl ihr =>\n"
            "    simp only [BTree.map, BTree.sum, ihl, ihr]\n"
            "    omega"
        )
        tasks.append(LoomLeanTask(name, split_name, "T3", "btree_map_scale", name, BTREE_PRELUDE, sig, ref))

    # --- Tier T4 (12 tasks): V4 & Vec2 struct invariants (Prime Classical.choice trap!) ---
    for i in range(4):
        k = v4_inv_vals[i]
        name = f"loom_{tag}_t4_v4_had_inv_{i}"
        sig = f"theorem {name} (u : V4) : V4.had4 (V4.had4 (V4.scale4 {k} u)) = V4.scale4 {4 * k} u"
        ref = (
            "by\n  cases u with\n  | mk x0 x1 x2 x3 =>\n"
            "    simp only [V4.had4, V4.scale4, V4.mk.injEq]\n"
            "    exact ⟨by omega, by omega, by omega, by omega⟩"
        )
        tasks.append(LoomLeanTask(name, split_name, "T4", "v4_had4_involution", name, V4_PRELUDE, sig, ref))

    for i in range(4):
        k = v4_add_vals[i]
        name = f"loom_{tag}_t4_v4_had_add_{i}"
        sig = f"theorem {name} (u v : V4) : V4.had4 (V4.scale4 {k} (V4.add4 u v)) = V4.add4 (V4.scale4 {k} (V4.had4 u)) (V4.scale4 {k} (V4.had4 v))"
        ref = (
            "by\n  cases u; cases v\n"
            "  simp only [V4.had4, V4.scale4, V4.add4, V4.mk.injEq]\n"
            "  exact ⟨by omega, by omega, by omega, by omega⟩"
        )
        tasks.append(LoomLeanTask(name, split_name, "T4", "v4_had4_linear", name, V4_PRELUDE, sig, ref))

    for i in range(4):
        s = vec2_s_vals[i]
        k = vec2_k_vals[i]
        name = f"loom_{tag}_t4_vec2_shear_{i}"
        sig = f"theorem {name} (v : Vec2) : Vec2.shear {s} (Vec2.scale {k} v) = Vec2.scale {k} (Vec2.shear {s} v)"
        ref = (
            "by\n  cases v\n"
            "  simp only [Vec2.shear, Vec2.scale, Int.mul_add, Int.mul_left_comm]"
        )
        tasks.append(LoomLeanTask(name, split_name, "T4", "vec2_shear_scale", name, VEC2_PRELUDE, sig, ref))

    return tasks


def _extract_13grams(text: str) -> set[str]:
    toks = text.split()
    if len(toks) < 13:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + 13]) for i in range(len(toks) - 12)}


def _extract_theorem_prop(signature: str) -> str:
    """Return the theorem proposition after the top-level `:` (ignoring `:` inside binders)."""
    depth = 0
    for idx, ch in enumerate(signature):
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
        elif ch == ":" and depth == 0:
            return signature[idx + 1 :].strip()
    return signature.strip()


def check_external_seed_overlap(
    eval_tasks: Sequence[dict[str, Any] | LoomLeanTask],
    seed_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero name, proposition-signature, or 13-gram overlap against external seed rescues."""
    ev_names: set[str] = set()
    ev_props: set[str] = set()
    ev_ngrams: set[str] = set()
    for t in eval_tasks:
        t_name = t.theorem_name if isinstance(t, LoomLeanTask) else str(t["theorem_name"])
        t_sig = t.signature if isinstance(t, LoomLeanTask) else str(t["signature"])
        ev_names.add(t_name)
        prop = _extract_theorem_prop(t_sig)
        ev_props.add(prop)
        ev_ngrams.update(_extract_13grams(prop))
        ev_ngrams.update(_extract_13grams(t_sig))

    sd_names: set[str] = set()
    sd_props: set[str] = set()
    sd_ngrams: set[str] = set()
    for rec in seed_records:
        nm = str(rec.get("theorem_name", "")).strip()
        if nm:
            sd_names.add(nm)
        sig = str(rec.get("original_signature", rec.get("signature", ""))).strip()
        if sig:
            prop = _extract_theorem_prop(sig)
            sd_props.add(prop)
            sd_ngrams.update(_extract_13grams(prop))
            sd_ngrams.update(_extract_13grams(sig))

    name_ov = sorted(ev_names.intersection(sd_names))
    sig_ov = sorted(ev_props.intersection(sd_props))
    ngram_ov = ev_ngrams.intersection(sd_ngrams)
    return {
        "seed_record_count": len(seed_records),
        "name_overlap": len(name_ov),
        "signature_overlap": len(sig_ov),
        "thirteen_gram_overlap": len(ngram_ov),
        "clean": (len(name_ov) == 0 and len(sig_ov) == 0 and len(ngram_ov) == 0),
    }


def verify_wcspec_overlap(
    eval_tasks: Sequence[dict[str, Any] | LoomLeanTask],
    *,
    wcspec_path: Path | None = None,
) -> dict[str, Any]:
    """Load rescued `wcspec` seed records and gate zero overlap against `eval_48`.

    Supports both full `wcspec_live_rescue.json` (nested under `stage4_teacher_rollout_live_rescue`)
    and the self-contained study copy `data/wcspec_r05_seed_records.json` (for isolated snapshots).
    """
    study_root = Path(__file__).resolve().parents[1]
    if wcspec_path is not None:
        candidates = [wcspec_path]
    else:
        candidates = [
            study_root.parent / "pure_init_axiom_tomography" / "data" / "wcspec_live_rescue.json",
            study_root / "data" / "wcspec_r05_seed_records.json",
        ]
    chosen: Path | None = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break
    if chosen is None:
        return {
            "checked": False,
            "seed_record_count": 0,
            "name_overlap": -1,
            "signature_overlap": -1,
            "thirteen_gram_overlap": -1,
            "clean": False,
            "reason": "wcspec seed records file not found",
        }
    blob = json.loads(chosen.read_text(encoding="utf-8"))
    if "stage4_teacher_rollout_live_rescue" in blob:
        recs = blob["stage4_teacher_rollout_live_rescue"]["records"]
        rescued = [r for r in recs if r.get("rescued") is True]
    else:
        rescued = list(blob["records"])
    ov = check_external_seed_overlap(eval_tasks, rescued)
    ov["checked"] = True
    return ov


def generate_disjoint_loom_splits(*, check_wcspec: bool = False) -> dict[str, Any]:
    """Build strictly parameter-disjoint `eval_48` and `harvest_48` Pure-Init Lean 4.36.0 suites."""
    eval_tasks = _generate_split("eval", seed=9001, tag="ev", is_eval=True)
    harvest_tasks = _generate_split("harvest", seed=7001, tag="hv", is_eval=False)

    # Fail-closed contamination check (zero shared names, propositions, or 13-grams)
    ev_names = {t.theorem_name for t in eval_tasks}
    hv_names = {t.theorem_name for t in harvest_tasks}
    name_overlap = ev_names.intersection(hv_names)
    if name_overlap:
        raise ValueError(f"CONTAMINATION_NAME_OVERLAP: {sorted(name_overlap)}")

    ev_sigs = {_extract_theorem_prop(t.signature) for t in eval_tasks}
    hv_sigs = {_extract_theorem_prop(t.signature) for t in harvest_tasks}
    sig_overlap = ev_sigs.intersection(hv_sigs)
    if sig_overlap:
        raise ValueError(f"CONTAMINATION_SIG_OVERLAP: {sorted(sig_overlap)}")

    ev_ngrams: set[str] = set()
    for t in eval_tasks:
        ev_ngrams.update(_extract_13grams(_extract_theorem_prop(t.signature)))
        ev_ngrams.update(_extract_13grams(t.signature))
    hv_ngrams: set[str] = set()
    for t in harvest_tasks:
        hv_ngrams.update(_extract_13grams(_extract_theorem_prop(t.signature)))
        hv_ngrams.update(_extract_13grams(t.signature))
    ngram_overlap = ev_ngrams.intersection(hv_ngrams)
    if ngram_overlap:
        raise ValueError(f"CONTAMINATION_13GRAM_OVERLAP: count={len(ngram_overlap)}")

    eval_fp = hashlib.sha256(
        json.dumps([t.to_dict() for t in eval_tasks], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    harvest_fp = hashlib.sha256(
        json.dumps([t.to_dict() for t in harvest_tasks], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    out: dict[str, Any] = {
        "schema": "baseten_recursive_loom_splits.v1",
        "lean_version": "4.36.0",
        "template_scope": "shared_12_parameterized_families_disjoint_constants",
        "eval_count": len(eval_tasks),
        "harvest_count": len(harvest_tasks),
        "eval_sha256": eval_fp,
        "harvest_sha256": harvest_fp,
        "contamination_check": {
            "name_overlap": 0,
            "signature_overlap": 0,
            "thirteen_gram_overlap": 0,
            "clean": True,
        },
        "eval_tasks": [t.to_dict() for t in eval_tasks],
        "harvest_tasks": [t.to_dict() for t in harvest_tasks],
    }
    if check_wcspec:
        wc_ov = verify_wcspec_overlap(eval_tasks)
        out["wcspec_overlap_check"] = wc_ov
        if wc_ov["checked"] and not wc_ov["clean"]:
            raise ValueError(f"CONTAMINATION_WCSPEC_OVERLAP: {wc_ov}")
    return out
