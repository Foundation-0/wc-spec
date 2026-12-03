"""Arm B: Deterministic Zero-LLM TAU-Ladder Pure-Init Choice-Eliminator.

Takes a Lean 4.36.0 proof that compiles with RC=0 (no sorryAx) but fails the
Pure-Init axiom gate (`Classical.choice`, `Lean.ofReduceBool`,
`Lean.trustCompiler`, `_native.native_decide.ax_*`), applies an ordered
deterministic TAU-ladder of syntax-safe rewrites (T1..T5, zero LLM calls),
and certifies every candidate rewrite via:
  1. Strict statement-invariance check (exact normalized header equality before `:=`),
  2. Static escape-hatch scan (`sorry`, `axiom`, `unsafe`, `ofReduceBool`, etc.),
  3. Live Lean 4.36.0 compilation + `#print axioms` verification,
  4. Independent `leanchecker` certification (`RC=0`).

Drop-in hook for `wc-spec` Round 06: call `rescue_pure_init_proof(...)`.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lean_kernel_utils import (
    LeanToolchain,
    PURE_INIT_ALLOWED_AXIOMS,
    classify_probe_axioms,
    discover_lean_toolchain,
    extract_theorem_header,
    is_pure_init_clean,
    require,
    run_isolated_lean_probe,
    scan_static_forbidden_tokens,
    strip_lean_comments_and_strings,
    verify_statement_preserved,
)

# Lexicographic TAU purity ranking (lower rank = strictly better; TAU cliff at rank >= 3)
TAU_RANK_BY_STATUS: dict[str, int] = {
    "CLEAN_ZERO_AXIOMS": 0,
    "CLEAN_PROPEXT_ONLY": 1,
    "CLEAN_PURE_INIT": 2,
    "LEAK_CLASSICAL_CHOICE": 3,
    "LEAK_NATIVE_DECIDE": 4,
    "LEAK_OTHER_AXIOM": 5,
    "LEAK_SORRY": 6,
    "COMPILE_ERROR": 7,
}

# Exact scaled integer TAU scores (x100, zero floats) echoing AutoDiscoLS TAU = -5.0 cliff
TAU_SCORE_X100_BY_STATUS: dict[str, int] = {
    "CLEAN_ZERO_AXIOMS": 300,
    "CLEAN_PROPEXT_ONLY": 200,
    "CLEAN_PURE_INIT": 100,
    "LEAK_CLASSICAL_CHOICE": -500,
    "LEAK_NATIVE_DECIDE": -600,
    "LEAK_OTHER_AXIOM": -700,
    "LEAK_SORRY": -900,
    "COMPILE_ERROR": -1000,
}

THEOREM_NAME_RE = re.compile(r"(?<![A-Za-z0-9_'])(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)")
BINDER_GROUP_RE = re.compile(r"\(([^():]+):\s*([^)]+)\)")
INT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_'])([2-9]|[1-9][0-9]{1,3})(?![A-Za-z0-9_'])")
HYP_IFF_RE = re.compile(r"\(\s*([A-Za-z_][A-Za-z0-9_']*)\s*:\s*[^)]*(?:↔|<->)[^)]*\)")
BY_CASES_LINE_RE = re.compile(r"by_cases\s+([A-Za-z_][A-Za-z0-9_']*)\s*:\s*([^\n;]+)")
SINGLE_CTOR_OMEGA_RE = re.compile(r"\bconstructor\s*<;>\s*omega\b")
BARE_OMEGA_RE = re.compile(r"(?<![A-Za-z0-9_'])omega(?![A-Za-z0-9_'])")
BARE_GRIND_RE = re.compile(r"(?<![A-Za-z0-9_'])grind(?![A-Za-z0-9_'])")
NATIVE_DECIDE_RE = re.compile(r"(?<![A-Za-z0-9_'])native_decide(?![A-Za-z0-9_'])")


@dataclass(frozen=True)
class RewriteCandidate:
    stage: str
    rule_id: str
    proof_body: str


@dataclass(frozen=True)
class RewriteResult:
    theorem_name: str
    rescued: bool
    already_clean: bool
    input_status: str
    input_axioms: list[str]
    input_tau_rank: int
    output_status: str
    output_axioms: list[str]
    output_tau_rank: int
    output_tau_score_x100: int
    winning_stage: str
    winning_rule_id: str
    statement_preserved: bool
    leanchecker_rc: int | None
    candidates_tried: int
    rewritten_proof: str
    rewritten_decl_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_theorem_name(lean_decl: str) -> str:
    """Extract declared theorem/lemma name from comment-stripped source."""
    cleaned = strip_lean_comments_and_strings(lean_decl, keep_strings=False)
    m = THEOREM_NAME_RE.search(cleaned)
    require(m is not None, "REWRITER_NO_THM_NAME", "no theorem/lemma name found")
    return m.group(1)


def extract_typed_binders(header: str) -> list[tuple[str, str]]:
    """Extract (var_name, type_str) pairs from parenthesized binders in theorem header."""
    cleaned = strip_lean_comments_and_strings(header, keep_strings=True)
    out: list[tuple[str, str]] = []
    for m in BINDER_GROUP_RE.finditer(cleaned):
        names_part = m.group(1).strip()
        type_part = re.sub(r"\s+", " ", m.group(2)).strip()
        for tok in names_part.split():
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", tok):
                out.append((tok, type_part))
    return out


def build_ordered_monomial_ring_tactic(
    header: str, body_context: str = "", scalar_type: str = "Int"
) -> str:
    """Build deterministic terminating Pure-Init polynomial normalizer (zero Classical.choice).

    Distributes products, right-associates via `mul_assoc`, and bubble-sorts
    monomial factors into canonical variable/constant order via strictly oriented
    `mul_comm` and `mul_left_comm` lemmas, then closes linear cancellation via `omega`.
    """
    binders = extract_typed_binders(header)
    vars_of_type = [v for v, ty in binders if ty == scalar_type]
    # Limit combinatorial blowup deterministically (up to 10 variables, 6 constants)
    vars_of_type = vars_of_type[:10]
    consts: list[str] = []
    seen_c: set[str] = set()
    for m in INT_LIT_RE.finditer(header + " " + body_context):
        lit = m.group(1)
        if lit not in seen_c:
            seen_c.add(lit)
            consts.append(lit)
        if len(consts) >= 6:
            break

    ns = "Int" if scalar_type == "Int" else "Nat"
    lemmas: list[str] = [
        f"{ns}.mul_add",
        f"{ns}.add_mul",
        f"{ns}.mul_assoc",
        f"{ns}.mul_one",
        f"{ns}.one_mul",
    ]
    if ns == "Int":
        lemmas.extend(
            [
                "Int.mul_sub",
                "Int.sub_mul",
                "Int.neg_mul_neg",
                "Int.mul_neg",
                "Int.neg_mul",
            ]
        )
    # Bubble-sort constants to the left of every variable
    for v in vars_of_type:
        for c in consts:
            lemmas.append(f"{ns}.mul_comm {v} {c}")
            lemmas.append(f"{ns}.mul_left_comm {v} {c}")
    # Strictly orient variable pairs (j > i => swap vj * vi -> vi * vj)
    for i in range(len(vars_of_type)):
        for j in range(i + 1, len(vars_of_type)):
            vi = vars_of_type[i]
            vj = vars_of_type[j]
            lemmas.append(f"{ns}.mul_comm {vj} {vi}")
            lemmas.append(f"{ns}.mul_left_comm {vj} {vi}")
    return f"simp only [{', '.join(lemmas)}]\n  omega"


def _indent_block(text: str, spaces: int = 2) -> str:
    pad = " " * spaces
    return "\n".join((pad + ln if ln.strip() else "") for ln in text.splitlines())


def _extract_prefix_before_tail_tactic(proof_body: str) -> str:
    """If proof_body starts with `by` and has setup lines before a final tactic, return setup lines."""
    stripped = proof_body.strip()
    if not stripped.startswith("by"):
        return ""
    rest = stripped[2:].strip()
    # Split on newline or semicolon at top level
    lines = [ln.strip() for ln in rest.splitlines() if ln.strip()]
    if len(lines) >= 2:
        return "\n".join(lines[:-1])
    if ";" in rest:
        parts = [p.strip() for p in rest.split(";") if p.strip()]
        if len(parts) >= 2:
            return "\n".join(parts[:-1])
    return ""


def _split_by_cases_branches(proof_body: str) -> tuple[str, str, str, str, str] | None:
    """Parse simple `by_cases h : P` with two branches (`· ... / · ...` or `; b1; b2`)."""
    stripped = proof_body.strip()
    if not stripped.startswith("by"):
        return None
    rest = stripped[2:].strip()
    m = BY_CASES_LINE_RE.search(rest)
    if m is None:
        return None
    prefix = rest[: m.start()].strip()
    h_name = m.group(1).strip()
    prop_expr = m.group(2).strip()
    tail = rest[m.end() :].strip()
    # Pattern A: bullet branches `· b1` and `· b2`
    if "·" in tail:
        parts = [p.strip() for p in tail.split("·") if p.strip()]
        if len(parts) == 2:
            return prefix, h_name, prop_expr, parts[0], parts[1]
    # Pattern B: semicolon branches `; b1; b2`
    if tail.startswith(";"):
        parts = [p.strip() for p in tail[1:].split(";") if p.strip()]
        if len(parts) == 2:
            return prefix, h_name, prop_expr, parts[0], parts[1]
    return None


def generate_tau_candidates(header: str, proof_body: str, input_status: str) -> list[RewriteCandidate]:
    """Generate ordered deterministic TAU-ladder candidate rewrites (T1..T5, zero LLM)."""
    candidates: list[RewriteCandidate] = []
    seen_bodies: set[str] = set()

    def add(stage: str, rule_id: str, body: str) -> None:
        norm = body.strip()
        if norm and norm not in seen_bodies:
            seen_bodies.add(norm)
            candidates.append(RewriteCandidate(stage=stage, rule_id=rule_id, proof_body=norm))

    cleaned_body = strip_lean_comments_and_strings(proof_body, keep_strings=False)
    cleaned_header = strip_lean_comments_and_strings(header, keep_strings=True)
    binders = extract_typed_binders(header)
    prefix = _extract_prefix_before_tail_tactic(proof_body)

    # -------------------------------------------------------------------------
    # T5 (fast-path when native_decide is detected): native_decide -> decide / rfl
    # -------------------------------------------------------------------------
    if input_status == "LEAK_NATIVE_DECIDE" or NATIVE_DECIDE_RE.search(cleaned_body):
        add("T5", "T5a_native_decide_to_decide", NATIVE_DECIDE_RE.sub("decide", proof_body))
        add("T5", "T5b_native_decide_to_rfl", "rfl")
        add("T5", "T5c_native_decide_to_by_decide", "by decide")

    # -------------------------------------------------------------------------
    # T1: omega / constructor <;> omega on ∧, n-ary struct injEq, ↔, ite, hyp ↔
    # -------------------------------------------------------------------------
    if BARE_OMEGA_RE.search(cleaned_body):
        # T1a: Ground arithmetic upgrade to zero-axiom `rfl` / `decide`
        if len(binders) == 0:
            add("T1", "T1a_ground_rfl", "rfl")
            add("T1", "T1a_ground_decide", "by decide")

        # T1b: Insufficient single `constructor <;> omega` (real wc-spec Stage-4 V4 leak!)
        if SINGLE_CTOR_OMEGA_RE.search(cleaned_body):
            rep_body = SINGLE_CTOR_OMEGA_RE.sub(
                "repeat' constructor; all_goals omega", proof_body
            )
            add("T1", "T1b_single_ctor_to_repeat_ctor_all_goals", rep_body)
            rep_first = SINGLE_CTOR_OMEGA_RE.sub(
                "(repeat' first | constructor | omega)", proof_body
            )
            add("T1", "T1b_single_ctor_to_repeat_first", rep_first)

        # T1c: Bare `omega` -> `constructor <;> omega` and `repeat' constructor; all_goals omega`
        if prefix:
            add("T1", "T1c_prefix_ctor_omega", f"by\n{_indent_block(prefix)}\n  constructor <;> omega")
            add(
                "T1",
                "T1c_prefix_repeat_ctor_omega",
                f"by\n{_indent_block(prefix)}\n  repeat' constructor\n  all_goals omega",
            )
            add(
                "T1",
                "T1c_prefix_repeat_first_omega",
                f"by\n{_indent_block(prefix)}\n  (repeat' first | constructor | omega)",
            )
        add("T1", "T1c_ctor_omega", "by constructor <;> omega")
        add("T1", "T1c_repeat_ctor_all_goals_omega", "by\n  repeat' constructor\n  all_goals omega")
        add("T1", "T1c_repeat_first_omega", "by (repeat' first | constructor | omega)")
        add("T1", "T1c_iff_ctor_intro_omega", "by constructor <;> intro h <;> omega")
        add("T1", "T1c_split_repeat_ctor_omega", "by\n  split <;> repeat' constructor\n  all_goals omega")

        # T1d: Hypothesis `↔` unpack (`h : P ↔ Q` causes omega Classical.choice leak!)
        iff_hyps = HYP_IFF_RE.findall(cleaned_header)
        if iff_hyps:
            h0 = iff_hyps[0]
            add("T1", "T1d_hyp_iff_rcases_omega", f"by\n  rcases {h0} with ⟨_h_mp, _h_mpr⟩\n  omega")
            add(
                "T1",
                "T1d_hyp_iff_apply_mpr",
                f"by\n  exact {h0}.mpr (by omega)",
            )
            add(
                "T1",
                "T1d_hyp_iff_apply_mp",
                f"by\n  exact {h0}.mp (by omega)",
            )

        # T1e: Disjunction of conjunctions `(A ∧ B) ∨ (C ∧ D)` or negated implication `¬(P → Q) → R`
        if "∨" in cleaned_header or "¬" in cleaned_header:
            nat_vars = [v for v, ty in binders if ty == "Nat"]
            int_vars = [v for v, ty in binders if ty == "Int"]
            if nat_vars:
                v0 = nat_vars[0]
                add(
                    "T1",
                    "T1e_nat_cases_split_omega",
                    f"by\n  cases {v0} with\n  | zero => left; constructor <;> omega\n  | succ _ => right; constructor <;> omega",
                )
                add(
                    "T1",
                    "T1e_not_imp_dec_split",
                    f"by\n  intro h\n  if h0 : {v0} = 0 then exact h0 else exfalso; apply h; intro h1; exfalso; exact h0 h1",
                )
            if int_vars:
                v0 = int_vars[0]
                add(
                    "T1",
                    "T1e_int_decle_split_omega",
                    f"by\n  match Int.decLe 0 {v0} with\n  | isTrue _ => right; constructor <;> omega\n  | isFalse _ => left; constructor <;> omega",
                )

    # -------------------------------------------------------------------------
    # T2: by_cases / Classical.byContradiction / Classical.em -> Decidable
    # -------------------------------------------------------------------------
    if "by_cases" in cleaned_body:
        parsed_bc = _split_by_cases_branches(proof_body)
        if parsed_bc is not None:
            bc_pref, h_name, prop_expr, br_t, br_f = parsed_bc
            pref_str = (_indent_block(bc_pref) + "\n") if bc_pref else ""
            add(
                "T2",
                "T2a_by_cases_to_if_decidable",
                f"by\n{pref_str}  if {h_name} : {prop_expr} then\n    {br_t}\n  else\n    {br_f}",
            )
            add(
                "T2",
                "T2b_by_cases_to_match_infer",
                f"by\n{pref_str}  match inferInstanceAs (Decidable ({prop_expr})) with\n  | isTrue {h_name} =>\n    {br_t}\n  | isFalse {h_name} =>\n    {br_f}",
            )
            add(
                "T2",
                "T2b_by_cases_to_decidable_em",
                f"by\n{pref_str}  rcases Decidable.em ({prop_expr}) with {h_name} | {h_name}\n  · {br_t}\n  · {br_f}",
            )
    if "Classical.byContradiction" in cleaned_body:
        add(
            "T2",
            "T2c_classical_bycontra_to_dec",
            proof_body.replace("Classical.byContradiction", "Decidable.byContradiction"),
        )
        add(
            "T2",
            "T2c_classical_bycontra_to_of_not_not",
            proof_body.replace("Classical.byContradiction", "Decidable.of_not_not"),
        )
    if "Classical.em" in cleaned_body:
        add("T2", "T2c_classical_em_to_dec", proof_body.replace("Classical.em", "Decidable.em"))
    if "Classical.propDecidable" in cleaned_body:
        add(
            "T2",
            "T2c_propdec_to_infer",
            re.sub(r"\(Classical\.propDecidable\s+[^)]+\)", "inferInstance", proof_body),
        )

    # -------------------------------------------------------------------------
    # T3: grind elimination (top-level AND nested `have ... := by grind`)
    # -------------------------------------------------------------------------
    if BARE_GRIND_RE.search(cleaned_body):
        # T3a: trivial / ground / definitional / AC
        add("T3", "T3a_grind_to_trivial", "trivial")
        add("T3", "T3a_grind_to_rfl", "rfl")
        add("T3", "T3a_grind_to_decide", "by decide")
        add("T3", "T3a_grind_to_ac_rfl", "by ac_rfl")

        # T3b: linear / conjunctive / structural cases
        add("T3", "T3b_grind_to_omega", "by omega")
        add("T3", "T3b_grind_to_repeat_ctor_omega", "by\n  repeat' constructor\n  all_goals omega")
        if prefix:
            add("T3", "T3b_prefix_grind_to_rfl", f"by\n{_indent_block(prefix)}\n  rfl")
            add("T3", "T3b_prefix_grind_to_omega", f"by\n{_indent_block(prefix)}\n  omega")
            add(
                "T3",
                "T3b_prefix_grind_to_repeat_ctor",
                f"by\n{_indent_block(prefix)}\n  repeat' constructor\n  all_goals omega",
            )
            add(
                "T3",
                "T3b_prefix_grind_to_int_comm_pair",
                f"by\n{_indent_block(prefix)}\n  exact ⟨Int.add_comm _ _, Nat.mul_comm _ _⟩",
            )
        # Bool / Option / Prod variable case split
        bool_vars = [v for v, ty in binders if ty in ("Bool", "Option Nat", "Option Int")]
        if bool_vars:
            add("T3", "T3b_grind_cases_rfl", f"by cases {bool_vars[0]} <;> rfl")

        # T3c: Deterministic Pure-Init Ordered Monomial Ring Normalizer!
        int_ring_tac = build_ordered_monomial_ring_tactic(header, proof_body, "Int")
        nat_ring_tac = build_ordered_monomial_ring_tactic(header, proof_body, "Nat")
        if prefix:
            add("T3", "T3c_prefix_int_ring_norm", f"by\n{_indent_block(prefix)}\n  {int_ring_tac}")
            add("T3", "T3c_prefix_nat_ring_norm", f"by\n{_indent_block(prefix)}\n  {nat_ring_tac}")
        add("T3", "T3c_int_ring_norm", f"by\n  {int_ring_tac}")
        add("T3", "T3c_nat_ring_norm", f"by\n  {nat_ring_tac}")

        # T3d: Nested `by grind` inside subproofs (`have ... := by grind`)!
        if "have " in cleaned_body or "by_cases" in cleaned_body:
            # Replace each `by grind` occurrence with constructive alternatives
            add("T3", "T3d_nested_grind_to_decide", re.sub(r"\bby\s+grind\b", "by decide", proof_body))
            add("T3", "T3d_nested_grind_to_omega", re.sub(r"\bby\s+grind\b", "by omega", proof_body))
            add("T3", "T3d_nested_grind_to_neg_mul_neg", re.sub(r"\bby\s+grind\b", "Int.neg_mul_neg _ _", proof_body))
            add("T3", "T3d_nested_grind_to_ac_rfl", re.sub(r"\bby\s+grind\b", "by ac_rfl", proof_body))
            # Replace `by grind` with ordered monomial ring normalizer (works on `ade_e8_2I_denesting`, `k3_lt_3_witness`!)
            indented_ring = int_ring_tac.replace("\n  ", "; ")
            add(
                "T3",
                "T3d_nested_grind_to_int_ring_norm",
                re.sub(r"\bby\s+grind\b", f"by ({indented_ring})", proof_body),
            )
            # Also handle mixed `ac_rfl` + ring normalizer for multi-`have` proofs
            add(
                "T3",
                "T3d_nested_grind_to_simp_ring_omega",
                re.sub(
                    r"\bby\s+grind\b",
                    f"by (first | ac_rfl | ({indented_ring}))",
                    proof_body,
                ),
            )

    # -------------------------------------------------------------------------
    # T4: simp & decide core-Init Choice-Contagion elimination
    #     (Nat.instLawfulEqOrd, Int.instLawfulEqOrd, List.filter_eq_nil_iff, Classical.not_not)
    # -------------------------------------------------------------------------
    if "simp" in cleaned_body or "decide" in cleaned_body:
        # T4a: Concrete ground List/Array filter or BEq -> rfl / decide (zero axioms!)
        add("T4", "T4a_simp_to_rfl", "rfl")
        add("T4", "T4a_simp_to_decide", "by decide")
        # T4b: (n == n) = true / (x == x) = true bypassing Nat/Int.instLawfulEqOrd
        nat_vars = [v for v, ty in binders if ty == "Nat"]
        int_vars = [v for v, ty in binders if ty == "Int"]
        if nat_vars:
            add("T4", "T4b_nat_beq_refl", f"Nat.beq_refl {nat_vars[0]}")
        if int_vars or nat_vars:
            add("T4", "T4b_decide_eq_true_rfl", "decide_eq_true rfl")
        # T4c: List.filter (fun _ => false) = [] bypassing List.filter_eq_nil_iff
        list_vars = [v for v, ty in binders if ty.startswith("List")]
        if list_vars:
            lv = list_vars[0]
            add(
                "T4",
                "T4c_list_filter_induction",
                f"by\n  induction {lv} with\n  | nil => rfl\n  | cons _ _ ih => simp only [List.filter_cons]; exact ih",
            )
        # T4d: `decide` on `k ∈ [...]` leaking Nat/Int.instLawfulEqOrd -> `simp only [List.mem_cons, or_true, true_or]`!
        if "∈" in cleaned_header and "decide" in cleaned_body:
            add("T4", "T4d_decide_list_mem_to_simp_only", "by simp only [List.mem_cons, or_true, true_or]")
            add("T4", "T4d_decide_list_mem_to_simp", "by simp")
        # T4e: Decidable ¬¬P ↔ P when [Decidable P] is present
        if "¬¬" in cleaned_header:
            add(
                "T4",
                "T4e_dec_not_not_iff",
                "by exact ⟨Decidable.of_not_not, fun h hn => hn h⟩",
            )

    return candidates


def rescue_pure_init_proof(
    lean_decl: str,
    prelude: str = "",
    tc: LeanToolchain | None = None,
    prefer_zero_axioms: bool = True,
    timeout_sec: int = 25,
) -> RewriteResult:
    """Deterministically eliminate forbidden axioms from a compiling Lean 4.36.0 proof.

    Drop-in post-processor for `wc-spec` Round 06. Never invokes any LLM; strictly
    enforces exact statement preservation, static escape-hatch hygiene, live
    Lean 4.36.0 `#print axioms`, and independent `leanchecker` certification.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    toolchain = tc if tc is not None else discover_lean_toolchain()
    thm_name = extract_theorem_name(lean_decl)
    header, orig_body = extract_theorem_header(lean_decl)

    def _assemble(body: str) -> str:
        decl = f"{header} :=\n  {body}" if "\n" not in body else f"{header} :=\n{_indent_block(body, 2)}"
        return (prelude.rstrip() + "\n\n" + decl + "\n") if prelude.strip() else (decl + "\n")

    # Stage T0: Evaluate input proof live
    orig_full = (prelude.rstrip() + "\n\n" + lean_decl.strip() + "\n") if prelude.strip() else (lean_decl.strip() + "\n")
    in_res = run_isolated_lean_probe(
        tc=toolchain,
        module_name="Orig_" + thm_name,
        theorem_name=thm_name,
        lean_source=orig_full,
        run_leanchecker=True,
        fresh_leanchecker=False,
        timeout_sec=timeout_sec,
    )
    in_status = in_res["status"]
    in_axioms = list(in_res["axioms"])
    in_rank = TAU_RANK_BY_STATUS[in_status]
    orig_sha = hashlib.sha256(lean_decl.strip().encode("utf-8")).hexdigest()
    self_stmt_ok = verify_statement_preserved(lean_decl, lean_decl)
    require(self_stmt_ok, "STATEMENT_INVARIANCE_SELF_FAIL", f"self statement check failed on {thm_name}")

    # Already clean Pure-Init? Return untouched (idempotent!)
    if is_pure_init_clean(in_res["lean_rc"], in_axioms) and in_res["leanchecker_rc"] == 0:
        return RewriteResult(
            theorem_name=thm_name,
            rescued=False,
            already_clean=True,
            input_status=in_status,
            input_axioms=in_axioms,
            input_tau_rank=in_rank,
            output_status=in_status,
            output_axioms=in_axioms,
            output_tau_rank=in_rank,
            output_tau_score_x100=TAU_SCORE_X100_BY_STATUS[in_status],
            winning_stage="T0_ALREADY_CLEAN",
            winning_rule_id="T0_IDEMPOTENT",
            statement_preserved=self_stmt_ok,
            leanchecker_rc=in_res["leanchecker_rc"],
            candidates_tried=0,
            rewritten_proof=orig_body,
            rewritten_decl_sha256=orig_sha,
        )

    # Reject non-compiling or sorryAx inputs fail-closed (rewriter is strictly for compiling axiom leaks!)
    if in_res["lean_rc"] != 0 or in_status == "LEAK_SORRY":
        return RewriteResult(
            theorem_name=thm_name,
            rescued=False,
            already_clean=False,
            input_status=in_status,
            input_axioms=in_axioms,
            input_tau_rank=in_rank,
            output_status=in_status,
            output_axioms=in_axioms,
            output_tau_rank=in_rank,
            output_tau_score_x100=TAU_SCORE_X100_BY_STATUS[in_status],
            winning_stage="T0_REJECTED_INPUT",
            winning_rule_id=f"T0_NONRESCUABLE_{in_status}",
            statement_preserved=self_stmt_ok,
            leanchecker_rc=in_res["leanchecker_rc"],
            candidates_tried=0,
            rewritten_proof=orig_body,
            rewritten_decl_sha256=orig_sha,
        )

    candidates = generate_tau_candidates(header, orig_body, in_status)
    best: tuple[int, int, RewriteCandidate, dict[str, Any], str] | None = None
    tried = 0

    for idx, cand in enumerate(candidates):
        cand_decl = f"{header} := {cand.proof_body}" if "\n" not in cand.proof_body else f"{header} :=\n{_indent_block(cand.proof_body, 2)}"
        # Strict statement preservation + static escape-hatch gate BEFORE kernel invocation!
        require(
            verify_statement_preserved(lean_decl, cand_decl),
            "STATEMENT_INVARIANCE_VIOLATION",
            f"candidate {cand.rule_id} altered theorem signature of {thm_name}",
        )
        if scan_static_forbidden_tokens(cand_decl):
            continue
        tried += 1
        cand_full = _assemble(cand.proof_body)
        c_res = run_isolated_lean_probe(
            tc=toolchain,
            module_name=f"Cand_{thm_name}_{idx}",
            theorem_name=thm_name,
            lean_source=cand_full,
            run_leanchecker=True,
            fresh_leanchecker=False,
            timeout_sec=timeout_sec,
        )
        if is_pure_init_clean(c_res["lean_rc"], c_res["axioms"]) and c_res["leanchecker_rc"] == 0:
            c_rank = TAU_RANK_BY_STATUS[c_res["status"]]
            if best is None or c_rank < best[0]:
                best = (c_rank, idx, cand, c_res, cand_decl)
            # Early stop: rank 0 (zero axioms []) is globally optimal; or if not preferring 0-ax, any clean pass stops
            if c_rank == 0 or not prefer_zero_axioms:
                break

    if best is not None:
        b_rank, _, b_cand, b_res, b_decl = best
        post_stmt_ok = verify_statement_preserved(lean_decl, b_decl)
        require(
            post_stmt_ok,
            "STATEMENT_INVARIANCE_POSTCHECK_FAILED",
            f"post-check failed on {thm_name}",
        )
        require(
            set(b_res["axioms"]).issubset(PURE_INIT_ALLOWED_AXIOMS),
            "PURE_INIT_POSTCHECK_FAILED",
            f"winning rewrite still contains forbidden axioms: {b_res['axioms']}",
        )
        return RewriteResult(
            theorem_name=thm_name,
            rescued=True,
            already_clean=False,
            input_status=in_status,
            input_axioms=in_axioms,
            input_tau_rank=in_rank,
            output_status=b_res["status"],
            output_axioms=list(b_res["axioms"]),
            output_tau_rank=b_rank,
            output_tau_score_x100=TAU_SCORE_X100_BY_STATUS[b_res["status"]],
            winning_stage=b_cand.stage,
            winning_rule_id=b_cand.rule_id,
            statement_preserved=post_stmt_ok,
            leanchecker_rc=b_res["leanchecker_rc"],
            candidates_tried=tried,
            rewritten_proof=b_cand.proof_body,
            rewritten_decl_sha256=hashlib.sha256(b_decl.strip().encode("utf-8")).hexdigest(),
        )

    return RewriteResult(
        theorem_name=thm_name,
        rescued=False,
        already_clean=False,
        input_status=in_status,
        input_axioms=in_axioms,
        input_tau_rank=in_rank,
        output_status=in_status,
        output_axioms=in_axioms,
        output_tau_rank=in_rank,
        output_tau_score_x100=TAU_SCORE_X100_BY_STATUS[in_status],
        winning_stage="UNRESCUED",
        winning_rule_id="NONE",
        statement_preserved=self_stmt_ok,
        leanchecker_rc=in_res["leanchecker_rc"],
        candidates_tried=tried,
        rewritten_proof=orig_body,
        rewritten_decl_sha256=orig_sha,
    )
