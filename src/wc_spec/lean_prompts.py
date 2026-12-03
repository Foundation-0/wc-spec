"""Structured Pure-Init Lean 4.36.0 prompting (`rstation_p40`), `graph_init_guard`, & `K=2` repair.

Incorporates explicit reasoning + strict proof-block format discipline (`rstation` paper #40 /
PocketRL prompt-elicitation findings), `LEAP` / `LEAP-CLI` `graph_init_guard` preamble invariants
(`google-deepmind/superhuman`, `billkunghappy/LEAP-CLI`, Apache-2.0), error-structured `K=2`
goal-state repair with targeted Pure-Init lemma hints + anti-Mathlib/anti-hallucination guards,
and raised `T3-T4` budgets (`1536` new tokens) with honest anti-cheat-preserving early stopping.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Sequence
from wc_spec.anti_goodhart_gate import lex_lean_pure_init_source
from wc_spec.offline_grpo import sanitize_lean_diagnostic

PURE_INIT_TACTIC_CHEATSHEET = (
    "Pure-Init Lean 4.36.0 Cheatsheet (NO Mathlib):\n"
    "- Core tactics: `omega`, `decide`, `rfl`, `intro`, `cases`, `induction ... with`, `unfold`, "
    "`simp [...]`, `dsimp only [...]`, `rw [...]`, `have`, `exact`, `refine`, `constructor`, `rcases`, `funext`, `congr`, `calc`, `split`.\n"
    "- Verified `Init` lemmas: `Nat.add_comm`, `Nat.mul_comm`, `Nat.add_assoc`, `Nat.mul_assoc`, `Nat.left_distrib`, `Nat.right_distrib`, "
    "`Nat.mod_add_mod`, `Nat.add_mod`, `Nat.mul_mod`, `Int.add_comm`, `Int.mul_comm`, `Int.mul_assoc`, `Int.mul_add`, `Int.add_mul`, "
    "`Int.sub_eq_add_neg`, `List.map_append`, `List.length_append`, `List.foldl_append`.\n"
    "- Anti-loop rule: NEVER repeat `simp only [...]` or `have h1..h8 := by rfl` if the goal does not shrink; "
    "unfold local `Context` defs (`unfold ...; simp only [...]`) then close linear `Nat`/`Int` goals with `omega`.\n"
    "- Forbidden: `ring`, `linarith`, `nlinarith`, `norm_num`, `aesop`, `positivity`, `sorry`, `admit`, `native_decide`, `Classical.choice`, `Classical.em`."
)
PURE_INIT_TACTIC_CHEATSHEET_V2 = (
    "Pure-Init Lean 4.36.0 Cheatsheet (NO Mathlib; verified `Init` lemmas only):\n"
    "- Core tactics: `omega`, `decide`, `rfl`, `intro`, `cases`, `rcases`, `induction ... generalizing ... with`, `unfold`, "
    "`simp only [...]`, `simp only [...] at h ⊢`, `dsimp only [...]`, `rw [...]`, `have`, `let`, `change`, `exact`, `refine`, `constructor`, `funext`, `congr`, `congrArg`, `calc`, `split`.\n"
    "- Polynomial expansion (replaces Mathlib `ring`): "
    "`Nat`: `simp only [Nat.add_mul, Nat.mul_add, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]` + `omega`; "
    "`Int`: `simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]` + `omega`.\n"
    "- Constructive `Int` square nonnegativity & sign-splits (NEVER write `Int.mul_nonneg (by omega) (by omega)` for an unsigned term): "
    "`cases Int.le_total 0 e with | inl h => exact Int.mul_nonneg h h | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h` (or `Int.neg_mul_neg`).\n"
    "- Monotonicity & `Nat`/`Int` casts (for rational/fraction structures): "
    "`Int.mul_le_mul_of_nonneg_left`, `Int.mul_le_mul_of_nonneg_right`, `Int.add_le_add_left`, `Int.add_le_add_right`, "
    "`Int.ofNat_eq_natCast`, `Int.natCast_nonneg`, `Int.natCast_add`, `Int.natCast_mul`, `Int.sub_eq_add_neg`, `Nat.add_comm`, `Nat.mul_comm`, `Nat.mod_add_mod`, `Nat.add_mod`, `Nat.mul_mod`.\n"
    "- Lists/inductives: `List.map_append`, `List.length_append`, `List.foldl_append`; use `induction xs generalizing acc with` whenever an accumulator varies.\n"
    "- Anti-loop rule: NEVER repeat `rw [Int.mul_assoc, ...]` or `have h1..h8 := by ...`; normalize products in ONE `simp only [...]` call, unfold local `Context` defs (`at h ⊢`), and close linear goals with `omega`.\n"
    "- Forbidden: `ring`, `linarith`, `nlinarith`, `norm_num`, `aesop`, `positivity`, `field_simp`, `sorry`, `admit`, `native_decide`, `Classical.choice`, `Classical.em`."
)
RSTATION_P40_SYSTEM_PROMPT = (
    "You are a Pure-Init Lean 4.36.0 constructive theorem prover.\n"
    "Protocol:\n"
    "1. Briefly plan inside `<analysis>...</analysis>` (<= 8 lines): state goal type, local defs to unfold, induction var, and exact `Init` tactics.\n"
    "2. Emit ONLY the Lean 4.36.0 proof body (starting with `by` or a proof term after `:=`) inside ONE closed ```lean ... ``` block; do NOT repeat headers/imports.\n"
    "3. Constructive axioms at most `[propext, Quot.sound]`; zero Mathlib, zero `sorry`."
)
BARE_SYSTEM_PROMPT = "Prove the Pure-Init Lean 4.36.0 theorem. Emit ONLY the proof body after `:=` inside one ```lean ... ``` block. Constructive Pure-Init only."
_ANALYSIS_CLOSED_RE = re.compile(r"<analysis>.*?</analysis>", re.DOTALL)
_LEAN_FENCE_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_DELIM_PAIRS = {"(": ")", "[": "]", "{": "}", "\u27e8": "\u27e9"}
_CLOSE_DELIMS = frozenset(_DELIM_PAIRS.values())

@dataclass(frozen=True)
class TierTokenBudget:
    """Per-tier generation limits (`riccati_max_length` is a reserved multi-turn ceiling; Round-03 uses `max_new_tokens`)."""
    tier: str; max_new_tokens: int; max_seq_len: int; riccati_max_length: int; stop_on_proof_block: bool = True

TIER_TOKEN_BUDGETS: dict[str, TierTokenBudget] = {
    "T1": TierTokenBudget("T1", 512, 1536, 1536), "T2": TierTokenBudget("T2", 768, 1792, 1792),
    "T3": TierTokenBudget("T3", 1536, 2560, 2560), "T4": TierTokenBudget("T4", 1536, 3072, 3072),
}

def resolve_generation_budget(tier: str) -> TierTokenBudget:
    """Return tier-calibrated generation budget (`>= 1536` new tokens for `T3` and `T4`)."""
    key = tier.strip().upper()
    if key not in TIER_TOKEN_BUDGETS:
        raise ValueError(f"unsupported tier {tier!r}; expected {sorted(TIER_TOKEN_BUDGETS)}")
    return TIER_TOKEN_BUDGETS[key]

def build_rstation_lean_messages(
    theorem_signature: str, *, context: str = "", tier: str = "T1", prompt_style: str = "rstation_p40",
    include_cheatsheet: bool = True, prior_attempt: str | None = None, diagnostic: str | None = None,
) -> list[dict[str, str]]:
    """Build Turn-1 or Turn-2 Lean 4.36.0 chat messages (`rstation_p40` or `bare` control)."""
    budget = resolve_generation_budget(tier)
    if prompt_style not in ("rstation_p40", "rstation_p40_v2", "bare"):
        raise ValueError(f"unsupported prompt_style: {prompt_style!r}")
    sys_msg = BARE_SYSTEM_PROMPT if prompt_style == "bare" else RSTATION_P40_SYSTEM_PROMPT
    if prompt_style == "rstation_p40" and include_cheatsheet:
        sys_msg = f"{sys_msg}\n\n{PURE_INIT_TACTIC_CHEATSHEET}"
    elif prompt_style == "rstation_p40_v2" and include_cheatsheet:
        sys_msg = f"{sys_msg}\n\n{PURE_INIT_TACTIC_CHEATSHEET_V2}"
    parts = [f"Tier: {budget.tier} (budget <= {budget.max_new_tokens} tokens; stop once proof block closes)."]
    if prompt_style == "rstation_p40_v2" and include_cheatsheet:
        parts.append("Tier Pure-Init Strategy:\n- " + "\n- ".join(TIER_PURE_INIT_HINTS_V2[budget.tier]))
    if context.strip():
        parts.append(f"Context:\n```lean\n{context.strip()}\n```")
    parts.append(f"Target:\n```lean\n{theorem_signature.strip()} :=\n```")
    if prior_attempt is not None:
        clean_diag = sanitize_lean_diagnostic(diagnostic or "") or "Lean 4.36.0 elaboration failed."
        parts.append(f"Prior failed attempt:\n```lean\n{prior_attempt.strip()}\n```\n\nLean 4.36.0 diagnostic:\n```\n{clean_diag}\n```\nFix the error in one clean ```lean``` proof block.")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]

def _delims_balanced(text: str) -> bool:
    stack: list[str] = []
    for ch in text:
        if ch in _DELIM_PAIRS:
            stack.append(_DELIM_PAIRS[ch])
        elif ch in _CLOSE_DELIMS:
            if not stack or stack.pop() != ch:
                return False
    return not stack

def extract_rstation_proof(generated_text: str) -> tuple[bool, str]:
    """Extract proof body from closed ```lean``` fence without stripping forbidden tokens."""
    if "<analysis>" in generated_text and "</analysis>" not in generated_text:
        return False, ""
    tail = _ANALYSIS_CLOSED_RE.sub("", generated_text)
    m = _LEAN_FENCE_RE.search(tail) or _ANY_FENCE_RE.search(tail)
    if m is None:
        return False, ""
    body = m.group(1).strip()
    return (True, body) if (body and _delims_balanced(body)) else (False, "")

class ProofBlockEarlyStopper:
    """Streaming early-stop guard halting generation once a complete proof block closes."""
    def __init__(self, tier: str = "T4") -> None:
        self.budget = resolve_generation_budget(tier)

    def check(self, generated_text: str, generated_tokens: int) -> tuple[bool, str, str]:
        complete, body = extract_rstation_proof(generated_text)
        if complete and self.budget.stop_on_proof_block:
            return True, "VALID_PROOF_BLOCK_CLOSED", body
        if generated_tokens >= self.budget.max_new_tokens:
            return True, "MAX_NEW_TOKENS_REACHED", body
        return False, "CONTINUE", ""


# JSON-safe finite sentinel matching `LEAP-CLI` `dag.py` (`UNREACHABLE_COST = 1e9`, zero NaN/Inf).
UNREACHABLE_COST: float = 1e9

_LOCAL_CONTEXT_TYPE_RE = re.compile(
    r"\b(?:QRat|BTree|Vec2|Mat2|Mat4|Vec|Mat|sumNat|wsum_[A-Za-z0-9_]+|fsmRun_[A-Za-z0-9_]+|fsmStep_[A-Za-z0-9_]+)\b"
)
_DECL_DEF_RE = re.compile(r"(?m)^\s*(?:def|abbrev|structure|inductive|theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)")
_SIG_HEADER_RE = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b.*:\s*\S+", re.DOTALL)
_PREAMBLE_IMPORT_RE = re.compile(r"(?m)^\s*import\s+([A-Za-z0-9_.]+)")
_PREAMBLE_ESCAPE_WORDS = frozenset({
    "sorry", "sorryAx", "admit", "axiom", "unsafe", "implemented_by", "extern",
    "native_decide", "ofReduceBool", "trustCompiler", "Classical",
})
_SCOPE_OPEN_RE = re.compile(r"(?m)^\s*(?:namespace|section)\b")
_SCOPE_END_RE = re.compile(r"(?m)^\s*end\b")
_DIAG_LOC_RE = re.compile(r"(Verify\.lean:\d+:\d+):")
_UNKNOWN_IDENT_RE = re.compile(
    r"unknown\s+(?:identifier|constant|tactic|namespace)\s+[`'\u2018]([^`'\u2019\n]+)[`'\u2019]",
    re.IGNORECASE,
)
_HAS_TYPE_RE = re.compile(r"has type\s*\n\s*(.+?)\s*\n\s*but is expected to have type\s*\n\s*(.+?)(?:\n\n|\Z)", re.DOTALL)
_FUNC_EXPECTED_RE = re.compile(r"Function expected at\s*\n\s*(.+?)\s*\n\s*but this term has type\s*\n\s*(.+?)(?:\n\n|\Z)", re.DOTALL)

MATHLIB_FORBIDDEN_REPLACEMENTS: dict[str, str] = {
    "ring": "Replace Mathlib `ring` with `simp only [Nat.add_comm, Nat.add_assoc, Nat.mul_comm, Nat.mul_assoc, Nat.left_distrib, Nat.right_distrib, Int.add_comm, Int.mul_comm, Int.mul_assoc, Int.mul_add, Int.add_mul]` + `omega`.",
    "ring_nf": "Replace Mathlib `ring_nf` with explicit `Int.mul_add`, `Int.add_mul`, `Nat.left_distrib`, `Nat.right_distrib`, and `omega`.",
    "linarith": "Replace Mathlib `linarith` with Pure-Init `omega` (for linear `Nat`/`Int`) or `Int.mul_nonneg`/`Int.add_le_add`.",
    "nlinarith": "Replace Mathlib `nlinarith` with explicit factoring (`Int.mul_nonneg`, `Int.le_total`, `Int.mul_le_mul`, `Int.mul_add`) + `omega`.",
    "norm_num": "Replace Mathlib `norm_num` with Pure-Init `decide` (ground props) or `omega` / `rfl`.",
    "aesop": "Replace Mathlib `aesop` with explicit `intro`, `cases`, `constructor`, `simp only [...]`, `exact`, `omega`.",
    "positivity": "Replace Mathlib `positivity` with `Nat.zero_le`, `Int.mul_nonneg`, or `omega`.",
    "field_simp": "Replace Mathlib `field_simp` by clearing `QRat`/integer denominators directly via `Int.mul_comm`, `Int.mul_assoc`, and `omega`.",
    "polyrith": "Replace Mathlib `polyrith` with explicit `have` algebraic identities proved via `Int.mul_add`/`Int.add_mul` + `omega`.",
    "tauto": "Replace Mathlib `tauto` with constructive `intro`, `cases`, `constructor`, `exact` (NO `Classical.choice`).",
    "push_neg": "Replace Mathlib `push_neg` with explicit constructive `intro h; cases h` or `omega`.",
    "by_contra": "Avoid classical `by_contra`/`Classical.em`; prove constructively via `cases`, `Int.le_total`, `Nat.lt_or_ge`, or `omega`.",
    "lia": "Replace `lia` with Lean 4.36.0 built-in `omega`.",
}

TIER_PURE_INIT_HINTS: dict[str, tuple[str, ...]] = {
    "T1": (
        "Use `omega` for linear `Nat` / divisibility / mod goals; use `Nat.add_mod`, `Nat.mul_mod`, `Nat.mod_add_mod`, `Nat.left_distrib`, `Nat.right_distrib`, or `decide`.",
    ),
    "T2": (
        "For constructive `Int` / `QRat` inequalities: `unfold` local `QRat.*` defs (`cases p; cases q`), expand products with `Int.mul_add`/`Int.add_mul`/`Int.sub_eq_add_neg`, prove squares nonnegative via `Int.le_total` + `Int.mul_nonneg`, then close with `omega`.",
    ),
    "T3": (
        "For `List` / `BTree` / finite-state induction: use `induction xs generalizing ... with` when accumulator/second argument varies; combine `simp only [...]` on local recursive defs with `List.length_append`, `List.map_append`, `List.foldl_append`, `omega`, and `rfl`.",
    ),
    "T4": (
        "For `Vec2` / `Mat2` / subspace / gauge-invariance proofs: `unfold` local `Mat2.*`/`Vec2.*` defs, destruct structs via `cases v`, simplify componentwise with `simp only [...]` + `congrArg`/`funext`, expand with `Int.mul_add`/`Int.add_mul`, and finish with `omega` or `rfl`.",
    ),
}

TIER_PURE_INIT_HINTS_V2: dict[str, tuple[str, ...]] = {
    "T1": (
        "For linear `Nat`/mod/div goals use `omega`, `Nat.add_mod`, `Nat.mul_mod`, `Nat.mod_add_mod`, or `decide`; "
        "for nonlinear `Nat` polynomial identities expand with `simp only [Nat.add_mul, Nat.mul_add, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]` then `omega`.",
    ),
    "T2": (
        "For constructive `Int` squares/quadratic bounds: split sign via `cases Int.le_total 0 e with | inl h => exact Int.mul_nonneg h h | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h` (NEVER `Int.mul_nonneg (by omega) (by omega)` on unsigned terms), expand products in one `simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]`, then `omega`.",
        "For fraction/rational struct equalities or inequalities: `simp only [LocalDefs...] at h ⊢`; cast `Nat` sums/products with `Int.ofNat_eq_natCast`, `Int.natCast_add`, `Int.natCast_mul`, `Int.natCast_nonneg`; multiply/add inequalities via `Int.mul_le_mul_of_nonneg_left` and `Int.add_le_add_left`; normalize products via `Int.add_mul`/`Int.mul_add`/`Int.mul_assoc`/`Int.mul_left_comm`/`Int.mul_comm`.",
    ),
    "T3": (
        "For `List` / tree / finite-state recursion: ALWAYS check if an accumulator/state parameter varies across recursive calls and use `induction xs generalizing acc with` (not plain `induction xs with`); combine `simp only [...]` on local defs with `List.length_append`, `List.map_append`, `List.foldl_append`, `omega`, and `rfl`.",
    ),
    "T4": (
        "For 2D vector / 2x2 matrix / bilinear / determinant / conjugacy struct identities: `simp only [...]` local struct defs (plus `congr 1` / `cases v` if needed), normalize integer polynomials in ONE `simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]` call, and close with `omega` or `rfl`.",
    ),
}

ANTI_MATHLIB_HALLUCINATION_GUARD = (
    "STRICT ANTI-MATHLIB & ANTI-HALLUCINATION GUARD (Pure-Init Lean 4.36.0 ONLY):\n"
    "- NEVER invoke Mathlib tactics (`ring`, `linarith`, `nlinarith`, `norm_num`, `aesop`, `positivity`, `field_simp`, `tauto`, `by_contra`) or `import Mathlib`.\n"
    "- NEVER invent unverified lemma names (e.g. `Int.mul_mul`, `Nat.add_zero_right`); ONLY reference lemmas explicitly in `Init` (`Nat.*`, `Int.*`, `List.*`) or symbols defined in `Context`.\n"
    "- NEVER use `sorry`, `admit`, `axiom`, `native_decide`, `unsafe`, `partial`, `opaque`, `implemented_by`, `extern`, or `Classical.choice`."
)


@dataclass(frozen=True)
class GraphInitGuardResult:
    """Fail-closed `graph_init_guard` preamble & subgoal validation verdict."""
    passed: bool
    codes: tuple[str, ...]
    tier: str
    has_context: bool
    defined_symbols: tuple[str, ...]
    cost: float


@dataclass(frozen=True)
class ParsedLeanDiagnostic:
    """Structured Lean 4.36.0 compiler diagnostic extracted for targeted `K=2` repair."""
    error_class: str
    error_classes: tuple[str, ...]
    location: str
    unknown_identifiers: tuple[str, ...]
    mathlib_offenders: tuple[str, ...]
    unsolved_goal: str
    goal_cases: tuple[str, ...]
    goal_hypotheses: tuple[str, ...]
    actual_type: str
    expected_type: str
    raw_sanitized: str


@dataclass(frozen=True)
class StructuredRepairPlan:
    """Complete `graph_init_guard` + error-structured `K=2` repair prompt bundle."""
    guard: GraphInitGuardResult
    diagnostic: ParsedLeanDiagnostic
    hints: tuple[str, ...]
    anti_mathlib_guard: str
    subgoal_guidance: str
    messages: list[dict[str, str]]


def check_graph_init_guard(
    theorem_signature: str,
    *,
    context: str = "",
    tier: str = "T2",
    subgoal_sketches: Sequence[str] = (),
) -> GraphInitGuardResult:
    """Validate theorem signature, preamble context, and optional AND-OR subgoal sketches fail-closed."""
    budget = resolve_generation_budget(tier)
    codes: list[str] = []
    sig_clean, sig_lex_errs = lex_lean_pure_init_source(theorem_signature)
    ctx_clean, ctx_lex_errs = lex_lean_pure_init_source(context) if context else ("", ())
    if sig_lex_errs or ctx_lex_errs:
        codes.append("GRAPH_INIT_UNCLOSED_DELIM")
    if not _SIG_HEADER_RE.match(sig_clean.strip()):
        codes.append("GRAPH_INIT_INVALID_SIGNATURE")
    if not _delims_balanced(sig_clean) or (ctx_clean and not _delims_balanced(ctx_clean)):
        codes.append("GRAPH_INIT_UNBALANCED_DELIM")

    for imp in _PREAMBLE_IMPORT_RE.findall(ctx_clean) + _PREAMBLE_IMPORT_RE.findall(sig_clean):
        codes.append(f"GRAPH_INIT_FORBIDDEN_IMPORT:{imp}")

    ctx_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", ctx_clean))
    sig_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sig_clean))
    for bad in sorted(_PREAMBLE_ESCAPE_WORDS):
        if bad in ctx_words or bad in sig_words:
            codes.append(f"GRAPH_INIT_FORBIDDEN_PREAMBLE_ESCAPE:{bad}")

    n_open = len(_SCOPE_OPEN_RE.findall(ctx_clean))
    n_end = len(_SCOPE_END_RE.findall(ctx_clean))
    if n_open != n_end:
        codes.append("GRAPH_INIT_UNCLOSED_SCOPE")

    has_context = bool(ctx_clean.strip())
    if (not has_context) and _LOCAL_CONTEXT_TYPE_RE.search(sig_clean):
        codes.append("GRAPH_INIT_EMPTY_PREAMBLE")

    for idx, sketch in enumerate(subgoal_sketches):
        sk_clean, sk_errs = lex_lean_pure_init_source(sketch)
        if sk_errs or not sk_clean.strip():
            codes.append(f"GRAPH_INIT_INVALID_SUBGOAL:{idx}")
            continue
        sk_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sk_clean))
        if _PREAMBLE_IMPORT_RE.search(sk_clean) or any(w in sk_words for w in _PREAMBLE_ESCAPE_WORDS):
            codes.append(f"GRAPH_INIT_SUBGOAL_ESCAPE:{idx}")
        if re.search(r"\b(?:theorem|lemma|axiom|opaque)\b", sk_clean):
            codes.append(f"GRAPH_INIT_SUBGOAL_DRIFT:{idx}")

    defined = tuple(dict.fromkeys(_DECL_DEF_RE.findall(ctx_clean))) if has_context else ()
    uniq_codes = tuple(dict.fromkeys(codes))
    passed = len(uniq_codes) == 0
    return GraphInitGuardResult(
        passed=passed,
        codes=uniq_codes,
        tier=budget.tier,
        has_context=has_context,
        defined_symbols=defined,
        cost=0.0 if passed else UNREACHABLE_COST,
    )


def parse_lean_diagnostic(diagnostic: str, *, max_chars: int = 1600) -> ParsedLeanDiagnostic:
    """Extract structured Lean 4.36.0 error class, goal state, unknown identifiers, and types."""
    sanitized = sanitize_lean_diagnostic(diagnostic or "", max_chars=max_chars)
    loc_m = _DIAG_LOC_RE.search(sanitized)
    location = loc_m.group(1) if loc_m else ""

    unknown_idents = tuple(dict.fromkeys(m.group(1).strip() for m in _UNKNOWN_IDENT_RE.finditer(sanitized)))
    mathlib_offenders = tuple(
        dict.fromkeys(
            ident for ident in unknown_idents
            if ident in MATHLIB_FORBIDDEN_REPLACEMENTS
            or ident.startswith(("Mathlib.", "Classical.", "Std."))
        )
    )

    goal_cases: list[str] = []
    goal_hyps: list[str] = []
    goal_lines: list[str] = []
    for raw_line in sanitized.splitlines():
        line = raw_line.strip()
        if line.startswith("case "):
            goal_cases.append(line[5:].strip())
        elif line.startswith("\u22a2 ") or line.startswith("|- "):
            goal_lines.append(line)
        elif re.match(r"^[A-Za-z_][A-Za-z0-9_'\s]*\s*:\s*\S+", line) and not line.startswith("Verify.lean:"):
            if not line.startswith(("error:", "warning:", "Note:")):
                goal_hyps.append(line)
    unsolved_goal = " ; ".join(dict.fromkeys(goal_lines))

    actual_type, expected_type = "", ""
    tm = _HAS_TYPE_RE.search(sanitized)
    if tm:
        actual_type, expected_type = " ".join(tm.group(1).split()), " ".join(tm.group(2).split())
    else:
        fm = _FUNC_EXPECTED_RE.search(sanitized)
        if fm:
            actual_type = " ".join(fm.group(2).split())
            expected_type = f"function_applicable_to({fm.group(1).strip()})"

    classes: list[str] = []
    low = sanitized.lower()
    if unknown_idents or "unknown identifier" in low or "unknown tactic" in low or "unknown constant" in low:
        classes.append("unknown_identifier")
    if "unsolved goals" in low or bool(goal_lines):
        classes.append("unsolved_goals")
    if "type mismatch" in low or "function expected at" in low or bool(actual_type):
        classes.append("type_mismatch")
    if "tactic `rewrite` failed" in low or "did not find an occurrence of the pattern" in low:
        classes.append("rewrite_failed")
    if "simp made no progress" in low:
        classes.append("simp_no_progress")
    if "maximum recursion depth" in low or "deterministic timeout" in low or "maxheartbeats" in low:
        classes.append("timeout_or_recursion")
    if not classes:
        classes.append("syntax_or_other")

    return ParsedLeanDiagnostic(
        error_class=classes[0],
        error_classes=tuple(classes),
        location=location,
        unknown_identifiers=unknown_idents,
        mathlib_offenders=mathlib_offenders,
        unsolved_goal=unsolved_goal,
        goal_cases=tuple(dict.fromkeys(goal_cases)),
        goal_hypotheses=tuple(dict.fromkeys(goal_hyps[:8])),
        actual_type=actual_type,
        expected_type=expected_type,
        raw_sanitized=sanitized,
    )


def build_structured_k2_repair_plan(
    theorem_signature: str,
    prior_attempt: str,
    diagnostic: str,
    *,
    context: str = "",
    tier: str = "T2",
    include_cheatsheet: bool = True,
    subgoal_sketches: Sequence[str] = (),
    prompt_style: str = "rstation_p40",
) -> StructuredRepairPlan:
    """Build `graph_init_guard`-checked, error-structured `K=2` repair prompt for `T1-T4` proofs."""
    if prompt_style not in ("rstation_p40", "rstation_p40_v2"):
        raise ValueError(f"unsupported repair prompt_style: {prompt_style!r}")
    guard = check_graph_init_guard(
        theorem_signature, context=context, tier=tier, subgoal_sketches=subgoal_sketches
    )
    if not guard.passed:
        raise ValueError(f"graph_init_guard rejected repair prompt: {', '.join(guard.codes)}")

    parsed = parse_lean_diagnostic(diagnostic)
    budget = resolve_generation_budget(guard.tier)
    hints: list[str] = []

    attempt_clean, _ = lex_lean_pure_init_source(prior_attempt)
    attempt_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", attempt_clean))
    all_mathlib_offenders = list(parsed.mathlib_offenders)
    for tactic_name in sorted(MATHLIB_FORBIDDEN_REPLACEMENTS):
        if tactic_name in attempt_words and tactic_name not in all_mathlib_offenders:
            all_mathlib_offenders.append(tactic_name)

    for off in all_mathlib_offenders:
        if off in MATHLIB_FORBIDDEN_REPLACEMENTS:
            hints.append(MATHLIB_FORBIDDEN_REPLACEMENTS[off])
        else:
            hints.append(f"Remove forbidden non-Init reference `{off}` and replace with constructive Pure-Init `Init` lemmas.")

    non_mathlib_unknowns = [u for u in parsed.unknown_identifiers if u not in all_mathlib_offenders]
    if non_mathlib_unknowns:
        ctx_hint = f" Available Context defs: {', '.join(guard.defined_symbols[:10])}." if guard.defined_symbols else ""
        hints.append(
            f"Unknown identifier(s) `{', '.join(non_mathlib_unknowns)}` do not exist in Lean 4.36.0 `Init`; "
            f"do NOT guess lemma names.{ctx_hint} Unfold local defs or use `Nat.*`/`Int.*`/`List.*` from the cheatsheet."
        )

    if "type_mismatch" in parsed.error_classes:
        if "function expected at" in parsed.raw_sanitized.lower() and "ih" in parsed.raw_sanitized.lower():
            hints.append("Induction hypothesis `ih` was specialized too early: use `induction <var> generalizing <other_vars> with` so `ih` remains quantified.")
        elif parsed.actual_type and parsed.expected_type:
            hints.append(f"Resolve type mismatch: align `{parsed.actual_type}` with `{parsed.expected_type}` using `congrArg`, `rw [Nat.add_assoc]`/`Int.sub_eq_add_neg`, or `dsimp only [...]`.")
        else:
            hints.append("Resolve type mismatch by unfolding local Context defs and aligning associative/commutative terms before `exact` or `omega`.")

    if "rewrite_failed" in parsed.error_classes or "simp_no_progress" in parsed.error_classes:
        if guard.defined_symbols:
            hints.append(f"Before rewriting/simplifying, explicitly `unfold {', '.join(guard.defined_symbols[:6])}` (or `cases` on structures), then close linear arithmetic with `omega`.")
        else:
            hints.append("Stop repeating `simp only [...]` when the goal does not shrink; check induction generalization (`generalizing`) or close linear goals directly with `omega`.")

    if "unsolved_goals" in parsed.error_classes:
        if parsed.unsolved_goal:
            hints.append(f"Directly discharge remaining goal `{parsed.unsolved_goal}` (branches: {', '.join(parsed.goal_cases) or 'main'}).")
        else:
            hints.append("Close EVERY remaining subgoal branch explicitly (`| ... => ...`); zero `sorry` allowed.")

    if "timeout_or_recursion" in parsed.error_classes:
        hints.append("Avoid unconstrained `simp` recursion; split into explicit `have` steps with `simp only [...]` and `omega`.")

    hints.extend(TIER_PURE_INIT_HINTS_V2[guard.tier] if prompt_style == "rstation_p40_v2" else TIER_PURE_INIT_HINTS[guard.tier])
    if guard.tier in ("T2", "T3", "T4"):
        subgoal_guidance = (
            "AND-OR Subgoal Strategy (T2-T4): decompose the failed step into 1-3 short verified `have h_step : <subgoal> := by ...` "
            "lemmas (zero `sorry`, keeping the target theorem signature untouched), then combine them to close the main goal."
        )
    else:
        subgoal_guidance = "Close directly in <= 6 Pure-Init tactics (`unfold`, `simp only [...]`, `omega`, `decide`, `rfl`)."

    sys_parts = [RSTATION_P40_SYSTEM_PROMPT]
    if include_cheatsheet:
        sys_parts.append(PURE_INIT_TACTIC_CHEATSHEET_V2 if prompt_style == "rstation_p40_v2" else PURE_INIT_TACTIC_CHEATSHEET)
    sys_parts.append(ANTI_MATHLIB_HALLUCINATION_GUARD)
    sys_msg = "\n\n".join(sys_parts)

    user_parts = [f"Tier: {budget.tier} (K=2 structured repair; budget <= {budget.max_new_tokens} tokens; stop once proof block closes)."]
    if context.strip():
        user_parts.append(f"Context:\n```lean\n{context.strip()}\n```")
    user_parts.append(f"Target:\n```lean\n{theorem_signature.strip()} :=\n```")
    user_parts.append(f"Prior failed attempt:\n```lean\n{prior_attempt.strip()}\n```")

    diag_lines = [
        f"Structured Lean 4.36.0 Diagnostic ({parsed.error_class}):",
        f"- Error classes: {', '.join(parsed.error_classes)}",
    ]
    if parsed.location:
        diag_lines.append(f"- Location: {parsed.location}")
    if parsed.unknown_identifiers:
        diag_lines.append(f"- Unknown identifiers: {', '.join(parsed.unknown_identifiers)}")
    if all_mathlib_offenders:
        diag_lines.append(f"- Forbidden Mathlib/non-Init references: {', '.join(all_mathlib_offenders)}")
    if parsed.goal_cases:
        diag_lines.append(f"- Active branch(es): {', '.join(parsed.goal_cases)}")
    if parsed.unsolved_goal:
        diag_lines.append(f"- Extracted unsolved goal: {parsed.unsolved_goal}")
    if parsed.actual_type and parsed.expected_type:
        diag_lines.append(f"- Type mismatch: got `{parsed.actual_type}` vs expected `{parsed.expected_type}`")
    if parsed.raw_sanitized:
        diag_lines.append(f"```\n{parsed.raw_sanitized}\n```")
    user_parts.append("\n".join(diag_lines))

    uniq_hints = tuple(dict.fromkeys(hints))
    hint_block = "Targeted Pure-Init Repair Hints:\n" + "\n".join(f"- {h}" for h in uniq_hints) + f"\n- {subgoal_guidance}"
    user_parts.append(hint_block)
    if subgoal_sketches:
        user_parts.append("Candidate AND-OR Subgoal Sketches:\n```lean\n" + "\n".join(s.strip() for s in subgoal_sketches) + "\n```")
    user_parts.append("Emit ONE corrected Pure-Init Lean 4.36.0 proof body inside ```lean ... ```.")

    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(user_parts)}]
    return StructuredRepairPlan(
        guard=guard,
        diagnostic=parsed,
        hints=uniq_hints,
        anti_mathlib_guard=ANTI_MATHLIB_HALLUCINATION_GUARD,
        subgoal_guidance=subgoal_guidance,
        messages=messages,
    )


def build_structured_k2_repair_messages(
    theorem_signature: str,
    prior_attempt: str,
    diagnostic: str,
    *,
    context: str = "",
    tier: str = "T2",
    include_cheatsheet: bool = True,
    subgoal_sketches: Sequence[str] = (),
    prompt_style: str = "rstation_p40",
) -> list[dict[str, str]]:
    """Convenience wrapper returning `graph_init_guard`-verified structured `K=2` chat messages."""
    return build_structured_k2_repair_plan(
        theorem_signature,
        prior_attempt,
        diagnostic,
        context=context,
        tier=tier,
        include_cheatsheet=include_cheatsheet,
        subgoal_sketches=subgoal_sketches,
        prompt_style=prompt_style,
    ).messages
