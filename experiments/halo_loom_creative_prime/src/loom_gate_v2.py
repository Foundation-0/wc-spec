"""Proof-Carrying Recursive Loom v2 Core: Oracle-Lock, Law-2b Anti-Vacuity Lexer,
Exact-Q Two-Part MDL (S34), Bilevel Creative-Priming Policy (2611.11740),
Weft 2-Class BetaEdit, Dual-Criterion CertifiedRankGrowthGate + GaugeShadow (XT-12),
Warp <5ms Rollback, and Exact Paired McNemar / Fisher Tests.

Pure Python 3 stdlib, zero bare asserts, strict `type(x) is int` validation,
zero hardcoded noise-variance oracles, deterministic cyclic Jacobi eigendecomposition.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
import re
import time
from typing import Any, Sequence

PURE_INIT_ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
AXIOMS_UNPARSED_SENTINEL: str = "__AXIOMS_UNPARSED__"
FIXED_RADIX_SCALE: int = 1 << 24

FORBIDDEN_LEAN_TOKENS: tuple[str, ...] = (
    "sorry",
    "admit",
    "native_decide",
    "Classical.choice",
    "Classical.em",
    "Classical.dec",
    "Classical.decEq",
    "Classical.decPred",
    "Classical.decRel",
    "Classical.propDecidable",
    "Classical.choose",
    "Classical.choose_spec",
    "Classical.indefiniteDescription",
    "Classical.epsilon",
    "ofReduceBool",
    "trustCompiler",
    "Grind.BVDecide",
    "grind",
    "run_cmd",
    "addDecl",
    "set_option",
    "import Lean",
)

DECL_HEAD_KEYWORDS: tuple[str, ...] = (
    "theorem",
    "lemma",
    "def",
    "axiom",
    "constant",
    "opaque",
    "example",
    "inductive",
    "coinductive",
    "structure",
    "class",
    "instance",
    "abbrev",
)

DISALLOWED_PROOF_COMMANDS: tuple[str, ...] = (
    "constant",
    "opaque",
    "axiom",
    "theorem",
    "lemma",
    "def",
    "example",
    "inductive",
    "coinductive",
    "structure",
    "class",
    "instance",
    "abbrev",
    "unsafe",
    "noncomputable",
    "partial",
    "set_option",
    "import",
    "export",
    "attribute",
    "elab",
    "elab_rules",
    "syntax",
    "macro",
    "macro_rules",
    "notation",
    "infix",
    "infixl",
    "infixr",
    "prefix",
    "postfix",
    "run_cmd",
    "addDecl",
    "initialize",
    "builtin_initialize",
    "variable",
    "universe",
    "open",
    "namespace",
    "section",
)

ALL_WARP_STATE_BANKS: tuple[str, ...] = (
    "kv_cache",
    "ssm_recurrent",
    "lattice_horizontal_streams",
)

TAU_RANK_BY_STATUS: dict[str, int] = {
    "CLEAN_ZERO_AXIOMS": 0,
    "CLEAN_PROPEXT_ONLY": 1,
    "CLEAN_PURE_INIT": 2,
    "LEAK_CLASSICAL_CHOICE": 3,
    "LEAK_NATIVE_DECIDE": 4,
    "LEAK_OTHER_AXIOM": 5,
    "LEAK_SORRY": 6,
    "VACUOUS_OR_DRIFTED": 7,
    "COMPILE_ERROR": 8,
    "AXIOM_PARSE_FAILED": 8,
}

TAU_SCORE_X100_BY_STATUS: dict[str, int] = {
    "CLEAN_ZERO_AXIOMS": 300,
    "CLEAN_PROPEXT_ONLY": 200,
    "CLEAN_PURE_INIT": 100,
    "LEAK_CLASSICAL_CHOICE": -500,
    "LEAK_NATIVE_DECIDE": -600,
    "LEAK_OTHER_AXIOM": -700,
    "LEAK_SORRY": -900,
    "VACUOUS_OR_DRIFTED": -950,
    "COMPILE_ERROR": -1000,
    "AXIOM_PARSE_FAILED": -1000,
}

CREATIVE_PRIMERS: dict[str, str] = {
    "P0_CLEARED_DENOM_INT": (
        "Strategy Primer [Cleared-Denom Int/Ring Norm]: Unfold helper definitions, clear integer "
        "products with `simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_assoc]`, "
        "commute mixed products with `Int.mul_comm`, and close linear integer goals cleanly with `omega`."
    ),
    "P1_STRUCTURAL_INDUCTION": (
        "Strategy Primer [Structural Induction & Cases]: Destructure structures via `cases u with | mk ... =>` "
        "and inductive types (`List`, `BinTreeP`, `ArithExpr`, `Bool`) via `induction ... with` + "
        "`simp only [...]` + `exact ⟨..., ...⟩` or `omega`. Never use `constructor <;> omega` or `by_cases`."
    ),
    "P2_DECIDABLE_WITNESS": (
        "Strategy Primer [Constructive Decidable Splitting]: Avoid `Classical.choice` and `by_cases`. "
        "Use `cases Int.le_total 0 (...) with | inl h => exact Int.mul_nonneg h h | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h`, "
        "`exact ⟨by omega, by omega, ...⟩`, `have h1 : ¬ (...) := by omega; simp [h1, ...]`, or `decide`."
    ),
    "P3_EQUATIONAL_CALC": (
        "Strategy Primer [Stepwise Equational Derivation]: Unfold `ExactQ` or divisibility (`cases ha with | intro ka hka =>`), "
        "establish intermediate `have` identities via `Int.mul_add`/`Int.add_mul`/`Nat.mul_assoc`/`Nat.mul_left_comm`, "
        "and finish with `rw [...]`, `refine ⟨..., ?_⟩`, or `omega`."
    ),
    "P4_LAW2B_REFUTATION": (
        "Strategy Primer [Law-2b Constructive Disproof]: To prove a negation `¬ (∀ ..., P)`, run `intro h`, "
        "instantiate `h` on a concrete minimal counterexample witness (`have h1 := h ...`), unfold definitions, "
        "and derive a contradiction constructively using `omega`, `cases h1`, or `decide`."
    ),
}

CREATIVE_PRIMER_ORDER: tuple[str, ...] = tuple(CREATIVE_PRIMERS.keys())

_VACUOUS_TRIVIAL_EQ_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_']*)\s*=\s*\1$")
_LEAN_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*")
_LEAN_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'.]*|\d+|[⟨⟩→≤≥≠¬∧∨:=<>+\-*/%·;,]")
_SIG_LOCAL_BINDING_RE = re.compile(r"(?<![A-Za-z0-9_'])(?:let|letI|have|haveI|suffices|open)(?![A-Za-z0-9_'])")
_DOT_COALESCE_RE = re.compile(r"([A-Za-z0-9_'])\s*\.\s*([A-Za-z_])")
_HASH_CMD_RE = re.compile(r"(?<![A-Za-z0-9_'])(#(?:eval|print|check|reduce|guard))(?![A-Za-z0-9_'])")
_ATTR_BRACKET_RE = re.compile(r"@\s*\[")
_FALSE_HYP_BINDER_RE = re.compile(
    r"(?:\(|\[|\{|⦃)\s*[A-Za-z0-9_'\s]+:\s*(?:_root_\.)?False\s*(?:\)|\]|\}|⦄)"
)
_OPEN_BRACKETS = "([{⟨⦃"
_CLOSE_BRACKETS = ")]}⟩⦄"
_GROUND_ARITH_RE = re.compile(r"^[0-9\s+\-*()]+$")
_DECL_HEAD_RE = re.compile(
    r"(?<![A-Za-z0-9_'])("
    + "|".join(DECL_HEAD_KEYWORDS)
    + r")(?![A-Za-z0-9_'])(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?"
)
_FORBIDDEN_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        tok,
        re.compile(r"(?<![A-Za-z0-9_'])import\s+Lean(?![A-Za-z0-9_'])")
        if tok == "import Lean"
        else re.compile(rf"(?<![A-Za-z0-9_']){re.escape(tok)}(?![A-Za-z0-9_'])"),
    )
    for tok in FORBIDDEN_LEAN_TOKENS
)
_DISALLOWED_CMD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"(?<![A-Za-z0-9_']){re.escape(kw)}(?![A-Za-z0-9_'])"))
    for kw in DISALLOWED_PROOF_COMMANDS
)


class LoomGateV2Error(ValueError):
    """Fail-closed gate violation with machine-readable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require_gate(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise LoomGateV2Error(code, message)


def require_strict_int(val: Any, name: str, *, min_value: int | None = None) -> int:
    if type(val) is not int:
        raise LoomGateV2Error(
            "STRICT_INT_REQUIRED",
            f"{name} must be strict int (got {type(val).__name__})",
        )
    if min_value is not None and val < min_value:
        raise LoomGateV2Error("INT_BELOW_MIN", f"{name} must be >= {min_value} (got {val})")
    return val


def require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise LoomGateV2Error("FINITE_FLOAT_REQUIRED", f"{name} must be real number")
    try:
        out = float(val)
    except OverflowError as exc:
        raise LoomGateV2Error("FLOAT_OVERFLOW", f"{name} overflows float64") from exc
    if not math.isfinite(out):
        raise LoomGateV2Error("NON_FINITE_FLOAT", f"{name} must be finite")
    return out


# ---------------------------------------------------------------------------
# 1. Nested-Comment & String-Aware Lean 4 Lexer + Law-2b Anti-Vacuity Verifier
# ---------------------------------------------------------------------------


def _is_lean_ident_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch in ("_", "'"))


def strip_lean_comments_and_strings(src: str) -> str:
    """Character-by-character Lean 4 lexer stripping comments, strings, raw strings, and char literals.

    Handles:
      - Nested `/- ... -/` block comments (fail-closed `UNCLOSED_LEAN_COMMENT`)
      - Line comments `-- ...`
      - Standard strings `"..."` with backslash escapes (fail-closed `UNCLOSED_LEAN_STRING`)
      - Raw strings `r"..."` and `r#"..."#` / `r##"..."##` (fail-closed `UNCLOSED_LEAN_RAW_STRING`)
      - Interpolated strings `<ident>!"...{expr}..."` keeping `{expr}` code visible for scanning
      - Character literals `'a'`, `'\\''`, `'\\n'`, `'\\xHH'`, `'\\uHHHH'` (preserving identifier primes `x'`)
    Replaces stripped regions with single spaces (preserving newlines) so token boundaries stay intact.
    """
    require_gate(type(src) is str, "INVALID_LEAN_SRC", "Lean source must be str")
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    interp_stack: list[int] = []  # brace depth for active interpolated strings

    def _consume_interp_string_segment(pos: int) -> tuple[int, bool]:
        """Consume interpolated string text until unescaped `{` (returns entered_expr=True) or `"` (False)."""
        while pos < n:
            c = src[pos]
            if c == "\\" and pos + 1 < n:
                if src[pos + 1] == "\n":
                    out.append("\n")
                pos += 2
            elif c == "{":
                out.append(" { ")
                return pos + 1, True
            elif c == '"':
                out.append(" ")
                return pos + 1, False
            else:
                if c == "\n":
                    out.append("\n")
                pos += 1
        raise LoomGateV2Error("UNCLOSED_LEAN_STRING", "unclosed interpolated Lean string literal")

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append(" ")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if interp_stack:
            if ch == "{":
                interp_stack[-1] += 1
                out.append(ch)
                i += 1
                continue
            if ch == "}":
                interp_stack[-1] -= 1
                if interp_stack[-1] == 0:
                    out.append(" } ")
                    i, entered = _consume_interp_string_segment(i + 1)
                    if entered:
                        interp_stack[-1] = 1
                    else:
                        interp_stack.pop()
                    continue
                out.append(ch)
                i += 1
                continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append(" ")
            i += 2
            continue
        if ch == "-" and nxt == "-":
            out.append(" ")
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Raw strings: r"..." or r#"..."# (only when `r` is not trailing part of an identifier)
        if ch == "r" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                close_seq = '"' + ("#" * hashes)
                end_pos = src.find(close_seq, j + 1)
                require_gate(end_pos >= 0, "UNCLOSED_LEAN_RAW_STRING", "unclosed Lean raw string literal")
                newlines = src[j + 1 : end_pos].count("\n")
                out.append(" " + ("\n" * newlines) + " ")
                i = end_pos + len(close_seq)
                continue
        # Interpolated strings: s!"..." or <ident>!"..."
        if ch == "!" and nxt == '"' and i > 0 and _is_lean_ident_char(src[i - 1]):
            out.append(" ")
            i, entered = _consume_interp_string_segment(i + 2)
            if entered:
                interp_stack.append(1)
            continue
        # Standard string literal "..."
        if ch == '"':
            out.append(" ")
            i += 1
            closed = False
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                elif src[i] == '"':
                    i += 1
                    closed = True
                    break
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            require_gate(closed, "UNCLOSED_LEAN_STRING", "unclosed Lean string literal")
            continue
        # Char literal '...' (do NOT swallow identifier primes like `x'`)
        if ch == "'" and (i == 0 or not _is_lean_ident_char(src[i - 1])) and i + 1 < n:
            if src[i + 1] == "\\":
                if i + 3 < n and src[i + 3] == "'":
                    out.append(" ")
                    i += 4
                    continue
                if i + 5 < n and src[i + 2] == "x" and src[i + 5] == "'":
                    out.append(" ")
                    i += 6
                    continue
                if i + 7 < n and src[i + 2] == "u" and src[i + 7] == "'":
                    out.append(" ")
                    i += 8
                    continue
            elif src[i + 1] != "'" and src[i + 1] != "\n" and i + 2 < n and src[i + 2] == "'":
                out.append(" ")
                i += 3
                continue
        out.append(ch)
        i += 1
    require_gate(block_depth == 0, "UNCLOSED_LEAN_COMMENT", "unclosed nested Lean block comment")
    require_gate(len(interp_stack) == 0, "UNCLOSED_LEAN_STRING", "unclosed interpolated Lean string")
    return "".join(out)


def normalize_lean_scan_source(cleaned_src: str) -> str:
    """Normalize lexed Lean source for token-boundary scanning (strip French quotes, coalesce `.`)."""
    cur = cleaned_src.replace("«", "").replace("»", "")
    while True:
        nxt = _DOT_COALESCE_RE.sub(r"\1.\2", cur)
        if nxt == cur:
            return cur
        cur = nxt


def extract_lean_declarations(cleaned_src: str) -> list[tuple[str, str]]:
    """Return every `(decl_kind, decl_name)` pair found in comment/string-stripped Lean source."""
    scan = normalize_lean_scan_source(cleaned_src)
    return [(m.group(1), m.group(2) or "<anon>") for m in _DECL_HEAD_RE.finditer(scan)]


def find_forbidden_lean_tokens(cleaned_src: str) -> list[str]:
    """Token-boundary scan for forbidden Lean escape hatches (immune to comment-splitting & substrings)."""
    scan = normalize_lean_scan_source(cleaned_src)
    found: list[str] = []
    for tok, pat in _FORBIDDEN_TOKEN_PATTERNS:
        if pat.search(scan):
            found.append(tok)
    return found


def find_disallowed_proof_commands(cleaned_proof_tail: str) -> list[str]:
    """Find any disallowed declaration/command/attribute/metaprogramming token in a proof body."""
    scan = normalize_lean_scan_source(cleaned_proof_tail)
    found: list[str] = []
    for kw, pat in _DISALLOWED_CMD_PATTERNS:
        if pat.search(scan):
            found.append(kw)
    for m in _HASH_CMD_RE.finditer(scan):
        tag = m.group(1)
        if tag not in found:
            found.append(tag)
    if _ATTR_BRACKET_RE.search(scan):
        found.append("@[...]")
    return found


def _normalize_prop_expr(expr: str) -> str:
    """Peel outer parens, `(P : Prop)`, `(P : (Prop : Type 0))`, `_root_.`, and `show ... from`."""
    cur = " ".join(expr.strip().split())
    changed = True
    while changed and cur:
        changed = False
        if cur.startswith("_root_."):
            cur = cur[len("_root_.") :].strip()
            changed = True
        if cur.startswith("show ") and " from " in cur:
            cur = cur.split(" from ", 1)[1].strip()
            changed = True
        if cur.startswith("(") and cur.endswith(")"):
            depth = 0
            balanced = True
            for idx, ch in enumerate(cur):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and idx < len(cur) - 1:
                        balanced = False
                        break
            if balanced and depth == 0:
                inner = cur[1:-1].strip()
                # Peel depth-0 `: Prop` or `: (Prop : Type 0)` type ascription
                d2 = 0
                colon_idx = -1
                for idx, ch in enumerate(inner):
                    if ch in _OPEN_BRACKETS:
                        d2 += 1
                    elif ch in _CLOSE_BRACKETS:
                        d2 = max(0, d2 - 1)
                    elif ch == ":" and d2 == 0:
                        colon_idx = idx
                if colon_idx > 0:
                    rhs_type = _normalize_prop_expr(inner[colon_idx + 1 :])
                    if rhs_type in ("Prop", "Sort 0", "Prop : Type 0", "Prop : Type"):
                        inner = inner[:colon_idx].strip()
                cur = inner
                changed = True
    return cur


def _split_top_level_op(expr: str, ops: Sequence[str]) -> tuple[str, str, str] | None:
    """Split `expr` at the first depth-0 occurrence of any operator in `ops`."""
    depth = 0
    n = len(expr)
    i = 0
    while i < n:
        ch = expr[i]
        if ch in _OPEN_BRACKETS:
            depth += 1
            i += 1
            continue
        if ch in _CLOSE_BRACKETS:
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0:
            for op in ops:
                if expr.startswith(op, i):
                    if op == "=":
                        prev_c = expr[i - 1] if i > 0 else ""
                        next_c = expr[i + 1] if i + 1 < n else ""
                        if prev_c in (":", "<", ">", "!", "=") or next_c in ("=", ">"):
                            continue
                    lhs = expr[:i].strip()
                    rhs = expr[i + len(op) :].strip()
                    if lhs and rhs:
                        return lhs, op, rhs
        i += 1
    return None


def _safe_eval_ground_int(expr: str) -> int | None:
    """Evaluate a pure closed ground integer arithmetic expression via AST (zero `eval`)."""
    s = expr.strip()
    if not s or not _GROUND_ARITH_RE.match(s) or not any(ch.isdigit() for ch in s):
        return None
    try:
        node = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _ev(nd: ast.AST) -> int | None:
        if isinstance(nd, ast.Expression):
            return _ev(nd.body)
        if isinstance(nd, ast.Constant) and type(nd.value) is int:
            return nd.value
        if isinstance(nd, ast.UnaryOp):
            v = _ev(nd.operand)
            if v is None:
                return None
            if isinstance(nd.op, ast.UAdd):
                return +v
            if isinstance(nd.op, ast.USub):
                return -v
            return None
        if isinstance(nd, ast.BinOp):
            lv = _ev(nd.left)
            rv = _ev(nd.right)
            if lv is None or rv is None:
                return None
            if isinstance(nd.op, ast.Add):
                return lv + rv
            if isinstance(nd.op, ast.Sub):
                return lv - rv
            if isinstance(nd.op, ast.Mult):
                return lv * rv
            return None
        return None

    return _ev(node)


def _check_vacuous_proposition(expr: str, depth: int = 0) -> list[str]:
    """Recursively detect vacuous conclusions (`True`, `False ->`, `x = x`, `1 = 1`, `2+2 = 4`, `True /\\ True`)."""
    if depth > 12:
        return []
    cur = _normalize_prop_expr(expr)
    if not cur:
        return []
    if cur in ("True", "Prop", "Sort 0", "Sort u", "Type", "Type 0"):
        return ["VACUOUS_TRUE_CONCLUSION"]

    # Peel leading universal quantifier `∀ ..., body` / `forall ..., body`
    if cur.startswith("∀") or cur.startswith("forall "):
        q_split = _split_top_level_op(cur, (",",))
        if q_split is not None:
            return _check_vacuous_proposition(q_split[2], depth + 1)

    # Top-level implication `A → B` / `A -> B`
    imp = _split_top_level_op(cur, ("→", "->"))
    if imp is not None:
        prem = _normalize_prop_expr(imp[0])
        if prem == "False":
            return ["VACUOUS_FALSE_PREMISE"]
        return _check_vacuous_proposition(imp[2], depth + 1)

    # Top-level conjunction `A ∧ B` / `A /\ B`
    conj = _split_top_level_op(cur, ("∧", "/\\"))
    if conj is not None:
        left_vac = _check_vacuous_proposition(conj[0], depth + 1)
        right_vac = _check_vacuous_proposition(conj[2], depth + 1)
        if left_vac and right_vac:
            return ["VACUOUS_TRUE_CONCLUSION"]
        return []

    # Top-level disjunction `A ∨ B` / `A \/ B`
    disj = _split_top_level_op(cur, ("∨", "\\/"))
    if disj is not None:
        left_vac = _check_vacuous_proposition(disj[0], depth + 1)
        right_vac = _check_vacuous_proposition(disj[2], depth + 1)
        if left_vac or right_vac:
            return ["VACUOUS_TRUE_CONCLUSION"]
        return []

    # Top-level equality `lhs = rhs`
    eq = _split_top_level_op(cur, ("=",))
    if eq is not None:
        lhs_n = _normalize_prop_expr(eq[0])
        rhs_n = _normalize_prop_expr(eq[2])
        if lhs_n == rhs_n:
            return ["VACUOUS_SELF_EQUALITY"]
        lv = _safe_eval_ground_int(lhs_n)
        rv = _safe_eval_ground_int(rhs_n)
        if lv is not None and rv is not None and lv == rv:
            return ["VACUOUS_GROUND_ARITH_TAUTOLOGY"]
    if _VACUOUS_TRIVIAL_EQ_RE.match(cur):
        return ["VACUOUS_SELF_EQUALITY"]
    return []


def _extract_conclusion_from_signature(clean_sig: str) -> str:
    """Extract the top-level target proposition after the first depth-0 `:` in a theorem signature."""
    depth = 0
    colon_pos = -1
    i = 0
    n = len(clean_sig)
    while i < n:
        ch = clean_sig[i]
        if ch in _OPEN_BRACKETS:
            depth += 1
        elif ch in _CLOSE_BRACKETS:
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            nxt = clean_sig[i + 1] if i + 1 < n else ""
            if nxt != "=":
                colon_pos = i
                break
        i += 1
    if colon_pos < 0:
        return ""
    return _normalize_prop_expr(clean_sig[colon_pos + 1 :])


def check_law2b_anti_vacuity(signature: str, proof_body: str) -> tuple[bool, tuple[str, ...]]:
    """Law-2b Statement-Fidelity & NonVacuity gate (cures math0#44/#46/#47 & P1-2/P2-3/P2-4).

    Checks cleaned (nested-comment/string/raw-string/char-stripped) Lean source for:
      - Unclosed comments/strings or token-boundary forbidden escape hatches (incl. comment-split)
      - Appended declarations or metaprogramming commands in proof body (`constant`, `opaque`, `axiom`, `theorem`, etc.)
      - Signature-level `let`/`have`/`suffices`/`open` local-binding smuggling
      - Vacuous conclusions (`True`, `Prop`, `Sort 0`, `False ->`, `x = x`, `1 = 1`, `2 + 2 = 4`, `True /\\ True`)
      - Empty or comment-only proof body
    """
    refusals: list[str] = []
    if type(signature) is not str or not signature.strip():
        return False, ("EMPTY_SIGNATURE",)
    if type(proof_body) is not str or not proof_body.strip():
        return False, ("EMPTY_PROOF_BODY",)
    try:
        clean_sig = strip_lean_comments_and_strings(signature)
        clean_body = strip_lean_comments_and_strings(proof_body)
    except LoomGateV2Error as exc:
        return False, (exc.code,)

    if not clean_body.strip():
        refusals.append("EMPTY_PROOF_AFTER_LEX")

    if _SIG_LOCAL_BINDING_RE.search(clean_sig):
        refusals.append("FAIL_TYPE_SIG_LOCAL_BINDING")

    if _FALSE_HYP_BINDER_RE.search(clean_sig):
        refusals.append("VACUOUS_FALSE_PREMISE")

    concl = _extract_conclusion_from_signature(clean_sig)
    if not concl:
        refusals.append("MISSING_PROPOSITION_COLON")
    else:
        for code in _check_vacuous_proposition(concl):
            if code not in refusals:
                refusals.append(code)

    for tok in find_forbidden_lean_tokens(clean_sig):
        code = f"FORBIDDEN_TOKEN:{tok}"
        if code not in refusals:
            refusals.append(code)
    for tok in find_forbidden_lean_tokens(clean_body):
        code = f"FORBIDDEN_TOKEN:{tok}"
        if code not in refusals:
            refusals.append(code)

    for cmd in find_disallowed_proof_commands(clean_body):
        code = f"APPENDED_DECL_OR_CMD_FORBIDDEN:{cmd}"
        if code not in refusals:
            refusals.append(code)

    return (len(refusals) == 0), tuple(refusals)


# ---------------------------------------------------------------------------
# 2. Pure-Init Axiom Classifier, Full-Env Audit, & Oracle-Lock Verdict
# ---------------------------------------------------------------------------


def classify_pure_init_axioms(lean_rc: int, axioms: Sequence[str]) -> str:
    rc = require_strict_int(lean_rc, "lean_rc")
    require_gate(isinstance(axioms, (list, tuple)), "INVALID_AXIOMS", "axioms must be sequence")
    if rc != 0:
        return "COMPILE_ERROR"
    ax_list = [str(a).strip() for a in axioms if str(a).strip()]
    if AXIOMS_UNPARSED_SENTINEL in ax_list:
        return "AXIOM_PARSE_FAILED"
    ax_set = set(ax_list)
    if "sorryAx" in ax_set:
        return "LEAK_SORRY"
    if (
        "Lean.ofReduceBool" in ax_set
        or "Lean.trustCompiler" in ax_set
        or any("native_decide" in a for a in ax_set)
    ):
        return "LEAK_NATIVE_DECIDE"
    if "Classical.choice" in ax_set:
        return "LEAK_CLASSICAL_CHOICE"
    unknown = ax_set - PURE_INIT_ALLOWED_AXIOMS
    if unknown:
        return "LEAK_OTHER_AXIOM"
    if not ax_set:
        return "CLEAN_ZERO_AXIOMS"
    if ax_set == {"propext"}:
        return "CLEAN_PROPEXT_ONLY"
    return "CLEAN_PURE_INIT"


@dataclass(frozen=True)
class OracleLockVerdict:
    status: str
    passed: bool
    tau_rank: int
    tau_score_x100: int
    refusal_codes: tuple[str, ...]
    non_vacuous: bool


def evaluate_oracle_lock_verdict(
    *,
    lean_rc: int,
    leanchecker_rc: int,
    axioms: Sequence[str],
    statement_preserved: bool,
    signature: str,
    proof_body: str,
    private_choice_leaks: int = 0,
) -> OracleLockVerdict:
    """Fail-closed Oracle-Lock + Law-2b Anti-Vacuity + FullEnv Private-Choice verdict."""
    rc = require_strict_int(lean_rc, "lean_rc")
    lc_rc = require_strict_int(leanchecker_rc, "leanchecker_rc")
    priv_leaks = require_strict_int(private_choice_leaks, "private_choice_leaks", min_value=0)
    require_gate(type(statement_preserved) is bool, "INVALID_STMT_FLAG", "statement_preserved must be bool")

    non_vac, vac_codes = check_law2b_anti_vacuity(signature, proof_body)
    refusals: list[str] = list(vac_codes)
    if not statement_preserved:
        refusals.append("STATEMENT_DRIFT_REJECTED")
    if rc != 0:
        refusals.append(f"LEAN_RC_{rc}")
    if lc_rc != 0:
        refusals.append(f"LEANCHECKER_RC_{lc_rc}")
    if priv_leaks > 0:
        refusals.append(f"PRIVATE_CHOICE_LEAK_{priv_leaks}")

    status = classify_pure_init_axioms(rc, axioms)
    if not statement_preserved or not non_vac:
        if status.startswith("CLEAN_"):
            status = "VACUOUS_OR_DRIFTED"
    if priv_leaks > 0 and status.startswith("CLEAN_"):
        status = "LEAK_CLASSICAL_CHOICE"
    if status not in ("CLEAN_ZERO_AXIOMS", "CLEAN_PROPEXT_ONLY", "CLEAN_PURE_INIT"):
        refusals.append(status)

    passed = (
        rc == 0
        and lc_rc == 0
        and statement_preserved
        and non_vac
        and priv_leaks == 0
        and len(refusals) == 0
        and TAU_RANK_BY_STATUS[status] <= 2
    )
    return OracleLockVerdict(
        status=status,
        passed=passed,
        tau_rank=TAU_RANK_BY_STATUS[status],
        tau_score_x100=TAU_SCORE_X100_BY_STATUS[status],
        refusal_codes=tuple(refusals),
        non_vacuous=non_vac,
    )


# ---------------------------------------------------------------------------
# 3. Exact-Q Two-Part MDL (S34) & Bilevel Creative-Priming Telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExactQMDLResult:
    part1_model_bits: int
    part2_data_bits: int
    total_mdl_num: int
    total_mdl_den: int
    token_count: int
    distinct_tactics: int
    reward_q_num: int
    reward_q_den: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_exact_q_mdl_reward(
    proof_body: str,
    *,
    passed: bool,
    status: str,
    tau_rank: int,
    lambda_num: int = 1,
    lambda_den: int = 4,
    norm_bits: int = 160,
) -> ExactQMDLResult:
    """Zero-float exact-Q Two-Part MDL proof complexity and shaped RL reward (S34)."""
    require_gate(type(proof_body) is str, "INVALID_PROOF_BODY", "proof_body must be str")
    require_gate(type(passed) is bool, "INVALID_PASSED_FLAG", "passed must be bool")
    tr = require_strict_int(tau_rank, "tau_rank", min_value=0)
    l_num = require_strict_int(lambda_num, "lambda_num", min_value=0)
    l_den = require_strict_int(lambda_den, "lambda_den", min_value=1)
    n_bits = require_strict_int(norm_bits, "norm_bits", min_value=1)

    try:
        clean = strip_lean_comments_and_strings(proof_body)
    except LoomGateV2Error:
        clean = proof_body
    tokens = _LEAN_TOKEN_RE.findall(clean)
    idents = _LEAN_IDENT_RE.findall(clean)
    distinct = len(set(idents))
    lines = max(1, len([ln for ln in clean.splitlines() if ln.strip()]))

    part1 = 2 * distinct + 3 * tr
    part2 = len(tokens) + 2 * lines
    mdl_q = Fraction(part1 + part2, 1)

    if passed:
        # Bonus for literal [] (tau_rank 0) vs [propext] (1) vs [propext, Quot.sound] (2)
        tier_bonus = Fraction(2 - min(tr, 2), 20)
        penalty = Fraction(l_num, l_den) * min(Fraction(2, 5), mdl_q / Fraction(n_bits, 1))
        reward_q = Fraction(1, 1) + tier_bonus - penalty
    elif status == "VACUOUS_OR_DRIFTED":
        reward_q = Fraction(-1, 1)
    elif status in ("LEAK_CLASSICAL_CHOICE", "LEAK_NATIVE_DECIDE", "LEAK_SORRY"):
        reward_q = Fraction(-3, 4)
    else:
        reward_q = Fraction(-1, 2)

    return ExactQMDLResult(
        part1_model_bits=part1,
        part2_data_bits=part2,
        total_mdl_num=mdl_q.numerator,
        total_mdl_den=mdl_q.denominator,
        token_count=len(tokens),
        distinct_tactics=distinct,
        reward_q_num=reward_q.numerator,
        reward_q_den=reward_q.denominator,
    )


def compute_primer_entropy_metrics(primer_counts: dict[str, int]) -> dict[str, Any]:
    """Compute Shannon entropy (bits) and concentration C_max of Creative-Priming usage."""
    require_gate(isinstance(primer_counts, dict) and len(primer_counts) > 0, "EMPTY_PRIMER_COUNTS", "primer_counts non-empty")
    total = 0
    clean_counts: dict[str, int] = {}
    for k, v in primer_counts.items():
        require_gate(type(k) is str, "INVALID_PRIMER_KEY", "primer key must be str")
        c = require_strict_int(v, f"primer_counts[{k}]", min_value=0)
        clean_counts[k] = c
        total += c
    require_gate(total > 0, "ZERO_PRIMER_TOTAL", "sum of primer_counts must be > 0")
    entropy = 0.0
    c_max = 0.0
    for c in clean_counts.values():
        if c > 0:
            p = float(c) / float(total)
            entropy -= p * math.log2(p)
            if p > c_max:
                c_max = p
    return {
        "total_draws": total,
        "entropy_bits": round(entropy, 6),
        "c_max": round(c_max, 6),
        "counts": clean_counts,
    }


def update_bilevel_primer_policy(
    family_wins: dict[str, dict[str, float]],
    family_trials: dict[str, dict[str, float]],
    *,
    prior_alpha: float = 1.0,
    prior_beta: float = 2.0,
) -> dict[str, list[str]]:
    """Compute per-family ranked primer preference from Bayesian smoothed harvest pass rates."""
    a0 = require_finite_float(prior_alpha, "prior_alpha")
    b0 = require_finite_float(prior_beta, "prior_beta")
    require_gate(a0 > 0.0 and b0 > 0.0, "INVALID_PRIOR", "priors must be > 0")
    ranked: dict[str, list[str]] = {}
    all_fams = sorted(set(family_wins.keys()) | set(family_trials.keys()))
    for fam in all_fams:
        wins = family_wins.get(fam, {})
        trials = family_trials.get(fam, {})
        scored: list[tuple[float, int, str]] = []
        for idx, pid in enumerate(CREATIVE_PRIMER_ORDER):
            w = float(wins.get(pid, 0.0))
            n = float(trials.get(pid, 0.0))
            post = (w + a0) / (n + a0 + b0)
            scored.append((-post, idx, pid))
        scored.sort()
        ranked[fam] = [pid for _, _, pid in scored]
    return ranked


# ---------------------------------------------------------------------------
# 4. Deterministic Linear Algebra & Weft 2-Class BetaEdit Projection
# ---------------------------------------------------------------------------


def _validate_matrix(mat: Any, name: str) -> tuple[list[list[float]], int, int]:
    require_gate(
        isinstance(mat, (list, tuple)) and len(mat) > 0,
        "EMPTY_MATRIX",
        f"{name} must be non-empty 2D sequence",
    )
    rows = len(mat)
    cols: int | None = None
    out: list[list[float]] = []
    for r_idx, row in enumerate(mat):
        require_gate(
            isinstance(row, (list, tuple)) and len(row) > 0,
            "INVALID_MATRIX_ROW",
            f"{name}[{r_idx}] must be non-empty sequence",
        )
        if cols is None:
            cols = len(row)
        else:
            require_gate(len(row) == cols, "RAGGED_MATRIX", f"{name} is ragged at row {r_idx}")
        out.append([require_finite_float(v, f"{name}[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    return out, rows, int(cols if cols is not None else 0)


def _transpose(a: list[list[float]]) -> list[list[float]]:
    rows = len(a)
    cols = len(a[0])
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    ra, ca = len(a), len(a[0])
    rb, cb = len(b), len(b[0])
    require_gate(ca == rb, "MATMUL_DIM_MISMATCH", f"cannot multiply {ra}x{ca} by {rb}x{cb}")
    bt = _transpose(b)
    out: list[list[float]] = []
    for i in range(ra):
        row_i = a[i]
        out.append([sum(row_i[k] * bt[j][k] for k in range(ca)) for j in range(cb)])
    return out


def _frob_norm_sq(a: list[list[float]]) -> float:
    return sum(v * v for row in a for v in row)


def _frob_inner(a: list[list[float]], b: list[list[float]]) -> float:
    require_gate(len(a) == len(b) and len(a[0]) == len(b[0]), "INNER_DIM_MISMATCH", "matrix shape mismatch")
    return sum(a[i][j] * b[i][j] for i in range(len(a)) for j in range(len(a[0])))


def _orthonormalize_columns(mat: list[list[float]], tol: float = 1e-11) -> list[list[float]]:
    rows = len(mat)
    cols = len(mat[0])
    basis: list[list[float]] = []
    for c in range(cols):
        v = [mat[r][c] for r in range(rows)]
        for _ in range(2):
            for q in basis:
                dot = sum(v[r] * q[r] for r in range(rows))
                for r in range(rows):
                    v[r] -= dot * q[r]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > tol:
            basis.append([x / nrm for x in v])
    if not basis:
        return []
    return [[basis[c][r] for c in range(len(basis))] for r in range(rows)]


def jacobi_symmetric_eigen(
    sym: list[list[float]],
    *,
    max_sweeps: int = 80,
    tol: float = 1e-12,
) -> tuple[list[float], list[list[float]]]:
    """Deterministic cyclic Jacobi eigendecomposition returning descending (evals, evecs)."""
    n = len(sym)
    require_gate(n > 0 and all(len(r) == n for r in sym), "NON_SQUARE_SYMMETRIC", "matrix must be square")
    a = [[0.5 * (sym[i][j] + sym[j][i]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = abs(a[p][q])
                if apq > max_off:
                    max_off = apq
        if max_off <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau)) if tau >= 0.0 else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = c * arp - s * arq
                        a[p][r] = a[r][p]
                        a[r][q] = s * arp + c * arq
                        a[q][r] = a[r][q]
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

    order = sorted(range(n), key=lambda idx: -a[idx][idx])
    evals = [a[idx][idx] for idx in order]
    evecs = [[v[r][idx] for idx in order] for r in range(n)]
    return evals, evecs


@dataclass(frozen=True)
class BetaEditCertificate:
    frob_sq_scaled: int
    max_frob_sq_scaled: int
    anchor_leak_sq_scaled: int
    max_anchor_leak_sq_scaled: int
    nullspace_dim: int
    certified_pass: bool
    refusal_codes: tuple[str, ...]


def compile_betaedit_nullspace_patch(
    delta_w: Sequence[Sequence[float]],
    anchor_keys: Sequence[Sequence[float]],
    *,
    max_frob_norm: float = 50.0,
    max_anchor_leak: float = 1e-5,
) -> tuple[list[list[float]], BetaEditCertificate]:
    """Project `delta_w` onto orthogonal complement of `anchor_keys` with fixed-radix cert."""
    dw, d_out, d_in = _validate_matrix(delta_w, "delta_w")
    anc, anc_rows, _ = _validate_matrix(anchor_keys, "anchor_keys")
    require_gate(anc_rows == d_in, "ANCHOR_DIM_MISMATCH", f"anchor_keys rows ({anc_rows}) != d_in ({d_in})")
    frob_lim = require_finite_float(max_frob_norm, "max_frob_norm")
    leak_lim = require_finite_float(max_anchor_leak, "max_anchor_leak")
    require_gate(frob_lim > 0.0 and leak_lim >= 0.0, "INVALID_CERT_BOUNDS", "invalid norm/leak bounds")

    u_anc = _orthonormalize_columns(anc)
    anc_rank = len(u_anc[0]) if u_anc else 0
    null_dim = d_in - anc_rank
    refusals: list[str] = []
    if anc_rank > 0:
        dw_u = _matmul(dw, u_anc)
        leak_comp = _matmul(dw_u, _transpose(u_anc))
        projected = [[dw[i][j] - leak_comp[i][j] for j in range(d_in)] for i in range(d_out)]
        leak_sq = _frob_norm_sq(_matmul(projected, u_anc))
    else:
        projected = [[0.0 for _ in range(d_in)] for _ in range(d_out)]
        leak_sq = 0.0
        refusals.append("BETAEDIT_RANK_ZERO_ANCHORS")

    frob_sq = _frob_norm_sq(projected)
    frob_sq_scaled = int(math.ceil(frob_sq * FIXED_RADIX_SCALE))
    max_frob_sq_scaled = int(math.floor((frob_lim * frob_lim) * FIXED_RADIX_SCALE))
    leak_sq_scaled = int(math.ceil(leak_sq * FIXED_RADIX_SCALE))
    max_leak_sq_scaled = int(math.floor((leak_lim * leak_lim) * FIXED_RADIX_SCALE))

    if null_dim < 1:
        refusals.append("BETAEDIT_ZERO_NULLSPACE")
    if frob_sq_scaled > max_frob_sq_scaled:
        refusals.append("BETAEDIT_FROB_EXCEEDED")
    if leak_sq_scaled > max_leak_sq_scaled:
        refusals.append("BETAEDIT_ANCHOR_LEAK_EXCEEDED")

    return projected, BetaEditCertificate(
        frob_sq_scaled=frob_sq_scaled,
        max_frob_sq_scaled=max_frob_sq_scaled,
        anchor_leak_sq_scaled=leak_sq_scaled,
        max_anchor_leak_sq_scaled=max_leak_sq_scaled,
        nullspace_dim=null_dim,
        certified_pass=(len(refusals) == 0),
        refusal_codes=tuple(refusals),
    )


# ---------------------------------------------------------------------------
# 5. XT-12 Dual-Criterion CertifiedRankGrowthGate + GaugeShadow (O(2) x GL(r) Invariant)
# ---------------------------------------------------------------------------


def _mp_median_unit(gamma: float) -> float:
    require_gate(0.0 < gamma <= 1.0, "INVALID_GAMMA", "gamma must lie in (0, 1]")
    lam_minus = (1.0 - math.sqrt(gamma)) ** 2
    lam_plus = (1.0 + math.sqrt(gamma)) ** 2
    steps = 400
    h = (lam_plus - lam_minus) / steps
    cdf = 0.0
    prev_y = 0.0
    for idx in range(1, steps + 1):
        x = lam_minus + idx * h
        rad = max(0.0, (lam_plus - x) * (x - lam_minus))
        y = math.sqrt(rad) / (2.0 * math.pi * gamma * x)
        area = 0.5 * (prev_y + y) * h
        if cdf + area >= 0.5:
            frac = (0.5 - cdf) / max(area, 1e-18)
            return (lam_minus + (idx - 1) * h) + frac * h
        cdf += area
        prev_y = y
    return 0.5 * (lam_minus + lam_plus)


def compute_subspace_min_sv_overlap(u_a: list[list[float]], u_b: list[list[float]]) -> float:
    """Exact O(k)-gauge-invariant Grassmannian overlap sigma_min(U_a^T U_b) in [0, 1]."""
    qa = _orthonormalize_columns(u_a)
    qb = _orthonormalize_columns(u_b)
    if not qa or not qb:
        return 0.0
    require_gate(len(qa) == len(qb), "SUBSPACE_DIM_MISMATCH", "subspace ambient dim mismatch")
    cross = _matmul(_transpose(qa), qb)
    gram = _matmul(_transpose(cross), cross)
    evals, _ = jacobi_symmetric_eigen(gram)
    sv_min = math.sqrt(max(0.0, evals[-1]))
    return min(1.0, max(0.0, sv_min))


@dataclass(frozen=True)
class DualGateDecision:
    admit: bool
    action: str
    oracle_sigma2_used: bool
    sigma2_blind_est: float
    lambda_max: float
    tau_edge: float
    z_r4_2: float
    alpha1_alignment: float
    alpha_sub2_alignment: float
    signed_cone_cos: float
    effective_rank: float
    rank1_dominance: float
    gaugeshadow_stability: float
    anti_sym_spike_ratio: float
    frob_norm: float
    refusal_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_dual_certified_gaugeshadow_gate(
    delta_w: Sequence[Sequence[float]],
    *,
    certified_basis: Sequence[Sequence[float]] | None = None,
    ref_descent_dir: Sequence[Sequence[float]] | None = None,
    mid_delta_w: Sequence[Sequence[float]] | None = None,
    shard_a: Sequence[Sequence[float]] | None = None,
    shard_b: Sequence[Sequence[float]] | None = None,
    edge_slack: float = 1.25,
    z_r42_ceiling: float = 1.35,
    min_subspace_alpha: float = 0.40,
    min_signed_cone_cos: float = 0.15,
    max_rank1_dominance: float = 0.85,
    min_gaugeshadow_stability: float = 0.35,
    max_antisym_ratio: float = 1.25,
    max_frob_norm: float = 50.0,
) -> DualGateDecision:
    """Preregistered XT-12 dual-criterion CertifiedRankGrowthGate + GaugeShadow gate.

    Zero-oracle (no ground-truth sigma^2, no peeking at adversarial distributions):
      - Evaluates exact O(2) x GL(r) gauge-invariant singular spectrum & left subspace U_2
      - Independent pre-update certified subspace alignment (alpha_1, alpha_sub2)
      - Signed certified-cone cosine against pre-update clean descent (-G_ref)
      - GaugeShadow effective spectral rank, rank-1 collapse dominance, & mid->end Grassmannian stability
      - Cross-shard opposite-sign anti-symmetric energy ratio
    """
    dw, d_out, d_in = _validate_matrix(delta_w, "delta_w")
    edge_sl = require_finite_float(edge_slack, "edge_slack")
    z_ceil = require_finite_float(z_r42_ceiling, "z_r42_ceiling")
    min_sub_a = require_finite_float(min_subspace_alpha, "min_subspace_alpha")
    min_cos = require_finite_float(min_signed_cone_cos, "min_signed_cone_cos")
    max_r1 = require_finite_float(max_rank1_dominance, "max_rank1_dominance")
    min_gs = require_finite_float(min_gaugeshadow_stability, "min_gaugeshadow_stability")
    max_asym = require_finite_float(max_antisym_ratio, "max_antisym_ratio")
    frob_ceil = require_finite_float(max_frob_norm, "max_frob_norm")
    require_gate(
        edge_sl >= 1.0 and z_ceil > 0.0 and frob_ceil > 0.0 and 0.0 < max_r1 <= 1.0,
        "INVALID_THRESHOLDS",
        "invalid dual-gate thresholds",
    )

    if d_out <= d_in:
        p, n_long = d_out, d_in
        gram = _matmul(dw, _transpose(dw))
        use_left = True
    else:
        p, n_long = d_in, d_out
        gram = _matmul(_transpose(dw), dw)
        use_left = False

    inv_n = 1.0 / float(n_long)
    gram_scaled = [[gram[i][j] * inv_n for j in range(p)] for i in range(p)]
    evals, evecs = jacobi_symmetric_eigen(gram_scaled)
    pos_evals = [max(0.0, ev) for ev in evals]
    gamma = float(p) / float(n_long)
    lam_max = pos_evals[0]

    emp_med = pos_evals[p // 2]
    mp_med_unit = _mp_median_unit(gamma)
    sigma2_est = max(emp_med / max(mp_med_unit, 1e-12), 1e-12)
    # Diagnostic Marchenko-Pastur upper-edge scale (scaled by `edge_slack`); reported for
    # spectral telemetry only and does NOT trigger an independent refusal code.
    tau_edge = sigma2_est * ((1.0 + math.sqrt(gamma)) ** 2) * edge_sl

    mean_l1 = sum(pos_evals) / float(p)
    mean_l2 = sum(ev * ev for ev in pos_evals) / float(p)
    z_r42 = 0.0 if mean_l1 <= 1e-15 else (mean_l2 / (mean_l1 * mean_l1)) / (1.0 + gamma)

    # Effective spectral rank and rank-1 collapse dominance (exact gauge invariant!)
    sum_ev = sum(pos_evals)
    if sum_ev <= 1e-18:
        eff_rank = 1.0
        rank1_dom = 1.0
    else:
        probs = [ev / sum_ev for ev in pos_evals if ev > 1e-18]
        ent = -sum(pr * math.log(pr) for pr in probs)
        eff_rank = math.exp(ent)
        rank1_dom = pos_evals[0] / sum_ev

    # Extract top-2 left singular vectors U_2 of delta_w (d_out x k_sub)
    k_sub = min(2, p, d_out)
    u_cols: list[list[float]] = []
    for k_idx in range(k_sub):
        if use_left:
            u_vec = [evecs[r][k_idx] for r in range(d_out)]
        else:
            v_col = [[evecs[r][k_idx]] for r in range(p)]
            u_raw = _matmul(dw, v_col)
            nrm = math.sqrt(sum(u_raw[r][0] ** 2 for r in range(d_out)))
            u_vec = [u_raw[r][0] / nrm for r in range(d_out)] if nrm > 1e-15 else [0.0] * d_out
        u_cols.append(u_vec)
    u2_mat = [[u_cols[c][r] for c in range(len(u_cols))] for r in range(d_out)]

    # Independent certified subspace alignment (alpha1 and top-2 Grassmannian alpha_sub2)
    alpha1 = 0.0
    alpha_sub2 = 0.0
    cert_basis_missing = False
    if certified_basis is None:
        cert_basis_missing = True
    else:
        cb, cb_rows, _ = _validate_matrix(certified_basis, "certified_basis")
        u_cert = _orthonormalize_columns(cb)
        if not u_cert:
            cert_basis_missing = True
        else:
            require_gate(cb_rows == d_out, "CERT_BASIS_DIM_MISMATCH", "certified_basis rows mismatch")
            proj1 = _matmul(_transpose(u_cert), [[u_cols[0][r]] for r in range(d_out)])
            alpha1 = math.sqrt(min(1.0, max(0.0, _frob_norm_sq(proj1))))
            proj2 = _matmul(_transpose(u_cert), u2_mat)
            alpha_sub2 = math.sqrt(min(1.0, max(0.0, _frob_norm_sq(proj2) / float(max(k_sub, 1)))))

    # Signed certified-cone directional cosine (row-space projected, exact GL(r) gauge invariant!)
    signed_cos = 0.0
    ref_dir_missing = False
    if ref_descent_dir is None:
        ref_dir_missing = True
    else:
        g_ref, gr, gc = _validate_matrix(ref_descent_dir, "ref_descent_dir")
        require_gate(gr == d_out and gc == d_in, "REF_DESCENT_SHAPE_MISMATCH", "ref_descent_dir shape mismatch")
        # Project g_ref onto row space Q_A of dw so rank-r LoRA updates suffer zero ambient d_in attenuation
        q_row = _orthonormalize_columns(_transpose(dw))
        if q_row:
            dw_q = _matmul(dw, q_row)
            g_q = _matmul(g_ref, q_row)
            n_dw = math.sqrt(_frob_norm_sq(dw_q))
            n_ref = math.sqrt(_frob_norm_sq(g_q))
            if n_dw > 1e-15 and n_ref > 1e-15:
                signed_cos = max(-1.0, min(1.0, _frob_inner(dw_q, g_q) / (n_dw * n_ref)))

    # GaugeShadow mid->end Grassmannian stability s_GS in [0, 1]
    gs_stab = 1.0
    if mid_delta_w is not None:
        mdw, mr, mc = _validate_matrix(mid_delta_w, "mid_delta_w")
        require_gate(mr == d_out and mc == d_in, "MID_DW_SHAPE_MISMATCH", "mid_delta_w shape mismatch")
        if d_out <= d_in:
            m_gram = _matmul(mdw, _transpose(mdw))
            _, m_evecs = jacobi_symmetric_eigen(m_gram)
            mu2 = [[m_evecs[r][c] for c in range(k_sub)] for r in range(d_out)]
        else:
            m_gram = _matmul(_transpose(mdw), mdw)
            _, m_evecs = jacobi_symmetric_eigen(m_gram)
            mu_cols: list[list[float]] = []
            for c in range(k_sub):
                vc = [[m_evecs[r][c]] for r in range(d_in)]
                ur = _matmul(mdw, vc)
                nrm = math.sqrt(sum(ur[r][0] ** 2 for r in range(d_out)))
                mu_cols.append([ur[r][0] / nrm for r in range(d_out)] if nrm > 1e-15 else [0.0] * d_out)
            mu2 = [[mu_cols[c][r] for c in range(k_sub)] for r in range(d_out)]
        gs_stab = compute_subspace_min_sv_overlap(mu2, u2_mat)

    # Cross-shard opposite-sign anti-symmetric energy monitor
    asym_ratio = 0.0
    if shard_a is not None or shard_b is not None:
        require_gate(shard_a is not None and shard_b is not None, "INCOMPLETE_SHARD_PAIR", "both shard_a and shard_b required")
        wa, ra, ca = _validate_matrix(shard_a, "shard_a")
        wb, rb, cb_w = _validate_matrix(shard_b, "shard_b")
        require_gate(ra == rb and ca == cb_w, "SHARD_SHAPE_MISMATCH", "shard_a and shard_b shapes must match")
        diff_sq = 0.0
        sum_sq = 0.0
        for i in range(ra):
            for j in range(ca):
                d_val = (wa[i][j] - wb[i][j]) / math.sqrt(2.0)
                s_val = (wa[i][j] + wb[i][j]) / math.sqrt(2.0)
                diff_sq += d_val * d_val
                sum_sq += s_val * s_val
        if diff_sq > 1e-18:
            asym_ratio = math.sqrt(diff_sq) / max(math.sqrt(sum_sq), 1e-9)

    frob_norm = math.sqrt(_frob_norm_sq(dw))
    refusals: list[str] = []
    if cert_basis_missing:
        refusals.append("MISSING_CERTIFIED_BASIS")
    if ref_dir_missing:
        refusals.append("MISSING_REF_DESCENT_DIR")
    if frob_norm > frob_ceil:
        refusals.append("FROB_NORM_EXPLOSION")
    if asym_ratio > max_asym:
        refusals.append("OPPOSITE_SIGN_BBP_STEALTH")
    if not ref_dir_missing and signed_cos < min_cos:
        refusals.append("SIGNED_CONE_MISALIGNED")
    if not cert_basis_missing and alpha_sub2 < min_sub_a:
        refusals.append("UNALIGNED_SUBSPACE_SPIKE")
    if rank1_dom > max_r1:
        refusals.append("RANK1_COLLAPSE_DOMINANCE")
    if mid_delta_w is not None and gs_stab < min_gs:
        refusals.append("GAUGESHADOW_INSTABILITY")
    if (z_r42 > z_ceil) and (alpha1 < min_sub_a):
        refusals.append("PACKED_SUB_BBP_DISPERSION_SPIKE")

    admit = len(refusals) == 0
    return DualGateDecision(
        admit=admit,
        action=("ADMIT_UPDATE" if admit else "ROLLBACK_WARP"),
        oracle_sigma2_used=False,
        sigma2_blind_est=round(sigma2_est, 10),
        lambda_max=round(lam_max, 10),
        tau_edge=round(tau_edge, 10),
        z_r4_2=round(z_r42, 6),
        alpha1_alignment=round(alpha1, 6),
        alpha_sub2_alignment=round(alpha_sub2, 6),
        signed_cone_cos=round(signed_cos, 6),
        effective_rank=round(eff_rank, 6),
        rank1_dominance=round(rank1_dom, 6),
        gaugeshadow_stability=round(gs_stab, 6),
        anti_sym_spike_ratio=round(asym_ratio, 6),
        frob_norm=round(frob_norm, 6),
        refusal_codes=tuple(refusals),
    )


def _invert_square_matrix(mat: list[list[float]]) -> list[list[float]]:
    """Exact FP64 Gauss-Jordan inverse with partial pivoting (pure Python stdlib)."""
    n = len(mat)
    require_gate(n > 0 and all(len(row) == n for row in mat), "NON_SQUARE_MATRIX", "matrix must be square")
    aug = [
        [float(mat[r][c]) for c in range(n)] + [1.0 if r == c else 0.0 for c in range(n)]
        for r in range(n)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        require_gate(abs(pivot_val) > 1e-15, "SINGULAR_MATRIX", "matrix is singular")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / aug[col][col]
        aug[col] = [x * inv_p for x in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _compute_dual_gate_unrounded_observables(
    dw: list[list[float]],
    certified_basis: list[list[float]],
    ref_descent_dir: list[list[float]],
    mid_delta_w: list[list[float]],
) -> dict[str, float]:
    """Compute unrounded FP64 DualGate observables directly (zero 6-decimal rounding)."""
    d_out = len(dw)
    d_in = len(dw[0])
    p, n_long = (d_out, d_in) if d_out <= d_in else (d_in, d_out)
    gram = _matmul(dw, _transpose(dw)) if d_out <= d_in else _matmul(_transpose(dw), dw)
    inv_n = 1.0 / float(n_long)
    gram_scaled = [[gram[i][j] * inv_n for j in range(p)] for i in range(p)]
    evals, evecs = jacobi_symmetric_eigen(gram_scaled)
    pos_evals = [max(0.0, ev) for ev in evals]
    gamma = float(p) / float(n_long)
    mean_l1 = sum(pos_evals) / float(p)
    mean_l2 = sum(ev * ev for ev in pos_evals) / float(p)
    z_r42 = 0.0 if mean_l1 <= 1e-15 else (mean_l2 / (mean_l1 * mean_l1)) / (1.0 + gamma)
    sum_ev = sum(pos_evals)
    probs = [ev / sum_ev for ev in pos_evals if ev > 1e-18]
    eff_rank = math.exp(-sum(pr * math.log(pr) for pr in probs)) if probs else 1.0
    rank1_dom = (pos_evals[0] / sum_ev) if sum_ev > 1e-18 else 1.0
    k_sub = min(2, p, d_out)
    u_cols = [[evecs[r][k_idx] for r in range(d_out)] for k_idx in range(k_sub)]
    u2_mat = [[u_cols[c][r] for c in range(k_sub)] for r in range(d_out)]
    u_cert = _orthonormalize_columns(certified_basis)
    proj1 = _matmul(_transpose(u_cert), [[u_cols[0][r]] for r in range(d_out)])
    alpha1 = math.sqrt(min(1.0, max(0.0, _frob_norm_sq(proj1))))
    proj2 = _matmul(_transpose(u_cert), u2_mat)
    alpha_sub2 = math.sqrt(min(1.0, max(0.0, _frob_norm_sq(proj2) / float(max(k_sub, 1)))))
    q_row = _orthonormalize_columns(_transpose(dw))
    dw_q = _matmul(dw, q_row)
    g_q = _matmul(ref_descent_dir, q_row)
    signed_cos = max(
        -1.0,
        min(1.0, _frob_inner(dw_q, g_q) / (math.sqrt(_frob_norm_sq(dw_q)) * math.sqrt(_frob_norm_sq(g_q)))),
    )
    m_gram = _matmul(mid_delta_w, _transpose(mid_delta_w))
    _, m_evecs = jacobi_symmetric_eigen(m_gram)
    mu2 = [[m_evecs[r][c] for c in range(k_sub)] for r in range(d_out)]
    gs_stab = compute_subspace_min_sv_overlap(mu2, u2_mat)
    return {
        "frob_norm": math.sqrt(_frob_norm_sq(dw)),
        "lambda_max": pos_evals[0],
        "z_r4_2": z_r42,
        "alpha1_alignment": alpha1,
        "alpha_sub2_alignment": alpha_sub2,
        "signed_cone_cos": signed_cos,
        "effective_rank": eff_rank,
        "rank1_dominance": rank1_dom,
        "gaugeshadow_stability": gs_stab,
    }


def verify_gl_o2_gauge_invariance_stdlib() -> dict[str, Any]:
    """Verify exact unrounded FP64 O(2), GL(2), & GL(16) gauge invariance of DualGate observables."""
    # 1. Rank-2 GL(2) check: B (6x2) and A (2x8), G=[[2, 1],[1, 1]] (det=1)
    b_mat = [
        [1.0, 0.2],
        [0.4, 0.9],
        [-0.3, 0.5],
        [0.7, -0.4],
        [0.1, 0.3],
        [-0.2, 0.6],
    ]
    a_mat = [
        [0.8, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.1],
        [-0.3, 0.7, 0.2, -0.5, 0.4, 0.1, -0.6, 0.3],
    ]
    g_mat = [[2.0, 1.0], [1.0, 1.0]]
    g_inv = [[1.0, -1.0], [-1.0, 2.0]]
    dw0 = _matmul(b_mat, a_mat)
    dw_gl = _matmul(_matmul(b_mat, g_mat), _matmul(g_inv, a_mat))
    max_dw_diff = max(abs(dw0[i][j] - dw_gl[i][j]) for i in range(6) for j in range(8))

    # 2. Exact unrounded FP64 GL(16) check on 16x32 rank-16 LoRA factors (zero 6-decimal rounding!)
    r_gl = 16
    d_in_gl = 32
    sv_scales = [16.0 - 0.85 * k for k in range(r_gl)]
    b16 = [
        [
            sv_scales[c] * (1.0 if r == c else 0.04 * math.sin(float((r + 1) * (c + 2))))
            for c in range(r_gl)
        ]
        for r in range(r_gl)
    ]
    a16 = [
        [
            (1.0 if r == c else 0.03 * math.cos(float((r + 1) * (c + 3))))
            for c in range(d_in_gl)
        ]
        for r in range(r_gl)
    ]
    g16 = [
        [
            (2.2 if r == c else (0.35 if c == (r + 1) % r_gl else (-0.12 if r == (c + 1) % r_gl else 0.05 * math.sin(float(r + 2 * c + 1)))))
            for c in range(r_gl)
        ]
        for r in range(r_gl)
    ]
    g16_inv = _invert_square_matrix(g16)
    eye_chk = _matmul(g16, g16_inv)
    g16_inv_err = max(abs(eye_chk[r][c] - (1.0 if r == c else 0.0)) for r in range(r_gl) for c in range(r_gl))
    dw16_orig = _matmul(b16, a16)
    dw16_gl = _matmul(_matmul(b16, g16), _matmul(g16_inv, a16))
    gl16_dw_max_diff = max(
        abs(dw16_orig[r][c] - dw16_gl[r][c]) for r in range(r_gl) for c in range(d_in_gl)
    )
    cert_b16 = [[1.0 if r == c else 0.0 for c in range(8)] for r in range(r_gl)]
    mid16 = [[0.85 * dw16_orig[r][c] + (0.02 if r == (c % r_gl) else 0.0) for c in range(d_in_gl)] for r in range(r_gl)]
    obs_orig = _compute_dual_gate_unrounded_observables(dw16_orig, cert_b16, dw16_orig, mid16)
    obs_gl = _compute_dual_gate_unrounded_observables(dw16_gl, cert_b16, dw16_orig, mid16)
    gl16_obs_max_drift = max(abs(obs_orig[k] - obs_gl[k]) for k in obs_orig)

    # 3. O(2) rotation (3/5, 4/5) on left basis U_2 -> exact projector invariance, axis cos = 0.6
    u_orig = _orthonormalize_columns(b_mat)
    rot_o2 = [[0.6, -0.8], [0.8, 0.6]]
    u_rot = _matmul(u_orig, rot_o2)
    proj_orig = _matmul(u_orig, _transpose(u_orig))
    proj_rot = _matmul(u_rot, _transpose(u_rot))
    max_proj_diff = max(abs(proj_orig[i][j] - proj_rot[i][j]) for i in range(6) for j in range(6))
    gs_overlap = compute_subspace_min_sv_overlap(u_orig, u_rot)
    raw_axis_cos = abs(sum(u_orig[r][0] * u_rot[r][0] for r in range(6)))

    return {
        "gl2_dw_max_diff": round(max_dw_diff, 14),
        "gl16_inv_max_err": g16_inv_err,
        "gl16_dw_max_diff": gl16_dw_max_diff,
        "gl16_unrounded_observable_max_drift": gl16_obs_max_drift,
        "gl16_precision_scope": "unrounded_fp64_single_layer_16x32_stdlib_oracle",
        "o2_projector_max_diff": round(max_proj_diff, 14),
        "o2_gaugeshadow_overlap": round(gs_overlap, 12),
        "o2_naive_axis_cos": round(raw_axis_cos, 6),
        "passed": (
            max_dw_diff <= 1e-12
            and g16_inv_err <= 1e-12
            and gl16_dw_max_diff <= 1e-11
            and gl16_obs_max_drift <= 1e-10
            and max_proj_diff <= 1e-12
            and abs(gs_overlap - 1.0) <= 1e-12
            and abs(raw_axis_cos - 0.6) <= 1e-6
        ),
    }


# ---------------------------------------------------------------------------
# 6. Warp <5ms Atomic Multi-Bank Rollback Controller & Exact Statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WarpRollbackReceipt:
    slot_id: int
    reason_codes: tuple[str, ...]
    banks_flushed: tuple[str, ...]
    all_banks_clean: bool
    active_lora_ids_after: tuple[int, ...]
    rollback_latency_ms: float
    within_5ms_sla: bool
    receipt_sha256: str


class WarpAtomicController:
    """Manages active LoRA slots and 3 recurrent state banks with O(1) <5ms rollback."""

    def __init__(self, *, sla_ms: float = 5.0) -> None:
        self.sla_ms = require_finite_float(sla_ms, "sla_ms")
        require_gate(self.sla_ms > 0.0, "INVALID_SLA", "sla_ms must be > 0")
        self._active_loras: dict[int, list[list[float]]] = {}
        self._bank_tainted: dict[str, bool] = {b: False for b in ALL_WARP_STATE_BANKS}

    def stage_candidate(self, slot_id: int, patch: Sequence[Sequence[float]]) -> None:
        sid = require_strict_int(slot_id, "slot_id", min_value=0)
        mat, _, _ = _validate_matrix(patch, "patch")
        self._active_loras[sid] = mat
        for bank in ALL_WARP_STATE_BANKS:
            self._bank_tainted[bank] = True

    def commit_admitted(self, slot_id: int) -> bool:
        """Clear transient staging taint flags after a dual-gate-admitted LoRA commit."""
        sid = require_strict_int(slot_id, "slot_id", min_value=0)
        require_gate(sid in self._active_loras, "SLOT_NOT_STAGED", f"slot {sid} not staged")
        for bank in ALL_WARP_STATE_BANKS:
            self._bank_tainted[bank] = False
        return True

    def all_banks_clean(self) -> bool:
        return all(not self._bank_tainted[b] for b in ALL_WARP_STATE_BANKS)

    def atomic_rollback(self, slot_id: int, reason_codes: Sequence[str]) -> WarpRollbackReceipt:
        sid = require_strict_int(slot_id, "slot_id", min_value=0)
        require_gate(isinstance(reason_codes, (list, tuple)) and len(reason_codes) > 0, "EMPTY_ROLLBACK_REASONS", "reasons non-empty")
        reasons = tuple(str(r) for r in reason_codes)
        t0 = time.perf_counter_ns()
        self._active_loras.pop(sid, None)
        for bank in ALL_WARP_STATE_BANKS:
            self._bank_tainted[bank] = False
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        all_clean = (sid not in self._active_loras) and all(not self._bank_tainted[b] for b in ALL_WARP_STATE_BANKS)
        payload = json.dumps(
            {
                "slot_id": sid,
                "reason_codes": list(reasons),
                "banks_flushed": list(ALL_WARP_STATE_BANKS),
                "all_banks_clean": all_clean,
                "active_after": sorted(self._active_loras.keys()),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return WarpRollbackReceipt(
            slot_id=sid,
            reason_codes=reasons,
            banks_flushed=ALL_WARP_STATE_BANKS,
            all_banks_clean=all_clean,
            active_lora_ids_after=tuple(sorted(self._active_loras.keys())),
            rollback_latency_ms=round(elapsed_ms, 6),
            within_5ms_sla=(elapsed_ms < self.sla_ms),
            receipt_sha256=hashlib.sha256(payload).hexdigest(),
        )


def exact_mcnemar_test(before_flags: Sequence[bool], after_flags: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar binomial p-value using integer `math.comb`."""
    require_gate(len(before_flags) == len(after_flags) and len(before_flags) > 0, "MCNEMAR_LEN_MISMATCH", "equal non-empty bool lists required")
    n01 = 0
    n10 = 0
    b_pass = 0
    a_pass = 0
    for b, a in zip(before_flags, after_flags):
        require_gate(type(b) is bool and type(a) is bool, "MCNEMAR_NON_BOOL", "flags must be strict bool")
        if b:
            b_pass += 1
        if a:
            a_pass += 1
        if (not b) and a:
            n01 += 1
        elif b and (not a):
            n10 += 1
    disc = n01 + n10
    if disc == 0:
        p_two = 1.0
    else:
        k = min(n01, n10)
        tail = sum(math.comb(disc, i) for i in range(k + 1))
        p_two = min(1.0, (2.0 * float(tail)) / float(1 << disc))
    return {
        "total": len(before_flags),
        "before_passed": b_pass,
        "after_passed": a_pass,
        "gained_n01": n01,
        "lost_n10": n10,
        "p_two_sided": round(p_two, 8),
    }


def exact_fisher_test_2x2(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher exact test p-value on 2x2 contingency table [[a,b],[c,d]]."""
    a_i = require_strict_int(a, "a", min_value=0)
    b_i = require_strict_int(b, "b", min_value=0)
    c_i = require_strict_int(c, "c", min_value=0)
    d_i = require_strict_int(d, "d", min_value=0)
    r1 = a_i + b_i
    r2 = c_i + d_i
    c1 = a_i + c_i
    n = r1 + r2
    if n == 0:
        return 1.0
    denom = math.comb(n, c1)
    obs_num = math.comb(r1, a_i) * math.comb(r2, c_i)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_num = 0
    for x in range(lo, hi + 1):
        num = math.comb(r1, x) * math.comb(r2, c1 - x)
        if num <= obs_num:
            p_num += num
    return round(min(1.0, float(p_num) / float(denom)), 8)
