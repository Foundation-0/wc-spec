#!/usr/bin/env python3
"""Stdlib-only 3x -I independent verifier for Dec-04 Inverse Psychophysics & QuasimetricHolonomy.

Independently verifies:
  1. Nested-comment, raw-string (`r"..."`/`r#"..."#`), char-literal (`'a'`, `'\\''`),
     and interpolation-aware (`s!"{...}"`/`ident!"{...}"`) Lean 4 static audit of
     `lean/QuasimetricHolonomy.lean` and `lean/VerifyAxioms.lean`:
       - Zero `import` in `QuasimetricHolonomy.lean`, single `import QuasimetricHolonomy`
         in `VerifyAxioms.lean`,
       - Bans `Classical.choice`, `Grind.BVDecide`, `partial`, `opaque`, `unsafe`, `axiom`,
         `sorry`, `admit`, `native_decide`, `funext`, `grind`, `elab`, `syntax`, `macro`,
         `set_option`, `run_cmd`, `addDecl`, `attribute`, `instance`, `export`, `protected`,
         `variable`, `include`, `open`, `@[...]`, semicolon-chained decls, and guillemets,
       - Exact 25 public theorem names (18 domain + 7 `listSum_*`) AND exact non-True
         statement-signature pinning against `EXPECTED_THEOREM_SIGNATURES`,
       - Exact 1:1 `#print axioms` parity between `QuasimetricHolonomy.lean` and
         `VerifyAxioms.lean`,
       - Declarative `lean/lakefile.toml`, `lean/lean-toolchain` (`v4.36.0`), and
         `lean/lake-manifest.json` (`packages == []`).
  2. Live Lean 4.36.0 kernel replay (`--live-lean`) in an isolated temporary directory
     (leaving zero `.lake/` artifacts in the repository):
       - `lake build`, `leanchecker --fresh QuasimetricHolonomy`, `leanchecker --fresh VerifyAxioms`,
       - Live `#print axioms` output across all 25 theorems asserting zero `Classical.choice`,
         zero `sorryAx`, and exact axiom profile (`1 []` + `1 [propext]` + `23 [propext, Quot.sound]`).
  3. Deep quantitative invariants across all 6 modules in `psychophysics_residual_results.json`
     (strict JSON duplicate-key, `NaN`/`Infinity`, and `-0.0` rejection + recomputed
     Wilson-Hilferty `z_chi2`, LRT `2*dLogL`, Snitz `(1,1)/(1,20)/(30,30)` buckets,
     and Module-5 decoupled benchmark win counts/means).
  4. `SHA256SUMS` verification for every listed file on disk (via `O_NOFOLLOW`).
  5. Repository hygiene scan across all `.py`, `.md`, and `.json` files (AST compile,
     zero bare asserts, zero host/scratch/tmp paths, zero CRLF, zero `NaN`/`-0.0`).
  6. Built-in R5 adversarial self-tests (`--self-test`, additive with verification and
     `--live-lean`; `--self-test-only` for fast standalone self-test).

Stdlib-only, zero bare asserts, zero GPU touch, LF-only, 3x -I bit-exact parity.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import tomllib
from typing import Any, Sequence


SCHEMA_VERSION = "wc_spec.dec04_inverse_psychophysics_verify.v2"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
EXPECTED_LEAN_VERSION_TOKEN = "version 4.36.0,"
MAX_FILE_BYTES = 8 * 1024 * 1024
HERE = Path(__file__).resolve().parent

ALLOWED_LAKEFILE_KEYS: frozenset[str] = frozenset({"name", "version", "defaultTargets", "lean_lib"})
ALLOWED_LEAN_LIB_KEYS: frozenset[str] = frozenset({"name"})

PINNED_DATASET_SHA256: dict[str, str] = {
    "keller_molecules.csv": "5f862b6ea62dd3ee0a15138605ea2567d06a527263284348a5982844f9bec81f",
    "keller_stimuli.csv": "49c1a6bfb8c1665a31e13f515add95a95291f29416be1bb0b54d3317efb6665b",
    "keller_behavior.csv": "ab31c17c475c8b471706822f89aaf9e148bebe5f50f33ff03ebc42b32ac94df8",
    "snitz_behavior.csv": "24b2006a0541c6b7ddd77e503136785dbdcfdfd7ac13b3d427871292e3dc5904",
    "snitz_physics.csv": "cb4166e410639d8494e8db72809dcc2b081b54abae5a720582731372aeb8d3af",
    "smacof_morse2.rda": "4c19c884caac229dae621d0a345e15750b1ad1aa7e2ee8337f77285e315ee06b",
    "fechner_wish.rda": "b87adb109b2dc0ead5cf5c108e75f797be0d38daa88fb22a41bad87e066e6926",
    "lanl_gray_complete.csv": "397d4cf297c818809eb075d1d236d6feb0fb4e796ab47a31a029e30016d969b9",
}

EXPECTED_THEOREMS: tuple[str, ...] = (
    "InversePsychophysics.skewPart_antisym",
    "InversePsychophysics.skewPart_diag",
    "InversePsychophysics.symPart_comm",
    "InversePsychophysics.decompose_twice",
    "InversePsychophysics.holonomy3_eq_delta1_skew",
    "InversePsychophysics.delta1_delta0_eq_zero",
    "InversePsychophysics.tversky_holonomy_zero",
    "InversePsychophysics.nonzero_holonomy_obstructs_tversky",
    "InversePsychophysics.sympForm_holonomy_eq_twice_area",
    "InversePsychophysics.sympForm_not_tversky",
    "InversePsychophysics.listSum_add",
    "InversePsychophysics.listSum_sub",
    "InversePsychophysics.listSum_const",
    "InversePsychophysics.listSum_mul_left",
    "InversePsychophysics.listSum_zero",
    "InversePsychophysics.listSum_swap",
    "InversePsychophysics.listSum_neg",
    "InversePsychophysics.skew_double_sum_zero",
    "InversePsychophysics.scaledCurl_div_free",
    "InversePsychophysics.scaledCurl_antisym",
    "InversePsychophysics.scaledCurl_delta1",
    "InversePsychophysics.hodge_grad_curl_orthogonal",
    "InversePsychophysics.coopBilinear_mixed_diff",
    "InversePsychophysics.coopBilinear_obstructs_additive",
    "InversePsychophysics.strict_subadditive_obstructs_riemannian_1d",
)

EXPECTED_LISTSUM_LEMMAS: frozenset[str] = frozenset(
    t for t in EXPECTED_THEOREMS if t.split(".", 1)[1].startswith("listSum_")
)

EXPECTED_THEOREM_SIGNATURES: dict[str, str] = {
    "InversePsychophysics.skewPart_antisym": "{V : Type} (D : V → V → Int) (x y : V) : skewPart D x y = - skewPart D y x",
    "InversePsychophysics.skewPart_diag": "{V : Type} (D : V → V → Int) (x : V) : skewPart D x x = 0",
    "InversePsychophysics.symPart_comm": "{V : Type} (D : V → V → Int) (x y : V) : symPart D x y = symPart D y x",
    "InversePsychophysics.decompose_twice": "{V : Type} (D : V → V → Int) (x y : V) : symPart D x y + skewPart D x y = 2 * D x y",
    "InversePsychophysics.holonomy3_eq_delta1_skew": "{V : Type} (D : V → V → Int) (x y z : V) : holonomy3 D x y z = delta1 (skewPart D) x y z",
    "InversePsychophysics.delta1_delta0_eq_zero": "{V : Type} (phi : V → Int) (x y z : V) : delta1 (delta0 phi) x y z = 0",
    "InversePsychophysics.tversky_holonomy_zero": "{V : Type} (S : V → V → Int) (phi : V → Int) (hS : ∀ a b, S a b = S b a) (x y z : V) : holonomy3 (fun a b => S a b + delta0 phi a b) x y z = 0",
    "InversePsychophysics.nonzero_holonomy_obstructs_tversky": "{V : Type} (D : V → V → Int) (x y z : V) (hH : holonomy3 D x y z ≠ 0) : ¬ ∃ (S : V → V → Int) (phi : V → Int), (∀ a b, S a b = S b a) ∧ (∀ a b, D a b = S a b + delta0 phi a b)",
    "InversePsychophysics.sympForm_holonomy_eq_twice_area": "(u v w : Int × Int) : holonomy3 sympForm u v w = 2 * ((v.1 - u.1) * (w.2 - u.2) - (v.2 - u.2) * (w.1 - u.1))",
    "InversePsychophysics.sympForm_not_tversky": ": ¬ ∃ (S : (Int × Int) → (Int × Int) → Int) (phi : (Int × Int) → Int), (∀ a b, S a b = S b a) ∧ (∀ a b, sympForm a b = S a b + delta0 phi a b)",
    "InversePsychophysics.listSum_add": "{V : Type} (f g : V → Int) (vs : List V) : listSum (fun x => f x + g x) vs = listSum f vs + listSum g vs",
    "InversePsychophysics.listSum_sub": "{V : Type} (f g : V → Int) (vs : List V) : listSum (fun x => f x - g x) vs = listSum f vs - listSum g vs",
    "InversePsychophysics.listSum_const": "{V : Type} (c : Int) (vs : List V) : listSum (fun _ => c) vs = (vs.length : Int) * c",
    "InversePsychophysics.listSum_mul_left": "{V : Type} (c : Int) (f : V → Int) (vs : List V) : listSum (fun x => c * f x) vs = c * listSum f vs",
    "InversePsychophysics.listSum_zero": "{V : Type} (vs : List V) : listSum (fun _ => (0 : Int)) vs = 0",
    "InversePsychophysics.listSum_swap": "{V : Type} (f : V → V → Int) (xs ys : List V) : listSum (fun x => listSum (fun y => f x y) ys) xs = listSum (fun y => listSum (fun x => f x y) xs) ys",
    "InversePsychophysics.listSum_neg": "{V : Type} (f : V → Int) (vs : List V) : listSum (fun x => - f x) vs = - listSum f vs",
    "InversePsychophysics.skew_double_sum_zero": "{V : Type} (A : V → V → Int) (hA : ∀ x y, A x y = - A y x) (vs : List V) : listSum (fun x => listSum (fun y => A x y) vs) vs = 0",
    "InversePsychophysics.scaledCurl_div_free": "{V : Type} (A : V → V → Int) (hA : ∀ x y, A x y = - A y x) (vs : List V) (x : V) : listSum (fun y => scaledCurl A vs x y) vs = 0",
    "InversePsychophysics.scaledCurl_antisym": "{V : Type} (A : V → V → Int) (hA : ∀ x y, A x y = - A y x) (vs : List V) (x y : V) : scaledCurl A vs x y = - scaledCurl A vs y x",
    "InversePsychophysics.scaledCurl_delta1": "{V : Type} (A : V → V → Int) (vs : List V) (x y z : V) : delta1 (scaledCurl A vs) x y z = (vs.length : Int) * delta1 A x y z",
    "InversePsychophysics.hodge_grad_curl_orthogonal": "{V : Type} (A : V → V → Int) (hA : ∀ x y, A x y = - A y x) (vs : List V) : listSum (fun x => listSum (fun y => scaledGrad A vs x y * scaledCurl A vs x y) vs) vs = 0",
    "InversePsychophysics.coopBilinear_mixed_diff": "(gamma : Int) : coopBilinear gamma 1 1 - coopBilinear gamma 1 0 - coopBilinear gamma 0 1 + coopBilinear gamma 0 0 = gamma",
    "InversePsychophysics.coopBilinear_obstructs_additive": "(gamma : Int) (hg : gamma ≠ 0) : ¬ ∃ (f g : Int → Int), ∀ u v, coopBilinear gamma u v = f u + g v",
    "InversePsychophysics.strict_subadditive_obstructs_riemannian_1d": "(g : Int → Int) (f : Int → Int) (hSub : ∀ p q, 0 < p → 0 < q → f (p + q) < f p + f q) (x y z : Int) (hxy : g x < g y) (hyz : g y < g z) : f (g z - g x) < f (g y - g x) + f (g z - g y)",
}

EXPECTED_AXIOM_PROFILE: dict[str, list[str]] = {
    thm: (
        []
        if thm == "InversePsychophysics.listSum_zero"
        else (["propext"] if thm == "InversePsychophysics.listSum_mul_left" else ["propext", "Quot.sound"])
    )
    for thm in EXPECTED_THEOREMS
}

FORBIDDEN_LEAN_KEYWORDS: frozenset[str] = frozenset({
    "sorry",
    "admit",
    "axiom",
    "unsafe",
    "partial",
    "opaque",
    "native_decide",
    "funext",
    "grind",
    "elab",
    "syntax",
    "macro",
    "set_option",
    "run_cmd",
    "addDecl",
    "attribute",
    "instance",
    "export",
    "import",
    "protected",
    "variable",
    "include",
    "open",
})

# Non-self-matching hygiene needles for .py / .md / .json scanning
FORBIDDEN_PATH_NEEDLES: tuple[tuple[str, str], ...] = (
    ("abs_home", "/" + "home" + "/"),
    ("file_uri", "file" + "://"),
    ("expedition_scratch", "Projects/" + "expedition/" + "scratch"),
    ("venv_path", ".ven" + "vs/"),
    ("tmp_psychophysics", "/tmp/" + "psychophysics_data"),
    ("tmp_lean_check", "/tmp/" + "lean_check"),
)

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_']*\b")
_PUBLIC_THM_RE = re.compile(r"^\s*theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", re.MULTILINE)
_ANY_THM_RE = re.compile(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_']*)\b")
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)\b", re.MULTILINE)
_SEMICOLON_DECL_RE = re.compile(r";\s*(?:theorem|lemma|axiom|def)\b")
_ATTR_PREFIX_RE = re.compile(r"@\[")


class VerificationError(Exception):
    """Fail-closed verification refusal carrying a structured error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def need(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerificationError(code, message)


def read_regular_bytes(path: Path, *, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    """Read a regular non-symlink file safely via O_RDONLY | O_NOFOLLOW."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise VerificationError("IO_OPEN_FAILED", f"cannot open {path.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode), "NON_REGULAR_FILE", f"{path.name} is not a regular file")
        need(st.st_size <= max_bytes, "FILE_TOO_LARGE", f"{path.name} exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            need(total <= max_bytes, "FILE_TOO_LARGE", f"{path.name} grew past {max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strip_lean_comments_and_literals(src: str) -> str:
    """Nested-block-comment, line-comment, raw-string (`r"..."`/`r#"..."#`),
    char-literal (`'a'`, `'\\''`), and interpolation-aware (`s!"{...}"`/`ident!"{...}"`)
    Lean 4 lexer/stripper. Expressions inside `{...}` interpolations are scanned as live code.
    """
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    stack: list[tuple[str, int | None]] = [("code", None)]

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        mode, bdepth = stack[-1]

        if mode == "interp_str":
            if ch == "\\":
                out.append(" ")
                i += 1
                if i < n:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
                continue
            if ch == "{":
                out.append("{")
                stack.append(("code", 1))
                i += 1
                continue
            if ch == '"':
                out.append(" ")
                stack.pop()
                i += 1
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.extend((" ", " "))
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.extend((" ", " "))
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.extend((" ", " "))
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if bdepth is not None:
            if ch == "{":
                stack[-1] = ("code", bdepth + 1)
                out.append("{")
                i += 1
                continue
            if ch == "}":
                if bdepth == 1:
                    stack.pop()
                else:
                    stack[-1] = ("code", bdepth - 1)
                out.append("}")
                i += 1
                continue

        if ch == "r" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_'")):
            j = i + 1
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                out.extend(" " for _ in range(j - i + 1))
                i = j + 1
                closing = '"' + ("#" * hashes)
                found = False
                while i < n:
                    if src.startswith(closing, i):
                        out.extend(" " for _ in range(len(closing)))
                        i += len(closing)
                        found = True
                        break
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
                need(found, "UNTERMINATED_RAW_STRING", "unterminated Lean raw string literal")
                continue

        if (ch.isalpha() or ch == "_") and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_'")):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in "_'"):
                j += 1
            if j < n and src[j] == "!":
                k = j + 1
                while k < n and src[k] in " \t":
                    k += 1
                if k < n and src[k] == '"':
                    out.extend(" " for _ in range(k - i + 1))
                    stack.append(("interp_str", None))
                    i = k + 1
                    continue

        if ch == '"':
            out.append(" ")
            i += 1
            found = False
            while i < n:
                c = src[i]
                if c == "\\":
                    out.append(" ")
                    i += 1
                    if i < n:
                        out.append("\n" if src[i] == "\n" else " ")
                        i += 1
                    continue
                if c == '"':
                    out.append(" ")
                    i += 1
                    found = True
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            need(found, "UNTERMINATED_STRING", "unterminated Lean string literal")
            continue

        if ch == "'" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_'")):
            if i + 3 < n and src[i + 1] == "\\":
                j = i + 3
                while j < n and src[j] != "'" and src[j] != "\n":
                    j += 1
                if j < n and src[j] == "'":
                    out.extend(" " for _ in range(j - i + 1))
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and src[i + 1] != "\n":
                out.extend((" ", " ", " "))
                i += 3
                continue

        out.append(ch)
        i += 1

    need(block_depth == 0, "UNCLOSED_BLOCK_COMMENT", "unclosed /- ... -/ block comment in Lean source")
    need(len(stack) == 1, "UNTERMINATED_INTERP_STRING", "unterminated Lean interpolated string literal")
    return "".join(out)


def _extract_public_theorem_signatures(cleaned: str) -> dict[str, str]:
    sigs: dict[str, str] = {}
    n = len(cleaned)
    for m in _PUBLIC_THM_RE.finditer(cleaned):
        name = m.group(1)
        need(name not in sigs, "DUPLICATE_THEOREM", f"duplicate public theorem name: {name}")
        pos = m.end()
        depth = 0
        end_pos: int | None = None
        while pos < n:
            c = cleaned[pos]
            if c in "({[⟨":
                depth += 1
            elif c in ")}]⟩":
                depth = max(0, depth - 1)
            elif depth == 0 and cleaned.startswith(":=", pos):
                end_pos = pos
                break
            pos += 1
        need(end_pos is not None, "THEOREM_MISSING_ASSIGN", f"theorem {name} missing top-level ':='")
        sigs[name] = " ".join(cleaned[m.end():end_pos].split())
    return sigs


def _is_trivial_true_return(norm_sig: str) -> bool:
    depth = 0
    last_colon = -1
    for idx, ch in enumerate(norm_sig):
        if ch in "({[⟨":
            depth += 1
        elif ch in ")}]⟩":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":":
            last_colon = idx
    if last_colon < 0:
        return False
    ret = norm_sig[last_colon + 1:].strip()
    while ret.startswith("(") and ret.endswith(")"):
        ret = ret[1:-1].strip()
    return ret in ("True", "_root_.True")


def audit_lean_source(
    src: str,
    verify_axioms_src: str,
    *,
    expected_namespace: str = "InversePsychophysics",
) -> dict[str, Any]:
    """Run strict Pure-Init static audit on `QuasimetricHolonomy.lean` + `VerifyAxioms.lean`."""
    need("\r" not in src, "CRLF_DETECTED", "CR/CRLF detected in QuasimetricHolonomy.lean")
    need("\r" not in verify_axioms_src, "CRLF_VERIFY_AXIOMS", "CR/CRLF detected in VerifyAxioms.lean")

    cleaned = strip_lean_comments_and_literals(src)
    need(_ATTR_PREFIX_RE.search(cleaned) is None, "FORBIDDEN_ATTRIBUTE", "Lean @[...] attribute syntax forbidden")
    need(_SEMICOLON_DECL_RE.search(cleaned) is None, "SEMICOLON_DECL", "semicolon-chained declaration forbidden")
    need("Classical.choice" not in cleaned, "FORBIDDEN_CLASSICAL", "Classical.choice reference forbidden")
    need("Grind.BVDecide" not in cleaned, "FORBIDDEN_GRIND", "Grind.BVDecide reference forbidden")
    need("«" not in cleaned and "»" not in cleaned, "FORBIDDEN_GUILLEMET", "guillemet-quoted identifier forbidden")

    tokens = _IDENT_RE.findall(cleaned)
    bad_hits = sorted({tok for tok in tokens if tok in FORBIDDEN_LEAN_KEYWORDS})
    need(not bad_hits, "FORBIDDEN_LEAN_KEYWORDS", f"forbidden Lean keywords found: {bad_hits}")

    namespaces = _NAMESPACE_RE.findall(cleaned)
    need(namespaces == [expected_namespace], "NAMESPACE_MISMATCH", f"expected [{expected_namespace!r}], got {namespaces!r}")

    public_names = _PUBLIC_THM_RE.findall(cleaned)
    need(len(public_names) == len(set(public_names)), "DUPLICATE_THEOREM", f"duplicate public theorems: {public_names}")
    qualified = [f"{expected_namespace}.{name}" for name in public_names]

    private_names = re.findall(r"^\s*private\s+theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", cleaned, re.MULTILINE)
    all_thm_names = _ANY_THM_RE.findall(cleaned)
    need(
        len(all_thm_names) == len(public_names) + len(private_names),
        "HIDDEN_THEOREM_DECL",
        f"unexpected inline theorem declaration: all={len(all_thm_names)} vs public+private={len(public_names) + len(private_names)}",
    )
    need(
        set(qualified) == set(EXPECTED_THEOREMS),
        "THEOREM_SET_MISMATCH",
        f"theorem set mismatch: missing={sorted(set(EXPECTED_THEOREMS) - set(qualified))}, extra={sorted(set(qualified) - set(EXPECTED_THEOREMS))}",
    )

    extracted_sigs = _extract_public_theorem_signatures(cleaned)
    for full_name in EXPECTED_THEOREMS:
        short_name = full_name.split(".", 1)[1]
        got_sig = extracted_sigs.get(short_name, "")
        need(
            not _is_trivial_true_return(got_sig),
            "TRIVIAL_THEOREM_SIGNATURE",
            f"theorem {full_name} has trivial ': True' return signature",
        )
        expected_sig = EXPECTED_THEOREM_SIGNATURES[full_name]
        need(
            got_sig == expected_sig,
            "THEOREM_SIGNATURE_MISMATCH",
            f"signature mismatch for {full_name}: got={got_sig!r}",
        )

    # Audit VerifyAxioms.lean 1:1 parity
    va_cleaned = strip_lean_comments_and_literals(verify_axioms_src)
    va_lines = [ln.strip() for ln in va_cleaned.splitlines() if ln.strip()]
    need(len(va_lines) >= 2, "VERIFY_AXIOMS_EMPTY", "VerifyAxioms.lean is empty")
    need(va_lines[0] == "import QuasimetricHolonomy", "VERIFY_AXIOMS_IMPORT", f"unexpected first line in VerifyAxioms.lean: {va_lines[0]!r}")
    va_prints: list[str] = []
    for ln in va_lines[1:]:
        m_pa = re.match(r"^#print\s+axioms\s+([A-Za-z_][A-Za-z0-9_.']*)$", ln)
        need(m_pa is not None, "VERIFY_AXIOMS_SYNTAX", f"unexpected line in VerifyAxioms.lean: {ln!r}")
        va_prints.append(m_pa.group(1))
    need(len(va_prints) == len(set(va_prints)), "VERIFY_AXIOMS_DUP", "duplicate #print axioms entries in VerifyAxioms.lean")
    need(
        tuple(va_prints) == EXPECTED_THEOREMS,
        "VERIFY_AXIOMS_PARITY",
        f"VerifyAxioms.lean mismatch: missing={sorted(set(EXPECTED_THEOREMS) - set(va_prints))}, extra={sorted(set(va_prints) - set(EXPECTED_THEOREMS))}",
    )

    listsum_count = len(EXPECTED_LISTSUM_LEMMAS)
    domain_count = len(EXPECTED_THEOREMS) - listsum_count
    return {
        "namespace": expected_namespace,
        "public_theorem_count": len(qualified),
        "domain_theorem_count": domain_count,
        "listsum_lemma_count": listsum_count,
        "private_lemma_count": len(private_names),
        "signatures_pinned": len(EXPECTED_THEOREM_SIGNATURES),
        "verify_axioms_parity": True,
        "forbidden_keyword_count": 0,
    }


def audit_project_config(lean_dir: Path) -> dict[str, Any]:
    tc_raw = read_regular_bytes(lean_dir / "lean-toolchain")
    need(b"\r" not in tc_raw, "CRLF_TOOLCHAIN", "CR byte in lean-toolchain")
    tc = tc_raw.decode("utf-8").strip()
    need(tc == EXPECTED_TOOLCHAIN, "TOOLCHAIN_MISMATCH", f"expected {EXPECTED_TOOLCHAIN!r}, got {tc!r}")

    lf_raw = read_regular_bytes(lean_dir / "lakefile.toml")
    need(b"\r" not in lf_raw, "CRLF_LAKEFILE", "CR byte in lakefile.toml")
    lf = tomllib.loads(lf_raw.decode("utf-8"))
    need(isinstance(lf, dict), "LAKEFILE_TYPE", "lakefile.toml must be a TOML table")
    extra_keys = set(lf.keys()) - ALLOWED_LAKEFILE_KEYS
    need(not extra_keys, "LAKEFILE_EXTRA_KEYS", f"disallowed lakefile.toml keys: {sorted(extra_keys)}")
    need(lf.get("name") == "QuasimetricHolonomy", "LAKEFILE_NAME", f"unexpected lakefile name: {lf.get('name')!r}")
    need(
        lf.get("defaultTargets") == ["QuasimetricHolonomy", "VerifyAxioms"],
        "LAKEFILE_TARGETS",
        f"unexpected defaultTargets: {lf.get('defaultTargets')!r}",
    )
    libs = lf.get("lean_lib")
    need(isinstance(libs, list) and len(libs) == 2 and all(isinstance(x, dict) for x in libs), "LAKEFILE_LIBS", f"invalid lean_lib: {libs!r}")
    lib_names: list[str] = []
    for entry in libs:
        need(set(entry.keys()) == ALLOWED_LEAN_LIB_KEYS, "LAKEFILE_LIB_SCHEMA", f"disallowed lean_lib keys: {entry!r}")
        need(isinstance(entry.get("name"), str), "LAKEFILE_LIB_NAME", f"non-str lean_lib name: {entry!r}")
        lib_names.append(entry["name"])
    need(lib_names == ["QuasimetricHolonomy", "VerifyAxioms"], "LAKEFILE_LIB_NAMES", f"unexpected lean_lib names: {lib_names!r}")

    mf_raw = read_regular_bytes(lean_dir / "lake-manifest.json")
    need(b"\r" not in mf_raw, "CRLF_MANIFEST", "CR byte in lake-manifest.json")
    mf = strict_json_loads(mf_raw.decode("utf-8"), label="lake-manifest.json")
    need(isinstance(mf, dict), "MANIFEST_TYPE", "lake-manifest.json must be JSON object")
    pkgs = mf.get("packages")
    need(isinstance(pkgs, list) and len(pkgs) == 0, "MANIFEST_EXTERNAL_PACKAGES", f"external packages forbidden: {pkgs!r}")

    return {
        "toolchain": tc,
        "lakefile_sha256": sha256_bytes(lf_raw),
        "toolchain_sha256": sha256_bytes(tc_raw),
        "manifest_packages": 0,
    }


def _no_dup_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        need(k not in out, "JSON_DUPLICATE_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_json_constant(token: str) -> Any:
    raise VerificationError("JSON_NON_FINITE", f"non-RFC-8259 JSON constant rejected: {token!r}")


def _check_no_neg_zero_or_nonfinite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        need(math.isfinite(obj), "JSON_NON_FINITE", f"non-finite float at {path}: {obj!r}")
        need(not (obj == 0.0 and math.copysign(1.0, obj) < 0.0), "JSON_NEGATIVE_ZERO", f"signed -0.0 at {path}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_neg_zero_or_nonfinite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_neg_zero_or_nonfinite(v, f"{path}.{k}")
        return
    raise VerificationError("JSON_BAD_TYPE", f"unexpected type {type(obj).__name__} at {path}")


def strict_json_loads(text: str, *, label: str) -> Any:
    need("\r" not in text, "CRLF_JSON", f"CR/CRLF detected in {label}")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_dup_object_pairs_hook,
            parse_constant=_reject_json_constant,
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("JSON_PARSE_FAIL", f"failed parsing {label}: {exc}") from exc
    _check_no_neg_zero_or_nonfinite(parsed, label)
    return parsed


def _wilson_hilferty_z(chi2_val: float, df: int) -> float:
    x = (chi2_val / float(df)) ** (1.0 / 3.0)
    mu = 1.0 - 2.0 / (9.0 * float(df))
    sd = math.sqrt(2.0 / (9.0 * float(df)))
    return (x - mu) / sd


def verify_results_json(res: dict[str, Any]) -> dict[str, Any]:
    """Verify deep quantitative invariants across all 6 modules in `psychophysics_residual_results.json`."""
    need(isinstance(res, dict), "RES_TYPE", "results JSON must be object")
    need(res.get("schema") == "aletheia.inverse_psychophysics_residual.v2", "RES_SCHEMA", f"unexpected results schema: {res.get('schema')!r}")
    need("elapsed_sec" not in res, "RES_WALL_CLOCK", "non-deterministic wall-clock elapsed_sec must not be stored in SHA-pinned JSON")

    # 1. Dataset receipts
    receipts = res.get("dataset_receipts")
    need(isinstance(receipts, dict), "RES_RECEIPTS", "missing dataset_receipts")
    need(set(receipts.keys()) == set(PINNED_DATASET_SHA256.keys()), "RES_RECEIPT_KEYS", f"dataset receipt keys mismatch: {sorted(receipts.keys())}")
    for fname, expected_sha in PINNED_DATASET_SHA256.items():
        rec = receipts[fname]
        need(isinstance(rec, dict), "RES_RECEIPT_ENTRY", f"invalid receipt for {fname}")
        need(rec.get("sha256") == expected_sha, "RES_DATASET_SHA", f"dataset SHA mismatch for {fname}")
        need(rec.get("sha256_verified") is True, "RES_DATASET_UNVERIFIED", f"sha256_verified not True for {fname}")
        need(type(rec.get("bytes")) is int and rec["bytes"] > 0, "RES_DATASET_BYTES", f"invalid byte count for {fname}")

    # 2. Axiom 1 (Hyperbolic Keller 2016 Law-3 partial falsification)
    ax1 = res.get("axiom1_hyperbolic")
    need(isinstance(ax1, dict), "RES_AX1", "missing axiom1_hyperbolic")
    need(
        ax1.get("law3_verdict") == "PARTIAL_FALSIFICATION_HIGH_D_MIRAGE_SHUFFLED_NULL_GAINS_MORE_IN_H3",
        "RES_AX1_VERDICT",
        f"unexpected Axiom 1 Law-3 verdict: {ax1.get('law3_verdict')!r}",
    )
    need(ax1["shuffled_null_H3_rel_gain_mean_pct"] > 5.0 * ax1["mds_n60_H3_rel_gain_pct"], "RES_AX1_NULL", "shuffled null should strongly exceed observed H3 gain")
    need(abs(ax1["gromov_z_vs_shuffled"]) < 2.0, "RES_AX1_GROMOV_Z", "unexpected Gromov z-score")
    need(ax1["mds_n60_R3_stress"] < ax1["shuffled_null_R3_stress_mean"], "RES_AX1_R3", "observed R3 stress should beat shuffled null")

    # 3. Axiom 2a (Rothkopf 1957 & Wish 1967 Hodge-Curl + Wilson-Hilferty z_chi2)
    ax2a = res.get("axiom2a_quasimetric_hodge_curl")
    need(isinstance(ax2a, dict), "RES_AX2A", "missing axiom2a_quasimetric_hodge_curl")
    roth = ax2a["rothkopf_1957"]
    wish = ax2a["wish_1967"]
    for tag, obj, exp_n, exp_df, exp_trials, min_curl, min_tv_z in (
        ("rothkopf_1957", roth, 36, 595, 150, 80.0, 30.0),
        ("wish_1967", wish, 32, 465, 100, 70.0, 40.0),
    ):
        need(obj["n_stimuli"] == exp_n, "RES_AX2A_N", f"{tag}: n_stimuli != {exp_n}")
        need(obj["n_trials_per_cell"] == exp_trials, "RES_AX2A_TRIALS", f"{tag}: n_trials != {exp_trials}")
        need(isinstance(obj.get("n_trials_provenance"), str) and len(obj["n_trials_provenance"]) > 20, "RES_AX2A_PROV", f"{tag}: missing n_trials_provenance")
        need(isinstance(obj.get("matrix_patch_note"), str) and len(obj["matrix_patch_note"]) > 10, "RES_AX2A_PATCH", f"{tag}: missing matrix_patch_note")
        need(abs((obj["grad_var_pct"] + obj["curl_var_pct"]) - 100.0) <= 0.02, "RES_AX2A_SUM100", f"{tag}: grad+curl != 100%")
        need(obj["curl_var_pct"] > min_curl, "RES_AX2A_CURL", f"{tag}: curl_var_pct below {min_curl}")
        need(abs(obj["orthogonality_inner"]) < 1e-12, "RES_AX2A_ORTH", f"{tag}: Hodge orthogonality violated")
        need(abs(obj["hodge_cycle_energy_ratio"] - exp_n / 2.0) < 1e-5, "RES_AX2A_RATIO", f"{tag}: cycle energy ratio != n/2")
        need(obj["curl_vs_tversky_bin_null"]["z"] > min_tv_z, "RES_AX2A_TVZ", f"{tag}: Tversky bin null z too low")
        mle = obj["nonlinear_logistic_tversky_mle"]
        need(mle["df"] == exp_df, "RES_AX2A_DF", f"{tag}: df != {exp_df}")
        need(mle.get("z_chi2_method") == "wilson_hilferty_cube_root", "RES_AX2A_WH_METHOD", f"{tag}: z_chi2 must use Wilson-Hilferty")
        recomp_wh = _wilson_hilferty_z(float(mle["pearson_chi2"]), exp_df)
        need(abs(float(mle["z_chi2"]) - recomp_wh) <= 0.02, "RES_AX2A_WH_MATCH", f"{tag}: z_chi2={mle['z_chi2']} != WH({recomp_wh:.2f})")
        need(20.0 < float(mle["z_chi2"]) < 26.0, "RES_AX2A_WH_RANGE", f"{tag}: WH z_chi2 out of range")
        need(float(mle["exact_chi2_log_p"]) < -250.0 and float(mle["exact_chi2_log10_p"]) < -100.0, "RES_AX2A_LOGP", f"{tag}: exact chi2 log-p invalid")

    blv = roth["iso_duration_witness_BLV"]
    need(blv["durations"] == [9, 9, 9], "RES_BLV_DUR", f"BLV durations != [9,9,9]: {blv['durations']}")
    need(abs(blv["H_signed_3cycle"] - 0.7) < 1e-6, "RES_BLV_H", f"BLV H != 0.7: {blv['H_signed_3cycle']}")
    need("0.03" in wish["matrix_patch_note"], "RES_WISH_PATCH", "Wish matrix_patch_note must disclose 0.03 restoration")

    # 4. Axiom 2b (LANL Color Snowflake beta=0.55)
    snow = res.get("axiom2b_nonriemannian_snowflake")
    need(isinstance(snow, dict), "RES_AX2B", "missing axiom2b_nonriemannian_snowflake")
    need(snow["total_human_trials"] == 91896 and snow["unique_triads"] == 320 and snow["unique_luminance_knots"] == 41, "RES_AX2B_COUNTS", "LANL counts mismatch")
    need(abs(float(snow["best_snowflake_beta"]) - 0.55) < 1e-9, "RES_AX2B_BETA", "best_snowflake_beta != 0.55")
    recomp_lrt = 2.0 * (float(snow["riemannian_beta1_nll"]) - float(snow["best_snowflake_nll"]))
    need(abs(float(snow["lrt_2dlogL_vs_nonparam_riemannian"]) - recomp_lrt) <= 0.05, "RES_AX2B_LRT", "LRT recomputation mismatch")
    need(abs(float(snow["equiv_chi2_1_z"]) - math.sqrt(recomp_lrt)) <= 0.02, "RES_AX2B_Z", "Snowflake z recomputation mismatch")
    need(float(snow["equiv_chi2_1_z"]) > 36.0 and float(snow["parametric_riemannian_null_lrt_max"]) < -500.0, "RES_AX2B_NULL", "Snowflake null separation invalid")

    # 5. Axiom 3 (Snitz 2013 + Umami T1R1/T1R3)
    ax3 = res.get("axiom3_nonadditive_synergy")
    need(isinstance(ax3, dict), "RES_AX3", "missing axiom3_nonadditive_synergy")
    sn = ax3["snitz_2013_olfactory_mixtures"]
    need(sn["n_raw_total_pairs"] == 360 and sn["n_raw_disjoint_pairs"] == 257, "RES_SNITZ_RAW_N", "Snitz raw pair counts mismatch")
    need(sn["n_total_pairs"] == 350 and sn["n_disjoint_pairs"] == 250, "RES_SNITZ_N", "Snitz filtered pair counts mismatch")
    need(float(sn["r2_gain_ratio_nonadd_over_additive"]) > 6.0, "RES_SNITZ_GAIN", "Snitz R2 gain ratio unexpected")
    need(float(sn["disjoint_only_min_size_convergence_z"]) > 5.0, "RES_SNITZ_Z", "Snitz disjoint convergence z unexpected")
    buckets = sn.get("raw_disjoint_cardinality_buckets")
    need(isinstance(buckets, dict), "RES_SNITZ_BUCKETS", "missing raw_disjoint_cardinality_buckets")
    for key, exp_n, exp_mean in (("1_1", 77, 38.44), ("1_20", 8, 24.88), ("30_30", 4, 54.74)):
        need(key in buckets, "RES_SNITZ_BUCKET_KEY", f"missing bucket {key}")
        need(buckets[key]["n_pairs"] == exp_n, "RES_SNITZ_BUCKET_N", f"bucket {key} n_pairs != {exp_n}")
        need(abs(float(buckets[key]["mean_similarity"]) - exp_mean) <= 0.02, "RES_SNITZ_BUCKET_MEAN", f"bucket {key} mean != {exp_mean}")
    need(
        buckets["30_30"]["mean_similarity"] > buckets["1_1"]["mean_similarity"] > buckets["1_20"]["mean_similarity"],
        "RES_SNITZ_ORDER",
        "Snitz bucket ordering (30,30) > (1,1) > (1,20) violated",
    )
    um = ax3["umami_t1r1_t1r3_zhang2008_yamaguchi1967"]
    need(abs(float(um["wt_affinity_boost_1mM_IMP"]) - 65.0) < 1e-6, "RES_UMAMI_BOOST", "Umami WT boost != 65x")
    need(float(um["chimeric_synergy_matrix_rank1_energy_frac"]) > 0.98, "RES_UMAMI_RANK1", "Umami rank-1 energy too low")
    need(float(um["wt_peak_fold_over_additive"]) > 8.0, "RES_UMAMI_FOLD", "Umami peak fold over additive too low")

    # 6. Axiom 4 (Bi-Lipschitz Keller 2016)
    ax4 = res.get("axiom4_structural_discontinuities")
    need(isinstance(ax4, dict), "RES_AX4", "missing axiom4_structural_discontinuities")
    need(ax4["n_smelled_molecules"] == 461 and ax4["total_pairs"] == 106030, "RES_AX4_COUNTS", "Keller molecule/pair counts mismatch")
    need(float(ax4["r2_chem_vs_perc"]) < 0.02, "RES_AX4_R2", "Keller chem-vs-perc R2 unexpected")
    need(ax4["activity_cliffs_count"] == 59 and ax4["perceptual_twins_count"] == 192, "RES_AX4_CLIFFS", "Keller cliffs/twins count mismatch")
    musky = ax4["musky_top12_equivalence_class"]
    need(abs(float(musky["z_chem_dist"])) < 1.0 and float(musky["z_perc_cos_dist"]) < -4.0, "RES_AX4_MUSKY", "MUSKY equivalence class z-scores unexpected")

    # 7. Module 5 (Decoupled Synthetic Benchmark Check, beta=0.55)
    m5 = res.get("module5_nn_transfer_cpu_pilot")
    need(isinstance(m5, dict), "RES_MOD5", "missing module5_nn_transfer_cpu_pilot")
    need(m5.get("benchmark_scope") == "specification_matched_synthetic_benchmark_check", "RES_MOD5_SCOPE", "Module 5 must declare honest synthetic benchmark scope")
    need(m5.get("params_per_arm") == 36, "RES_MOD5_PARAMS", "Module 5 params_per_arm != 36")
    need(abs(float(m5.get("arm4_beta", 0.0)) - 0.55) < 1e-9, "RES_MOD5_BETA", "Module 5 arm4_beta must equal empirical 0.55")
    need("non_arm4_decoupled" in str(m5.get("cyclic_transport_generator", "")), "RES_MOD5_GEN", "Module 5 generator must be decoupled from Arm 4")

    ct = m5["tasks"]["cyclic_transport"]
    sc = m5["tasks"]["symmetric_control"]
    for tname, tobj in (("cyclic_transport", ct), ("symmetric_control", sc)):
        for arm in ("arm1_sym_metric", "arm2_tversky_grad", "arm3_std_qk", "arm4_hodge_curl_snowflake"):
            ps = tobj[arm]["per_seed"]
            need(isinstance(ps, list) and len(ps) == 5, "RES_MOD5_SEEDS", f"{tname}.{arm}: expected 5 seeds")
            recomp_mean = sum(ps) / 5.0
            need(abs(float(tobj[arm]["test_mse_mean"]) - recomp_mean) <= 0.0005, "RES_MOD5_MEAN", f"{tname}.{arm}: mean mismatch")
        a4 = tobj["arm4_hodge_curl_snowflake"]["per_seed"]
        for key, base in (
            ("arm4_wins_vs_arm1_sym_metric", "arm1_sym_metric"),
            ("arm4_wins_vs_arm2_tversky", "arm2_tversky_grad"),
            ("arm4_wins_vs_arm3_std_qk", "arm3_std_qk"),
        ):
            recomp_wins = sum(1 for x, y in zip(a4, tobj[base]["per_seed"]) if x < y)
            need(tobj.get(key) == recomp_wins, "RES_MOD5_WINS", f"{tname}.{key}: {tobj.get(key)} != {recomp_wins}")
        ratios = tobj.get("arm4_mse_ratio_vs_all_baselines")
        need(isinstance(ratios, dict) and set(ratios.keys()) == {"arm1_over_arm4", "arm2_over_arm4", "arm3_over_arm4"}, "RES_MOD5_RATIOS", f"{tname}: missing baseline ratios")

    need(ct["arm4_wins_vs_arm1_sym_metric"] == 5 and ct["arm4_wins_vs_arm2_tversky"] == 5 and ct["arm4_wins_vs_arm3_std_qk"] == 5, "RES_MOD5_CT_WINS", "Arm 4 should beat all 3 baselines 5/5 on decoupled cyclic_transport")
    need(ct["arm4_hodge_curl_snowflake"]["test_mse_mean"] < 1.0, "RES_MOD5_CT_MSE", "Arm 4 cyclic_transport MSE unexpected")
    # Honest symmetric control ordering: Arm 1 < Arm 2 < Arm 4 < Arm 3
    need(
        sc["arm1_sym_metric"]["test_mse_mean"] < sc["arm2_tversky_grad"]["test_mse_mean"] < sc["arm4_hodge_curl_snowflake"]["test_mse_mean"] < sc["arm3_std_qk"]["test_mse_mean"],
        "RES_MOD5_SC_ORDER",
        "symmetric_control MSE ordering Arm1 < Arm2 < Arm4 < Arm3 violated",
    )
    need(sc["arm4_wins_vs_arm1_sym_metric"] == 0 and sc["arm4_wins_vs_arm2_tversky"] == 0 and sc["arm4_wins_vs_arm3_std_qk"] == 5, "RES_MOD5_SC_WINS", "symmetric_control win counts mismatch")

    return {
        "modules_verified": 6,
        "rothkopf_curl_pct": roth["curl_var_pct"],
        "rothkopf_wh_z_chi2": roth["nonlinear_logistic_tversky_mle"]["z_chi2"],
        "wish_curl_pct": wish["curl_var_pct"],
        "wish_wh_z_chi2": wish["nonlinear_logistic_tversky_mle"]["z_chi2"],
        "wish_curl_z": wish["curl_vs_tversky_bin_null"]["z"],
        "snowflake_beta": snow["best_snowflake_beta"],
        "snowflake_z": snow["equiv_chi2_1_z"],
        "snitz_buckets_verified": ["1_1", "1_20", "30_30"],
        "mod5_cyclic_arm4_mse": ct["arm4_hodge_curl_snowflake"]["test_mse_mean"],
        "mod5_sym_arm4_mse": sc["arm4_hodge_curl_snowflake"]["test_mse_mean"],
    }


def verify_sha256sums(study_dir: Path) -> dict[str, Any]:
    """Verify every listed file in `SHA256SUMS` exists as a regular file and matches on disk."""
    sums_path = study_dir / "SHA256SUMS"
    raw = read_regular_bytes(sums_path)
    need(b"\r" not in raw, "CRLF_SHA256SUMS", "CR byte in SHA256SUMS")
    lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    need(len(lines) >= 10, "SHA256SUMS_SHORT", f"expected >=10 entries in SHA256SUMS, got {len(lines)}")

    seen: set[str] = set()
    checked: dict[str, str] = {}
    for ln in lines:
        m = re.match(r"^([0-9a-f]{64})  (.+)$", ln)
        need(m is not None, "SHA256SUMS_FORMAT", f"malformed SHA256SUMS line: {ln!r}")
        expected_hex, rel_path = m.group(1), m.group(2)
        need(not rel_path.startswith("/") and ".." not in Path(rel_path).parts, "SHA256SUMS_TRAVERSAL", f"unsafe path in SHA256SUMS: {rel_path!r}")
        need(rel_path not in seen, "SHA256SUMS_DUP", f"duplicate entry in SHA256SUMS: {rel_path!r}")
        seen.add(rel_path)
        target = study_dir / rel_path
        actual_hex = sha256_bytes(read_regular_bytes(target))
        need(actual_hex == expected_hex, "SHA256SUMS_MISMATCH", f"SHA-256 mismatch for {rel_path}: manifest={expected_hex}, disk={actual_hex}")
        checked[rel_path] = actual_hex

    required_entries = {
        "INVERSE_PSYCHOPHYSICS_EXPEDITION.md",
        "README.md",
        "lean/QuasimetricHolonomy.lean",
        "lean/VerifyAxioms.lean",
        "lean/lake-manifest.json",
        "lean/lakefile.toml",
        "lean/lean-toolchain",
        "probe_psychophysics_residual.py",
        "psychophysics_residual_results.json",
        "verify_inverse_psychophysics.py",
    }
    missing_req = sorted(required_entries - seen)
    need(not missing_req, "SHA256SUMS_MISSING_REQUIRED", f"SHA256SUMS missing required files: {missing_req}")
    return {"entries_verified": len(checked), "sha256sums_sha256": sha256_bytes(raw)}


def audit_repo_hygiene(study_dir: Path) -> dict[str, Any]:
    """Scan all `.py`, `.md`, and `.json` files in `study_dir` for bare asserts, host/scratch/tmp paths, CRLF, NaN, and -0.0."""
    py_files: list[Path] = []
    md_files: list[Path] = []
    json_files: list[Path] = []
    for root, dirs, files in os.walk(study_dir, followlinks=False):
        dirs.sort()
        for dname in dirs:
            need(dname not in (".lake", "__pycache__"), "HYGIENE_DIRTY_DIR", f"forbidden build/cache directory present: {Path(root) / dname}")
        for fname in sorted(files):
            fpath = Path(root) / fname
            if fname.endswith(".py"):
                py_files.append(fpath)
            elif fname.endswith(".md"):
                md_files.append(fpath)
            elif fname.endswith(".json"):
                json_files.append(fpath)

    need(len(py_files) >= 2, "HYGIENE_PY_COUNT", f"expected >=2 .py files, got {len(py_files)}")
    bare_asserts = 0
    for pf in py_files:
        raw = read_regular_bytes(pf)
        need(b"\r" not in raw, "HYGIENE_CRLF_PY", f"CRLF in {pf.name}")
        src = raw.decode("utf-8")
        compile(src, pf.name, "exec")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        for tag, needle in FORBIDDEN_PATH_NEEDLES:
            need(needle not in src, "HYGIENE_HOST_PATH_PY", f"forbidden path pattern ({tag}) in {pf.name}")
    need(bare_asserts == 0, "HYGIENE_BARE_ASSERT", f"bare asserts found: {bare_asserts}")

    for mf in md_files:
        raw = read_regular_bytes(mf)
        need(b"\r" not in raw, "HYGIENE_CRLF_MD", f"CRLF in {mf.name}")
        txt = raw.decode("utf-8")
        for tag, needle in FORBIDDEN_PATH_NEEDLES:
            need(needle not in txt, "HYGIENE_HOST_PATH_MD", f"forbidden path pattern ({tag}) in {mf.name}")

    for jf in json_files:
        raw = read_regular_bytes(jf)
        txt = raw.decode("utf-8")
        strict_json_loads(txt, label=jf.name)
        for tag, needle in FORBIDDEN_PATH_NEEDLES:
            need(needle not in txt, "HYGIENE_HOST_PATH_JSON", f"forbidden path pattern ({tag}) in {jf.name}")

    return {
        "py_files_checked": len(py_files),
        "md_files_checked": len(md_files),
        "json_files_checked": len(json_files),
        "bare_asserts": bare_asserts,
        "host_path_hits": 0,
    }


def _find_lean_bin_dir() -> Path:
    env_dir = os.environ.get("QUASIMETRIC_LEAN_BIN", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin")
    for cand in candidates:
        if (cand / "lean").is_file() and (cand / "lake").is_file() and (cand / "leanchecker").is_file():
            return cand
    raise VerificationError("LEAN_436_NOT_FOUND", "Lean 4.36.0 toolchain bin directory not found")


def run_live_lean_replay(lean_dir: Path) -> dict[str, Any]:
    """Execute live Lean 4.36.0 `lake build`, `leanchecker --fresh`, and `VerifyAxioms.lean`
    in an isolated temporary directory so zero `.lake/` artifacts are left in the repo.
    """
    lean_bin = _find_lean_bin_dir()
    env = dict(os.environ)
    env["PATH"] = f"{lean_bin}:{env.get('PATH', '')}"

    ver_cp = subprocess.run([str(lean_bin / "lean"), "--version"], capture_output=True, text=True, env=env, timeout=30)
    need(ver_cp.returncode == 0, "LEAN_VERSION_RC", f"lean --version failed: {ver_cp.stderr.strip()}")
    ver_line = ver_cp.stdout.strip().splitlines()[0] if ver_cp.stdout.strip() else ""
    need(EXPECTED_LEAN_VERSION_TOKEN in ver_line, "LEAN_VERSION_MISMATCH", f"expected {EXPECTED_LEAN_VERSION_TOKEN!r}, got {ver_line!r}")

    lean_files = sorted(p.name for p in lean_dir.glob("*.lean"))
    need(lean_files == ["QuasimetricHolonomy.lean", "VerifyAxioms.lean"], "UNEXPECTED_LEAN_FILES", f"unexpected .lean files: {lean_files!r}")

    with tempfile.TemporaryDirectory(prefix="quasimetric_live_") as tmp_dir:
        work_dir = Path(tmp_dir)
        for fname in ("QuasimetricHolonomy.lean", "VerifyAxioms.lean", "lakefile.toml", "lean-toolchain", "lake-manifest.json"):
            (work_dir / fname).write_bytes(read_regular_bytes(lean_dir / fname))

        build_cp = subprocess.run([str(lean_bin / "lake"), "build"], cwd=str(work_dir), capture_output=True, text=True, env=env, timeout=180)
        need(build_cp.returncode == 0, "LAKE_BUILD_FAIL", f"lake build failed: {build_cp.stdout}\n{build_cp.stderr}")

        libdir_cp = subprocess.run([str(lean_bin / "lean"), "--print-libdir"], capture_output=True, text=True, env=env, timeout=30)
        need(libdir_cp.returncode == 0, "LEAN_LIBDIR_FAIL", "lean --print-libdir failed")
        lean_path = f"{work_dir / '.lake' / 'build' / 'lib' / 'lean'}:{libdir_cp.stdout.strip()}"
        check_env = dict(env)
        check_env["LEAN_PATH"] = lean_path

        for mod in ("QuasimetricHolonomy", "VerifyAxioms"):
            lc_cp = subprocess.run(
                [str(lean_bin / "leanchecker"), "--fresh", mod],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                env=check_env,
                timeout=180,
            )
            need(lc_cp.returncode == 0, "LEANCHECKER_FAIL", f"leanchecker --fresh {mod} failed (rc={lc_cp.returncode}): {lc_cp.stdout}\n{lc_cp.stderr}")

        ax_cp = subprocess.run(
            [str(lean_bin / "lean"), "VerifyAxioms.lean"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            env=check_env,
            timeout=60,
        )
        need(ax_cp.returncode == 0, "AXIOM_CHECK_RC", f"lean VerifyAxioms.lean failed: {ax_cp.stderr}")

    axiom_map: dict[str, list[str]] = {}
    for line in ax_cp.stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        m_zero = re.match(r"^'([^']+)' does not depend on any axioms$", s)
        if m_zero:
            axiom_map[m_zero.group(1)] = []
            continue
        m_dep = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", s)
        if m_dep:
            items = [x.strip() for x in m_dep.group(2).split(",") if x.strip()]
            axiom_map[m_dep.group(1)] = items

    for thm in EXPECTED_THEOREMS:
        need(thm in axiom_map, "AXIOM_OUTPUT_MISSING", f"missing #print axioms output for {thm}")
        got = axiom_map[thm]
        need("Classical.choice" not in got and "sorryAx" not in got, "FORBIDDEN_KERNEL_AXIOM", f"{thm} depends on forbidden axiom: {got!r}")
        need(got == EXPECTED_AXIOM_PROFILE[thm], "AXIOM_PROFILE_MISMATCH", f"{thm}: expected {EXPECTED_AXIOM_PROFILE[thm]!r}, got {got!r}")

    return {
        "lean_version": ver_line,
        "isolated_temp_build": True,
        "lake_build_rc": 0,
        "leanchecker_fresh_rc": 0,
        "theorems_verified": len(EXPECTED_THEOREMS),
        "zero_classical_choice": True,
        "zero_sorry_ax": True,
        "axiom_counts": {
            "literal_empty": sum(1 for v in axiom_map.values() if v == []),
            "propext_only": sum(1 for v in axiom_map.values() if v == ["propext"]),
            "propext_and_quot_sound": sum(1 for v in axiom_map.values() if v == ["propext", "Quot.sound"]),
        },
    }


def run_self_test() -> dict[str, Any]:
    """R5 must-fail adversarial controls on Lean lexer, signature pinning, VerifyAxioms parity, and JSON/hygiene checks."""
    clean_lean = (
        "/- outer /- nested sorry axiom Classical.choice partial opaque -/ comment -/\n"
        "namespace InversePsychophysics\n"
        'def _benignRaw : String := r#"sorry axiom partial opaque unsafe"#\n'
        "def _benignChar : Char := '\\''\n"
        'def _benignInterp (n : Nat) : String := s!"sorry_text {n}"\n'
        + "\n".join(
            f"theorem {t.split('.', 1)[1]} {EXPECTED_THEOREM_SIGNATURES[t]} := by rfl"
            for t in EXPECTED_THEOREMS
        )
        + "\nend InversePsychophysics\n"
    )
    clean_va = "import QuasimetricHolonomy\n" + "\n".join(f"#print axioms {t}" for t in EXPECTED_THEOREMS) + "\n"
    ok_res = audit_lean_source(clean_lean, clean_va)
    need(ok_res["public_theorem_count"] == 25 and ok_res["domain_theorem_count"] == 18 and ok_res["listsum_lemma_count"] == 7, "ST_POS_FAIL", "positive control failed")

    trivial_true_src = (
        "namespace InversePsychophysics\n"
        + "\n".join(f"theorem {t.split('.', 1)[1]} : True := True.intro" for t in EXPECTED_THEOREMS)
        + "\nend InversePsychophysics\n"
    )
    weakened_sig_src = clean_lean.replace(
        "theorem delta1_delta0_eq_zero {V : Type}",
        "theorem delta1_delta0_eq_zero {V : Type} (hFalse : False)",
        1,
    )

    neg_cases: list[tuple[str, str, str, str]] = [
        ("trivial_true_sig", trivial_true_src, clean_va, "TRIVIAL_THEOREM_SIGNATURE"),
        ("weakened_sig", weakened_sig_src, clean_va, "THEOREM_SIGNATURE_MISMATCH"),
        ("sorry_leak", clean_lean.replace(":= by rfl", ":= sorry", 1), clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("axiom_leak", "axiom fake : False\n" + clean_lean, clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("classical_choice_leak", clean_lean + "\ndef _c := Classical.choice\n", clean_va, "FORBIDDEN_CLASSICAL"),
        ("partial_leak", clean_lean + "\npartial def _p : Nat := 0\n", clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("opaque_leak", clean_lean + "\nopaque _o : Nat := 0\n", clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("unsafe_leak", clean_lean + "\nunsafe def _u : Nat := 0\n", clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("funext_leak", clean_lean.replace(":= by rfl", ":= by funext", 1), clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("grind_leak", clean_lean.replace(":= by rfl", ":= by grind", 1), clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("elab_leak", clean_lean + "\nelab \"x\" : term => pure default\n", clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("syntax_leak", clean_lean + "\nsyntax \"x\" : term\n", clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("interp_sorry_leak", clean_lean + '\ndef _s := s!"ok {sorry}"\n', clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("interp_axiom_leak", clean_lean + '\ndef _m := m!"ok {axiom}"\n', clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("nested_interp_sorry", clean_lean + '\ndef _n := s!"a { s!"b {sorry}" }"\n', clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("escaped_char_smuggle", clean_lean + "\ndef _q := '\\''\ndef _bad := sorry\n", clean_va, "FORBIDDEN_LEAN_KEYWORDS"),
        ("verify_axioms_missing", clean_lean, "\n".join(clean_va.splitlines()[:-1]) + "\n", "VERIFY_AXIOMS_PARITY"),
        ("unclosed_comment", "/- /- unclosed -/\n" + clean_lean, clean_va, "UNCLOSED_BLOCK_COMMENT"),
        ("unterminated_interp", clean_lean + '\ndef _u := s!"unclosed {0\n', clean_va, "UNTERMINATED_INTERP_STRING"),
        ("crlf_leak", clean_lean.replace("\n", "\r\n", 1), clean_va, "CRLF_DETECTED"),
    ]
    caught: list[str] = []
    for label, bad_lean, bad_va, expected_code in neg_cases:
        try:
            audit_lean_source(bad_lean, bad_va)
        except VerificationError as exc:
            need(exc.code == expected_code, "ST_WRONG_CODE", f"{label}: expected {expected_code}, got {exc.code}")
            caught.append(label)
        else:
            raise VerificationError("ST_NEG_SURVIVED", f"adversarial control survived: {label}")

    # Strict JSON negative controls (-0.0, NaN, duplicate key)
    for label, bad_json, expected_code in (
        ("json_neg_zero", '{"x": -0.0}', "JSON_NEGATIVE_ZERO"),
        ("json_nan", '{"x": NaN}', "JSON_NON_FINITE"),
        ("json_dup_key", '{"x": 1, "x": 2}', "JSON_DUPLICATE_KEY"),
    ):
        try:
            strict_json_loads(bad_json, label=label)
        except VerificationError as exc:
            need(exc.code == expected_code, "ST_JSON_CODE", f"{label}: expected {expected_code}, got {exc.code}")
            caught.append(label)
        else:
            raise VerificationError("ST_JSON_SURVIVED", f"JSON negative control survived: {label}")

    # Lakefile extra-key negative control
    with tempfile.TemporaryDirectory(prefix="quasimetric_st_") as td:
        d = Path(td)
        (d / "lean-toolchain").write_text(EXPECTED_TOOLCHAIN + "\n", encoding="utf-8")
        (d / "lakefile.toml").write_text(
            'name = "QuasimetricHolonomy"\nversion = "0.1.0"\n'
            'defaultTargets = ["QuasimetricHolonomy", "VerifyAxioms"]\nmoreLeanArgs = ["--bad"]\n'
            '[[lean_lib]]\nname = "QuasimetricHolonomy"\n[[lean_lib]]\nname = "VerifyAxioms"\n',
            encoding="utf-8",
        )
        (d / "lake-manifest.json").write_text('{"packages": []}\n', encoding="utf-8")
        try:
            audit_project_config(d)
        except VerificationError as exc:
            need(exc.code == "LAKEFILE_EXTRA_KEYS", "ST_LAKE_CODE", f"unexpected lakefile code: {exc.code}")
            caught.append("lakefile_moreLeanArgs")
        else:
            raise VerificationError("ST_LAKE_SURVIVED", "lakefile moreLeanArgs survived")

    return {
        "self_test_passed": True,
        "controls_caught": caught,
        "control_count": len(caught),
    }


def verify_study(study_dir: Path, *, live_lean: bool = False, skip_sha256sums: bool = False) -> dict[str, Any]:
    hygiene = audit_repo_hygiene(study_dir)

    res_path = study_dir / "psychophysics_residual_results.json"
    res_raw = read_regular_bytes(res_path)
    res_obj = strict_json_loads(res_raw.decode("utf-8"), label=res_path.name)
    results_audit = verify_results_json(res_obj)

    lean_dir = study_dir / "lean"
    lean_path = lean_dir / "QuasimetricHolonomy.lean"
    va_path = lean_dir / "VerifyAxioms.lean"
    lean_raw = read_regular_bytes(lean_path)
    va_raw = read_regular_bytes(va_path)
    static_lean = audit_lean_source(lean_raw.decode("utf-8"), va_raw.decode("utf-8"))
    config_audit = audit_project_config(lean_dir)
    live_res = run_live_lean_replay(lean_dir) if live_lean else None
    sums_audit = None if skip_sha256sums else verify_sha256sums(study_dir)

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "passed": True,
        "verification_scope": "live_lean_4_36_0_kernel_and_static" if live_lean else "static_json_hygiene_and_sha256sums",
        "axiom_verification_mode": "live_verify_axioms_exact_profile" if live_lean else "not_run_static_mode",
        "lean_sha256": sha256_bytes(lean_raw),
        "verify_axioms_sha256": sha256_bytes(va_raw),
        "results_json_sha256": sha256_bytes(res_raw),
        "hygiene_audit": hygiene,
        "results_audit": results_audit,
        "static_lean_audit": static_lean,
        "config_audit": config_audit,
        "sha256sums_audit": sums_audit,
        "live_lean": live_res,
    }
    return report


def attach_unsigned_digest(report: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical SHA-256 over the unsigned report object and store as `unsigned_report_sha256`."""
    unsigned = {k: v for k, v in report.items() if k != "unsigned_report_sha256"}
    canon = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    out = dict(unsigned)
    out["unsigned_report_sha256"] = sha256_bytes(canon)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for Dec-04 Inverse Psychophysics & QuasimetricHolonomy.")
    parser.add_argument("--study-dir", type=Path, default=HERE, help="Path to dec04_inverse_psychophysics directory")
    parser.add_argument("--live-lean", action="store_true", help="Run live Lean 4.36.0 lake build, leanchecker --fresh, and VerifyAxioms.lean in isolated temp dir")
    parser.add_argument("--self-test", action="store_true", help="Run built-in R5 adversarial self-tests in addition to verify_study (never skips --live-lean)")
    parser.add_argument("--self-test-only", action="store_true", help="Run only built-in R5 adversarial self-tests (incompatible with --live-lean)")
    parser.add_argument("--json", action="store_true", help="Emit indented canonical JSON output")
    args = parser.parse_args(argv)

    try:
        if args.self_test_only:
            need(not args.live_lean, "CONFLICTING_FLAGS", "--self-test-only cannot be combined with --live-lean")
            out: dict[str, Any] = attach_unsigned_digest({"schema": SCHEMA_VERSION, "passed": True, "self_test": run_self_test()})
        else:
            st_res = run_self_test() if args.self_test else None
            out = verify_study(args.study_dir.resolve(), live_lean=bool(args.live_lean))
            if st_res is not None:
                out["self_test"] = st_res
            out = attach_unsigned_digest(out)
    except VerificationError as exc:
        err = {"schema": SCHEMA_VERSION, "passed": False, "error_code": exc.code, "error": exc.message}
        sys.stdout.write(json.dumps(err, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 1
    except (KeyError, TypeError, ValueError, AttributeError, subprocess.SubprocessError) as exc:
        err = {"schema": SCHEMA_VERSION, "passed": False, "error_code": "RUNTIME_SCHEMA_OR_SUBPROCESS_ERROR", "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(err, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 1

    if args.json:
        sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        sys.stdout.write(json.dumps(out, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
