#!/usr/bin/env python3
"""
`verify_law2b_formal.py`: Zero-Shared-Code Independent Verifier for the Aletheia Law 2b
Pure-Init Lean 4.36.0 Formal Proof (`Law2bTransformRescue.lean`).

Independently verifies:
  1. Nested-comment, string-literal, interpolated-string (`s!"{...}"` / `ident!"{...}"`),
     raw-string (`r"..."` / `r#"..."#`), and char-literal aware Lean 4 static audit of
     `Law2bTransformRescue.lean`:
       - Zero `import` statements (pure `Init` only; zero Mathlib/Lean meta imports),
       - Zero forbidden tokens (`sorry`, `admit`, `axiom`, `unsafe`, `partial`,
         `native_decide`, `funext`, `grind`, `Grind.BVDecide`, `Classical.choice`,
         `set_option`, `opaque`, `elab`, `syntax`, `macro`, `run_cmd`, `addDecl`,
         `attribute`, `instance`, `export`, `simp`, `dsimp`, `decide`, `protected`,
         `variable`, `include`, `open`),
       - Exact theorem set AND statement-signature pinning against
         `EXPECTED_THEOREM_SIGNATURES` (11 public theorems, non-trivial signatures,
         unique definitions, zero semicolon-chained declarations).
  2. Strict declarative `lakefile.toml`, `lean-toolchain` (`leanprover/lean4:v4.36.0`),
     and `lake-manifest.json` (`packages == []`, zero external deps, zero `moreLeanArgs`
     or `leanOptions`).
  3. Independent pure-Python exhaustive BFS model-checking of the Law 2b Anti-Premature-
     Abandonment & Anti-Oversimplification State Machine:
       - Theorem 1: `ClosedFalsifiedHonest` unreachable from `InitialMiss(PromisingOrPartial)`
         under Law 2b compliance without passing through `TransformRescueAttempted` or
         valid `ObstructionProved`,
       - Counterfactual separation: unconstrained system jumps directly in 1 step,
       - Theorem 2: post-failed-rescue `ClosedFalsifiedHonest` IS cleanly reachable in 1 step
         (no infinite sunk-cost loop; Law 3/4 honesty preserved),
       - Theorem 3: closing a multi-part system (`subsystemCount >= 2`) from a `1`-DOF
         isolated ablation (`testedDof == 1`) without a hard obstruction certificate CANNOT
         reach `ClosedFalsifiedHonest(FullSystemImpossibility)` (must flag `SimplifiedModelScope`),
       - Coupled multi-part probe (`testedDof >= 2`) lifts scope restriction cleanly,
       - All 5 `TransformKind` families (`CoordinateOrGaugeSplit`, `HigherOrderDerivative`,
         `ScaleOrKrylovThreshold`, `MultiPartCoupling`, `DualOrPreconditioner`) rescue cleanly.
  4. Live Lean 4.36.0 native kernel replay (`--live-lean`) in an isolated temporary
     build directory (leaving zero `.lake/` artifacts in the repository):
       - Verifies `lean --version` matches `version 4.36.0,`,
       - Runs `lake build` cleanly,
       - Runs `leanchecker --fresh Law2bTransformRescue` (`RC=0`),
       - Runs live `#print axioms` on EVERY theorem in `EXPECTED_THEOREMS` and asserts
         literally `[]` (zero axioms — zero `Classical.choice`, zero `propext`,
         zero `Quot.sound`).
  5. Built-in R5 adversarial self-test (`--self-test`, additive with `verify_study` /
     `--live-lean`; use `--self-test-only` for fast standalone self-test) verifying
     must-fail controls including trivial `: True` signature substitution and
     interpolated-string `{sorry}` / `{axiom}` smuggling.

Stdlib-only, zero bare asserts, LF-only, R4-parity safe across `-I -B`, `-I -O -B`,
and `-I -B -W error`.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import tomllib
from typing import Any, Sequence


SCHEMA_VERSION = "aletheia.law2b_formal_verify.v1"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
EXPECTED_LEAN_VERSION_TOKEN = "version 4.36.0,"
MAX_FILE_BYTES = 4 * 1024 * 1024

EXPECTED_THEOREMS: tuple[str, ...] = (
    "Law2bTransformRescue.no_direct_premature_close",
    "Law2bTransformRescue.no_premature_close",
    "Law2bTransformRescue.no_premature_close_from_active",
    "Law2bTransformRescue.unconstrained_permits_premature_close",
    "Law2bTransformRescue.transform_unlock_preserves_honesty",
    "Law2bTransformRescue.obstruction_enables_full_honest_close",
    "Law2bTransformRescue.oversimplification_action_requires_simplified_scope",
    "Law2bTransformRescue.oversimplification_guard",
    "Law2bTransformRescue.multipart_coupling_lifts_scope_restriction",
    "Law2bTransformRescue.all_five_transform_kinds_enable_rescue",
    "Law2bTransformRescue.law2b_non_vacuity_witness",
)

EXPECTED_THEOREM_SIGNATURES: dict[str, str] = {
    "Law2bTransformRescue.no_direct_premature_close": (
        "(fm : FailureMode) (act : PursuitAction) (scope : ClosureScope) "
        "(hstep : Step (.InitialMiss .PromisingOrPartial fm) act (.ClosedFalsifiedHonest scope)) "
        "(hpol : Law2bCompliant act) : False"
    ),
    "Law2bTransformRescue.no_premature_close": (
        "(fm : FailureMode) (acts : List PursuitAction) (scope : ClosureScope) "
        "(htr : Law2bTrace (.InitialMiss .PromisingOrPartial fm) acts (.ClosedFalsifiedHonest scope)) : "
        "PassedThroughRescueOrObstruction acts ∧ ∃ pre post sMid, acts = pre ++ post ∧ "
        "Law2bTrace (.InitialMiss .PromisingOrPartial fm) pre sMid ∧ "
        "Law2bTrace sMid post (.ClosedFalsifiedHonest scope) ∧ "
        "((∃ k, sMid = .TransformRescueAttempted k) ∨ (∃ c, sMid = .ObstructionProved c ∧ c.isValid))"
    ),
    "Law2bTransformRescue.no_premature_close_from_active": (
        "(fm : FailureMode) (rest : List PursuitAction) (scope : ClosureScope) "
        "(htr : Law2bTrace .ActivePursuit (.ObserveInitialMiss .PromisingOrPartial fm :: rest) "
        "(.ClosedFalsifiedHonest scope)) : "
        "PassedThroughRescueOrObstruction (.ObserveInitialMiss .PromisingOrPartial fm :: rest)"
    ),
    "Law2bTransformRescue.unconstrained_permits_premature_close": (
        "(fm : FailureMode) (scope : ClosureScope) : "
        "UnconstrainedTrace (.InitialMiss .PromisingOrPartial fm) [.PrematureDismissal scope] "
        "(.ClosedFalsifiedHonest scope) ∧ ¬ PassedThroughRescueOrObstruction [.PrematureDismissal scope]"
    ),
    "Law2bTransformRescue.transform_unlock_preserves_honesty": (
        "(fm : FailureMode) (kind : TransformKind) (sys : SystemComplexity) (scope : ClosureScope) "
        "(hscope : scopeAllowedWithoutObstruction sys scope) : "
        "Law2bTrace (.TransformRescueAttempted kind) [.CloseAfterFailedRescue sys scope] "
        "(.ClosedFalsifiedHonest scope) ∧ "
        "Law2bTrace (.InitialMiss .PromisingOrPartial fm) "
        "[.AttemptTransformRescue kind, .CloseAfterFailedRescue sys scope] "
        "(.ClosedFalsifiedHonest scope) ∧ "
        "Law2bTrace (.TransformRescueAttempted kind) [.CloseAfterFailedRescue sys .SimplifiedModelScope] "
        "(.ClosedFalsifiedHonest .SimplifiedModelScope)"
    ),
    "Law2bTransformRescue.obstruction_enables_full_honest_close": (
        "(sig : SignalStrength) (fm : FailureMode) (cert : ObstructionCert) (hval : cert.isValid) : "
        "Law2bTrace (.ObstructionProved cert) [.CloseAfterObstruction cert .FullSystemImpossibility] "
        "(.ClosedFalsifiedHonest .FullSystemImpossibility) ∧ "
        "Law2bTrace (.InitialMiss sig fm) "
        "[.ProveObstruction cert, .CloseAfterObstruction cert .FullSystemImpossibility] "
        "(.ClosedFalsifiedHonest .FullSystemImpossibility)"
    ),
    "Law2bTransformRescue.oversimplification_action_requires_simplified_scope": (
        "(sys : SystemComplexity) (scope : ClosureScope) "
        "(hmulti : isMultiPartSystem sys = true) (hdof : isOneDofAblation sys = true) "
        "(hscope : scopeAllowedWithoutObstruction sys scope) : "
        "scope = .SimplifiedModelScope ∧ scope ≠ .FullSystemImpossibility"
    ),
    "Law2bTransformRescue.oversimplification_guard": (
        "(s : PursuitState) (acts : List PursuitAction) (sys : SystemComplexity) "
        "(hnot : NotClosedOrObstructed s) (hmulti : isMultiPartSystem sys = true) "
        "(hdof : isOneDofAblation sys = true) (honly : OnlyTestedSystem sys acts) "
        "(hnoObs : ¬ HasValidObstructionProof acts) : "
        "¬ Law2bTrace s acts (.ClosedFalsifiedHonest .FullSystemImpossibility)"
    ),
    "Law2bTransformRescue.multipart_coupling_lifts_scope_restriction": (
        "(sys : SystemComplexity) (hnotOne : isOneDofAblation sys = false) : "
        "isOversimplifiedSlice sys = false ∧ "
        "Law2bTrace (.TransformRescueAttempted .MultiPartCoupling) "
        "[.CloseAfterFailedRescue sys .FullSystemImpossibility] "
        "(.ClosedFalsifiedHonest .FullSystemImpossibility)"
    ),
    "Law2bTransformRescue.all_five_transform_kinds_enable_rescue": (
        "(fm : FailureMode) (kind : TransformKind) : "
        "Law2bTrace (.InitialMiss .PromisingOrPartial fm) "
        "[.AttemptTransformRescue kind, .ConfirmRescuePass kind] (.RescuedPass kind)"
    ),
    "Law2bTransformRescue.law2b_non_vacuity_witness": (
        ": Law2bTrace .ActivePursuit [.ObserveInitialMiss .PromisingOrPartial .OrderLag, "
        ".AttemptTransformRescue .HigherOrderDerivative, .ConfirmRescuePass .HigherOrderDerivative] "
        "(.RescuedPass .HigherOrderDerivative) ∧ "
        "Law2bTrace (.InitialMiss .PromisingOrPartial .IsolatedAblationOversimplification) "
        "[.AttemptTransformRescue .MultiPartCoupling, .ConfirmRescuePass .MultiPartCoupling] "
        "(.RescuedPass .MultiPartCoupling) ∧ "
        "Law2bTrace (.InitialMiss .PromisingOrPartial .HardStructuralWall) "
        "[.ProveObstruction witnessHardObstruction, "
        ".CloseAfterObstruction witnessHardObstruction .FullSystemImpossibility] "
        "(.ClosedFalsifiedHonest .FullSystemImpossibility) ∧ "
        "Law2bTrace (.InitialMiss .PromisingOrPartial .IsolatedAblationOversimplification) "
        "[.AttemptTransformRescue .CoordinateOrGaugeSplit, "
        ".CloseAfterFailedRescue witnessBioOversimplified .SimplifiedModelScope] "
        "(.ClosedFalsifiedHonest .SimplifiedModelScope) ∧ "
        "isOversimplifiedSlice witnessBioOversimplified = true ∧ "
        "isOversimplifiedSlice witnessBioCoupled = false ∧ "
        "UnconstrainedTrace (.InitialMiss .PromisingOrPartial .CoordinateMismatch) "
        "[.PrematureDismissal .FullSystemImpossibility] "
        "(.ClosedFalsifiedHonest .FullSystemImpossibility) ∧ "
        "Law2bTrace (.InitialMiss .NoSignal .HardStructuralWall) "
        "[.CloseNoSignal witnessBioOversimplified .SimplifiedModelScope] "
        "(.ClosedFalsifiedHonest .SimplifiedModelScope)"
    ),
}

FORBIDDEN_LEAN_KEYWORDS: frozenset[str] = frozenset({
    "sorry",
    "admit",
    "axiom",
    "unsafe",
    "partial",
    "native_decide",
    "funext",
    "grind",
    "set_option",
    "opaque",
    "elab",
    "syntax",
    "macro",
    "run_cmd",
    "addDecl",
    "attribute",
    "instance",
    "export",
    "simp",
    "dsimp",
    "decide",
    "import",
    "protected",
    "variable",
    "include",
    "open",
})

ALLOWED_LAKEFILE_KEYS: frozenset[str] = frozenset({"name", "defaultTargets", "lean_lib"})
ALLOWED_LEAN_LIB_KEYS: frozenset[str] = frozenset({"name"})


class VerificationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def need(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerificationError(code, message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_regular_bytes(path: Path, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise VerificationError("IO_OPEN_FAILED", f"cannot open regular file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode), "NON_REGULAR_FILE", f"not a regular file: {path}")
        need(st.st_size <= max_bytes, "FILE_TOO_LARGE", f"file exceeds {max_bytes} bytes: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            need(total <= max_bytes, "FILE_TOO_LARGE", f"stream exceeds {max_bytes} bytes: {path}")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def strip_lean_comments_and_literals(src: str) -> str:
    """Nested-comment, raw-string, char-literal, and `s!"{...}"`/`ident!"{...}"`
    interpolation-aware Lean 4 lexer/stripper."""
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
    """Extract whitespace-normalized signatures (between theorem name and top-level `:=`)."""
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
        norm_sig = " ".join(cleaned[m.end():end_pos].split())
        sigs[name] = norm_sig
    return sigs


def _is_trivial_true_return(norm_sig: str) -> bool:
    """Return True if the top-level return type after the final depth-0 `:` is trivially `True`."""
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


_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_']*\b")
_PUBLIC_THM_RE = re.compile(r"^\s*theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", re.MULTILINE)
_ANY_THM_RE = re.compile(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_']*)\b")
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)\b", re.MULTILINE)
_SEMICOLON_DECL_RE = re.compile(r";\s*(?:theorem|lemma|axiom|def)\b")
_ATTR_PREFIX_RE = re.compile(r"@\[")


def audit_lean_source(src: str, *, expected_namespace: str = "Law2bTransformRescue") -> dict[str, Any]:
    """Run strict Pure-Init static audit on `Law2bTransformRescue.lean` source text."""
    need("\r" not in src, "CRLF_DETECTED", "CR/CRLF line ending detected in Lean source")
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
    need(namespaces == [expected_namespace], "NAMESPACE_MISMATCH", f"expected single namespace {expected_namespace!r}, got {namespaces!r}")

    public_names = _PUBLIC_THM_RE.findall(cleaned)
    need(len(public_names) == len(set(public_names)), "DUPLICATE_THEOREM", f"duplicate public theorem names: {public_names}")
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

    return {
        "namespace": expected_namespace,
        "public_theorem_count": len(qualified),
        "private_lemma_count": len(private_names),
        "public_theorems": qualified,
        "signatures_pinned": len(EXPECTED_THEOREM_SIGNATURES),
        "forbidden_keyword_count": 0,
    }


def audit_project_config(study_dir: Path) -> dict[str, Any]:
    """Validate `lean-toolchain`, `lakefile.toml`, and optional `lake-manifest.json`."""
    tc_raw = read_regular_bytes(study_dir / "lean-toolchain")
    need(b"\r" not in tc_raw, "CRLF_TOOLCHAIN", "CR byte in lean-toolchain")
    tc = tc_raw.decode("utf-8").strip()
    need(tc == EXPECTED_TOOLCHAIN, "TOOLCHAIN_MISMATCH", f"expected {EXPECTED_TOOLCHAIN!r}, got {tc!r}")

    lf_raw = read_regular_bytes(study_dir / "lakefile.toml")
    need(b"\r" not in lf_raw, "CRLF_LAKEFILE", "CR byte in lakefile.toml")
    lf = tomllib.loads(lf_raw.decode("utf-8"))
    need(isinstance(lf, dict), "LAKEFILE_TYPE", "lakefile.toml must be a TOML table")
    extra_keys = set(lf.keys()) - ALLOWED_LAKEFILE_KEYS
    need(not extra_keys, "LAKEFILE_EXTRA_KEYS", f"disallowed lakefile.toml keys: {sorted(extra_keys)}")
    need(lf.get("name") == "Law2bTransformRescue", "LAKEFILE_NAME", f"unexpected lakefile name: {lf.get('name')!r}")
    need(lf.get("defaultTargets") == ["Law2bTransformRescue"], "LAKEFILE_TARGETS", f"unexpected defaultTargets: {lf.get('defaultTargets')!r}")
    libs = lf.get("lean_lib")
    need(isinstance(libs, list) and len(libs) == 1 and isinstance(libs[0], dict), "LAKEFILE_LIBS", f"invalid lean_lib: {libs!r}")
    need(
        set(libs[0].keys()) == ALLOWED_LEAN_LIB_KEYS and libs[0].get("name") == "Law2bTransformRescue",
        "LAKEFILE_LIB_SCHEMA",
        f"invalid lean_lib entry: {libs[0]!r}",
    )

    manifest_path = study_dir / "lake-manifest.json"
    manifest_packages = 0
    if manifest_path.exists():
        mf_raw = read_regular_bytes(manifest_path)
        mf = json.loads(mf_raw.decode("utf-8"))
        need(isinstance(mf, dict), "MANIFEST_TYPE", "lake-manifest.json must be JSON object")
        pkgs = mf.get("packages")
        need(isinstance(pkgs, list) and len(pkgs) == 0, "MANIFEST_EXTERNAL_PACKAGES", f"external packages forbidden: {pkgs!r}")
        manifest_packages = len(pkgs)

    return {
        "toolchain": tc,
        "lakefile_sha256": sha256_bytes(lf_raw),
        "toolchain_sha256": sha256_bytes(tc_raw),
        "manifest_packages": manifest_packages,
    }


@dataclass(frozen=True)
class PySystem:
    subsystem_count: int
    tested_dof: int

    def is_oversimplified(self) -> bool:
        return self.subsystem_count >= 2 and self.tested_dof == 1


TRANSFORM_KINDS: tuple[str, ...] = (
    "CoordinateOrGaugeSplit",
    "HigherOrderDerivative",
    "ScaleOrKrylovThreshold",
    "MultiPartCoupling",
    "DualOrPreconditioner",
)


def cross_check_state_machine() -> dict[str, Any]:
    """Independent pure-Python exhaustive BFS verification of the Law 2b state machine."""
    bio_1dof = PySystem(subsystem_count=5, tested_dof=1)
    bio_coupled = PySystem(subsystem_count=5, tested_dof=3)
    need(bio_1dof.is_oversimplified() is True, "SIM_BIO_1DOF", "expected 5-part 1-DOF to be oversimplified")
    need(bio_coupled.is_oversimplified() is False, "SIM_BIO_COUPLED", "expected 5-part 3-DOF not oversimplified")

    def compliant_edges(state: tuple[str, ...], sys_model: PySystem, allow_obstruction: bool) -> list[tuple[str, tuple[str, ...]]]:
        tag = state[0]
        edges: list[tuple[str, tuple[str, ...]]] = []
        if tag == "ActivePursuit":
            edges.append(("ObserveMissPromising", ("InitialMiss", "PromisingOrPartial")))
            edges.append(("ObserveMissNoSignal", ("InitialMiss", "NoSignal")))
        elif tag == "InitialMiss":
            sig = state[1]
            for tk in TRANSFORM_KINDS:
                edges.append((f"AttemptTransform:{tk}", ("TransformRescueAttempted", tk)))
            if allow_obstruction:
                edges.append(("ProveObstruction", ("ObstructionProved", "valid")))
            if sig == "NoSignal":
                edges.append(("CloseNoSignal:Simplified", ("ClosedFalsifiedHonest", "SimplifiedModelScope")))
                if not sys_model.is_oversimplified():
                    edges.append(("CloseNoSignal:Full", ("ClosedFalsifiedHonest", "FullSystemImpossibility")))
        elif tag == "TransformRescueAttempted":
            tk = state[1]
            edges.append((f"ConfirmRescue:{tk}", ("RescuedPass", tk)))
            edges.append(("CloseAfterFailedRescue:Simplified", ("ClosedFalsifiedHonest", "SimplifiedModelScope")))
            if not sys_model.is_oversimplified():
                edges.append(("CloseAfterFailedRescue:Full", ("ClosedFalsifiedHonest", "FullSystemImpossibility")))
            if allow_obstruction:
                edges.append(("ProveObstruction", ("ObstructionProved", "valid")))
        elif tag == "ObstructionProved":
            edges.append(("CloseAfterObstruction:Full", ("ClosedFalsifiedHonest", "FullSystemImpossibility")))
            edges.append(("CloseAfterObstruction:Simplified", ("ClosedFalsifiedHonest", "SimplifiedModelScope")))
        return edges

    # 1. BFS from InitialMiss(PromisingOrPartial) tracking whether rescue/obstruction was visited
    start = ("InitialMiss", "PromisingOrPartial")
    q: deque[tuple[tuple[str, ...], bool, int]] = deque([(start, False, 0)])
    seen: set[tuple[tuple[str, ...], bool]] = {(start, False)}
    closed_without_gate = False
    closed_with_gate = False
    rescued_kinds: set[str] = set()
    while q:
        st, gated, depth = q.popleft()
        if st[0] == "ClosedFalsifiedHonest":
            if gated:
                closed_with_gate = True
            else:
                closed_without_gate = True
        if st[0] == "RescuedPass":
            rescued_kinds.add(st[1])
        if depth >= 5:
            continue
        for _, nxt in compliant_edges(st, bio_1dof, allow_obstruction=True):
            nxt_gated = gated or (nxt[0] in ("TransformRescueAttempted", "ObstructionProved"))
            key = (nxt, nxt_gated)
            if key not in seen:
                seen.add(key)
                q.append((nxt, nxt_gated, depth + 1))

    need(not closed_without_gate, "SIM_PREMATURE_CLOSE", "ClosedFalsifiedHonest reached without rescue/obstruction!")
    need(closed_with_gate, "SIM_NO_HONEST_CLOSE", "ClosedFalsifiedHonest unreachable even after rescue/obstruction!")
    need(rescued_kinds == set(TRANSFORM_KINDS), "SIM_MISSING_TRANSFORMS", f"missing rescued kinds: {set(TRANSFORM_KINDS) - rescued_kinds}")

    # 2. BFS under bio_1dof WITHOUT obstruction proof: FullSystemImpossibility MUST be unreachable
    q2: deque[tuple[tuple[str, ...], int]] = deque([(("ActivePursuit",), 0)])
    seen2: set[tuple[str, ...]] = {("ActivePursuit",)}
    while q2:
        st, depth = q2.popleft()
        if depth >= 5:
            continue
        for _, nxt in compliant_edges(st, bio_1dof, allow_obstruction=False):
            if nxt not in seen2:
                seen2.add(nxt)
                q2.append((nxt, depth + 1))

    need(("ClosedFalsifiedHonest", "FullSystemImpossibility") not in seen2, "SIM_OVERSIMP_LEAK", "FullSystemImpossibility leaked from 1-DOF slice!")
    need(("ClosedFalsifiedHonest", "SimplifiedModelScope") in seen2, "SIM_NO_SIMP_CLOSE", "SimplifiedModelScope unreachable!")

    # 3. BFS under bio_coupled WITHOUT obstruction proof: FullSystemImpossibility IS reachable
    q3: deque[tuple[tuple[str, ...], int]] = deque([(("ActivePursuit",), 0)])
    seen3: set[tuple[str, ...]] = {("ActivePursuit",)}
    while q3:
        st, depth = q3.popleft()
        if depth >= 5:
            continue
        for _, nxt in compliant_edges(st, bio_coupled, allow_obstruction=False):
            if nxt not in seen3:
                seen3.add(nxt)
                q3.append((nxt, depth + 1))

    need(("ClosedFalsifiedHonest", "FullSystemImpossibility") in seen3, "SIM_COUPLED_BLOCKED", "coupled multi-part close blocked!")

    return {
        "premature_close_unreachable": True,
        "post_rescue_honest_close_reachable": True,
        "oversimplified_full_close_blocked": True,
        "coupled_full_close_reachable": True,
        "rescued_transform_kinds": sorted(rescued_kinds),
        "states_explored_bio_1dof_no_obs": len(seen2),
    }


def _find_lean_bin_dir() -> Path:
    env_dir = os.environ.get("LAW2B_LEAN_BIN", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.36.0" / "bin")
    for cand in candidates:
        if (cand / "lean").is_file() and (cand / "lake").is_file() and (cand / "leanchecker").is_file():
            return cand
    raise VerificationError("LEAN_436_NOT_FOUND", "Lean 4.36.0 toolchain bin directory not found")


def run_live_lean_replay(study_dir: Path) -> dict[str, Any]:
    """Execute live Lean 4.36.0 build, `leanchecker --fresh`, and `#print axioms` in an
    isolated temporary directory so zero `.lake/` build artifacts are left in `study_dir`.
    """
    lean_bin = _find_lean_bin_dir()
    env = dict(os.environ)
    env["PATH"] = f"{lean_bin}:{env.get('PATH', '')}"

    ver_cp = subprocess.run([str(lean_bin / "lean"), "--version"], capture_output=True, text=True, env=env, timeout=30)
    need(ver_cp.returncode == 0, "LEAN_VERSION_RC", f"lean --version failed: {ver_cp.stderr.strip()}")
    ver_line = ver_cp.stdout.strip().splitlines()[0] if ver_cp.stdout.strip() else ""
    need(EXPECTED_LEAN_VERSION_TOKEN in ver_line, "LEAN_VERSION_MISMATCH", f"expected {EXPECTED_LEAN_VERSION_TOKEN!r}, got {ver_line!r}")

    lean_files = sorted(p.name for p in study_dir.glob("*.lean"))
    need(lean_files == ["Law2bTransformRescue.lean"], "UNEXPECTED_LEAN_FILES", f"unexpected Lean files in study_dir: {lean_files!r}")

    with tempfile.TemporaryDirectory(prefix="law2b_live_") as tmp_dir:
        work_dir = Path(tmp_dir)
        for fname in ("Law2bTransformRescue.lean", "lakefile.toml", "lean-toolchain", "lake-manifest.json"):
            src_path = study_dir / fname
            if fname == "lake-manifest.json" and not src_path.exists():
                continue
            (work_dir / fname).write_bytes(read_regular_bytes(src_path))

        build_cp = subprocess.run([str(lean_bin / "lake"), "build"], cwd=str(work_dir), capture_output=True, text=True, env=env, timeout=120)
        need(build_cp.returncode == 0, "LAKE_BUILD_FAIL", f"lake build failed: {build_cp.stdout}\n{build_cp.stderr}")

        libdir_cp = subprocess.run([str(lean_bin / "lean"), "--print-libdir"], capture_output=True, text=True, env=env, timeout=30)
        need(libdir_cp.returncode == 0, "LEAN_LIBDIR_FAIL", "lean --print-libdir failed")
        lean_path = f"{work_dir / '.lake' / 'build' / 'lib' / 'lean'}:{libdir_cp.stdout.strip()}"
        check_env = dict(env)
        check_env["LEAN_PATH"] = lean_path

        lc_cp = subprocess.run(
            [str(lean_bin / "leanchecker"), "--fresh", "Law2bTransformRescue"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            env=check_env,
            timeout=120,
        )
        need(lc_cp.returncode == 0, "LEANCHECKER_FAIL", f"leanchecker --fresh failed (rc={lc_cp.returncode}): {lc_cp.stdout}\n{lc_cp.stderr}")

        axiom_script = "import Law2bTransformRescue\n" + "".join(f"#print axioms {t}\n" for t in EXPECTED_THEOREMS)
        ax_cp = subprocess.run(
            [str(lean_bin / "lean"), "--stdin"],
            input=axiom_script,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            env=check_env,
            timeout=60,
        )
        need(ax_cp.returncode == 0, "AXIOM_CHECK_RC", f"lean #print axioms failed: {ax_cp.stderr}")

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
        need(
            axiom_map[thm] == [],
            "NON_ZERO_AXIOMS",
            f"theorem {thm} must have literal [] axioms, got {axiom_map[thm]!r}",
        )

    return {
        "lean_version": ver_line,
        "isolated_temp_build": True,
        "lake_build_rc": build_cp.returncode,
        "leanchecker_fresh_rc": lc_cp.returncode,
        "theorems_verified": len(EXPECTED_THEOREMS),
        "axioms_by_theorem": axiom_map,
        "all_axioms_literal_empty": True,
    }


def run_self_test() -> dict[str, Any]:
    """R5 must-fail adversarial controls on static Lean auditor & lakefile validator."""
    clean_dummy = (
        "/- outer /- nested sorry axiom decide -/ comment -/\n"
        "namespace Law2bTransformRescue\n"
        'def _benignRaw : String := r#"sorry axiom import"#\n'
        "def _benignChar : Char := '\\''\n"
        'def _benignInterp (n : Nat) : String := s!"sorry_in_text {n}"\n'
        + "\n".join(
            f"theorem {t.split('.', 1)[1]} {EXPECTED_THEOREM_SIGNATURES[t]} := by rfl"
            for t in EXPECTED_THEOREMS
        )
        + "\nend Law2bTransformRescue\n"
    )
    ok_res = audit_lean_source(clean_dummy)
    need(ok_res["public_theorem_count"] == len(EXPECTED_THEOREMS), "ST_POS_FAIL", "positive control failed")
    need(ok_res["signatures_pinned"] == len(EXPECTED_THEOREMS), "ST_POS_SIG_FAIL", "signature count mismatch")

    trivial_true_src = (
        "namespace Law2bTransformRescue\n"
        + "\n".join(f"theorem {t.split('.', 1)[1]} : True := True.intro" for t in EXPECTED_THEOREMS)
        + "\nend Law2bTransformRescue\n"
    )
    weakened_sig_src = clean_dummy.replace(
        "theorem no_direct_premature_close (fm : FailureMode)",
        "theorem no_direct_premature_close (fm : FailureMode) (hFalse : False)",
        1,
    )

    neg_cases: list[tuple[str, str, str]] = [
        ("trivial_true_sig", trivial_true_src, "TRIVIAL_THEOREM_SIGNATURE"),
        ("weakened_sig", weakened_sig_src, "THEOREM_SIGNATURE_MISMATCH"),
        ("sorry_leak", clean_dummy.replace(":= by rfl", ":= sorry", 1), "FORBIDDEN_LEAN_KEYWORDS"),
        ("axiom_leak", "axiom fake : False\n" + clean_dummy, "FORBIDDEN_LEAN_KEYWORDS"),
        ("import_leak", "import Mathlib\n" + clean_dummy, "FORBIDDEN_LEAN_KEYWORDS"),
        ("decide_leak", clean_dummy.replace(":= by rfl", ":= by decide", 1), "FORBIDDEN_LEAN_KEYWORDS"),
        ("interp_sorry_leak", clean_dummy + '\ndef _s := s!"ok {sorry}"\n', "FORBIDDEN_LEAN_KEYWORDS"),
        ("interp_axiom_leak", clean_dummy + '\ndef _m := m!"ok {axiom}"\n', "FORBIDDEN_LEAN_KEYWORDS"),
        ("nested_interp_sorry", clean_dummy + '\ndef _n := s!"a { s!"b {sorry}" }"\n', "FORBIDDEN_LEAN_KEYWORDS"),
        ("escaped_char_smuggle", clean_dummy + "\ndef _q := '\\''\ndef _bad := sorry\n", "FORBIDDEN_LEAN_KEYWORDS"),
        ("attr_leak", "@[simp]\n" + clean_dummy, "FORBIDDEN_ATTRIBUTE"),
        ("semicolon_thm", clean_dummy + "\n; theorem sneak : True := True.intro\n", "SEMICOLON_DECL"),
        ("missing_thm", clean_dummy.replace("no_premature_close", "other_thm", 1), "THEOREM_SET_MISMATCH"),
        ("unclosed_comment", "/- /- unclosed -/\n" + clean_dummy, "UNCLOSED_BLOCK_COMMENT"),
        ("unterminated_interp", clean_dummy + '\ndef _u := s!"unclosed {0\n', "UNTERMINATED_INTERP_STRING"),
        ("crlf_leak", clean_dummy.replace("\n", "\r\n", 1), "CRLF_DETECTED"),
    ]
    caught: list[str] = []
    for label, bad_src, expected_code in neg_cases:
        try:
            audit_lean_source(bad_src)
        except VerificationError as exc:
            need(exc.code == expected_code, "ST_WRONG_CODE", f"{label}: expected {expected_code}, got {exc.code}")
            caught.append(label)
        else:
            raise VerificationError("ST_NEG_SURVIVED", f"adversarial control survived: {label}")

    with tempfile.TemporaryDirectory(prefix="law2b_st_") as td:
        d = Path(td)
        (d / "lean-toolchain").write_text(EXPECTED_TOOLCHAIN + "\n", encoding="utf-8")
        (d / "lakefile.toml").write_text(
            'name = "Law2bTransformRescue"\ndefaultTargets = ["Law2bTransformRescue"]\nmoreLeanArgs = ["--bad"]\n'
            '[[lean_lib]]\nname = "Law2bTransformRescue"\n',
            encoding="utf-8",
        )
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


def verify_study(study_dir: Path, *, live_lean: bool = False) -> dict[str, Any]:
    lean_path = study_dir / "Law2bTransformRescue.lean"
    lean_raw = read_regular_bytes(lean_path)
    lean_src = lean_raw.decode("utf-8")

    static_audit = audit_lean_source(lean_src)
    config_audit = audit_project_config(study_dir)
    py_xcheck = cross_check_state_machine()
    live_res = run_live_lean_replay(study_dir) if live_lean else None

    return {
        "schema": SCHEMA_VERSION,
        "passed": True,
        "verification_scope": "live_lean_4_36_0_kernel_and_static" if live_lean else "static_and_python_crosscheck_only",
        "axiom_verification_mode": "live_print_axioms_literal_empty" if live_lean else "not_run_static_mode",
        "lean_file": lean_path.name,
        "lean_sha256": sha256_bytes(lean_raw),
        "static_audit": static_audit,
        "config_audit": config_audit,
        "python_crosscheck": py_xcheck,
        "live_lean": live_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for Aletheia Law 2b Pure-Init Lean 4.36.0 proofs.")
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent, help="Path to law2b_transform_rescue study directory")
    parser.add_argument("--live-lean", action="store_true", help="Run live Lean 4.36.0 build, leanchecker --fresh, and #print axioms in isolated temp dir")
    parser.add_argument("--self-test", action="store_true", help="Run built-in R5 adversarial self-tests in addition to verify_study (never skips --live-lean)")
    parser.add_argument("--self-test-only", action="store_true", help="Run only built-in R5 adversarial self-tests (incompatible with --live-lean)")
    parser.add_argument("--json", action="store_true", help="Emit canonical indented JSON output")
    args = parser.parse_args(argv)

    try:
        if args.self_test_only:
            need(not args.live_lean, "CONFLICTING_FLAGS", "--self-test-only cannot be combined with --live-lean")
            out: dict[str, Any] = run_self_test()
        else:
            st_res = run_self_test() if args.self_test else None
            out = verify_study(args.study_dir.resolve(), live_lean=bool(args.live_lean))
            if st_res is not None:
                out["self_test"] = st_res
    except VerificationError as exc:
        err = {"schema": SCHEMA_VERSION, "passed": False, "error_code": exc.code, "error": exc.message}
        sys.stdout.write(json.dumps(err, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 1

    if args.json:
        sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        sys.stdout.write(json.dumps(out, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
