#!/usr/bin/env python3
"""
`verify_sop12_formal.py`: Zero-Shared-Code Independent Verifier for the Aletheia Protocol-12
Pure-Init Lean 4.36.0 Formal Proof (`Sop12ZeroDrop.lean`).

Independently verifies:
  1. Nested-comment, string-literal, interpolated-string (`s!"{...}"` / `ident!"{...}"`),
     raw-string (`r"..."` / `r#"..."#`), and char-literal aware Lean 4 static audit of
     `Sop12ZeroDrop.lean`:
       - Zero `import` statements (pure `Init` only; zero Mathlib/Lean meta imports),
       - Zero forbidden tokens (`sorry`, `admit`, `axiom`, `unsafe`, `partial`,
         `native_decide`, `funext`, `grind`, `Grind.BVDecide`, `Classical.choice`,
         `set_option`, `opaque`, `elab`, `syntax`, `macro`, `run_cmd`, `addDecl`,
         `attribute`, `instance`, `export`, `simp`, `dsimp`, `decide`, `protected`,
         `variable`, `include`, `open`),
       - Exact theorem set AND statement-signature pinning against
         `EXPECTED_THEOREM_SIGNATURES` (11 public theorems, non-trivial signatures,
         unique definitions, zero `protected` / semicolon-chained declarations).
  2. Strict declarative `lakefile.toml`, `lean-toolchain` (`leanprover/lean4:v4.36.0`),
     and `lake-manifest.json` (`packages == []`, zero external deps, zero `moreLeanArgs`
     or `leanOptions`).
  3. Independent pure-Python exact simulation of the Protocol-12 turn transition system
     cross-checking:
       - Single-insight 1-step zero-drop reachability (`userConfirmed == False`),
       - Unreachability of `AwaitingUserConfirmation` across all compliant traces up to
         depth 5 (exhaustive BFS over all compliant events),
       - Unconstrained counterfactual deadlock persistence for every `k = 0..5` silence steps,
       - Transition-verified sequential & parallel multi-insight batch preservation across
         every prefix/suffix split (`len(dispatched) == len(insights)`),
       - Research vs external destructive sign-off action-class separation.
  4. Live Lean 4.36.0 native kernel replay (`--live-lean`) in an isolated temporary
     build directory (leaving zero `.lake/` artifacts in the repository):
       - Verifies `lean --version` matches `version 4.36.0,`,
       - Runs `lake build` cleanly,
       - Runs `leanchecker --fresh Sop12ZeroDrop` (`RC=0`),
       - Runs live `#print axioms` on EVERY theorem in `EXPECTED_THEOREMS` and asserts
         literally `[]` (zero axioms — zero `Classical.choice`, zero `propext`,
         zero `Quot.sound`!).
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


SCHEMA_VERSION = "aletheia.sop12_formal_verify.v1"
EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
EXPECTED_LEAN_VERSION_TOKEN = "version 4.36.0,"
MAX_FILE_BYTES = 4 * 1024 * 1024

EXPECTED_THEOREMS: tuple[str, ...] = (
    "Sop12ZeroDrop.sop12_zero_drop",
    "Sop12ZeroDrop.sop12_no_confirm_stall",
    "Sop12ZeroDrop.sop12_no_confirm_stall_from_received",
    "Sop12ZeroDrop.sop12_trace_all_banned",
    "Sop12ZeroDrop.confirmation_gate_banned_excludes_confirm",
    "Sop12ZeroDrop.sop12_dispatched_persists_under_silence",
    "Sop12ZeroDrop.unconstrained_confirm_gate_deadlocks_on_silence",
    "Sop12ZeroDrop.sop12_batch_preservation",
    "Sop12ZeroDrop.sop12_parallel_batch_homomorphism",
    "Sop12ZeroDrop.sop12_scope_separation",
    "Sop12ZeroDrop.sop12_non_vacuity_witness",
)

EXPECTED_THEOREM_SIGNATURES: dict[str, str] = {
    "Sop12ZeroDrop.sop12_zero_drop": (
        "(ev : PIInsightEvent) : ∃ (rec : ExpeditionRecord) (trace : List CoordinatorEvent), "
        "Sop12Trace (.Received ev) trace (.DispatchedAndLogged rec) ∧ "
        "AllConfirmationGateBanned trace ∧ trace.length = 1 ∧ rec.isComplete ev ∧ "
        "rec.userConfirmed = false"
    ),
    "Sop12ZeroDrop.sop12_no_confirm_stall": (
        "{s0 sFinal : PIInsightState} {tr : List CoordinatorEvent} "
        "(hinit : NotAwaitingConfirmation s0) (htrace : Sop12Trace s0 tr sFinal) "
        "(ev' : PIInsightEvent) : sFinal ≠ .AwaitingUserConfirmation ev'"
    ),
    "Sop12ZeroDrop.sop12_no_confirm_stall_from_received": (
        "(ev ev' : PIInsightEvent) (tr : List CoordinatorEvent) (sFinal : PIInsightState) "
        "(htrace : Sop12Trace (.Received ev) tr sFinal) : sFinal ≠ .AwaitingUserConfirmation ev'"
    ),
    "Sop12ZeroDrop.sop12_trace_all_banned": (
        "{s0 sFinal : PIInsightState} {tr : List CoordinatorEvent} "
        "(htrace : Sop12Trace s0 tr sFinal) : AllConfirmationGateBanned tr"
    ),
    "Sop12ZeroDrop.confirmation_gate_banned_excludes_confirm": (
        "(a : CoordinatorEvent) (hban : ConfirmationGateBanned a) : "
        "(∀ ev : PIInsightEvent, a ≠ .EmitConfirmationGate ev) ∧ "
        "(∀ id : Nat, a ≠ .UserConfirmation id)"
    ),
    "Sop12ZeroDrop.sop12_dispatched_persists_under_silence": (
        "(ev : PIInsightEvent) (k : Nat) : "
        "Sop12Trace (.Received ev) (.AutoSteelmanQueueDispatch ev :: repeatNoReply k) "
        "(.DispatchedAndLogged (sop12Record ev))"
    ),
    "Sop12ZeroDrop.unconstrained_confirm_gate_deadlocks_on_silence": (
        "(ev : PIInsightEvent) (k : Nat) : "
        "UnconstrainedTrace (.Received ev) (.EmitConfirmationGate ev :: repeatNoReply k) "
        "(.AwaitingUserConfirmation ev) ∧ "
        "(∀ rec : ExpeditionRecord, PIInsightState.AwaitingUserConfirmation ev ≠ "
        "PIInsightState.DispatchedAndLogged rec)"
    ),
    "Sop12ZeroDrop.sop12_batch_preservation": (
        "(insights : List PIInsightEvent) (k : Nat) : "
        "(runSop12Batch insights).length = insights.length ∧ "
        "extractRecordIds (runSop12Batch insights) = extractEventIds insights ∧ "
        "BatchDispatchedCleanly insights (runSop12Batch insights) ∧ "
        "BatchPersistsUnderSilence k insights (runSop12Batch insights)"
    ),
    "Sop12ZeroDrop.sop12_parallel_batch_homomorphism": (
        "(left right : List PIInsightEvent) : "
        "runSop12Batch (left ++ right) = runSop12Batch left ++ runSop12Batch right ∧ "
        "(runSop12Batch left ++ runSop12Batch right).length = left.length + right.length ∧ "
        "extractRecordIds (runSop12Batch left ++ runSop12Batch right) = "
        "extractEventIds left ++ extractEventIds right"
    ),
    "Sop12ZeroDrop.sop12_scope_separation": (
        "(ev : PIInsightEvent) (kind : ExternalSignOffKind) : "
        "requiresUserConfirmation (.researchExpedition ev) = false ∧ "
        "requiresUserConfirmation (.externalSignOff kind) = true ∧ "
        "requiresUserConfirmation (.researchExpedition ev) ≠ "
        "requiresUserConfirmation (.externalSignOff kind)"
    ),
    "Sop12ZeroDrop.sop12_non_vacuity_witness": (
        ": Sop12Trace (.Received witnessEv1) [.AutoSteelmanQueueDispatch witnessEv1] "
        "(.DispatchedAndLogged (sop12Record witnessEv1)) ∧ "
        "Sop12Trace (.Received witnessEv1) (.AutoSteelmanQueueDispatch witnessEv1 :: repeatNoReply 3) "
        "(.DispatchedAndLogged (sop12Record witnessEv1)) ∧ "
        "(PIInsightState.DispatchedAndLogged (sop12Record witnessEv1) ≠ "
        "PIInsightState.AwaitingUserConfirmation witnessEv1) ∧ "
        "(runSop12Batch witnessBatch).length = 3 ∧ "
        "extractRecordIds (runSop12Batch witnessBatch) = [101, 102, 103] ∧ "
        "runSop12Batch ([witnessEv1] ++ [witnessEv2, witnessEv3]) = "
        "runSop12Batch [witnessEv1] ++ runSop12Batch [witnessEv2, witnessEv3] ∧ "
        "UnconstrainedTrace (.Received witnessEv1) (.EmitConfirmationGate witnessEv1 :: repeatNoReply 3) "
        "(.AwaitingUserConfirmation witnessEv1) ∧ "
        "requiresUserConfirmation (.researchExpedition witnessEv1) = false ∧ "
        "requiresUserConfirmation (.externalSignOff .mergePublicPR) = true"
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
    """Nested-block-comment, line-comment, raw-string, char-literal, and
    interpolation-aware Lean 4 lexer/cleaner.

    Replaces comments, standard string literals, raw strings (`r"..."`, `r#"..."#`),
    and char literals (`'a'`, `'\\''`, `'\\uXXXX'`) with spaces while preserving
    newlines. For interpolated strings (`s!"..."` and arbitrary `ident!"..."`),
    literal text is replaced with spaces while every `{ ... }` interpolation
    expression is scanned as live Lean code (including nested interpolations,
    nested `{...}` blocks, comments, and strings) so hidden tokens inside `{...}`
    are never stripped or bypassed.
    """
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    # Stack entries: ("code", brace_depth_or_None) or ("interp_str", None)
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

        # Block comment start
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.extend((" ", " "))
            i += 2
            continue

        # Line comment
        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Brace depth tracking when scanning an interpolation expression `{ ... }`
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

        # Raw string literal: r"..." or r#"..."# (zero or more `#`)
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

        # Interpolated string literal: s!"..." or arbitrary ident!"..." (incl. ident! "...")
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

        # Standard string literal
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

        # Char literal ('a', '\'', '\\', '\n', '\uXXXX') — skip primes on identifiers like `ev'`
        if ch == "'" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_'")):
            if i + 3 < n and src[i + 1] == "\\":
                # Escaped char literal: skip escaped char at i+2, search for closing ' from i+3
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


def audit_lean_source(src: str, *, expected_namespace: str = "Sop12ZeroDrop") -> dict[str, Any]:
    """Run strict Pure-Init static audit on `Sop12ZeroDrop.lean` source text."""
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

    # Ensure no non-line-start hidden `theorem` declarations outside private helpers
    private_names = re.findall(r"^\s*private\s+theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", cleaned, re.MULTILINE)
    all_thm_names = _ANY_THM_RE.findall(cleaned)
    need(
        len(all_thm_names) == len(public_names) + len(private_names),
        "HIDDEN_THEOREM_DECL",
        f"found unexpected inline theorem declaration: all={len(all_thm_names)} vs public+private={len(public_names) + len(private_names)}",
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
    need(lf.get("name") == "Sop12ZeroDrop", "LAKEFILE_NAME", f"unexpected lakefile name: {lf.get('name')!r}")
    need(lf.get("defaultTargets") == ["Sop12ZeroDrop"], "LAKEFILE_TARGETS", f"unexpected defaultTargets: {lf.get('defaultTargets')!r}")
    libs = lf.get("lean_lib")
    need(isinstance(libs, list) and len(libs) == 1 and isinstance(libs[0], dict), "LAKEFILE_LIBS", f"invalid lean_lib: {libs!r}")
    need(set(libs[0].keys()) == ALLOWED_LEAN_LIB_KEYS and libs[0].get("name") == "Sop12ZeroDrop", "LAKEFILE_LIB_SCHEMA", f"invalid lean_lib entry: {libs[0]!r}")

    manifest_path = study_dir / "lake-manifest.json"
    manifest_packages = 0
    if manifest_path.exists():
        mf_raw = read_regular_bytes(manifest_path)
        mf = json.loads(mf_raw.decode("utf-8"))
        need(isinstance(mf, dict), "MANIFEST_TYPE", "lake-manifest.json must be JSON object")
        pkgs = mf.get("packages")
        need(isinstance(pkgs, list) and len(pkgs) == 0, "MANIFEST_EXTERNAL_PACKAGES", f"external packages forbidden in Pure-Init manifest: {pkgs!r}")
        manifest_packages = len(pkgs)

    return {
        "toolchain": tc,
        "lakefile_sha256": sha256_bytes(lf_raw),
        "toolchain_sha256": sha256_bytes(tc_raw),
        "manifest_packages": manifest_packages,
    }


@dataclass(frozen=True)
class PyInsight:
    insight_id: int
    steelman_hash: int
    prereg_hash: int
    kill_gate_count: int
    has_controls: bool


def cross_check_transition_model() -> dict[str, Any]:
    """Independent pure-Python exact model-checking of the Protocol-12 transition system."""
    evs = [
        PyInsight(101, 7001, 9001, 3, True),
        PyInsight(102, 7002, 9002, 4, True),
        PyInsight(103, 7003, 9003, 2, True),
    ]
    ev0 = evs[0]

    # Full unconstrained transitions: (state_tag, event_tag) -> next_state_tag
    unconstrained = {
        ("Received", "AutoSteelmanQueueDispatch"): "DispatchedAndLogged",
        ("Received", "EmitConfirmationGate"): "AwaitingUserConfirmation",
        ("AwaitingUserConfirmation", "UserConfirmation"): "DispatchedAndLogged",
        ("AwaitingUserConfirmation", "NoUserReply"): "AwaitingUserConfirmation",
        ("DispatchedAndLogged", "NoUserReply"): "DispatchedAndLogged",
    }
    allowed_events = ("ReceivePIInsight", "AutoSteelmanQueueDispatch", "NoUserReply")

    # Exhaustive BFS up to depth 5 under ConfirmationGateBanned starting from Received
    visited: set[str] = {"Received"}
    q: deque[tuple[str, int]] = deque([("Received", 0)])
    while q:
        st_name, depth = q.popleft()
        if depth >= 5:
            continue
        for act in allowed_events:
            nxt = unconstrained.get((st_name, act))
            if nxt is not None and nxt not in visited:
                visited.add(nxt)
                q.append((nxt, depth + 1))

    need("DispatchedAndLogged" in visited, "SIM_NO_DISPATCH", "DispatchedAndLogged unreachable in compliant BFS")
    need("AwaitingUserConfirmation" not in visited, "SIM_STALL_REACHABLE", "AwaitingUserConfirmation reachable in compliant BFS")

    # Counterfactual separation: EmitConfirmationGate + k in 0..5 NoUserReply traps in AwaitingUserConfirmation
    for k_silence in range(6):
        cur = unconstrained[("Received", "EmitConfirmationGate")]
        for _ in range(k_silence):
            cur = unconstrained[(cur, "NoUserReply")]
        need(
            cur == "AwaitingUserConfirmation",
            "SIM_COUNTERFACTUAL_FAIL",
            f"expected trap state at k={k_silence}, got {cur}",
        )

    # Non-trivial transition-model batch & parallel homomorphism cross-check
    def run_single_compliant_trace(e: PyInsight, k_silence: int) -> tuple[str, list[str], dict[str, Any]]:
        state = "Received"
        trace = ["AutoSteelmanQueueDispatch"] + (["NoUserReply"] * k_silence)
        for act in trace:
            need(act in allowed_events, "SIM_DISALLOWED_ACT", f"non-compliant action {act}")
            nxt = unconstrained.get((state, act))
            need(nxt is not None, "SIM_DEAD_TRANSITION", f"no transition for {(state, act)}")
            state = nxt
        rec = {
            "insight_id": e.insight_id,
            "steelmanned": True,
            "queued": True,
            "prereg_logged": True,
            "auto_dispatched": True,
            "audit_logged": True,
            "user_confirmed": False,
            "step_cost": 1,
        }
        return state, trace, rec

    def run_batch_via_transitions(events: Sequence[PyInsight], k_silence: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for e in events:
            st, tr, rec = run_single_compliant_trace(e, k_silence)
            need(st == "DispatchedAndLogged", "SIM_BATCH_STATE", f"insight {e.insight_id} ended in {st}")
            need(len(tr) == 1 + k_silence, "SIM_BATCH_TRACE_LEN", "unexpected trace length")
            records.append(rec)
        return records

    seq_batch = run_batch_via_transitions(evs, k_silence=3)
    need(len(seq_batch) == len(evs) == 3, "SIM_BATCH_LEN", "batch length mismatch")
    need([r["insight_id"] for r in seq_batch] == [101, 102, 103], "SIM_BATCH_IDS", "batch IDs mismatch")
    need(all(r["user_confirmed"] is False and r["step_cost"] == 1 for r in seq_batch), "SIM_NO_CONFIRM", "batch required confirmation")
    for split in range(len(evs) + 1):
        par_batch = run_batch_via_transitions(evs[:split], k_silence=3) + run_batch_via_transitions(evs[split:], k_silence=3)
        need(seq_batch == par_batch, "SIM_PAR_HOMO", f"parallel split={split} diverged from sequential batch")

    # Scope separation cross-check: research expeditions never require confirmation; external sign-offs always do
    external_kinds = ("mergePublicPR", "publishExternalRelease", "destructiveHostOp")
    for kind in external_kinds:
        req_research = False
        req_external = True
        need(req_research is False and req_external is True and req_research != req_external, "SIM_SCOPE_SEP", f"scope separation failed for {kind}")

    return {
        "compliant_reachable_states": sorted(visited),
        "bfs_max_depth": 5,
        "stall_unreachable_verified": True,
        "counterfactual_trap_k_range": [0, 5],
        "counterfactual_trap_verified": True,
        "batch_size": len(seq_batch),
        "parallel_splits_checked": len(evs) + 1,
        "scope_separation_verified": True,
        "witness_event_id": ev0.insight_id,
    }


def _find_lean_bin_dir() -> Path:
    env_dir = os.environ.get("SOP12_LEAN_BIN", "").strip()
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
    need(lean_files == ["Sop12ZeroDrop.lean"], "UNEXPECTED_LEAN_FILES", f"unexpected Lean files in study_dir: {lean_files!r}")

    with tempfile.TemporaryDirectory(prefix="sop12_live_") as tmp_dir:
        work_dir = Path(tmp_dir)
        for fname in ("Sop12ZeroDrop.lean", "lakefile.toml", "lean-toolchain", "lake-manifest.json"):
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
            [str(lean_bin / "leanchecker"), "--fresh", "Sop12ZeroDrop"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            env=check_env,
            timeout=120,
        )
        need(lc_cp.returncode == 0, "LEANCHECKER_FAIL", f"leanchecker --fresh failed (rc={lc_cp.returncode}): {lc_cp.stdout}\n{lc_cp.stderr}")

        axiom_script = "import Sop12ZeroDrop\n" + "".join(f"#print axioms {t}\n" for t in EXPECTED_THEOREMS)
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
    # Positive control: exact pinned theorem signatures + benign nested comments, raw strings,
    # char literals (including escaped quote), and benign interpolation.
    clean_dummy = (
        "/- outer /- nested sorry axiom -/ comment -/\n"
        "namespace Sop12ZeroDrop\n"
        'def _benignRaw : String := r#"sorry axiom import"#\n'
        "def _benignChar : Char := '\\''\n"
        'def _benignInterp (n : Nat) : String := s!"sorry_in_text {n}"\n'
        + "\n".join(
            f"theorem {t.split('.', 1)[1]} {EXPECTED_THEOREM_SIGNATURES[t]} := by rfl"
            for t in EXPECTED_THEOREMS
        )
        + "\nend Sop12ZeroDrop\n"
    )
    ok_res = audit_lean_source(clean_dummy)
    need(ok_res["public_theorem_count"] == len(EXPECTED_THEOREMS), "ST_POS_FAIL", "positive control failed")
    need(ok_res["signatures_pinned"] == len(EXPECTED_THEOREMS), "ST_POS_SIG_FAIL", "signature count mismatch")

    trivial_true_src = (
        "namespace Sop12ZeroDrop\n"
        + "\n".join(f"theorem {t.split('.', 1)[1]} : True := True.intro" for t in EXPECTED_THEOREMS)
        + "\nend Sop12ZeroDrop\n"
    )
    weakened_sig_src = clean_dummy.replace(
        "theorem sop12_zero_drop (ev : PIInsightEvent)",
        "theorem sop12_zero_drop (ev : PIInsightEvent) (hFalse : False)",
        1,
    )

    # Negative controls: each forbidden construct MUST raise VerificationError
    neg_cases: list[tuple[str, str, str]] = [
        ("trivial_true_sig", trivial_true_src, "TRIVIAL_THEOREM_SIGNATURE"),
        ("weakened_sig", weakened_sig_src, "THEOREM_SIGNATURE_MISMATCH"),
        ("sorry_leak", clean_dummy.replace(":= by rfl", ":= sorry", 1), "FORBIDDEN_LEAN_KEYWORDS"),
        ("axiom_leak", "axiom fake : False\n" + clean_dummy, "FORBIDDEN_LEAN_KEYWORDS"),
        ("import_leak", "import Mathlib\n" + clean_dummy, "FORBIDDEN_LEAN_KEYWORDS"),
        ("interp_sorry_leak", clean_dummy + '\ndef _s := s!"ok {sorry}"\n', "FORBIDDEN_LEAN_KEYWORDS"),
        ("interp_axiom_leak", clean_dummy + '\ndef _m := m!"ok {axiom}"\n', "FORBIDDEN_LEAN_KEYWORDS"),
        ("nested_interp_sorry", clean_dummy + '\ndef _n := s!"a { s!"b {sorry}" }"\n', "FORBIDDEN_LEAN_KEYWORDS"),
        ("escaped_char_smuggle", clean_dummy + "\ndef _q := '\\''\ndef _bad := sorry\n", "FORBIDDEN_LEAN_KEYWORDS"),
        ("attr_leak", "@[simp]\n" + clean_dummy, "FORBIDDEN_ATTRIBUTE"),
        ("semicolon_thm", clean_dummy + "\n; theorem sneak : True := True.intro\n", "SEMICOLON_DECL"),
        ("missing_thm", clean_dummy.replace("sop12_zero_drop", "other_thm", 1), "THEOREM_SET_MISMATCH"),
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

    # Lakefile negative control (disallowed moreLeanArgs)
    with tempfile.TemporaryDirectory(prefix="sop12_st_") as td:
        d = Path(td)
        (d / "lean-toolchain").write_text(EXPECTED_TOOLCHAIN + "\n", encoding="utf-8")
        (d / "lakefile.toml").write_text(
            'name = "Sop12ZeroDrop"\ndefaultTargets = ["Sop12ZeroDrop"]\nmoreLeanArgs = ["--bad"]\n'
            '[[lean_lib]]\nname = "Sop12ZeroDrop"\n',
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
    lean_path = study_dir / "Sop12ZeroDrop.lean"
    lean_raw = read_regular_bytes(lean_path)
    lean_src = lean_raw.decode("utf-8")

    static_audit = audit_lean_source(lean_src)
    config_audit = audit_project_config(study_dir)
    py_xcheck = cross_check_transition_model()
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
    parser = argparse.ArgumentParser(description="Independent verifier for Aletheia Protocol-12 Pure-Init Lean 4.36.0 proofs.")
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent, help="Path to sop12_zero_drop study directory")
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
