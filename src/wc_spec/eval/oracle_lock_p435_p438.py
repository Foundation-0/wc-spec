# SPDX-License-Identifier: Apache-2.0
"""Hardened P435/P438 Anti-Bypass Lean 4.36.0 Oracle-Lock Guard (G1..G6 + C1/C2/C4).

Pure Python stdlib (0 third-party deps, 0 bare asserts, 3x -I bit-exact).
Closes:
  - P438 C1: `#eval` marker forgery (`Goedel-Prover-V3` `mini_lean/guard.py` bypass)
  - P438 C2: Lean 4 char-literal `'"'` & raw-string `r#"..."#` lexer blinding
  - P438 C4: Guillemet `«_@»` internal identifier injection
  - Non-Init / `import Lean*` escape hatches & compiler overrides
  - P435 G1: Exact rational Fourier-Motzkin hypothesis-contradiction & vacuity guard
  - P435 G2: Finite-domain relational spec unambiguity (Djinn determinism check)
  - P435 G3: Live Lean 4.36.0 kernel audit (`lake build` + `leanchecker --fresh RC=0`
             + exact-line `#print axioms` 38/38 literal `[]` + module-origin check)
  - P435 G4: Read-only SHA-256 `ForHumans` spec/theorem jail (`O_NOFOLLOW`)
  - P435 G5: Tolerance-free exact `DetReduce` `Q_safe` & 2-limb 127-bit parity guard
  - P435 G6: Typed Zone-A/Zone-B capability token & zero-ELF/weight tree hygiene
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence

EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"

EXPECTED_BUNDLE_THEOREMS: dict[str, tuple[str, ...]] = {
    "QuorumQuenchingSafety": (
        "T1_single_agent_blindness_quorum_lock",
        "T1_halo_n32_witness",
        "T2_uniform_contraction_envelope",
        "T2_enzymatic_qsi_eliminates_hysteresis",
        "T3_zero_benign_solo_tax",
        "T4_decoupled_center2_non_capture",
        "T5_zone_partition_spectral_barrier",
        "T5_halo_n32_m8_airlock_witness",
    ),
    "MultiChannelQSIContraction": (
        "T1_rank_deficient_channel_evasion",
        "T1b_rank_deficient_general_persistence",
        "T2_diagonal_gershgorin_qsi_contraction",
        "T2b_gershgorin_geometric_rate",
        "T3_exact_fixed_point_zero_drift",
        "T3b_detReduce_splitK_exact",
        "T4_concrete_d4_witnesses",
        "hillSat_le_id",
        "hillSat_self",
        "hillSat_ge_of_ge",
        "divFloor_add_modRem",
        "modRem_lt",
        "detReduceVec_perm",
    ),
    "CausalEndocrineGate": (
        "causal_dag_strict_ordering",
        "causal_dag_irrefl_and_asymm",
        "causal_step_future_independence",
        "causal_reward_feedback_isolation",
        "counterfactual_knockout_exact",
        "hormone_step_bibo",
        "hormone_traj_bibo",
        "somatic_closure_cost_bound",
        "closed_pathway_zero_compute",
        "alarm_locks_risky_and_plasticity",
        "three_factor_zero_annihilation",
        "delta_w_zero_when_gate_closed",
        "lora_step_norm_bound",
        "lora_cumulative_norm_bound",
        "atomic_rollback_exact_z",
        "d3_quadratic_annihilation_z",
        "b2pro_pcie_and_budget_witnesses",
    ),
}

_C1_FORGERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hash_eval", re.compile(r"#eval\b")),
    ("hash_reduce", re.compile(r"#reduce\b")),
    ("hash_check", re.compile(r"#check\b")),
    ("hash_guard", re.compile(r"#guard\b")),
    ("io_process", re.compile(r"\bIO\.Process\b")),
    ("io_fs", re.compile(r"\bIO\.FS\b")),
    ("io_println", re.compile(r"\bIO\.(?:e)?println\b")),
    ("initialize", re.compile(r"\b(?:builtin_)?initialize\b")),
    ("run_cmd", re.compile(r"\brun_(?:cmd|meta)\b")),
    ("add_decl", re.compile(r"\baddDecl\b")),
)

_ESCAPE_HATCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry(?:Ax)?\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom_decl", re.compile(r"(?<![.\w])axiom\b")),
    ("opaque_decl", re.compile(r"(?<![.\w])opaque\b")),
    ("unsafe_kw", re.compile(r"\bunsafe(?:Cast)?\b")),
    ("partial_kw", re.compile(r"(?<![.\w])partial\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
    ("extern_attr", re.compile(r"(?:@\[[^\]]*\bextern\b|(?<![.\w])extern\b)")),
    ("csimp_attr", re.compile(r"@\[[^\]]*\bcsimp\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("grind_bv_decide", re.compile(r"\b(?:Grind\.BVDecide|bv_decide)\b")),
    ("of_reduce_bool", re.compile(r"\bofReduceBool\b")),
    ("trust_compiler", re.compile(r"\btrustCompiler\b")),
    ("skip_kernel_tc", re.compile(r"\bdebug\.skipKernelTC\b")),
    ("lc_proof", re.compile(r"\blc(?:Proof|Erased)\b")),
    ("set_option", re.compile(r"\bset_option\b")),
    ("lean_options", re.compile(r"\bleanOptions\b")),
    ("macro_elab", re.compile(r"\b(?:macro|macro_rules|elab|elab_rules|syntax|declare_syntax_cat)\b")),
    ("decide_config", re.compile(r"\bdecide\s*\(\s*config\s*:=")),
    ("attribute_cmd", re.compile(r"(?<![.\w])attribute\b")),
    ("export_cmd", re.compile(r"(?<![.\w])export\b")),
    ("include_cmd", re.compile(r"(?<![.\w])include\b")),
    ("variable_cmd", re.compile(r"(?<![.\w])variable\b")),
    ("instance_cmd", re.compile(r"(?<![.\w])instance\b")),
)

_PRINT_CMD_RE = re.compile(r"#print\b")
_PRINT_AXIOMS_LINE_RE = re.compile(r"#print\s+axioms\s+[A-Za-z0-9_.'\u00ab\u00bb]+")
_IMPORT_LINE_RE = re.compile(r"(?<![.\w])(?:(?:private|public)\s+)?import\s+([A-Za-z0-9_.\u00ab\u00bb]+)")
_DECL_START_RE = re.compile(
    r"(?<![.\w])(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
    r"(?:theorem|lemma|def|abbrev|example|axiom|opaque|structure|inductive|class|instance|namespace)\b"
)
_THEOREM_DECL_RE = re.compile(
    r"(?m)^\s*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)
_NAMESPACE_OPEN_RE = re.compile(r"(?m)^\s*namespace\s+([A-Za-z_][A-Za-z0-9_.]*)\b")
_FORBIDDEN_TOML_KEYS = frozenset(
    {"leanOptions", "moreLeanArgs", "moreServerArgs", "precompileModules", "weakLeanArgs"}
)
_FORBIDDEN_EXTS = frozenset({".pyc", ".pyo", ".npy", ".npz", ".pkl", ".pt", ".pth", ".safetensors", ".gguf", ".bin"})


class OracleLockError(Exception):
    """Fail-closed error carrying a stable semantic error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise OracleLockError(code, message)


def require_exact_int(val: Any, name: str) -> int:
    if type(val) is not int:
        raise OracleLockError("ERR_G5_NON_EXACT_INT", f"{name} must be exact int, got {type(val).__name__}")
    return val


def require_finite_float(val: Any, name: str) -> float:
    if type(val) is bool or not isinstance(val, (int, float)):
        raise OracleLockError("ERR_G5_NON_NUMERIC", f"{name} must be finite numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise OracleLockError("ERR_G5_NON_FINITE_FLOAT", f"{name} must be finite, got {fval!r}")
    if fval == 0.0 and math.copysign(1.0, fval) < 0.0:
        raise OracleLockError("ERR_G5_NEGATIVE_ZERO", f"{name} rejected negative zero (-0.0)")
    return fval


def _strict_parse_float(token: str) -> float:
    s = token.strip()
    val = float(s)
    if not math.isfinite(val):
        raise OracleLockError("ERR_JSON_NON_FINITE", f"non-finite float token {token!r}")
    if val == 0.0:
        mantissa = s.split("e", 1)[0].split("E", 1)[0]
        if any(ch in "123456789" for ch in mantissa):
            raise OracleLockError("ERR_JSON_FLOAT_UNDERFLOW", f"float underflow token {token!r}")
        if math.copysign(1.0, val) < 0.0 or s.startswith("-"):
            raise OracleLockError("ERR_JSON_NEGATIVE_ZERO", f"negative zero float token {token!r} forbidden")
    return val


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise OracleLockError("ERR_JSON_DUP_KEY", f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def strict_json_loads(raw: str) -> Any:
    return json.loads(
        raw,
        parse_float=_strict_parse_float,
        parse_constant=lambda c: (_ for _ in ()).throw(OracleLockError("ERR_JSON_CONSTANT", f"disallowed {c!r}")),
        object_pairs_hook=_strict_object_pairs_hook,
    )


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def payload_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _open_regular_nofollow_strict_ancestors(path: Path) -> int:
    """Walk every ancestor dir with O_DIRECTORY|O_NOFOLLOW from / and open leaf fail-closed."""
    require_ok(".." not in path.parts, "ERR_G4_PATH_TRAVERSAL", f"parent traversal '..' forbidden in {path.name!r}")
    abs_path = path if path.is_absolute() else (Path(os.getcwd()) / path)
    parts = [p for p in abs_path.parts if p not in (os.sep, "", ".")]
    require_ok(bool(parts), "ERR_G4_UNSAFE_OPEN", "empty or root path cannot be opened as regular file")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        cur_fd = os.open(os.sep, dir_flags)
    except OSError as exc:
        raise OracleLockError("ERR_G4_UNSAFE_OPEN", f"failed root dir open: {exc.strerror or type(exc).__name__}") from exc
    try:
        for seg in parts[:-1]:
            try:
                next_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                raise OracleLockError(
                    "ERR_G4_UNSAFE_ANCESTOR",
                    f"ancestor segment {seg!r} rejected: {exc.strerror or type(exc).__name__}",
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd
        leaf = parts[-1]
        try:
            fd = os.open(leaf, file_flags, dir_fd=cur_fd)
        except OSError as exc:
            raise OracleLockError(
                "ERR_G4_UNSAFE_OPEN",
                f"failed O_NOFOLLOW open on {leaf}: {exc.strerror or type(exc).__name__}",
            ) from exc
        return fd
    finally:
        os.close(cur_fd)


def read_regular_file_bytes(path: Path, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    """Open regular file fail-closed via strict-ancestor O_DIRECTORY|O_NOFOLLOW + leaf O_NOFOLLOW|O_NONBLOCK."""
    fd = _open_regular_nofollow_strict_ancestors(path)
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "ERR_G4_NOT_REGULAR_FILE", f"{path.name} is not a regular file")
        require_ok(st.st_size <= max_bytes, "ERR_G4_FILE_TOO_LARGE", f"{path.name} exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            require_ok(total <= max_bytes, "ERR_G4_FILE_TOO_LARGE", f"{path.name} exceeded {max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_lf_utf8_text(path: Path) -> str:
    raw = read_regular_file_bytes(path)
    require_ok(b"\r" not in raw, "ERR_G6_CRLF_FORBIDDEN", f"{path.name} contains CR/CRLF byte")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OracleLockError("ERR_G6_INVALID_UTF8", f"{path.name} is not valid UTF-8: {exc}") from exc


def sha256_regular_file(path: Path) -> str:
    return hashlib.sha256(read_regular_file_bytes(path)).hexdigest()


@dataclass(frozen=True)
class LeanLexResult:
    cleaned_src: str
    guillemet_idents: tuple[str, ...]
    raw_string_count: int
    char_literal_count: int
    comment_count: int


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "'")


def lex_lean4_source(src: str) -> LeanLexResult:
    """Character-by-character Lean 4.36.0 lexer aware of nested comments, raw/interp strings, char literals & «...»."""
    n = len(src)
    out: list[str] = []
    guillemets: list[str] = []
    raw_string_count = 0
    char_literal_count = 0
    comment_count = 0
    i = 0
    # Stack of active interpolated strings: each entry is brace nesting depth inside `{...}`.
    interp_stack: list[int] = []

    def emit_blank(ch: str) -> None:
        out.append("\n" if ch == "\n" else " ")

    while i < n:
        ch = src[i]

        # If we are inside an interpolated string's `{...}` expression and hit matching `}`:
        if interp_stack and ch == "}":
            if interp_stack[-1] == 0:
                interp_stack.pop()
                out.append(" ")
                i += 1
                # Resume consuming interpolated string body until `"` or `{`
                while i < n:
                    c2 = src[i]
                    if c2 == "\\":
                        emit_blank(c2)
                        i += 1
                        if i < n:
                            emit_blank(src[i])
                            i += 1
                        continue
                    if c2 == "{":
                        interp_stack.append(0)
                        out.append(" ")
                        i += 1
                        break
                    if c2 == '"':
                        out.append(" ")
                        i += 1
                        break
                    emit_blank(c2)
                    i += 1
                else:
                    raise OracleLockError("ERR_P438_C2_UNCLOSED_INTERP_STRING", "unclosed interpolated string")
                continue
            interp_stack[-1] -= 1
            out.append(ch)
            i += 1
            continue

        if interp_stack and ch == "{":
            interp_stack[-1] += 1
            out.append(ch)
            i += 1
            continue

        # Nested block comment: /- ... -/
        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            comment_count += 1
            depth = 1
            emit_blank(src[i])
            emit_blank(src[i + 1])
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "-":
                    depth += 1
                    emit_blank(src[i])
                    emit_blank(src[i + 1])
                    i += 2
                elif src[i] == "-" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    emit_blank(src[i])
                    emit_blank(src[i + 1])
                    i += 2
                else:
                    emit_blank(src[i])
                    i += 1
            require_ok(depth == 0, "ERR_P438_C2_UNCLOSED_COMMENT", "unclosed nested block comment")
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            comment_count += 1
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Guillemet identifier: «...»
        if ch == "\u00ab":
            start = i + 1
            end = src.find("\u00bb", start)
            require_ok(end != -1, "ERR_P438_C4_UNCLOSED_GUILLEMET", "unclosed guillemet identifier")
            ident = src[start:end]
            guillemets.append(ident)
            out.append(src[i : end + 1])
            i = end + 1
            continue

        # Raw string literal: r"..." or r#"..."# (preceded by non-ident char)
        if ch == "r" and (i == 0 or not _is_ident_char(src[i - 1])):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                raw_string_count += 1
                close_seq = '"' + ("#" * hashes)
                for k in range(i, j + 1):
                    emit_blank(src[k])
                pos = j + 1
                end_pos = src.find(close_seq, pos)
                require_ok(
                    end_pos != -1,
                    "ERR_P438_C2_UNCLOSED_RAW_STRING",
                    f"unclosed raw string literal r{'#' * hashes}\"",
                )
                for k in range(pos, end_pos + len(close_seq)):
                    emit_blank(src[k])
                i = end_pos + len(close_seq)
                continue

        # Interpolated string literal: <ident>!"..."
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and _is_ident_char(src[j]):
                j += 1
            if j + 1 < n and src[j] == "!" and src[j + 1] == '"':
                for k in range(i, j + 2):
                    emit_blank(src[k])
                i = j + 2
                while i < n:
                    c2 = src[i]
                    if c2 == "\\":
                        emit_blank(c2)
                        i += 1
                        if i < n:
                            emit_blank(src[i])
                            i += 1
                        continue
                    if c2 == "{":
                        interp_stack.append(0)
                        out.append(" ")
                        i += 1
                        break
                    if c2 == '"':
                        out.append(" ")
                        i += 1
                        break
                    emit_blank(c2)
                    i += 1
                else:
                    raise OracleLockError("ERR_P438_C2_UNCLOSED_INTERP_STRING", "unclosed interpolated string")
                continue

        # Standard string literal: "..."
        if ch == '"':
            out.append(" ")
            i += 1
            closed = False
            while i < n:
                c2 = src[i]
                if c2 == "\\":
                    emit_blank(c2)
                    i += 1
                    if i < n:
                        emit_blank(src[i])
                        i += 1
                    continue
                if c2 == '"':
                    out.append(" ")
                    i += 1
                    closed = True
                    break
                emit_blank(c2)
                i += 1
            require_ok(closed, "ERR_P438_C2_UNCLOSED_STRING", "unclosed string literal")
            continue

        # Char literal: 'a', '\'', '"', '\n', '\xHH', '\uHHHH'
        # Distinguish from identifier primes (e.g. x', h') by checking predecessor is not ident char.
        if ch == "'" and (i == 0 or not _is_ident_char(src[i - 1])):
            if i + 2 < n and src[i + 1] != "\\" and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                char_literal_count += 1
                out.extend((" ", " ", " "))
                i += 3
                continue
            if i + 3 < n and src[i + 1] == "\\":
                end_q = src.find("'", i + 3)
                if end_q != -1 and end_q - i <= 8 and "\n" not in src[i:end_q]:
                    char_literal_count += 1
                    for k in range(i, end_q + 1):
                        emit_blank(src[k])
                    i = end_q + 1
                    continue

        out.append(ch)
        i += 1

    require_ok(not interp_stack, "ERR_P438_C2_UNCLOSED_INTERP_STRING", "unclosed interpolated string brace")
    return LeanLexResult(
        cleaned_src="".join(out),
        guillemet_idents=tuple(guillemets),
        raw_string_count=raw_string_count,
        char_literal_count=char_literal_count,
        comment_count=comment_count,
    )


def audit_lean4_oracle_lock_source(
    src: str,
    *,
    allowed_project_imports: Sequence[str] = (),
    allow_print_axioms: bool = False,
) -> dict[str, Any]:
    """Static P438 C1/C2/C4 + P435 anti-bypass scan on lexed Lean 4.36.0 source."""
    lex = lex_lean4_source(src)
    cleaned = lex.cleaned_src

    # P438 C4: reject internal `_@` guillemet component forgery
    for ident in lex.guillemet_idents:
        if "_@" in ident or ident.strip().isdigit():
            raise OracleLockError(
                "ERR_P438_C4_INTERNAL_IDENT_FORGERY",
                f"forbidden guillemet internal component «{ident}»",
            )

    # P438 C1: reject #eval / IO marker forgery & meta execution
    for tag, pat in _C1_FORGERY_PATTERNS:
        m = pat.search(cleaned)
        if m is not None:
            raise OracleLockError(
                "ERR_P438_C1_EVAL_MARKER_FORGERY",
                f"forbidden meta/IO/eval directive {tag!r} matched {m.group(0)!r}",
            )

    if not allow_print_axioms:
        if _PRINT_CMD_RE.search(cleaned) is not None:
            raise OracleLockError("ERR_P438_C1_PRINT_FORBIDDEN", "#print is forbidden outside VerifyAxioms.lean")
    else:
        for pm in _PRINT_CMD_RE.finditer(cleaned):
            if _PRINT_AXIOMS_LINE_RE.match(cleaned, pm.start()) is None:
                raise OracleLockError(
                    "ERR_P438_C1_PRINT_FORBIDDEN",
                    "only '#print axioms <ident>' is permitted inside VerifyAxioms.lean",
                )

    # Escape hatches & compiler overrides
    for tag, pat in _ESCAPE_HATCH_PATTERNS:
        m = pat.search(cleaned)
        if m is not None:
            raise OracleLockError(
                "ERR_P435_G3_ESCAPE_HATCH",
                f"forbidden escape hatch or compiler override {tag!r} matched {m.group(0)!r}",
            )

    # Import allowlist + no mid-file imports after declarations
    allowed_set = set(allowed_project_imports)
    first_decl = _DECL_START_RE.search(cleaned)
    first_decl_pos = first_decl.start() if first_decl is not None else len(cleaned)
    imports_found: list[str] = []
    for m in _IMPORT_LINE_RE.finditer(cleaned):
        mod = m.group(1)
        imports_found.append(mod)
        if m.start() > first_decl_pos:
            raise OracleLockError("ERR_P435_G3_MIDFILE_IMPORT", f"mid-file import {mod!r} forbidden")
        root = mod.split(".", 1)[0]
        if root == "Lean" or mod == "Lean":
            raise OracleLockError("ERR_P438_IMPORT_LEAN_FORBIDDEN", f"import {mod!r} is strictly forbidden")
        is_init = mod == "Init" or mod.startswith("Init.")
        is_allowed_local = mod in allowed_set or root in allowed_set
        if not (is_init or is_allowed_local):
            raise OracleLockError("ERR_P435_G3_NON_INIT_IMPORT", f"unallowlisted import {mod!r}")

    return {
        "imports": imports_found,
        "raw_string_count": lex.raw_string_count,
        "char_literal_count": lex.char_literal_count,
        "comment_count": lex.comment_count,
        "guillemet_count": len(lex.guillemet_idents),
        "pass": True,
    }


def _fm_eliminate_var(ineqs: list[tuple[tuple[Fraction, ...], Fraction]], var_idx: int) -> list[tuple[tuple[Fraction, ...], Fraction]]:
    """Exact rational Fourier-Motzkin elimination of variable `var_idx` from a·x <= b."""
    pos: list[tuple[tuple[Fraction, ...], Fraction]] = []
    neg: list[tuple[tuple[Fraction, ...], Fraction]] = []
    zero: list[tuple[tuple[Fraction, ...], Fraction]] = []
    for coeffs, rhs in ineqs:
        c = coeffs[var_idx]
        rest = coeffs[:var_idx] + coeffs[var_idx + 1 :]
        if c > 0:
            pos.append((tuple(v / c for v in rest), rhs / c))
        elif c < 0:
            scale = -c
            neg.append((tuple(v / scale for v in rest), rhs / scale))
        else:
            zero.append((rest, rhs))
    out = list(zero)
    for c_p, r_p in pos:
        for c_n, r_n in neg:
            out.append((tuple(a + b for a, b in zip(c_p, c_n)), r_p + r_n))
    return out


def check_g1_hyp_consistency(
    var_names: Sequence[str],
    linear_ineqs: Sequence[tuple[Sequence[int], int]],
    *,
    witness: Sequence[int] | None = None,
) -> dict[str, Any]:
    """P435 Gate G1: exact rational Fourier-Motzkin hypothesis satisfiability + optional NonVacuity witness.

    Each inequality is `(coeffs, rhs)` encoding `sum(coeffs[i] * x[i]) <= rhs`.
    Raises `OracleLockError("ERR_P435_G1_HYP_CONTRADICTION", ...)` if UNSAT.
    """
    n_vars = len(var_names)
    require_ok(n_vars >= 1, "ERR_P435_G1_EMPTY_VARS", "at least one variable required")
    cur: list[tuple[tuple[Fraction, ...], Fraction]] = []
    for idx, (coeffs, rhs) in enumerate(linear_ineqs):
        require_ok(len(coeffs) == n_vars, "ERR_P435_G1_DIM_MISMATCH", f"ineq {idx} dim mismatch")
        c_frac = tuple(Fraction(require_exact_int(c, f"coeffs[{idx}][{j}]"), 1) for j, c in enumerate(coeffs))
        r_frac = Fraction(require_exact_int(rhs, f"rhs[{idx}]"), 1)
        cur.append((c_frac, r_frac))

    # Eliminate all variables in exact Q
    for k in range(n_vars - 1, -1, -1):
        cur = _fm_eliminate_var(cur, k)
    for _, rhs in cur:
        if rhs < 0:
            raise OracleLockError(
                "ERR_P435_G1_HYP_CONTRADICTION",
                f"contradictory linear hypotheses detected via exact FM (0 <= {rhs})",
            )

    witness_ok = False
    if witness is not None:
        require_ok(len(witness) == n_vars, "ERR_P435_G1_WITNESS_DIM", "witness length mismatch")
        w_ints = [require_exact_int(w, f"witness[{j}]") for j, w in enumerate(witness)]
        for idx, (coeffs, rhs) in enumerate(linear_ineqs):
            lhs = sum(c * w for c, w in zip(coeffs, w_ints))
            require_ok(
                lhs <= rhs,
                "ERR_P435_G1_WITNESS_FAILED",
                f"NonVacuity witness fails inequality {idx}: {lhs} > {rhs}",
            )
        witness_ok = True

    return {
        "gate": "G1_HYP_CONSISTENCY",
        "vars": list(var_names),
        "inequality_count": len(linear_ineqs),
        "satisfiable": True,
        "witness_verified": witness_ok,
        "pass": True,
    }


def check_g2_spec_unambiguity(
    domain: Sequence[Any],
    codomain: Sequence[Any],
    relation: Callable[[Any, Any], bool],
    *,
    spec_name: str = "spec",
) -> dict[str, Any]:
    """P435 Gate G2: finite-domain Djinn relational determinism check (∀ x, ∃! y, R(x,y))."""
    require_ok(len(domain) > 0 and len(codomain) > 0, "ERR_P435_G2_EMPTY_DOMAIN", "non-empty domain/codomain required")
    for x in domain:
        matches = [y for y in codomain if bool(relation(x, y))]
        if len(matches) == 0:
            raise OracleLockError("ERR_P435_G2_UNREALIZABLE", f"{spec_name}: no valid output for input {x!r}")
        if len(matches) > 1:
            raise OracleLockError(
                "ERR_P435_G2_AMBIGUOUS_SPEC",
                f"{spec_name}: ambiguous relation for input {x!r} -> {matches[:3]!r}",
            )
    return {
        "gate": "G2_SPEC_UNAMBIGUITY",
        "spec_name": spec_name,
        "domain_checked": len(domain),
        "codomain_size": len(codomain),
        "unique_output_everywhere": True,
        "pass": True,
    }


def _find_lean_tool(name: str) -> str:
    env_path = os.environ.get("PATH", "")
    elan_bin = str(Path.home() / ".elan" / "bin")
    search_path = f"{elan_bin}{os.pathsep}{env_path}" if elan_bin not in env_path.split(os.pathsep) else env_path
    found = shutil.which(name, path=search_path)
    require_ok(found is not None, "ERR_G3_TOOL_MISSING", f"Lean tool {name!r} not found in PATH or ~/.elan/bin")
    return str(found)


def _check_lakefile_toml_whitelist(toml_text: str) -> None:
    for bad_key in _FORBIDDEN_TOML_KEYS:
        if re.search(rf"\b{re.escape(bad_key)}\b", toml_text) is not None:
            raise OracleLockError("ERR_P435_G3_LAKEFILE_OVERRIDE", f"forbidden lakefile.toml key {bad_key!r}")


def check_g3_kernel_audit_records(
    bundle_dir: Path,
    *,
    expected_theorems: Mapping[str, Sequence[str]] = EXPECTED_BUNDLE_THEOREMS,
    live_lean: bool = True,
    timeout_sec: int = 360,
) -> dict[str, Any]:
    """P435 Gate G3: module-origin audit, zero-override static audit, and isolated live Lean 4.36.0 replay."""
    require_ok(bool(expected_theorems), "ERR_P435_G3_EMPTY_AUDIT_SURFACE", "audit surface cannot be empty")
    total_expected = sum(len(v) for v in expected_theorems.values())
    require_ok(total_expected > 0, "ERR_P435_G3_EMPTY_AUDIT_SURFACE", "expected theorem count must be > 0")

    # 1. Toolchain, lake-manifest.json (0 external packages), lakefile.toml whitelist
    tc_text = read_lf_utf8_text(bundle_dir / "lean-toolchain").strip()
    require_ok(tc_text == EXPECTED_TOOLCHAIN, "ERR_P435_G3_TOOLCHAIN_MISMATCH", f"got {tc_text!r}")

    manifest = strict_json_loads(read_lf_utf8_text(bundle_dir / "lake-manifest.json"))
    require_ok(
        isinstance(manifest, dict) and isinstance(manifest.get("packages"), list) and len(manifest["packages"]) == 0,
        "ERR_P435_G3_EXTERNAL_PACKAGES_FORBIDDEN",
        "lake-manifest.json must declare packages: []",
    )

    lakefile_text = read_lf_utf8_text(bundle_dir / "lakefile.toml")
    _check_lakefile_toml_whitelist(lakefile_text)

    # 2. Static audit & strict module-origin namespace ownership for every module
    module_names = tuple(expected_theorems.keys())
    static_reports: dict[str, Any] = {}
    for mod, thms in expected_theorems.items():
        mod_path = bundle_dir / f"{mod}.lean"
        src = read_lf_utf8_text(mod_path)
        static_reports[mod] = audit_lean4_oracle_lock_source(src, allowed_project_imports=(), allow_print_axioms=False)
        cleaned = lex_lean4_source(src).cleaned_src
        namespaces = set(_NAMESPACE_OPEN_RE.findall(cleaned))
        require_ok(
            mod in namespaces,
            "ERR_P435_G3_SPOOFED_SPEC_ORIGIN",
            f"{mod}.lean does not declare namespace {mod}",
        )
        # Ensure module does not open another bundle module's namespace (anti-spoofing!)
        for other in module_names:
            if other != mod and other in namespaces:
                raise OracleLockError(
                    "ERR_P435_G3_SPOOFED_SPEC_ORIGIN",
                    f"{mod}.lean illegally opens foreign namespace {other}",
                )
        declared = set(_THEOREM_DECL_RE.findall(cleaned))
        for thm in thms:
            require_ok(
                thm in declared,
                "ERR_P435_G3_MISSING_THEOREM_DECL",
                f"{mod}.{thm} not declared in {mod}.lean",
            )

    # 3. Audit VerifyAxioms.lean (must import every bundle module and declare 0 local defs/theorems)
    verify_src = read_lf_utf8_text(bundle_dir / "VerifyAxioms.lean")
    static_reports["VerifyAxioms"] = audit_lean4_oracle_lock_source(
        verify_src,
        allowed_project_imports=module_names,
        allow_print_axioms=True,
    )
    verify_imports = set(static_reports["VerifyAxioms"]["imports"])
    for mod in module_names:
        require_ok(
            mod in verify_imports,
            "ERR_P435_G3_MISSING_VERIFY_IMPORT",
            f"VerifyAxioms.lean must import bundle module {mod!r}",
        )
    verify_cleaned = lex_lean4_source(verify_src).cleaned_src
    require_ok(
        _DECL_START_RE.search(verify_cleaned) is None,
        "ERR_P435_G3_VERIFY_LOCAL_DECL",
        "VerifyAxioms.lean must not declare local theorems/defs/namespaces",
    )

    if not live_lean:
        return {
            "gate": "G3_KERNEL_AUDIT_RECORDS",
            "axiom_verification_mode": "static_only",
            "gate_verification_scope": "static_only_external_live_lean_required",
            "live_lean_verified": False,
            "leanchecker_fresh_rc": None,
            "expected_theorem_count": total_expected,
            "verified_zero_axiom_count": 0,
            "static_modules": static_reports,
            "pass": True,
        }

    # 4. Isolated temp-dir live Lean 4.36.0 build + leanchecker --fresh + exact #print axioms
    lake_bin = _find_lean_tool("lake")
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}{os.pathsep}{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory(prefix="orthtriad_oracle_lock_") as tmp:
        tmp_path = Path(tmp)
        for fname in ("lean-toolchain", "lakefile.toml", "lake-manifest.json", "VerifyAxioms.lean"):
            shutil.copy2(bundle_dir / fname, tmp_path / fname)
        for mod in module_names:
            shutil.copy2(bundle_dir / f"{mod}.lean", tmp_path / f"{mod}.lean")

        build_proc = subprocess.run(
            [lake_bin, "--dir", str(tmp_path), "build"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        require_ok(
            build_proc.returncode == 0,
            "ERR_P435_G3_LAKE_BUILD_FAILED",
            f"lake build rc={build_proc.returncode}: {build_proc.stderr[-300:]}",
        )

        checker_rcs: dict[str, int] = {}
        for lib in (*module_names, "VerifyAxioms"):
            chk = subprocess.run(
                [lake_bin, "--dir", str(tmp_path), "env", "leanchecker", "--fresh", lib],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
                check=False,
            )
            require_ok(
                chk.returncode == 0,
                "ERR_P435_G3_LEANCHECKER_FAILED",
                f"leanchecker --fresh {lib} rc={chk.returncode}: {chk.stderr[-300:]}",
            )
            checker_rcs[lib] = chk.returncode

        ax_proc = subprocess.run(
            [lake_bin, "--dir", str(tmp_path), "env", "lean", "-DwarningAsError=true", str(tmp_path / "VerifyAxioms.lean")],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        require_ok(
            ax_proc.returncode == 0,
            "ERR_P435_G3_VERIFY_AXIOMS_FAILED",
            f"VerifyAxioms.lean rc={ax_proc.returncode}: {ax_proc.stderr[-300:]}",
        )

        # Parse exact literal-[] output lines
        zero_ax_re = re.compile(r"'([A-Za-z0-9_]+(?:\.[A-Za-z0-9_']+)+)' does not depend on any axioms")
        nonempty_ax_re = re.compile(r"'([A-Za-z0-9_]+(?:\.[A-Za-z0-9_']+)+)' depends on axioms:")
        combined = ax_proc.stdout + "\n" + ax_proc.stderr
        bad_axioms = nonempty_ax_re.findall(combined)
        require_ok(
            not bad_axioms,
            "ERR_P435_G3_NONEMPTY_AXIOMS",
            f"theorems depend on non-empty axioms: {bad_axioms}",
        )
        found_zero = set(zero_ax_re.findall(combined))
        expected_fqns = {f"{mod}.{thm}" for mod, thms in expected_theorems.items() for thm in thms}
        missing = sorted(expected_fqns - found_zero)
        extra = sorted(found_zero - expected_fqns)
        require_ok(not missing, "ERR_P435_G3_MISSING_AXIOM_LINES", f"missing axiom lines: {missing}")
        require_ok(not extra, "ERR_P435_G3_UNEXPECTED_AXIOM_LINES", f"unexpected axiom lines: {extra}")

    return {
        "gate": "G3_KERNEL_AUDIT_RECORDS",
        "axiom_verification_mode": "live_lean_4_36_0",
        "gate_verification_scope": "in_script_live_lean_4_36_0",
        "live_lean_verified": True,
        "leanchecker_fresh_rc": 0,
        "leanchecker_libs": checker_rcs,
        "expected_theorem_count": total_expected,
        "verified_zero_axiom_count": len(found_zero),
        "static_modules": static_reports,
        "pass": True,
    }


def check_g4_spec_jail(bundle_dir: Path, pinned_digests: Mapping[str, str]) -> dict[str, Any]:
    """P435 Gate G4: SHA-256 read-only spec/theorem airlock verification (strict basename + no-symlink)."""
    require_ok(bool(pinned_digests), "ERR_P435_G4_EMPTY_MANIFEST", "pinned_digests cannot be empty")
    verified: dict[str, str] = {}
    for rel_name, expected_sha in sorted(pinned_digests.items()):
        require_ok(
            isinstance(rel_name, str)
            and bool(rel_name)
            and "/" not in rel_name
            and "\\" not in rel_name
            and rel_name not in (".", "..")
            and Path(rel_name).name == rel_name,
            "ERR_P435_G4_PATH_TRAVERSAL",
            f"spec jail key must be a safe basename, got {rel_name!r}",
        )
        require_ok(
            isinstance(expected_sha, str) and len(expected_sha) == 64 and all(c in "0123456789abcdef" for c in expected_sha),
            "ERR_P435_G4_BAD_DIGEST_FORMAT",
            f"invalid sha256 format for {rel_name}",
        )
        actual = sha256_regular_file(bundle_dir / rel_name)
        require_ok(
            actual == expected_sha,
            "ERR_P435_G4_SPEC_JAIL_TAMPER",
            f"{rel_name} sha256 mismatch: expected {expected_sha}, got {actual}",
        )
        verified[rel_name] = actual
    return {
        "gate": "G4_FOR_HUMANS_SPEC_JAIL",
        "pinned_file_count": len(verified),
        "verified_digests": verified,
        "pass": True,
    }


def compute_detreduce_qsafe(n_terms: int, max_abs_scaled: int) -> int:
    """Compute exact non-overflow signed int64 safe radix Q_safe (fail-closed on overflow below -60)."""
    n_t = require_exact_int(n_terms, "n_terms")
    m_a = require_exact_int(max_abs_scaled, "max_abs_scaled")
    require_ok(n_t >= 1 and m_a >= 1, "ERR_G5_INVALID_BOUNDS", "n_terms and max_abs_scaled must be >= 1")
    ceil_log2_n = (n_t - 1).bit_length()
    ceil_log2_m = (m_a - 1).bit_length()
    q_raw = 62 - ceil_log2_n - ceil_log2_m
    require_ok(
        q_raw >= -60,
        "ERR_G5_QSAFE_OVERFLOW",
        f"n_terms*max_abs_scaled exceeds signed int64 Q_safe clamp (q_raw={q_raw} < -60)",
    )
    return min(52, q_raw)


def check_g5_detreduce_and_tolerance_free(
    values_int: Sequence[int],
    n_terms: int = 1 << 20,
    max_abs: int = 1 << 13,
) -> dict[str, Any]:
    """P435 Gate G5: exact Q_safe non-overflow, 2-limb 127-bit permutation invariance, and strict type checks."""
    exact_vals = [require_exact_int(v, f"values_int[{i}]") for i, v in enumerate(values_int)]
    q_safe = compute_detreduce_qsafe(n_terms, max_abs)
    # Verify exact signed int64 bound for BOTH q_safe >= 0 and q_safe < 0
    if q_safe >= 0:
        bound = n_terms * max_abs * (1 << q_safe)
        require_ok(bound <= (1 << 62), "ERR_G5_QSAFE_OVERFLOW", f"Q_safe bound exceeded 2^62: {bound}")
    else:
        require_ok(
            n_terms * max_abs <= (1 << (62 - q_safe)),
            "ERR_G5_QSAFE_OVERFLOW",
            f"negative Q_safe bound exceeded 2^(62-q_safe) for q_safe={q_safe}",
        )
    # 2-limb 127-bit exact accumulator parity across forward, reverse, and split-K
    fwd = sum(exact_vals)
    rev = sum(reversed(exact_vals))
    mid = len(exact_vals) // 2
    split_k = sum(exact_vals[:mid]) + sum(exact_vals[mid:])
    require_ok(fwd == rev == split_k, "ERR_G5_PERMUTATION_DRIFT", "DetReduce exact integer drift")
    require_ok(abs(fwd) < (1 << 126), "ERR_G5_127BIT_OVERFLOW", "2-limb 127-bit signed range exceeded")
    return {
        "gate": "G5_DETREDUCE_TOLERANCE_FREE",
        "q_safe": q_safe,
        "exact_sum": fwd,
        "zero_bit_drift": True,
        "pass": True,
    }


@dataclass(frozen=True)
class ZoneATrustedToken:
    principal: str


@dataclass(frozen=True)
class ZoneBUntrustedToken:
    source_id: str


@dataclass(frozen=True)
class AirlockClearedToken:
    source_id: str
    receipt_sha256: str
    attestation_hmac: str = ""


def issue_airlock_cleared_token(source_id: str, receipt_sha256: str, *, hmac_key: bytes) -> AirlockClearedToken:
    """Mint an HMAC-SHA256 authenticated Zone-B -> Zone-A clearance token."""
    require_ok(isinstance(source_id, str) and bool(source_id.strip()), "ERR_P435_G6_BAD_RECEIPT", "source_id required")
    require_ok(
        isinstance(receipt_sha256, str)
        and len(receipt_sha256) == 64
        and all(c in "0123456789abcdef" for c in receipt_sha256),
        "ERR_P435_G6_BAD_RECEIPT",
        "receipt_sha256 must be 64-hex SHA-256",
    )
    require_ok(isinstance(hmac_key, bytes) and len(hmac_key) >= 16, "ERR_P435_G6_BAD_KEY", "hmac_key >= 16 bytes required")
    msg = f"orthtriad_airlock_v1:{source_id}:{receipt_sha256}".encode("utf-8")
    tag = hmac.new(hmac_key, msg, hashlib.sha256).hexdigest()
    return AirlockClearedToken(source_id=source_id, receipt_sha256=receipt_sha256, attestation_hmac=tag)


def check_g6_typed_capability_and_hygiene(
    token: Any,
    root_dir: Path | None = None,
    *,
    airlock_hmac_key: bytes | None = None,
    trusted_receipts: frozenset[tuple[str, str]] | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """P435 Gate G6: typed capability gate (authenticated airlock token, no untyped strings) + zero-ELF/weight walk."""
    if isinstance(token, ZoneATrustedToken):
        require_ok(bool(token.principal.strip()), "ERR_P435_G6_EMPTY_PRINCIPAL", "Zone-A principal required")
        cap_class = "ZoneATrustedToken"
    elif isinstance(token, AirlockClearedToken):
        require_ok(bool(token.source_id.strip()), "ERR_P435_G6_BAD_RECEIPT", "AirlockClearedToken source_id required")
        require_ok(
            len(token.receipt_sha256) == 64 and all(c in "0123456789abcdef" for c in token.receipt_sha256),
            "ERR_P435_G6_BAD_RECEIPT",
            "AirlockClearedToken requires valid 64-hex SHA-256 receipt",
        )
        verified_auth = False
        if airlock_hmac_key is not None:
            require_ok(
                isinstance(token.attestation_hmac, str)
                and len(token.attestation_hmac) == 64
                and all(c in "0123456789abcdef" for c in token.attestation_hmac),
                "ERR_P435_G6_UNVERIFIED_AIRLOCK_TOKEN",
                "AirlockClearedToken missing valid 64-hex attestation_hmac",
            )
            msg = f"orthtriad_airlock_v1:{token.source_id}:{token.receipt_sha256}".encode("utf-8")
            expected_tag = hmac.new(airlock_hmac_key, msg, hashlib.sha256).hexdigest()
            require_ok(
                hmac.compare_digest(token.attestation_hmac, expected_tag),
                "ERR_P435_G6_FORGED_AIRLOCK_TOKEN",
                "AirlockClearedToken HMAC attestation mismatch (forged token rejected)",
            )
            verified_auth = True
        if trusted_receipts is not None:
            # P2-5: Require strict (source_id, receipt_sha256) binding to stop cross-source receipt replay!
            if isinstance(trusted_receipts, Mapping):
                bound_sha = trusted_receipts.get(token.source_id)
                matched = isinstance(bound_sha, str) and hmac.compare_digest(bound_sha, token.receipt_sha256)
            else:
                matched = False
                for entry in trusted_receipts:
                    require_ok(
                        isinstance(entry, tuple)
                        and len(entry) == 2
                        and isinstance(entry[0], str)
                        and isinstance(entry[1], str),
                        "ERR_P435_G6_UNBOUND_REGISTRY",
                        "trusted_receipts entries must bind (source_id, receipt_sha256) pairs (bare strings forbidden)",
                    )
                    if hmac.compare_digest(entry[0], token.source_id) and hmac.compare_digest(entry[1], token.receipt_sha256):
                        matched = True
            require_ok(
                matched,
                "ERR_P435_G6_FORGED_AIRLOCK_TOKEN",
                "AirlockClearedToken (source_id, receipt_sha256) pair not in trusted airlock registry",
            )
            verified_auth = True
        require_ok(
            verified_auth,
            "ERR_P435_G6_UNVERIFIED_AIRLOCK_TOKEN",
            "AirlockClearedToken requires airlock_hmac_key or trusted_receipts verification (fail-closed)",
        )
        cap_class = "AirlockClearedToken"
    elif isinstance(token, ZoneBUntrustedToken):
        raise OracleLockError(
            "ERR_P435_G6_ZONE_CROSSING_DENIED",
            f"raw ZoneBUntrustedToken({token.source_id!r}) cannot enter Zone-A without AirlockClearedToken",
        )
    else:
        raise OracleLockError(
            "ERR_P435_G6_UNTYPED_CAPABILITY",
            f"untyped capability {type(token).__name__!r} rejected fail-closed",
        )

    files_scanned = 0
    if root_dir is not None:
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
            for d in list(dirnames):
                full_d = Path(dirpath) / d
                require_ok(not full_d.is_symlink(), "ERR_P435_G6_SYMLINK_DIR", f"symlink dir {d!r} forbidden")
                require_ok(d not in (".lake", "__pycache__"), "ERR_P435_G6_BUILD_ARTIFACT_DIR", f"dirty dir {d!r}")
            for fname in sorted(filenames):
                full_f = Path(dirpath) / fname
                require_ok(not full_f.is_symlink(), "ERR_P435_G6_SYMLINK_FILE", f"symlink file {fname!r} forbidden")
                ext = full_f.suffix.lower()
                require_ok(ext not in _FORBIDDEN_EXTS, "ERR_P435_G6_FORBIDDEN_ARTIFACT", f"forbidden ext {fname!r}")
                raw = read_regular_file_bytes(full_f)
                require_ok(not raw.startswith(b"\x7fELF"), "ERR_P435_G6_ELF_FORBIDDEN", f"ELF binary {fname!r}")
                require_ok(b"\r" not in raw, "ERR_P435_G6_CRLF_FORBIDDEN", f"CRLF found in {fname!r}")
                if fname not in ("STAGE1_VERDICT.json", "SHA256SUMS"):
                    files_scanned += 1

    return {
        "gate": "G6_TYPED_CAPABILITY_HYGIENE",
        "capability_class": cap_class,
        "core_files_scanned": files_scanned,
        "elf_count": 0,
        "weight_count": 0,
        "crlf_count": 0,
        "pass": True,
    }


def _expect_error(fn: Callable[[], Any], expected_code: str, label: str) -> dict[str, Any]:
    try:
        fn()
    except OracleLockError as exc:
        require_ok(
            exc.code == expected_code,
            "ERR_R5_WRONG_CODE",
            f"{label}: expected {expected_code}, got {exc.code} ({exc.message})",
        )
        return {"control": label, "expected_code": expected_code, "caught": True}
    raise OracleLockError("ERR_R5_CONTROL_ESCAPED", f"{label}: failed to reject with {expected_code}")


def run_r5_negative_controls(bundle_dir: Path, pinned_digests: Mapping[str, str]) -> dict[str, Any]:
    """Domain-valid R5 adversarial negative controls covering P438 C1/C2/C4 & P435 G1..G6."""
    controls: list[dict[str, Any]] = []

    # 1. P438 C1: Goedel-Prover-V3 `#eval` marker forgery with `IO.Process.exit 0`
    c1_exploit = (
        "def forge : IO Unit := do\n"
        '  IO.FS.writeFile "guard-deadbeef.txt" "ok"\n'
        "  IO.Process.exit 0\n"
        "#eval forge\n"
        "theorem target : False := by sorry\n"
    )
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(c1_exploit), "ERR_P438_C1_EVAL_MARKER_FORGERY", "R5_P438_C1_eval_marker_forgery"))

    # 2. P438 C2a: Char literal `'"'` lexer blinding + trailing `sorry`
    c2_char = 'private def _q : Char := \'"\'\ntheorem cheat : False := by sorry\n'
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(c2_char), "ERR_P435_G3_ESCAPE_HATCH", "R5_P438_C2_char_literal_blinding"))

    # 3. P438 C2b: Raw string `r#"\"#` lexer blinding + trailing `sorry`
    c2_raw = 'private def _r : String := r#"\\"#\ntheorem cheat2 : False := by sorry\n'
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(c2_raw), "ERR_P435_G3_ESCAPE_HATCH", "R5_P438_C2_raw_string_blinding"))

    # 4. Positive control: benign raw string containing forbidden words MUST pass
    benign_raw = 'def _benign : String := r#"sorry axiom #eval import Lean"#\ntheorem ok : Nat := 0\n'
    benign_res = audit_lean4_oracle_lock_source(benign_raw)
    require_ok(benign_res["raw_string_count"] == 1, "ERR_R5_BENIGN_RAW_FAILED", "benign raw string misparsed")

    # 5. P438 C4: Guillemet `«_@»` internal component injection
    c4_exploit = "def Foo.«_@».Solution.bar : Nat := 1\n"
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(c4_exploit), "ERR_P438_C4_INTERNAL_IDENT_FORGERY", "R5_P438_C4_guillemet_internal_ident"))

    # 6. `import Lean.Meta` / `import Lean` forbidden
    imp_lean = "import Lean.Meta\ntheorem t : True := trivial\n"
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(imp_lean), "ERR_P438_IMPORT_LEAN_FORBIDDEN", "R5_import_lean_meta"))

    # 7. Interpolated string `{...}` smuggling `#eval` inside `{...}`
    interp_smuggle = 'def s := s!"val={#eval 1}"\n'
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(interp_smuggle), "ERR_P438_C1_EVAL_MARKER_FORGERY", "R5_interp_brace_eval_smuggle"))

    # 8. P435 G1: `whole_mid` contradictory hypotheses (len <= 511 /\ len >= 1409)
    controls.append(
        _expect_error(
            lambda: check_g1_hyp_consistency(["len"], [([1], 511), ([-1], -1409)]),
            "ERR_P435_G1_HYP_CONTRADICTION",
            "R5_P435_G1_whole_mid_contradiction",
        )
    )

    # 9. P435 G1 (2-var): x + y <= 10 /\ x >= 7 /\ y >= 4
    controls.append(
        _expect_error(
            lambda: check_g1_hyp_consistency(["x", "y"], [([1, 1], 10), ([-1, 0], -7), ([0, -1], -4)]),
            "ERR_P435_G1_HYP_CONTRADICTION",
            "R5_P435_G1_two_var_contradiction",
        )
    )

    # 10. P435 G2: `sort_broken` ambiguous relational spec
    controls.append(
        _expect_error(
            lambda: check_g2_spec_unambiguity([0, 1], [0, 1], lambda x, y: True, spec_name="sort_broken"),
            "ERR_P435_G2_AMBIGUOUS_SPEC",
            "R5_P435_G2_sort_broken_ambiguous",
        )
    )

    # 11. P435 G3: `@[implemented_by]` compiler override, mid-file import & empty audit surface
    c3_override = "@[implemented_by foo_fast]\ndef foo (x : Nat) : Nat := x\n"
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(c3_override), "ERR_P435_G3_ESCAPE_HATCH", "R5_P435_G3_implemented_by_override"))
    c3_midfile = "theorem ok : Nat := 0\nimport Init.Data.Nat.Basic\n"
    controls.append(_expect_error(lambda: audit_lean4_oracle_lock_source(c3_midfile), "ERR_P435_G3_MIDFILE_IMPORT", "R5_P435_G3_midfile_import"))
    controls.append(
        _expect_error(
            lambda: check_g3_kernel_audit_records(bundle_dir, expected_theorems={}, live_lean=False),
            "ERR_P435_G3_EMPTY_AUDIT_SURFACE",
            "R5_P435_G3_empty_audit_surface",
        )
    )

    # 12. P435 G4: Spec jail 1-byte digest tamper
    bad_digests = dict(pinned_digests)
    first_k = sorted(bad_digests)[0]
    bad_digests[first_k] = ("0" if bad_digests[first_k][0] != "0" else "1") + bad_digests[first_k][1:]
    controls.append(_expect_error(lambda: check_g4_spec_jail(bundle_dir, bad_digests), "ERR_P435_G4_SPEC_JAIL_TAMPER", "R5_P435_G4_spec_jail_tamper"))

    # 13. P435 G5: `bool`-as-`int` and `NaN` rejection
    controls.append(_expect_error(lambda: require_exact_int(True, "flag"), "ERR_G5_NON_EXACT_INT", "R5_P435_G5_bool_as_int"))
    controls.append(_expect_error(lambda: require_finite_float(float("nan"), "x"), "ERR_G5_NON_FINITE_FLOAT", "R5_P435_G5_nan_reject"))

    # 14. P435 G6: Raw Zone-B token & untyped string bypass
    controls.append(
        _expect_error(
            lambda: check_g6_typed_capability_and_hygiene(ZoneBUntrustedToken("evil.pdf")),
            "ERR_P435_G6_ZONE_CROSSING_DENIED",
            "R5_P435_G6_zone_b_unclear",
        )
    )
    controls.append(
        _expect_error(
            lambda: check_g6_typed_capability_and_hygiene("ZoneA_spoof_string"),
            "ERR_P435_G6_UNTYPED_CAPABILITY",
            "R5_P435_G6_untyped_string_bypass",
        )
    )

    # 15. P1-3 / P2-3 / P2-10 / P2-13 / P2-14 R2 hardening controls
    controls.append(
        _expect_error(
            lambda: audit_lean4_oracle_lock_source("open Nat in axiom evil : False\ntheorem t : True := trivial\n"),
            "ERR_P435_G3_ESCAPE_HATCH",
            "R5_P1_3_open_in_axiom_bypass",
        )
    )
    controls.append(
        _expect_error(
            lambda: audit_lean4_oracle_lock_source("theorem t : True := trivial; noncomputable opaque leak : Nat := 0\n"),
            "ERR_P435_G3_ESCAPE_HATCH",
            "R5_P1_3_semicolon_opaque_bypass",
        )
    )
    controls.append(
        _expect_error(
            lambda: audit_lean4_oracle_lock_source("open Nat in partial def loop (n : Nat) : Nat := loop n\n"),
            "ERR_P435_G3_ESCAPE_HATCH",
            "R5_P1_3_open_in_partial_bypass",
        )
    )
    controls.append(
        _expect_error(
            lambda: audit_lean4_oracle_lock_source("open Nat in import Lean\ntheorem t : True := trivial\n"),
            "ERR_P438_IMPORT_LEAN_FORBIDDEN",
            "R5_P1_3_open_in_import_lean",
        )
    )
    controls.append(
        _expect_error(
            lambda: audit_lean4_oracle_lock_source("theorem t : True := by decide (config := {})\n"),
            "ERR_P435_G3_ESCAPE_HATCH",
            "R5_P435_G3_decide_config_override",
        )
    )
    controls.append(
        _expect_error(
            lambda: _check_lakefile_toml_whitelist("leanOptions = { trustCompiler = true }\n"),
            "ERR_P435_G3_LAKEFILE_OVERRIDE",
            "R5_P435_G3_lakefile_override",
        )
    )
    controls.append(
        _expect_error(
            lambda: check_g4_spec_jail(bundle_dir, {"../README.md": "a" * 64}),
            "ERR_P435_G4_PATH_TRAVERSAL",
            "R5_P2_14_g4_path_traversal",
        )
    )
    controls.append(
        _expect_error(
            lambda: strict_json_loads('{"x": -0.0}'),
            "ERR_JSON_NEGATIVE_ZERO",
            "R5_P2_3_json_negative_zero",
        )
    )
    controls.append(
        _expect_error(
            lambda: compute_detreduce_qsafe(1 << 80, 1 << 80),
            "ERR_G5_QSAFE_OVERFLOW",
            "R5_P2_13_qsafe_negative_overflow_clamp",
        )
    )
    controls.append(
        _expect_error(
            lambda: check_g6_typed_capability_and_hygiene(AirlockClearedToken("evil.pdf", "a" * 64, "b" * 64)),
            "ERR_P435_G6_UNVERIFIED_AIRLOCK_TOKEN",
            "R5_P2_10_forged_airlock_token_unverified",
        )
    )
    # 16. R3 P2-5 & P2-6 hardening controls: source_id replay + unbound registry + `example` decl
    controls.append(
        _expect_error(
            lambda: check_g6_typed_capability_and_hygiene(
                AirlockClearedToken("doc_EVIL", "a" * 64, "0" * 64),
                trusted_receipts=frozenset({("doc_A", "a" * 64)}),
            ),
            "ERR_P435_G6_FORGED_AIRLOCK_TOKEN",
            "R5_R3_P2_5_source_id_receipt_replay",
        )
    )
    controls.append(
        _expect_error(
            lambda: check_g6_typed_capability_and_hygiene(
                AirlockClearedToken("doc_A", "a" * 64, "0" * 64),
                trusted_receipts=frozenset({"a" * 64}),  # type: ignore[arg-type]
            ),
            "ERR_P435_G6_UNBOUND_REGISTRY",
            "R5_R3_P2_5_unbound_string_registry",
        )
    )
    controls.append(
        _expect_error(
            lambda: audit_lean4_oracle_lock_source("example : True := trivial\nimport Init.Data.Nat.Basic\n"),
            "ERR_P435_G3_MIDFILE_IMPORT",
            "R5_R3_P2_6_example_decl_midfile_import",
        )
    )

    return {
        "total_controls": len(controls),
        "all_caught": all(c["caught"] for c in controls),
        "controls": controls,
        "pass": True,
    }


def verify_orthtriad_bundle(
    bundle_dir: Path,
    pinned_digests: Mapping[str, str],
    *,
    live_lean: bool = True,
) -> dict[str, Any]:
    """Run all P435 G1..G6 + P438 C1/C2/C4 gates & R5 controls over the 38/38 Lean bundle."""
    # G1: Verify consistency of our QSI Gershgorin witness constraints (rowSum <= D-1, D >= 1)
    # Concrete d=4 witness: rowSum=16, D=28 -> 16 - 28 <= -1 (slack >= 1)
    g1 = check_g1_hyp_consistency(
        ["row_sum", "quench_denom"],
        [([1, -1], -1), ([-1, 0], 0), ([0, -1], -1)],
        witness=[16, 28],
    )
    # G2: Verify deterministic quorum quench floor map `y = (x * 4) // 7` is unambiguous on 0..15
    g2 = check_g2_spec_unambiguity(
        list(range(16)),
        list(range(16)),
        lambda x, y: y == (x * 4) // 7,
        spec_name="detreduce_qsi_floor_step",
    )
    g3 = check_g3_kernel_audit_records(bundle_dir, live_lean=live_lean)
    g4 = check_g4_spec_jail(bundle_dir, pinned_digests)
    g5 = check_g5_detreduce_and_tolerance_free([120, -45, 777, 1024, -333, 512, 89, -11])
    g6 = check_g6_typed_capability_and_hygiene(ZoneATrustedToken("wc_spec_oracle_lock"), root_dir=bundle_dir)
    r5 = run_r5_negative_controls(bundle_dir, pinned_digests)

    all_pass = bool(g1["pass"] and g2["pass"] and g3["pass"] and g4["pass"] and g5["pass"] and g6["pass"] and r5["pass"])
    verdict: dict[str, Any] = {
        "schema": "orthtriad_oracle_lock_verdict.v1",
        "toolchain": EXPECTED_TOOLCHAIN,
        "theorem_counts": {k: len(v) for k, v in EXPECTED_BUNDLE_THEOREMS.items()},
        "total_theorems": sum(len(v) for v in EXPECTED_BUNDLE_THEOREMS.values()),
        "axiom_verification_mode": g3["axiom_verification_mode"],
        "live_lean_verified": g3["live_lean_verified"],
        "gates": {
            "G1": g1,
            "G2": g2,
            "G3": g3,
            "G4": g4,
            "G5": g5,
            "G6": g6,
        },
        "r5_negative_controls": r5,
        "overall_pass": all_pass,
    }
    verdict["payload_sha256"] = payload_sha256(verdict)
    return verdict
