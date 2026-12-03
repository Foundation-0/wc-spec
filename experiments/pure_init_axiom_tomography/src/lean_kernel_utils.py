"""Deterministic Pure-Init Lean 4.36.0 kernel utilities, lexer, and axiom gate.

CPU-only (CUDA_VISIBLE_DEVICES=""), zero bare asserts, strict nested-comment /
string-literal-aware Lean lexer, live `#print axioms` parsing, and isolated
`lean` / `leanchecker` / `lake` runners.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

PURE_INIT_ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
LEAN_4360_VERSION_RE = re.compile(r"^Lean \(version 4\.36\.0,")
PRINT_AXIOMS_LIST_RE = re.compile(
    r"^'([^']+)' depends on axioms: \[([^\]]*)\]\s*$", re.MULTILINE
)
PRINT_AXIOMS_NONE_RE = re.compile(
    r"^'([^']+)' does not depend on any axioms\s*$", re.MULTILINE
)
NATIVE_DECIDE_AX_RE = re.compile(r"(?:^|\.)_native\.native_decide\.ax_")
FORBIDDEN_STATIC_TOKENS: tuple[str, ...] = (
    "sorry",
    "sorryAx",
    "admit",
    "axiom",
    "opaque",
    "unsafe",
    "partial",
    "implemented_by",
    "extern",
    "ofReduceBool",
    "trustCompiler",
    "debug.skipKernelTC",
    "unsafeCast",
    "lcProof",
    "lcErased",
    "native_decide",
)
_CLASSICAL_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9_'])Classical\.")
_LOCAL_ASSIGN_KEYWORDS: frozenset[str] = frozenset({"let", "letI", "have", "haveI", "let_fun"})
_TOP_LEVEL_DECL_KEYWORDS: frozenset[str] = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "axiom",
        "abbrev",
        "structure",
        "inductive",
        "class",
        "instance",
        "opaque",
        "example",
        "import",
        "namespace",
        "section",
        "end",
        "variable",
        "universe",
        "set_option",
        "attribute",
        "export",
    }
)
_HEADER_MODIFIER_KEYWORDS: frozenset[str] = frozenset({"private", "protected", "noncomputable"})
_THEOREM_DECL_START_RE = re.compile(
    r"^(?:theorem|lemma)\s+(?:«[^»]+»|[A-Za-z_][A-Za-z0-9_']*)(?:\.(?:«[^»]+»|[A-Za-z_][A-Za-z0-9_']*))*(?:\.\{[^}]*\})?"
)


class GuardError(ValueError):
    """Fail-closed domain guard error carrying an explicit machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require(condition: bool, code: str, message: str) -> None:
    """Fail-closed guard replacing bare asserts everywhere."""
    if not condition:
        raise GuardError(code, message)


def require_strict_int(value: Any, code: str, name: str) -> int:
    """Verify value is strictly an int (rejecting bool)."""
    require(type(value) is int, code, f"{name} must be strict int, got {type(value).__name__}")
    return value


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object_pairs_hook rejecting duplicate keys fail-closed."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def parse_finite_float(s: str) -> float:
    """Strict JSON float parser rejecting NaN, Inf, -0.0, and non-zero underflow to 0.0."""
    val = float(s)
    require(math.isfinite(val), "JSON_NONFINITE_FLOAT", f"non-finite float literal: {s!r}")
    mantissa = s.lower().split("e", 1)[0]
    if val == 0.0 and any(ch in "123456789" for ch in mantissa):
        raise GuardError("JSON_UNDERFLOW_FLOAT", f"non-zero float literal underflowed to 0.0: {s!r}")
    require(
        not (val == 0.0 and math.copysign(1.0, val) < 0.0),
        "JSON_NEG_ZERO_FLOAT",
        f"negative zero float literal forbidden: {s!r}",
    )
    return val


def _reject_json_constant(const: str) -> Any:
    raise GuardError("JSON_NONFINITE_CONST", f"forbidden JSON constant: {const!r}")


def load_json_strict(path: Path) -> Any:
    """Load UTF-8 LF-only JSON strictly (no CR, no duplicate keys, no NaN/Inf/-0.0/underflow)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise GuardError("JSON_READ_ERROR", f"failed reading {path.name}: {exc}") from exc
    require(b"\r" not in raw, "CRLF_FORBIDDEN", f"CR byte found in {path.name}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GuardError("JSON_BAD_UTF8", f"invalid UTF-8 in {path.name}: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_float=parse_finite_float,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise GuardError("JSON_DECODE_ERROR", f"malformed JSON in {path.name}: {exc}") from exc


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 LF-only canonical JSON encoding."""
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    data = text.encode("utf-8")
    require(b"\r" not in data, "CRLF_IN_OUTPUT", "canonical JSON must be LF-only")
    return data


def write_atomic_utf8(path: Path, text: str) -> str:
    """Atomically write LF-only UTF-8 text via O_CREAT|O_EXCL|O_NOFOLLOW temp file."""
    require("\r" not in text, "CRLF_FORBIDDEN", f"refusing to write CR to {path.name}")
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    for attempt in range(32):
        tmp_path = path.parent / f".{path.name}.{os.getpid()}.{attempt}.tmp"
        try:
            fd = os.open(str(tmp_path), flags, 0o644)
        except FileExistsError:
            continue
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp_path), str(path))
            return digest
        except BaseException:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
    raise GuardError("ATOMIC_WRITE_EXHAUSTED", f"could not allocate unique temp file for {path.name}")


def sha256_file(path: Path) -> str:
    """Compute exact 64-char hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_lean_comments_and_strings(src: str, keep_strings: bool = False) -> str:
    """Character-by-character Lean 4 lexer stripping nested /- ... -/, -- ..., strings, chars.

    Supports raw strings (`r"..."`, `r#"..."#` with word boundary) and interpolated strings
    (`s!"{...}"`, `ident!"{...}"`) preserving code inside `{...}` interpolations.
    Raises GuardError on unclosed block comment or unclosed string literal (fail-closed).
    """
    n = len(src)
    i = 0
    out: list[str] = []
    block_depth = 0
    in_interp_lit = False
    interp_brace_stack: list[int] = []
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_interp_lit:
            if ch == "\\":
                require(i + 1 < n, "LEAN_UNCLOSED_STRING", "unclosed interpolated string escape")
                if keep_strings:
                    out.append(src[i : i + 2])
                else:
                    out.append(" \n" if nxt == "\n" else "  ")
                i += 2
                continue
            if ch == '"':
                out.append('"' if keep_strings else " ")
                in_interp_lit = False
                i += 1
                continue
            if ch == "{":
                out.append("{")
                in_interp_lit = False
                interp_brace_stack.append(0)
                i += 1
                continue
            out.append(ch if keep_strings else ("\n" if ch == "\n" else " "))
            i += 1
            continue
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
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
            out.append("  ")
            i += 2
            continue
        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Interpolated string literal: ident!"...{expr}..."
        if ch == "!" and nxt == '"' and i > 0 and (src[i - 1].isalnum() or src[i - 1] in ("_", "'")):
            out.append('!"' if keep_strings else "  ")
            in_interp_lit = True
            i += 2
            continue
        # Raw string literal: r"..." or r#"..."# (requires identifier word boundary before `r`)
        if (
            ch == "r"
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in ("_", "'")))
            and i + 1 < n
            and (src[i + 1] == '"' or src[i + 1] == "#")
        ):
            j = i + 1
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                start = i
                j += 1
                closing = '"' + ("#" * hashes)
                end_idx = src.find(closing, j)
                require(end_idx != -1, "LEAN_UNCLOSED_RAW_STRING", "unclosed raw string literal")
                end_pos = end_idx + len(closing)
                seg = src[start:end_pos]
                if keep_strings:
                    out.append(seg)
                else:
                    out.append("".join("\n" if c == "\n" else " " for c in seg))
                i = end_pos
                continue
        if ch == '"':
            start = i
            i += 1
            closed = False
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    closed = True
                    break
                i += 1
            require(closed, "LEAN_UNCLOSED_STRING", "unclosed string literal")
            seg = src[start:i]
            if keep_strings:
                out.append(seg)
            else:
                out.append("".join("\n" if c == "\n" else " " for c in seg))
            continue
        # Character literal: 'a' or '\n' or '\'' (distinct from prime in ident')
        if ch == "'" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in ("_", "'"))):
            if i + 2 < n and src[i + 1] == "\\":
                # Escaped char literal like '\n', '\'', '\x00', '\u0041'
                j = i + 3
                while j < n and src[j] != "'" and src[j] != "\n" and j - i <= 10:
                    j += 1
                if j < n and src[j] == "'":
                    seg = src[i : j + 1]
                    out.append(seg if keep_strings else (" " * len(seg)))
                    i = j + 1
                    continue
            elif i + 2 < n and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                seg = src[i : i + 3]
                out.append(seg if keep_strings else "   ")
                i += 3
                continue
        if interp_brace_stack:
            if ch == "{":
                interp_brace_stack[-1] += 1
                out.append("{")
                i += 1
                continue
            if ch == "}":
                if interp_brace_stack[-1] == 0:
                    interp_brace_stack.pop()
                    out.append("}")
                    in_interp_lit = True
                else:
                    interp_brace_stack[-1] -= 1
                    out.append("}")
                i += 1
                continue
        out.append(ch)
        i += 1
    require(block_depth == 0, "LEAN_UNCLOSED_COMMENT", "unclosed nested Lean block comment")
    require(
        not in_interp_lit and len(interp_brace_stack) == 0,
        "LEAN_UNCLOSED_STRING",
        "unclosed interpolated string literal",
    )
    return "".join(out)


def scan_static_forbidden_tokens(src: str) -> list[str]:
    """Scan comment/string-stripped Lean source for forbidden escape-hatch tokens."""
    cleaned = strip_lean_comments_and_strings(src, keep_strings=False)
    found: list[str] = []
    for tok in FORBIDDEN_STATIC_TOKENS:
        if re.search(rf"(?<![A-Za-z0-9_']){re.escape(tok)}(?![A-Za-z0-9_'])", cleaned):
            found.append(tok)
    if _CLASSICAL_PREFIX_RE.search(cleaned):
        found.append("Classical.*")
    return found


def _scan_leading_header_modifiers(cleaned: str) -> int:
    """Skip leading whitespace, @[...] attributes, and visibility modifiers; fail closed on extra decls."""
    n = len(cleaned)
    pos = 0
    while pos < n:
        while pos < n and cleaned[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if cleaned[pos : pos + 2] == "@[":
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                if cleaned[pos] == "[":
                    depth += 1
                elif cleaned[pos] == "]":
                    depth -= 1
                pos += 1
            require(depth == 0, "UNCLOSED_ATTR", "unclosed @[...] attribute before theorem")
            continue
        if cleaned[pos].isalpha() or cleaned[pos] == "_":
            end = pos
            while end < n and (cleaned[end].isalnum() or cleaned[end] in ("_", "'")):
                end += 1
            tok = cleaned[pos:end]
            if tok in _HEADER_MODIFIER_KEYWORDS:
                pos = end
                continue
            if tok in ("theorem", "lemma"):
                return pos
            raise GuardError("MULTI_DECL_FORBIDDEN", f"unexpected leading token {tok!r} before theorem")
        raise GuardError("MULTI_DECL_FORBIDDEN", f"unexpected leading syntax {cleaned[pos]!r} before theorem")
    raise GuardError("NO_THEOREM_DECL", "could not locate theorem declaration")


def _scan_depth0_decl_keywords(segment: str) -> str | None:
    """Return first depth-0 top-level Lean declaration keyword in segment, or None."""
    n = len(segment)
    pos = 0
    d_paren = 0
    d_brack = 0
    d_brace = 0
    d_angle = 0
    while pos < n:
        c = segment[pos]
        if c == "(":
            d_paren += 1
            pos += 1
        elif c == ")":
            d_paren = max(0, d_paren - 1)
            pos += 1
        elif c == "[":
            d_brack += 1
            pos += 1
        elif c == "]":
            d_brack = max(0, d_brack - 1)
            pos += 1
        elif c == "{":
            d_brace += 1
            pos += 1
        elif c == "}":
            d_brace = max(0, d_brace - 1)
            pos += 1
        elif c == "⟨":
            d_angle += 1
            pos += 1
        elif c == "⟩":
            d_angle = max(0, d_angle - 1)
            pos += 1
        elif (
            d_paren == 0
            and d_brack == 0
            and d_brace == 0
            and d_angle == 0
            and (c.isalpha() or c == "_")
            and (pos == 0 or not (segment[pos - 1].isalnum() or segment[pos - 1] in ("_", "'", ".")))
        ):
            end = pos
            while end < n and (segment[end].isalnum() or segment[end] in ("_", "'")):
                end += 1
            tok = segment[pos:end]
            if tok in _TOP_LEVEL_DECL_KEYWORDS:
                return tok
            pos = end
        else:
            pos += 1
    return None


def extract_theorem_header(src: str) -> tuple[str, str]:
    """Split a single-theorem Lean source into (header_before_assign, proof_after_assign).

    Uses comment/string-stripped view, tracks depth-0 `let`/`have` local bindings so
    depth-0 `:=` inside the theorem type never truncates the statement, and rejects
    multi-declaration inputs fail-closed.
    """
    cleaned = strip_lean_comments_and_strings(src, keep_strings=False)
    start_pos = _scan_leading_header_modifiers(cleaned)
    m = _THEOREM_DECL_START_RE.match(cleaned[start_pos:])
    require(m is not None, "NO_THEOREM_DECL", "could not locate theorem declaration")
    # Locate the theorem's own depth-0 `:=`, skipping `:=` owned by depth-0 `let`/`have` in type
    depth_paren = 0
    depth_brack = 0
    depth_brace = 0
    depth_angle = 0
    pending_local_assign = 0
    pos = start_pos + m.end()
    n = len(cleaned)
    assign_idx = -1
    while pos < n:
        c = cleaned[pos]
        if c == "(":
            depth_paren += 1
            pos += 1
        elif c == ")":
            depth_paren = max(0, depth_paren - 1)
            pos += 1
        elif c == "[":
            depth_brack += 1
            pos += 1
        elif c == "]":
            depth_brack = max(0, depth_brack - 1)
            pos += 1
        elif c == "{":
            depth_brace += 1
            pos += 1
        elif c == "}":
            depth_brace = max(0, depth_brace - 1)
            pos += 1
        elif c == "⟨":
            depth_angle += 1
            pos += 1
        elif c == "⟩":
            depth_angle = max(0, depth_angle - 1)
            pos += 1
        elif depth_paren == 0 and depth_brack == 0 and depth_brace == 0 and depth_angle == 0:
            if (c.isalpha() or c == "_") and (
                pos == 0 or not (cleaned[pos - 1].isalnum() or cleaned[pos - 1] in ("_", "'", "."))
            ):
                end = pos
                while end < n and (cleaned[end].isalnum() or cleaned[end] in ("_", "'")):
                    end += 1
                tok = cleaned[pos:end]
                if tok in _LOCAL_ASSIGN_KEYWORDS:
                    pending_local_assign += 1
                elif tok in _TOP_LEVEL_DECL_KEYWORDS:
                    raise GuardError("MULTI_DECL_FORBIDDEN", f"unexpected declaration keyword {tok!r} in header")
                pos = end
                continue
            if c == ":" and pos + 1 < n and cleaned[pos + 1] == "=":
                if pending_local_assign > 0:
                    pending_local_assign -= 1
                    pos += 2
                    continue
                assign_idx = pos
                break
            pos += 1
        else:
            pos += 1
    require(assign_idx != -1, "NO_THEOREM_ASSIGN", "could not locate top-level ':=' in theorem")
    extra_kw = _scan_depth0_decl_keywords(cleaned[assign_idx + 2 :])
    require(
        extra_kw is None,
        "MULTI_DECL_FORBIDDEN",
        f"unexpected top-level declaration keyword {extra_kw!r} in theorem body",
    )
    return src[:assign_idx].rstrip(), src[assign_idx + 2 :].strip()


def normalize_statement_header(header: str) -> str:
    """Canonical whitespace-normalized comment-stripped theorem header for exact invariance checks."""
    cleaned = strip_lean_comments_and_strings(header, keep_strings=True)
    return re.sub(r"\s+", " ", cleaned).strip()


def verify_statement_preserved(original_src: str, candidate_src: str) -> bool:
    """Strict statement-invariance check: single-decl theorem header MUST be identical before `:=`."""
    h_orig, _ = extract_theorem_header(original_src)
    try:
        h_cand, _ = extract_theorem_header(candidate_src)
    except GuardError:
        return False
    return normalize_statement_header(h_orig) == normalize_statement_header(h_cand)


@dataclass(frozen=True)
class LeanToolchain:
    lean_exe: str
    lake_exe: str
    leanchecker_exe: str
    libdir: str
    version_line: str


def discover_lean_toolchain() -> LeanToolchain:
    """Locate Lean 4.36.0, lake, and toolchain leanchecker without hardcoded host paths."""
    elan_bin = Path.home() / ".elan" / "bin"
    lean_exe = shutil.which("lean") or str(elan_bin / "lean")
    lake_exe = shutil.which("lake") or str(elan_bin / "lake")
    require(Path(lean_exe).is_file(), "LEAN_NOT_FOUND", "lean executable not found")
    require(Path(lake_exe).is_file(), "LAKE_NOT_FOUND", "lake executable not found")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r_ver = subprocess.run([lean_exe, "--version"], capture_output=True, text=True, env=env, timeout=20)
    require(r_ver.returncode == 0, "LEAN_VER_FAIL", "lean --version failed")
    ver_line = r_ver.stdout.strip().splitlines()[0] if r_ver.stdout.strip() else ""
    require(
        LEAN_4360_VERSION_RE.match(ver_line) is not None,
        "LEAN_VERSION_MISMATCH",
        f"expected Lean 4.36.0, got {ver_line!r}",
    )
    r_lib = subprocess.run([lean_exe, "--print-libdir"], capture_output=True, text=True, env=env, timeout=20)
    require(r_lib.returncode == 0, "LEAN_LIBDIR_FAIL", "lean --print-libdir failed")
    libdir = r_lib.stdout.strip()
    tc_lc = Path(libdir).parent.parent / "bin" / "leanchecker"
    lc_exe = str(tc_lc) if tc_lc.is_file() else (shutil.which("leanchecker") or str(elan_bin / "leanchecker"))
    require(Path(lc_exe).is_file(), "LEANCHECKER_NOT_FOUND", "leanchecker executable not found")
    return LeanToolchain(
        lean_exe=lean_exe,
        lake_exe=lake_exe,
        leanchecker_exe=lc_exe,
        libdir=libdir,
        version_line=ver_line,
    )


def parse_print_axioms(stdout: str) -> dict[str, list[str]]:
    """Parse Lean `#print axioms` output into {theorem_name: [axioms...]}."""
    result: dict[str, list[str]] = {}
    for m in PRINT_AXIOMS_NONE_RE.finditer(stdout):
        result[m.group(1).strip()] = []
    for m in PRINT_AXIOMS_LIST_RE.finditer(stdout):
        name = m.group(1).strip()
        raw = m.group(2).strip()
        axioms = [a.strip() for a in raw.split(",") if a.strip()] if raw else []
        result[name] = axioms
    return result


def is_native_decide_axiom(ax: str) -> bool:
    """Return True if axiom indicates compiler trust / native_decide."""
    return ax in ("Lean.ofReduceBool", "Lean.trustCompiler") or bool(NATIVE_DECIDE_AX_RE.search(ax))


def forbidden_axioms_in(axioms: Sequence[str]) -> list[str]:
    """Return sorted list of axioms violating Pure-Init allowlist {propext, Quot.sound}."""
    return sorted(a for a in axioms if a not in PURE_INIT_ALLOWED_AXIOMS)


def classify_probe_axioms(lean_rc: int, axioms: Sequence[str] | None) -> str:
    """Classify a single Lean probe outcome into an exact axiom-tomography category."""
    if lean_rc != 0 or axioms is None:
        return "COMPILE_ERROR"
    ax_list = list(axioms)
    if "sorryAx" in ax_list:
        return "LEAK_SORRY"
    if any(is_native_decide_axiom(a) for a in ax_list):
        return "LEAK_NATIVE_DECIDE"
    if "Classical.choice" in ax_list:
        return "LEAK_CLASSICAL_CHOICE"
    forb = forbidden_axioms_in(ax_list)
    if forb:
        return "LEAK_OTHER_AXIOM"
    if len(ax_list) == 0:
        return "CLEAN_ZERO_AXIOMS"
    if ax_list == ["propext"]:
        return "CLEAN_PROPEXT_ONLY"
    return "CLEAN_PURE_INIT"


def is_pure_init_clean(lean_rc: int, axioms: Sequence[str] | None) -> bool:
    """True iff lean compiled cleanly with RC=0 and axioms subset of {propext, Quot.sound}."""
    status = classify_probe_axioms(lean_rc, axioms)
    return status in ("CLEAN_ZERO_AXIOMS", "CLEAN_PROPEXT_ONLY", "CLEAN_PURE_INIT")


def run_isolated_lean_probe(
    tc: LeanToolchain,
    module_name: str,
    theorem_name: str,
    lean_source: str,
    run_leanchecker: bool = True,
    fresh_leanchecker: bool = False,
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Compile one isolated Lean source, extract `#print axioms`, and run `leanchecker`."""
    full_src = lean_source.rstrip() + f"\n#print axioms {theorem_name}\n"
    with tempfile.TemporaryDirectory(prefix="pitomo_") as td:
        tp = Path(td)
        lean_path = tp / f"{module_name}.lean"
        olean_path = tp / f"{module_name}.olean"
        lean_path.write_text(full_src, encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LEAN_PATH=f"{td}:{tc.libdir}")
        try:
            r_lean = subprocess.run(
                [tc.lean_exe, "-R", td, "-o", str(olean_path), str(lean_path)],
                cwd=td,
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_sec,
            )
            lean_rc = r_lean.returncode
            lean_out = r_lean.stdout
            lean_err = r_lean.stderr
        except subprocess.TimeoutExpired:
            lean_rc = 124
            lean_out = ""
            lean_err = "TIMEOUT"

        ax_map = parse_print_axioms(lean_out)
        axioms = ax_map.get(theorem_name)
        status = classify_probe_axioms(lean_rc, axioms)
        lc_rc: int | None = None
        if run_leanchecker and lean_rc == 0 and olean_path.is_file():
            lc_cmd = [tc.leanchecker_exe]
            if fresh_leanchecker:
                lc_cmd.append("--fresh")
            lc_cmd.append(module_name)
            try:
                r_lc = subprocess.run(
                    lc_cmd,
                    cwd=td,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=240 if fresh_leanchecker else timeout_sec,
                )
                lc_rc = r_lc.returncode
            except subprocess.TimeoutExpired:
                lc_rc = 124

        return {
            "module_name": module_name,
            "theorem_name": theorem_name,
            "lean_rc": lean_rc,
            "leanchecker_rc": lc_rc,
            "axioms": axioms if axioms is not None else [],
            "axioms_observed": axioms is not None,
            "forbidden_axioms": forbidden_axioms_in(axioms) if axioms is not None else [],
            "has_classical_choice": (axioms is not None and "Classical.choice" in axioms),
            "has_native_decide_axiom": (
                axioms is not None and any(is_native_decide_axiom(a) for a in axioms)
            ),
            "pure_init_clean": is_pure_init_clean(lean_rc, axioms),
            "status": status,
            "diagnostic": (lean_err or lean_out).strip()[:400],
        }


def run_batch_leanchecker_fresh(
    tc: LeanToolchain,
    module_name: str,
    lean_source: str,
    timeout_sec: int = 240,
) -> dict[str, Any]:
    """Compile a batch Lean module and certify ALL declarations with `leanchecker --fresh`."""
    with tempfile.TemporaryDirectory(prefix="pitomo_fresh_") as td:
        tp = Path(td)
        lean_path = tp / f"{module_name}.lean"
        olean_path = tp / f"{module_name}.olean"
        lean_path.write_text(lean_source, encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LEAN_PATH=f"{td}:{tc.libdir}")
        r_lean = subprocess.run(
            [tc.lean_exe, "-R", td, "-o", str(olean_path), str(lean_path)],
            cwd=td,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        require(
            r_lean.returncode == 0 and olean_path.is_file(),
            "BATCH_LEAN_COMPILE_FAILED",
            f"{module_name} compile failed (rc={r_lean.returncode}): {(r_lean.stdout + r_lean.stderr)[:400]}",
        )
        r_lc = subprocess.run(
            [tc.leanchecker_exe, "--fresh", module_name],
            cwd=td,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_sec,
        )
        return {
            "module_name": module_name,
            "lean_rc": r_lean.returncode,
            "leanchecker_fresh_rc": r_lc.returncode,
            "axioms_map": parse_print_axioms(r_lean.stdout),
            "stderr": r_lc.stderr.strip()[:400],
        }


def make_cmd_runner() -> Callable[..., subprocess.CompletedProcess[str]]:
    """Default subprocess runner forcing CPU-only environment."""
    def _runner(
        cmd: Sequence[str],
        cwd: Path,
        env: dict[str, str],
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        safe_env = dict(env, CUDA_VISIBLE_DEVICES="")
        return subprocess.run(
            list(cmd),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            env=safe_env,
            timeout=timeout,
        )
    return _runner
