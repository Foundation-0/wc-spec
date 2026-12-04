"""Self-contained Pure-Init Lean 4.36.0 Oracle + Mechanical TAU Choice-Eliminator.

Combines:
  - Hardened `oracle_lock_fs.py` (`O_DIRECTORY|O_NOFOLLOW` + `lstat`/`fstat` + `realpath`)
  - Real `lean` 4.36.0 + `leanchecker --fresh` + `#print axioms` verification
  - Deterministic zero-LLM `TAU`-ladder Choice-Eliminator (eliminating `Classical.choice`
    from `constructor <;> omega`, `by_cases`, `Classical.em`, `native_decide`, etc.)
  - Strict statement-preservation invariance before and after rewriting

Pure Python 3 stdlib, zero bare asserts, works identically on local CPU, Modal H200,
and Baseten microVM Sandboxes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import loom_gate as lg
import oracle_lock_fs as olfs

_SINGLE_CTOR_OMEGA_RE = re.compile(r"\bconstructor\s*<;>\s*omega\b")
_REPEAT_CTOR_OMEGA_RE = re.compile(r"\brepeat\s*\(\s*constructor\s*<;>\s*omega\s*\)")
_BY_CASES_RE = re.compile(r"\bby_cases\s+([A-Za-z_][A-Za-z0-9_']*)\s*:\s*([^\n;]+)")
_NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")
_GRIND_RE = re.compile(r"\bgrind\b")

# Explicit scope accounting (P1-7): these fallback templates replace raw_proof using
# benchmark-family constructive patterns rather than general syntax-local rewriting.
BENCHMARK_COUPLED_TEMPLATE_RULES: frozenset[str] = frozenset(
    {
        "T1e_v4_cases_exact_quad",
        "T1f_v4_cases_uv_exact_quad",
        "T2c_int_le_total_sq",
        "T5a_direct_pair_omega",
        "T5b_direct_quad_omega",
        "T5c_vec2_cases_exact_pair",
        "T5d_v4_cases_quad",
        "T5e_v4_cases_uv_quad",
    }
)


def discover_lean_bins() -> tuple[str, str]:
    """Locate `lean` and `leanchecker` binaries cleanly without hardcoded user paths."""
    lean_bin = shutil.which("lean")
    lc_bin = shutil.which("leanchecker")
    if lean_bin and not lc_bin:
        cand = Path(lean_bin).resolve().parent / "leanchecker"
        if cand.is_file():
            lc_bin = str(cand)
    if not lean_bin:
        for base in (Path("/opt/lean4/bin"), Path.home() / ".elan" / "bin"):
            c_lean = base / "lean"
            if c_lean.is_file():
                lean_bin = str(c_lean)
                break
    if not lc_bin and lean_bin:
        for base in (
            Path(lean_bin).resolve().parent,
            Path("/opt/lean4/bin"),
            Path.home() / ".elan" / "bin",
        ):
            c_lc = base / "leanchecker"
            if c_lc.is_file():
                lc_bin = str(c_lc)
                break
    if not lean_bin:
        raise FileNotFoundError("lean binary not found on PATH, /opt/lean4/bin, or ~/.elan/bin")
    if not lc_bin:
        raise FileNotFoundError("leanchecker binary not found alongside lean")
    return lean_bin, lc_bin


def normalize_signature(sig: str) -> str:
    return " ".join(sig.strip().split())


def _format_lean_decl(signature: str, proof_body: str) -> str:
    body_clean = proof_body.strip()
    if not body_clean:
        body_clean = "by exact False.elim _"
    if "\n" in body_clean:
        indented = "\n".join("  " + ln if ln.strip() else "" for ln in body_clean.splitlines())
        return f"{signature.strip()} :=\n{indented}"
    return f"{signature.strip()} := {body_clean}"


def verify_statement_preserved(expected_signature: str, full_decl: str) -> bool:
    """Verify `full_decl` begins with the exact `expected_signature` followed by `:=`.

    Safely handles signatures that themselves contain `:=` (e.g., default binder values
    `(k : Nat := 1)`) without naively splitting on the first `:=`.
    """
    if type(expected_signature) is not str or type(full_decl) is not str:
        return False
    norm_exp = normalize_signature(expected_signature)
    norm_full = normalize_signature(full_decl)
    prefix = norm_exp + " :="
    if not norm_full.startswith(prefix):
        return False
    tail = norm_full[len(prefix) :]
    return tail == "" or tail.startswith(" ")


def parse_print_axioms(stdout: str, theorem_name: str) -> list[str]:
    """Fail-closed parser for Lean 4 `#print axioms <theorem_name>` stdout.

    Returns `[]` ONLY when an exact `'theorem_name' does not depend on any axioms` line
    is present. Missing, wrapped, name-mismatched, or empty-bracket output returns
    `[lg.AXIOMS_UNPARSED_SENTINEL]` so downstream checks fail closed (`AXIOM_PARSE_FAILED`).
    """
    lg.require_gate(type(stdout) is str, "INVALID_STDOUT_TYPE", "stdout must be str")
    lg.require_gate(
        type(theorem_name) is str and len(theorem_name.strip()) > 0,
        "INVALID_THEOREM_NAME",
        "theorem_name must be non-empty str",
    )
    no_ax_re = re.compile(rf"^'{re.escape(theorem_name)}'\s+does not depend on any axioms\s*$")
    ax_line_re = re.compile(rf"^'{re.escape(theorem_name)}'\s+depends on axioms:\s*\[([^\]]*)\]\s*$")
    for raw in stdout.splitlines():
        line = raw.strip()
        if no_ax_re.match(line):
            return []
        m = ax_line_re.match(line)
        if m:
            inner = m.group(1).strip()
            if not inner:
                return [lg.AXIOMS_UNPARSED_SENTINEL]
            parsed = [a.strip() for a in inner.split(",") if a.strip()]
            return parsed if parsed else [lg.AXIOMS_UNPARSED_SENTINEL]
    return [lg.AXIOMS_UNPARSED_SENTINEL]


@dataclass(frozen=True)
class LeanCheckResult:
    theorem_name: str
    lean_rc: int
    leanchecker_rc: int
    axioms: list[str]
    status: str
    passed: bool
    tau_rank: int
    tau_score_x100: int
    refusal_codes: list[str]
    diagnostic: str
    decl_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_lean_env(root_p: Path, lean_bin: str) -> dict[str, str]:
    env = dict(os.environ)
    sysroot_lib = Path(lean_bin).resolve().parents[1] / "lib" / "lean"
    parts = [str(root_p)]
    if sysroot_lib.is_dir():
        parts.append(str(sysroot_lib))
    prev = env.get("LEAN_PATH", "")
    if prev:
        parts.append(prev)
    env["LEAN_PATH"] = ":".join(parts)
    return env


def verify_lean_proof_hardened(
    *,
    prelude: str,
    signature: str,
    theorem_name: str,
    proof_body: str,
    lean_bin: str | None = None,
    leanchecker_bin: str | None = None,
    timeout_sec: float = 20.0,
    run_leanchecker: bool = True,
    fresh_leanchecker: bool = False,
) -> LeanCheckResult:
    """Compile and kernel-verify one Pure-Init Lean 4.36.0 proof inside an Oracle-Lock dir."""
    if lean_bin is None or leanchecker_bin is None:
        lean_bin, leanchecker_bin = discover_lean_bins()

    body_clean = proof_body.strip()
    if not body_clean:
        body_clean = "by exact False.elim _"
    decl = _format_lean_decl(signature, body_clean)

    stmt_ok = verify_statement_preserved(signature, decl)
    decl_sha = hashlib.sha256(decl.encode("utf-8")).hexdigest()

    src_parts = []
    if prelude.strip():
        src_parts.append(prelude.strip())
    src_parts.append(decl)
    src_parts.append(f"#print axioms {theorem_name}")
    full_src = "\n\n".join(src_parts) + "\n"

    lean_rc = 1
    lc_rc = 1
    axioms: list[str] = [lg.AXIOMS_UNPARSED_SENTINEL]
    diag = ""

    with tempfile.TemporaryDirectory(prefix="loom_oracle_") as td:
        root_p = Path(td)
        lean_file = root_p / "Probe.lean"
        olean_file = root_p / "Probe.olean"
        olfs.atomic_write_utf8_hardened(lean_file, full_src, root=root_p)

        env = _build_lean_env(root_p, lean_bin)
        try:
            proc = subprocess.run(
                [lean_bin, "-o", str(olean_file), str(lean_file)],
                cwd=str(root_p),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            lean_rc = int(proc.returncode)
            axioms = parse_print_axioms(proc.stdout, theorem_name)
            diag = (proc.stderr or proc.stdout or "").strip()[:800]
        except subprocess.TimeoutExpired:
            lean_rc = 124
            diag = f"lean timed out after {timeout_sec}s"

        if lean_rc == 0 and run_leanchecker and olean_file.is_file():
            lc_cmd = [leanchecker_bin, "--fresh", "Probe"] if fresh_leanchecker else [leanchecker_bin, "Probe"]
            lc_to = max(timeout_sec, 120.0) if fresh_leanchecker else timeout_sec
            try:
                lc_proc = subprocess.run(
                    lc_cmd,
                    cwd=str(root_p),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=lc_to,
                    check=False,
                )
                lc_rc = int(lc_proc.returncode)
                if lc_rc != 0:
                    diag = (lc_proc.stderr or lc_proc.stdout or diag).strip()[:800]
            except subprocess.TimeoutExpired:
                lc_rc = 124
                diag = f"leanchecker timed out after {lc_to}s"
        elif lean_rc == 0 and not run_leanchecker:
            lc_rc = 0

    verdict = lg.evaluate_oracle_lock_verdict(
        lean_rc=lean_rc,
        leanchecker_rc=lc_rc,
        axioms=axioms,
        statement_preserved=stmt_ok,
        proof_body=body_clean,
    )
    return LeanCheckResult(
        theorem_name=theorem_name,
        lean_rc=lean_rc,
        leanchecker_rc=lc_rc,
        axioms=axioms,
        status=verdict.status,
        passed=verdict.passed,
        tau_rank=verdict.tau_rank,
        tau_score_x100=verdict.tau_score_x100,
        refusal_codes=list(verdict.refusal_codes),
        diagnostic=diag,
        decl_sha256=decl_sha,
    )


def certify_bundle_leanchecker_fresh(
    entries: list[dict[str, str]],
    *,
    lean_bin: str | None = None,
    leanchecker_bin: str | None = None,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Compile all verified theorems into one deduplicated Pure-Init module and run `leanchecker --fresh`."""
    if not entries:
        return {
            "count": 0,
            "lean_rc": 1,
            "leanchecker_fresh_rc": 1,
            "bad_axioms_count": 0,
            "all_pure_init": False,
            "diag": "empty bundle refused fail-closed",
        }
    if lean_bin is None or leanchecker_bin is None:
        lean_bin, leanchecker_bin = discover_lean_bins()

    seen_preludes: list[str] = []
    seen_set: set[str] = set()
    decls: list[str] = []
    axiom_prints: list[str] = []
    for e in entries:
        pr = str(e.get("prelude", "")).strip()
        if pr and pr not in seen_set:
            seen_set.add(pr)
            seen_preludes.append(pr)
        decls.append(_format_lean_decl(str(e["signature"]), str(e["proof_body"])))
        axiom_prints.append(f"#print axioms {e['theorem_name']}")

    full_src = "\n\n".join(seen_preludes + decls + axiom_prints) + "\n"
    with tempfile.TemporaryDirectory(prefix="loom_fresh_bundle_") as td:
        root_p = Path(td)
        lean_file = root_p / "LoomVerifiedBundle.lean"
        olean_file = root_p / "LoomVerifiedBundle.olean"
        olfs.atomic_write_utf8_hardened(lean_file, full_src, root=root_p)
        env = _build_lean_env(root_p, lean_bin)
        p1 = subprocess.run(
            [lean_bin, "-o", str(olean_file), str(lean_file)],
            cwd=str(root_p),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if p1.returncode != 0:
            return {
                "count": len(entries),
                "lean_rc": int(p1.returncode),
                "leanchecker_fresh_rc": 1,
                "all_pure_init": False,
                "diag": (p1.stderr or p1.stdout)[:600],
            }
        # Verify every theorem's axioms fail-closed from combined stdout
        bad_axioms: list[dict[str, Any]] = []
        for e in entries:
            ax = parse_print_axioms(p1.stdout, e["theorem_name"])
            st = lg.classify_pure_init_axioms(int(p1.returncode), ax)
            if lg.TAU_RANK_BY_STATUS[st] > 2:
                bad_axioms.append({"theorem": e["theorem_name"], "status": st, "axioms": ax})
        p2 = subprocess.run(
            [leanchecker_bin, "--fresh", "LoomVerifiedBundle"],
            cwd=str(root_p),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return {
            "count": len(entries),
            "lean_rc": int(p1.returncode),
            "leanchecker_fresh_rc": int(p2.returncode),
            "bad_axioms_count": len(bad_axioms),
            "all_pure_init": (p1.returncode == 0 and p2.returncode == 0 and len(bad_axioms) == 0),
            "bundle_sha256": hashlib.sha256(full_src.encode("utf-8")).hexdigest(),
            "diag": (p2.stderr or p2.stdout)[:400],
        }


def generate_choice_elimination_candidates(signature: str, raw_proof: str) -> list[tuple[str, str]]:
    """Generate ordered zero-LLM TAU-ladder rewrite candidates removing Classical.choice."""
    cands: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(rule_id: str, body: str) -> None:
        b = body.strip()
        if b and b not in seen and not lg.scan_forbidden_lean_tokens(b):
            seen.add(b)
            cands.append((rule_id, b))

    # T1a: Direct `constructor <;> omega` -> explicit constructive tuple / repeat-first
    if _SINGLE_CTOR_OMEGA_RE.search(raw_proof) or _REPEAT_CTOR_OMEGA_RE.search(raw_proof):
        _add("T1a_ctor_to_exact_pair_omega", _SINGLE_CTOR_OMEGA_RE.sub("exact ⟨by omega, by omega⟩", raw_proof))
        _add(
            "T1b_ctor_to_exact_quad_omega",
            _SINGLE_CTOR_OMEGA_RE.sub("exact ⟨by omega, by omega, by omega, by omega⟩", raw_proof),
        )
        _add(
            "T1c_ctor_to_repeat_first",
            _SINGLE_CTOR_OMEGA_RE.sub("repeat (first | exact ⟨by omega, by omega⟩ | constructor | omega)", raw_proof),
        )
        _add(
            "T1d_ctor_to_refine_omega",
            _SINGLE_CTOR_OMEGA_RE.sub("refine ⟨by omega, by omega, ?_, ?_⟩ <;> omega", raw_proof),
        )
        # If V4 struct without cases, inject `cases u` before simp
        if "V4" in signature and "cases " not in raw_proof:
            _add(
                "T1e_v4_cases_exact_quad",
                "by\n  cases u\n  simp only [V4.had4, V4.scale4, V4.add4, V4.mk.injEq]\n  exact ⟨by omega, by omega, by omega, by omega⟩",
            )
            _add(
                "T1f_v4_cases_uv_exact_quad",
                "by\n  cases u; cases v\n  simp only [V4.had4, V4.scale4, V4.add4, V4.mk.injEq]\n  exact ⟨by omega, by omega, by omega, by omega⟩",
            )

    # T2: `by_cases h : P` -> decidable `if`/`cases Int.le_total` or `omega`
    if _BY_CASES_RE.search(raw_proof):
        _add("T2a_by_cases_to_omega", "by omega")
        m_bc = _BY_CASES_RE.search(raw_proof)
        if m_bc:
            hname = m_bc.group(1)
            prop = m_bc.group(2).strip()
            repl = _BY_CASES_RE.sub(f"rcases Decidable.em ({prop}) with {hname} | {hname}", raw_proof, count=1)
            _add("T2b_by_cases_to_decidable_em", repl)
            # Constructive Int square sign-split pattern
            if "0 ≤" in signature and "*" in signature:
                # Try extracting square factor `(x - c)`
                m_sq = re.search(r"0\s*≤\s*(\([^)]+\))\s*\*\s*\1", signature)
                if m_sq:
                    expr = m_sq.group(1)
                    _add(
                        "T2c_int_le_total_sq",
                        f"by\n  cases Int.le_total 0 {expr} with\n"
                        "  | inl h => exact Int.mul_nonneg h h\n"
                        "  | inr h => exact Int.mul_nonneg_of_nonpos_of_nonpos h h",
                    )

    # T3: `native_decide` or `grind` -> `decide` / `omega` / `rfl`
    if _NATIVE_DECIDE_RE.search(raw_proof):
        _add("T3a_native_to_decide", _NATIVE_DECIDE_RE.sub("decide", raw_proof))
        _add("T3b_native_to_omega", _NATIVE_DECIDE_RE.sub("omega", raw_proof))
    if _GRIND_RE.search(raw_proof):
        _add("T3c_grind_to_omega", _GRIND_RE.sub("omega", raw_proof))
        _add("T3d_grind_to_exact_pair", _GRIND_RE.sub("exact ⟨by omega, by omega⟩", raw_proof))

    # T4: Classical.choice fallback constructive normalizers
    if "Classical." in raw_proof:
        _add("T4a_drop_classical_omega", "by omega")
        _add("T4b_drop_classical_pair_omega", "by exact ⟨by omega, by omega⟩")
        _add("T4c_drop_classical_decide", "by decide")

    # T5: General constructive struct/conjunction normalizers (for subtle `omega` Choice leaks)
    _add("T5a_direct_pair_omega", "by exact ⟨by omega, by omega⟩")
    _add("T5b_direct_quad_omega", "by exact ⟨by omega, by omega, by omega, by omega⟩")
    if "Vec2" in signature:
        _add(
            "T5c_vec2_cases_exact_pair",
            "by\n  cases v\n  simp only [Vec2.shear, Vec2.scale, Int.mul_add, Int.mul_left_comm]",
        )
    if "V4" in signature:
        _add(
            "T5d_v4_cases_quad",
            "by\n  cases u\n  simp only [V4.had4, V4.scale4, V4.add4, V4.mk.injEq]\n  exact ⟨by omega, by omega, by omega, by omega⟩",
        )
        _add(
            "T5e_v4_cases_uv_quad",
            "by\n  cases u; cases v\n  simp only [V4.had4, V4.scale4, V4.add4, V4.mk.injEq]\n  exact ⟨by omega, by omega, by omega, by omega⟩",
        )
    return cands


def purify_choice_leaking_proof(
    *,
    prelude: str,
    signature: str,
    theorem_name: str,
    raw_proof: str,
    raw_check: LeanCheckResult,
    lean_bin: str | None = None,
    leanchecker_bin: str | None = None,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    """Mechanically rewrite a compiling Choice-leaking proof into a verified Pure-Init proof."""
    if raw_check.passed:
        return {
            "rescued": False,
            "already_clean": True,
            "winning_rule_id": "T0_ALREADY_CLEAN",
            "purified_proof": raw_proof,
            "output_check": raw_check.to_dict(),
            "delta_cert": None,
        }
    if raw_check.lean_rc != 0 or raw_check.status == "LEAK_SORRY":
        return {
            "rescued": False,
            "already_clean": False,
            "winning_rule_id": "T0_NON_RESCUABLE",
            "purified_proof": raw_proof,
            "output_check": raw_check.to_dict(),
            "delta_cert": None,
        }

    candidates = generate_choice_elimination_candidates(signature, raw_proof)
    best_rule = "UNRESCUED"
    best_body = raw_proof
    best_res: LeanCheckResult | None = None

    for rule_id, cand_body in candidates:
        res = verify_lean_proof_hardened(
            prelude=prelude,
            signature=signature,
            theorem_name=theorem_name,
            proof_body=cand_body,
            lean_bin=lean_bin,
            leanchecker_bin=leanchecker_bin,
            timeout_sec=timeout_sec,
            run_leanchecker=True,
        )
        if res.passed:
            if best_res is None or res.tau_rank < best_res.tau_rank:
                best_res = res
                best_rule = rule_id
                best_body = cand_body
            if res.tau_rank == 0:
                break

    if best_res is not None:
        purified_decl = _format_lean_decl(signature, best_body)
        stmt_ok = verify_statement_preserved(signature, purified_decl)
        delta = lg.verify_purification_delta(
            theorem_name=theorem_name,
            raw_proof=raw_proof,
            raw_lean_rc=raw_check.lean_rc,
            raw_axioms=raw_check.axioms,
            purified_proof=best_body,
            purified_lean_rc=best_res.lean_rc,
            purified_leanchecker_rc=best_res.leanchecker_rc,
            purified_axioms=best_res.axioms,
            statement_preserved=stmt_ok,
            winning_rule_id=best_rule,
        )
        return {
            "rescued": delta.accepted,
            "already_clean": False,
            "winning_rule_id": best_rule,
            "rule_scope": (
                "benchmark_coupled_template"
                if best_rule in BENCHMARK_COUPLED_TEMPLATE_RULES
                else "syntax_local_rewrite"
            ),
            "purified_proof": best_body,
            "output_check": best_res.to_dict(),
            "delta_cert": asdict(delta),
        }

    return {
        "rescued": False,
        "already_clean": False,
        "winning_rule_id": "UNRESCUED",
        "purified_proof": raw_proof,
        "output_check": raw_check.to_dict(),
        "delta_cert": None,
    }
