"""Stratified standalone Pure-Init Lean 4.36.0 RLVR task builder over `0`-leak `ground0`.

Extracts self-contained theorems from verified public `ground0` repositories where the
full Lean prelude fits cleanly inside the model prompt context (zero hidden lemmas),
verifies every reference proof live through `Lean4Oracle` (`R1-R5` + `#print axioms`),
and enforces `0` exact-AST & `0` 13-gram overlap against the 120-task held-out eval set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wc_spec.data.build_ground0_corpus import (
    CorpusDeclaration,
    build_ground0_corpus,
    discover_default_public_sources,
)
from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, generate_multiseed_benchmark
from wc_spec.eval.lean_oracle import Lean4Oracle, check_contamination
from wc_spec.eval.model_eval import build_chat_messages
from wc_spec.harnesses.protocol import LeanTask, ProverAttempt

_TRAILING_DOC_RE = re.compile(r"\n\s*(?:/-|---+|===+)")
_VISIBILITY_PREFIX_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
)
_STD_INIT_TYPES: frozenset[str] = frozenset(
    {
        "Nat", "Int", "Bool", "List", "Prop", "Type", "Sort", "Fin", "Array", "Option",
        "Prod", "Sum", "True", "False", "And", "Or", "Not", "Eq", "Iff", "Exists",
        "Unit", "Char", "String", "ByteArray", "UInt8", "UInt16", "UInt32", "UInt64", "USize",
    }
)


def _close_scopes_and_open(code_lines: Sequence[str]) -> str:
    """Close any open Lean namespaces/sections in a file prefix and reopen namespaces at top level."""
    scope_stack: list[tuple[str, str | None]] = []
    out: list[str] = []
    for ln in code_lines:
        s = ln.strip()
        if s.startswith(("import ", "set_option ")):
            continue
        m_ns = re.match(r"^namespace\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$", s)
        m_sec = re.match(r"^section(?:\s+([A-Za-z_][A-Za-z0-9_.]*))?\s*$", s)
        m_end = re.match(r"^end(?:\s+([A-Za-z_][A-Za-z0-9_.]*))?\s*$", s)
        if m_ns:
            scope_stack.append(("namespace", m_ns.group(1)))
        elif m_sec:
            scope_stack.append(("section", m_sec.group(1)))
        elif m_end and scope_stack:
            scope_stack.pop()
        out.append(ln)
    open_ns = [name for kind, name in scope_stack if kind == "namespace" and name]
    if scope_stack:
        for _kind, name in reversed(scope_stack):
            out.append(f"end {name}" if name else "end")
        if open_ns:
            full_opens: list[str] = []
            prefix = ""
            for ns in open_ns:
                prefix = f"{prefix}.{ns}" if prefix else ns
                full_opens.append(prefix)
            out.append("open " + " ".join(full_opens))
    return "\n".join(out).strip()


def _infer_rlvr_tier(stmt: str, proof: str, orig_tier: str) -> str:
    """Classify self-contained Pure-Init tasks into balanced T1..T4 skill buckets."""
    low = f"{stmt}\n{proof}".lower()
    if any(k in low for k in ("mat", "vec", "matrix", "det", "trace", "gauge", "subspace", "shear", "bilinear", "complex", "gaussint")):
        return "T4"
    if any(k in low for k in ("induction ", "list ", "btree", "tree", "fold", "array", "finset")):
        return "T3"
    if any(k in low for k in ("qrat", "int.", ": int", "int)", "≤", "<", "≥", ">")):
        if ": nat" in low and ": int" not in low and "qrat" not in low:
            return "T1"
        return "T2"
    if any(k in low for k in (": nat", "nat.", " % ", " / ", "dvd", "gcd", "coprime", "mod")):
        return "T1"
    return orig_tier[:2] if orig_tier[:2] in {"T1", "T2", "T3", "T4"} else "T2"


def build_verified_ground0_rlvr_tasks(
    *,
    target_total: int = 64,
    max_prelude_chars: int = 2400,
    max_proof_tokens: int = 90,
    max_verify_ms: float = 2500.0,
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    per_tier_eval: int = 10,
    max_workers: int = 12,
    projects_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract and live-verify a stratified, 0-leak standalone `ground0` RLVR training pack."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sources = discover_default_public_sources(projects_root)
    if not sources:
        raise RuntimeError("No public ground0 source repositories discovered locally")
    decls, corpus_stats = build_ground0_corpus(
        sources,
        eval_seeds=eval_seeds,
        per_tier=per_tier_eval,
    )
    if not corpus_stats["eval_disjointness_audit"]["zero_leak_pass"]:
        raise RuntimeError("ground0 corpus failed zero-leak disjointness audit")

    pkg_files: dict[tuple[str, str], Path] = {}
    for repo_id, root in sources:
        for p in sorted(root.rglob("*.lean")):
            if ".lake" in p.parts:
                continue
            pkg_files[(repo_id, p.relative_to(root).as_posix())] = p

    candidates: list[tuple[CorpusDeclaration, str, str, str, str]] = []
    seen_stmt_norm: set[str] = set()

    for d in decls:
        stmt_orig = d.theorem_statement.strip()
        proof = _TRAILING_DOC_RE.split(d.verified_proof.strip())[0].strip()
        if "=>" in stmt_orig or "\n  | " in stmt_orig or "have " in stmt_orig:
            continue
        if not proof or not proof.lstrip().startswith("by") or d.proof_tokens > max_proof_tokens:
            continue
        stmt = _VISIBILITY_PREFIX_RE.sub("", stmt_orig).strip()
        if not (stmt.startswith("theorem ") or stmt.startswith("lemma ")):
            continue
        if stmt in seen_stmt_norm:
            continue

        # Strategy 1: Zero-prelude pure-Init theorem (no custom types).
        custom_caps = set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", stmt)) - _STD_INIT_TYPES
        if not custom_caps:
            seen_stmt_norm.add(stmt)
            tier = _infer_rlvr_tier(stmt, proof, d.tier_tag)
            candidates.append((d, "", stmt, proof, tier))
            continue

        # Strategy 2: Self-contained standalone file with concise prelude fitting inside prompt context.
        key = (d.repo_id, d.rel_path)
        if key not in pkg_files:
            continue
        lines = pkg_files[key].read_text(encoding="utf-8", errors="replace").splitlines()
        pat = re.compile(
            r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
            r"(?:theorem|lemma)\s+" + re.escape(d.decl_name) + r"\b"
        )
        start_idx = next((idx for idx, ln in enumerate(lines) if pat.match(ln)), None)
        if start_idx is None:
            continue
        imports = [ln.strip()[7:].strip() for ln in lines[:start_idx] if ln.strip().startswith("import ")]
        if any(not im.startswith(("Init", "Std")) for im in imports):
            continue
        prelude = _close_scopes_and_open(lines[:start_idx])
        if len(prelude) > max_prelude_chars:
            continue
        seen_stmt_norm.add(stmt)
        tier = _infer_rlvr_tier(stmt, proof, d.tier_tag)
        candidates.append((d, prelude, stmt, proof, tier))

    # Live-verify every candidate through Lean 4.36.0 Lean4Oracle (R1-R5 + #print axioms).
    oracle = Lean4Oracle(default_timeout_sec=10.0)
    pairs: list[tuple[LeanTask, ProverAttempt]] = []
    for d, prelude, stmt, proof, tier in candidates:
        task = LeanTask(
            task_id=f"g0_{d.decl_id}",
            tier=tier,
            theorem_name=d.decl_name,
            theorem_signature=stmt,
            prelude_code=prelude,
            timeout_sec=10.0,
        )
        pairs.append((task, ProverAttempt(task_id=task.task_id, proof_source=proof, full_declaration=False)))

    verdicts = oracle.verify_batch(pairs, max_workers=max_workers)
    verified_by_tier: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}

    for (d, prelude, stmt, proof, tier), v in zip(candidates, verdicts):
        if not (v.passed and not v.forbidden_axioms and v.verifier_ms <= max_verify_ms):
            continue
        rec = {
            "task_id": f"g0_{d.decl_id}",
            "tier": tier,
            "orig_tier_tag": d.tier_tag,
            "repo_id": d.repo_id,
            "package": d.package,
            "theorem_name": d.decl_name,
            "theorem_signature": stmt,
            "prelude_code": prelude,
            "reference_proof": proof,
            "proof_tokens": d.proof_tokens,
            "prelude_chars": len(prelude),
            "verify_ms": round(v.verifier_ms, 1),
            "messages": build_chat_messages(stmt, context=prelude),
        }
        verified_by_tier[tier].append(rec)

    # Sort each tier prioritizing non-trivial tactic proofs (omega/simp/rw/induction/unfold)
    # over 1-line `by decide` / `by rfl`, while keeping concise, fast-verifying tasks first.
    for tier in verified_by_tier:
        verified_by_tier[tier].sort(
            key=lambda r: (
                1 if r["reference_proof"].strip() in {"by decide", "by rfl"} else 0,
                r["proof_tokens"],
                r["prelude_chars"],
                r["task_id"],
            )
        )

    # Stratified round-robin selection up to target_total across T1..T4.
    selected: list[dict[str, Any]] = []
    quotas = {t: target_total // 4 for t in ("T1", "T2", "T3", "T4")}
    leftovers: list[dict[str, Any]] = []
    for tier in ("T1", "T2", "T3", "T4"):
        pool = verified_by_tier[tier]
        take = pool[: quotas[tier]]
        selected.extend(take)
        leftovers.extend(pool[quotas[tier] :])
    if len(selected) < target_total and leftovers:
        leftovers.sort(key=lambda r: (r["proof_tokens"], r["prelude_chars"], r["task_id"]))
        selected.extend(leftovers[: target_total - len(selected)])
    selected.sort(key=lambda r: (r["tier"], r["task_id"]))

    # Final strict 0-leak contamination audit against all 120 held-out eval tasks.
    eval_probs = generate_multiseed_benchmark(eval_seeds, per_tier=per_tier_eval)
    contam = check_contamination(
        [r["theorem_signature"] for r in selected],
        [p.task.theorem_signature for p in eval_probs],
    )
    if not contam["zero_leak_pass"]:
        raise RuntimeError(f"Selected ground0 RLVR pack failed contamination check: {contam}")

    h = hashlib.sha256()
    for r in selected:
        h.update(json.dumps({"task_id": r["task_id"], "sig": r["theorem_signature"], "prelude": r["prelude_code"]}, sort_keys=True).encode("utf-8"))
        h.update(b"\n")

    summary = {
        "schema": "wc_spec.ground0_rlvr_pack.v1",
        "candidates_tested": len(candidates),
        "verified_pool_total": sum(len(v) for v in verified_by_tier.values()),
        "verified_pool_by_tier": {k: len(v) for k, v in sorted(verified_by_tier.items())},
        "selected_total": len(selected),
        "selected_by_tier": dict(sorted(Counter(r["tier"] for r in selected).items())),
        "selected_zero_prelude": sum(1 for r in selected if r["prelude_chars"] == 0),
        "selected_short_prelude": sum(1 for r in selected if r["prelude_chars"] > 0),
        "contamination_audit": contam,
        "pack_fingerprint_sha256": h.hexdigest(),
    }
    return selected, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build live-verified 0-leak ground0 RLVR task pack.")
    parser.add_argument("--target-total", type=int, default=64)
    parser.add_argument("--max-prelude-chars", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    tasks, summary = build_verified_ground0_rlvr_tasks(
        target_total=args.target_total,
        max_prelude_chars=args.max_prelude_chars,
        max_workers=args.workers,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"summary": summary, "tasks": tasks}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
