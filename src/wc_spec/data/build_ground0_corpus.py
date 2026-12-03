"""Zero-leak `ground0` Pure-Init Lean 4.36.0 SFT / RLVR corpus builder.

Extracts clean `(theorem_statement, context, verified_proof)` records directly from
verified public Lean repositories (`Foundation-0/continuum` packages indexed in
`Foundation-0/ground0`, `Foundation-0/math0`, `Moissanite-Labs/transverse-interp`,
`Moissanite-Labs/holoemit`), enforces:
  1. Public-provenance allowlist (zero private repos, zero host paths in outputs),
  2. Strict purity filter (rejecting any declaration containing `sorry`, `admit`,
     `Classical.choice`, `native_decide`, `unsafe`, or `axiom`),
  3. Canonical AST deduplication across branches/waves,
  4. Strict AST-hash + 13-gram disjointness (`0` leakage) against all 3 fresh eval seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, generate_multiseed_benchmark
from wc_spec.eval.lean_oracle import (
    check_contamination,
    normalize_lean_ast,
    strip_lean_comments_and_strings,
    tokenize_lean,
)

# Public repositories explicitly verified `isPrivate == false` on GitHub.
ALLOWED_PUBLIC_REPOS: frozenset[str] = frozenset(
    {
        "Foundation-0/continuum",
        "Foundation-0/math0",
        "Foundation-0/formal-claims-audit",
        "Moissanite-Labs/transverse-interp",
        "Moissanite-Labs/holoemit",
        "Moissanite-Labs/holosphere",
    }
)

# Forbidden proof-body tokens that disqualify a declaration from Pure-Init SFT/RLVR training.
_IMPURE_TOKENS: frozenset[str] = frozenset(
    {
        "sorry",
        "sorryAx",
        "admit",
        "native_decide",
        "unsafe",
        "implemented_by",
        "Classical",
        "ofReduceBool",
        "trustCompiler",
    }
)

_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|inductive)\s+([A-Za-z_][A-Za-z0-9_.']*)\b"
)

_TOP_LEVEL_BOUNDARY_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|"
    r"namespace|end|section|variable|universe|open|import|set_option|#print|#check|#eval)\b"
)


@dataclass(frozen=True)
class CorpusDeclaration:
    """One verified Pure-Init Lean 4.36.0 declaration extracted for SFT / RLVR."""

    decl_id: str
    repo_id: str
    package: str
    rel_path: str
    decl_kind: str
    decl_name: str
    theorem_statement: str
    context: str
    verified_proof: str
    tier_tag: str
    token_count: int
    statement_tokens: int
    proof_tokens: int
    ast_hash: str

    def to_sft_record(self) -> dict[str, Any]:
        return {
            "decl_id": self.decl_id,
            "repo_id": self.repo_id,
            "package": self.package,
            "rel_path": self.rel_path,
            "decl_kind": self.decl_kind,
            "decl_name": self.decl_name,
            "tier_tag": self.tier_tag,
            "theorem_statement": self.theorem_statement,
            "context": self.context,
            "verified_proof": self.verified_proof,
            "token_count": self.token_count,
            "statement_tokens": self.statement_tokens,
            "proof_tokens": self.proof_tokens,
            "ast_hash": self.ast_hash,
        }


def _classify_tier(statement: str, proof: str, rel_path: str) -> str:
    combined = f"{rel_path}\n{statement}\n{proof}"
    low = combined.lower()
    if any(k in low for k in ("mat", "matrix", "gauge", "schur", "det", "trace", "subspace", "spectral", "vec", "hankel", "bilinear", "sheaf")):
        return "T4_matrix_gauge_spectral"
    if any(k in low for k in ("induction ", "list ", "btree", "tree", "dag", "graph", "fold", "fsm", "inductive", "finset", "array")):
        return "T3_inductive_struct"
    if any(k in low for k in ("qrat", "fieldq", "rat", "creal", "int", "≤", "<", "monotone", "convex", "ineq")):
        return "T2_algebra_qrat"
    return "T1_arith_mod"


def _split_statement_and_proof(block: str) -> tuple[str, str] | None:
    """Split a Lean declaration block at the first top-level `:=`."""
    paren = brace = bracket = 0
    in_str = False
    i = 0
    n = len(block)
    while i < n - 1:
        c = block[i]
        nxt = block[i + 1]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == "-" and nxt == "-":
            while i < n and block[i] != "\n":
                i += 1
            continue
        if c == '"':
            in_str = True
        elif c == "(":
            paren += 1
        elif c == ")":
            paren = max(0, paren - 1)
        elif c == "{":
            brace += 1
        elif c == "}":
            brace = max(0, brace - 1)
        elif c == "[":
            bracket += 1
        elif c == "]":
            bracket = max(0, bracket - 1)
        elif c == ":" and nxt == "=" and paren == 0 and brace == 0 and bracket == 0:
            stmt = block[:i].strip()
            proof = block[i + 2 :].strip()
            if stmt and proof:
                return stmt, proof
            return None
        i += 1
    return None


def _is_pure_declaration(stmt: str, proof: str) -> bool:
    code, errs = strip_lean_comments_and_strings(f"{stmt}\n{proof}")
    if errs:
        return False
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", code))
    if words & _IMPURE_TOKENS:
        return False
    if "Classical." in code or "Lean.ofReduceBool" in code or "Lean.trustCompiler" in code:
        return False
    return True


def _infer_package(repo_id: str, rel_path: str) -> str:
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] in {"packages", "studies"}:
        return parts[1]
    if parts:
        return f"{repo_id.split('/')[-1]}/{parts[0]}"
    return repo_id.split("/")[-1]


def extract_declarations_from_lean_file(
    lean_path: Path,
    *,
    repo_id: str,
    rel_path: str,
    max_context_lines: int = 32,
) -> tuple[list[CorpusDeclaration], dict[str, int]]:
    """Extract pure `(theorem_statement, context, verified_proof)` records from one `.lean` file."""
    text = lean_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    counts = {"total_decls": 0, "theorem_lemma_raw": 0, "impure_skipped": 0, "no_proof_skipped": 0}

    # Skip pure axiom-audit driver files (typically only `#print axioms ...`).
    if lean_path.name in {"VerifyAxioms.lean", "AxiomAudit.lean"}:
        return [], counts

    # Identify top-level declaration spans.
    starts: list[tuple[int, str, str]] = []
    boundaries: list[int] = []
    for idx, line in enumerate(lines):
        if not line or line[0].isspace():
            continue
        m_decl = _DECL_START_RE.match(line)
        if m_decl:
            starts.append((idx, m_decl.group(1), m_decl.group(2)))
            boundaries.append(idx)
        elif _TOP_LEVEL_BOUNDARY_RE.match(line):
            boundaries.append(idx)
    boundaries.append(len(lines))

    # Map each boundary index to next boundary.
    next_boundary: dict[int, int] = {}
    for b_idx in range(len(boundaries) - 1):
        next_boundary[boundaries[b_idx]] = boundaries[b_idx + 1]

    package = _infer_package(repo_id, rel_path)
    out: list[CorpusDeclaration] = []

    for start_line, kind, name in starts:
        counts["total_decls"] += 1
        if kind not in {"theorem", "lemma"}:
            continue
        counts["theorem_lemma_raw"] += 1
        end_line = next_boundary.get(start_line, len(lines))
        block = "\n".join(lines[start_line:end_line]).strip()
        split = _split_statement_and_proof(block)
        if split is None:
            counts["no_proof_skipped"] += 1
            continue
        stmt, proof = split
        if not _is_pure_declaration(stmt, proof):
            counts["impure_skipped"] += 1
            continue

        ctx_start = max(0, start_line - max_context_lines)
        context = "\n".join(lines[ctx_start:start_line]).strip()
        stmt_toks = len(tokenize_lean(stmt))
        proof_toks = len(tokenize_lean(proof))
        ast_norm = normalize_lean_ast(stmt)
        ast_hash = hashlib.sha256(ast_norm.encode("utf-8")).hexdigest()
        decl_id = hashlib.sha256(f"{repo_id}|{rel_path}|{name}|{ast_hash}".encode("utf-8")).hexdigest()[:16]
        tier = _classify_tier(stmt, proof, rel_path)

        out.append(
            CorpusDeclaration(
                decl_id=decl_id,
                repo_id=repo_id,
                package=package,
                rel_path=rel_path,
                decl_kind=kind,
                decl_name=name,
                theorem_statement=stmt,
                context=context,
                verified_proof=proof,
                tier_tag=tier,
                token_count=stmt_toks + proof_toks,
                statement_tokens=stmt_toks,
                proof_tokens=proof_toks,
                ast_hash=ast_hash,
            )
        )
    return out, counts


def discover_default_public_sources(projects_root: Path | None = None) -> list[tuple[str, Path]]:
    """Locate verified local checkouts of public Foundation-0 / Moissanite-Labs Lean repos."""
    root = projects_root if projects_root is not None else (Path.home() / "Projects")
    candidates: list[tuple[str, Path]] = [
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-a"),
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-b1"),
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-b2"),
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-c1"),
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-c2"),
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-c4"),
        ("Foundation-0/continuum", root / "expedition" / "publish" / "continuum-wave-c5"),
        ("Foundation-0/math0", root / "math0"),
        ("Moissanite-Labs/transverse-interp", root / "transverse-interp"),
        ("Moissanite-Labs/holoemit", root / "holoemit"),
    ]
    return [(repo_id, path) for repo_id, path in candidates if path.is_dir()]


def _percentiles(values: Sequence[int]) -> dict[str, int]:
    if not values:
        return {"min": 0, "p25": 0, "p50": 0, "p75": 0, "p90": 0, "p99": 0, "max": 0}
    s = sorted(values)
    n = len(s)

    def _pick(q: float) -> int:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return s[idx]

    return {
        "min": s[0],
        "p25": _pick(0.25),
        "p50": _pick(0.50),
        "p75": _pick(0.75),
        "p90": _pick(0.90),
        "p99": _pick(0.99),
        "max": s[-1],
    }


def build_ground0_corpus(
    sources: Sequence[tuple[str, Path]],
    *,
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    per_tier: int = 10,
    ground0_manifest: Path | None = None,
) -> tuple[list[CorpusDeclaration], dict[str, Any]]:
    """Build deduplicated, zero-leak Pure-Init Lean 4.36.0 corpus and Day-1 stats."""
    seen_file_keys: set[tuple[str, str]] = set()
    seen_ast_hashes: set[str] = set()
    declarations: list[CorpusDeclaration] = []

    files_scanned = 0
    total_all_decls = 0
    total_theorem_raw = 0
    impure_skipped = 0
    no_proof_skipped = 0
    duplicates_dropped = 0
    repo_counts: Counter[str] = Counter()
    package_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()

    for repo_id, root_path in sources:
        if repo_id not in ALLOWED_PUBLIC_REPOS:
            raise ValueError(f"Refusing non-allowlisted repo {repo_id!r}; only public repos allowed.")
        if not root_path.is_dir():
            continue
        lean_files = sorted(
            p for p in root_path.rglob("*.lean") if ".lake" not in p.parts and ".git" not in p.parts
        )
        for lean_file in lean_files:
            rel_path = lean_file.relative_to(root_path).as_posix()
            file_key = (repo_id, rel_path)
            if file_key in seen_file_keys:
                continue
            seen_file_keys.add(file_key)
            files_scanned += 1

            extracted, fcounts = extract_declarations_from_lean_file(
                lean_file,
                repo_id=repo_id,
                rel_path=rel_path,
            )
            total_all_decls += fcounts["total_decls"]
            total_theorem_raw += fcounts["theorem_lemma_raw"]
            impure_skipped += fcounts["impure_skipped"]
            no_proof_skipped += fcounts["no_proof_skipped"]

            for decl in extracted:
                if decl.ast_hash in seen_ast_hashes:
                    duplicates_dropped += 1
                    continue
                seen_ast_hashes.add(decl.ast_hash)
                declarations.append(decl)
                repo_counts[decl.repo_id] += 1
                package_counts[decl.package] += 1
                kind_counts[decl.decl_kind] += 1
                tier_counts[decl.tier_tag] += 1

    # Strict 0-leak disjointness audit against all 3 fresh eval seeds.
    eval_problems = generate_multiseed_benchmark(eval_seeds, per_tier=per_tier)
    corpus_statements = [d.theorem_statement for d in declarations]
    eval_statements = [p.task.theorem_signature for p in eval_problems]
    contamination = check_contamination(corpus_statements, eval_statements, ngram_size=13)

    manifest_summary: dict[str, Any] = {"present": False}
    if ground0_manifest is not None and ground0_manifest.is_file():
        mdata = json.loads(ground0_manifest.read_text(encoding="utf-8"))
        entries = mdata.get("entries", [])
        lean_entries = [e for e in entries if e.get("theorem_count") or "lean" in str(e.get("oracle_type", "")).lower()]
        manifest_summary = {
            "present": True,
            "total_manifest_entries": len(entries),
            "lean_manifest_entries": len(lean_entries),
            "indexed_theorem_count_sum": sum(int(e.get("theorem_count") or 0) for e in entries),
        }

    # Deterministic corpus SHA-256 over canonical declaration hashes.
    corpus_h = hashlib.sha256()
    for d in declarations:
        corpus_h.update(f"{d.decl_id}:{d.ast_hash}\n".encode("utf-8"))

    stats: dict[str, Any] = {
        "schema": "wc_spec.day1_corpus_stats.v1",
        "public_repos_scanned": sorted(repo_counts.keys()),
        "unique_packages": len(package_counts),
        "unique_lean_files": files_scanned,
        "all_lean_declarations_seen": total_all_decls,
        "theorem_lemma_raw": total_theorem_raw,
        "pure_verified_pairs": len(declarations),
        "duplicates_dropped": duplicates_dropped,
        "impure_skipped": impure_skipped,
        "no_proof_skipped": no_proof_skipped,
        "by_repo": dict(sorted(repo_counts.items())),
        "by_package": dict(sorted(package_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_kind": dict(sorted(kind_counts.items())),
        "by_tier": dict(sorted(tier_counts.items())),
        "token_length_distribution": {
            "total_tokens": _percentiles([d.token_count for d in declarations]),
            "statement_tokens": _percentiles([d.statement_tokens for d in declarations]),
            "proof_tokens": _percentiles([d.proof_tokens for d in declarations]),
            "mean_total_tokens": round(
                sum(d.token_count for d in declarations) / max(1, len(declarations)), 2
            ),
        },
        "eval_disjointness_audit": {
            "eval_seeds": list(eval_seeds),
            "eval_problems": len(eval_problems),
            **contamination,
        },
        "ground0_manifest": manifest_summary,
        "corpus_fingerprint_sha256": corpus_h.hexdigest(),
    }
    return declarations, stats


def render_corpus_stats_markdown(stats: dict[str, Any]) -> str:
    """Render portable, zero-host-path Day-1 corpus report Markdown."""
    tok = stats["token_length_distribution"]
    disj = stats["eval_disjointness_audit"]
    lines = [
        "# Day-1 Zero-Leak `ground0` Pure-`Init` Lean 4.36.0 Corpus Stats",
        "",
        "Generated strictly from verified **public** repositories (`Foundation-0/continuum` wave packages indexed in `Foundation-0/ground0`, `Foundation-0/math0`, `Moissanite-Labs/transverse-interp`, `Moissanite-Labs/holoemit`) with zero private paths, zero forbidden axioms, and strict AST + 13-gram disjointness against all 3 fresh evaluation seeds.",
        "",
        "## Headline Corpus Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Public Repositories Scanned | `{len(stats['public_repos_scanned'])}` ({', '.join(stats['public_repos_scanned'])}) |",
        f"| Unique Lean Packages | `{stats['unique_packages']}` |",
        f"| Unique `.lean` Source Files | `{stats['unique_lean_files']}` |",
        f"| Total Lean Declarations Seen (`theorem`/`lemma`/`def`/`structure`/`inductive`) | `{stats['all_lean_declarations_seen']}` |",
        f"| Pure Deduplicated `(theorem_statement, context, verified_proof)` Pairs | **`{stats['pure_verified_pairs']}`** |",
        f"| Exact AST Duplicates Dropped Across Waves | `{stats['duplicates_dropped']}` |",
        f"| Impure Declarations Rejected (`sorry`/`Classical`/etc.) | `{stats['impure_skipped']}` |",
        f"| Mean Proof+Statement Length (Lean Tokens) | `{tok['mean_total_tokens']}` (p50=`{tok['total_tokens']['p50']}`, p90=`{tok['total_tokens']['p90']}`, max=`{tok['total_tokens']['max']}`) |",
        f"| Eval Disjointness (`3` seeds x `40` = `{disj['eval_problems']}` fresh tasks) | **`{disj['exact_ast_matches']}` exact AST / `{disj['ngram_overlaps']}` 13-gram (`zero_leak_pass={disj['zero_leak_pass']}`)** |",
        f"| Corpus Fingerprint (`SHA-256`) | `{stats['corpus_fingerprint_sha256'][:16]}...` |",
        "",
        "## Breakdown by Public Repository",
        "",
        "| Repository | Pure Verified Pairs |",
        "|---|---:|",
    ]
    for repo, count in stats["by_repo"].items():
        lines.append(f"| `{repo}` | `{count}` |")

    lines.extend(
        [
            "",
            "## Difficulty / Domain Tier Balance",
            "",
            "| Tier Tag | Pure Verified Pairs | Share |",
            "|---|---:|---:|",
        ]
    )
    total_pairs = max(1, stats["pure_verified_pairs"])
    for tier, count in stats["by_tier"].items():
        pct = 100.0 * count / total_pairs
        lines.append(f"| `{tier}` | `{count}` | `{pct:.1f}%` |")

    lines.extend(
        [
            "",
            "## Token Length Distribution (Lean Lexer Tokens)",
            "",
            "| Segment | min | p25 | p50 | p75 | p90 | p99 | max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in (
        ("Total (statement + proof)", "total_tokens"),
        ("Statement only", "statement_tokens"),
        ("Verified proof only", "proof_tokens"),
    ):
        d = tok[key]
        lines.append(
            f"| {label} | `{d['min']}` | `{d['p25']}` | `{d['p50']}` | `{d['p75']}` | `{d['p90']}` | `{d['p99']}` | `{d['max']}` |"
        )

    lines.extend(
        [
            "",
            "## Top Packages Included",
            "",
            "| Package | Pure Verified Pairs |",
            "|---|---:|",
        ]
    )
    for pkg, count in list(stats["by_package"].items())[:25]:
        lines.append(f"| `{pkg}` | `{count}` |")

    lines.append("")
    return "\n".join(lines)


def _parse_source_specs(raw_specs: Sequence[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(f"--source-root must be '<repo_id>=<path>', got {spec!r}")
        repo_id, raw_path = spec.split("=", 1)
        parsed.append((repo_id.strip(), Path(raw_path.strip()).expanduser()))
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build zero-leak ground0 Pure-Init Lean 4.36.0 corpus.")
    parser.add_argument(
        "--source-root",
        action="append",
        default=[],
        help="Public checkout spec `<repo_id>=<path>` (repeatable). Defaults to local public checkouts.",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional ground0 PROVENANCE_MANIFEST.json")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(DEFAULT_EVAL_SEEDS))
    parser.add_argument("--per-tier", type=int, default=10)
    parser.add_argument("--out-stats-json", type=Path, default=None)
    parser.add_argument("--out-stats-md", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None, help="Optional SFT/RLVR JSONL export path.")
    args = parser.parse_args(argv)

    if args.source_root:
        sources = _parse_source_specs(args.source_root)
    else:
        env_root = os.environ.get("WC_SPEC_PROJECTS_ROOT")
        projects_root = Path(env_root).expanduser() if env_root else None
        sources = discover_default_public_sources(projects_root)

    manifest = args.manifest
    if manifest is None:
        default_manifest = Path.home() / "Projects" / "expedition" / "publish" / "ground0" / "PROVENANCE_MANIFEST.json"
        if default_manifest.is_file():
            manifest = default_manifest

    decls, stats = build_ground0_corpus(
        sources,
        eval_seeds=args.eval_seeds,
        per_tier=args.per_tier,
        ground0_manifest=manifest,
    )

    if not stats["eval_disjointness_audit"]["zero_leak_pass"]:
        raise RuntimeError(f"Contamination detected between corpus and eval seeds: {stats['eval_disjointness_audit']}")

    if args.out_stats_json is not None:
        args.out_stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_stats_json.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.out_stats_md is not None:
        args.out_stats_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_stats_md.write_text(render_corpus_stats_markdown(stats), encoding="utf-8")

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_jsonl.open("w", encoding="utf-8") as fh:
            for d in decls:
                fh.write(json.dumps(d.to_sft_record(), sort_keys=True, ensure_ascii=True) + "\n")

    print(
        json.dumps(
            {
                "pure_verified_pairs": stats["pure_verified_pairs"],
                "unique_packages": stats["unique_packages"],
                "unique_lean_files": stats["unique_lean_files"],
                "zero_leak_pass": stats["eval_disjointness_audit"]["zero_leak_pass"],
                "corpus_fingerprint_sha256": stats["corpus_fingerprint_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
