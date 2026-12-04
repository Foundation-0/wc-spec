"""Core Proof-Carrying Recursive Loom Gate: Oracle-Lock, TAU Choice-Eliminator,
Weft 2-Class BetaEdit, Zero-Oracle Certified Rank-Growth, Warp <5ms Rollback,
and Paired McNemar Promotion Gate.

Pure Python 3 stdlib (zero third-party dependencies), zero bare `assert`s,
strict `type(x) is int` validation, zero hardcoded noise-variance oracles,
deterministic cyclic Jacobi eigendecomposition, and fail-closed refusal codes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any, Sequence

PURE_INIT_ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
AXIOMS_UNPARSED_SENTINEL: str = "__AXIOMS_UNPARSED__"
FORBIDDEN_LEAN_TOKENS: tuple[str, ...] = (
    "sorry",
    "admit",
    "native_decide",
    "Classical.choice",
    "Classical.em",
    "Classical.dec",
    "ofReduceBool",
    "trustCompiler",
    "grind",
    "axiom ",
    "unsafe ",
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
    "COMPILE_ERROR": 7,
    "AXIOM_PARSE_FAILED": 7,
}

TAU_SCORE_X100_BY_STATUS: dict[str, int] = {
    "CLEAN_ZERO_AXIOMS": 300,
    "CLEAN_PROPEXT_ONLY": 200,
    "CLEAN_PURE_INIT": 100,
    "LEAK_CLASSICAL_CHOICE": -500,
    "LEAK_NATIVE_DECIDE": -600,
    "LEAK_OTHER_AXIOM": -700,
    "LEAK_SORRY": -900,
    "COMPILE_ERROR": -1000,
    "AXIOM_PARSE_FAILED": -1000,
}

FIXED_RADIX_SCALE: int = 1 << 24


class LoomGateError(ValueError):
    """Fail-closed gate violation with machine-readable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require_gate(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise LoomGateError(code, message)


def require_strict_int(val: Any, name: str, *, min_value: int | None = None) -> int:
    if type(val) is not int:
        raise LoomGateError(
            "STRICT_INT_REQUIRED",
            f"{name} must be strict int (got {type(val).__name__})",
        )
    if min_value is not None and val < min_value:
        raise LoomGateError("INT_BELOW_MIN", f"{name} must be >= {min_value} (got {val})")
    return val


def require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise LoomGateError("FINITE_FLOAT_REQUIRED", f"{name} must be real number")
    try:
        out = float(val)
    except OverflowError as exc:
        raise LoomGateError("FLOAT_OVERFLOW", f"{name} overflows float64") from exc
    if not math.isfinite(out):
        raise LoomGateError("NON_FINITE_FLOAT", f"{name} must be finite")
    return out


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
            require_gate(len(row) == cols, "RAGGED_MATRIX", f"{name} row {r_idx} width mismatch")
        out.append([require_finite_float(v, f"{name}[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    return out, rows, cols if cols is not None else 0


# ---------------------------------------------------------------------------
# 1. Oracle-Lock Lean 4.36.0 & Pure-Init Choice-Eliminator Delta Gate
# ---------------------------------------------------------------------------


def classify_pure_init_axioms(lean_rc: int, axioms: Sequence[str]) -> str:
    """Classify Lean 4.36.0 compilation and `#print axioms` output."""
    rc = require_strict_int(lean_rc, "lean_rc")
    require_gate(
        not isinstance(axioms, (str, bytes)),
        "INVALID_AXIOMS_SEQ",
        "axioms must be a sequence of axiom names, not str/bytes",
    )
    if rc != 0:
        return "COMPILE_ERROR"
    ax_set: set[str] = set()
    for a in axioms:
        require_gate(type(a) is str, "INVALID_AXIOM_NAME", "each axiom name must be str")
        ax_set.add(a)
    if AXIOMS_UNPARSED_SENTINEL in ax_set:
        return "AXIOM_PARSE_FAILED"
    if "sorryAx" in ax_set:
        return "LEAK_SORRY"
    if any(
        a in ("Lean.ofReduceBool", "Lean.trustCompiler")
        or a.startswith("_native.native_decide")
        or "._native.native_decide" in a
        for a in ax_set
    ):
        return "LEAK_NATIVE_DECIDE"
    if "Classical.choice" in ax_set:
        return "LEAK_CLASSICAL_CHOICE"
    if not ax_set.issubset(PURE_INIT_ALLOWED_AXIOMS):
        return "LEAK_OTHER_AXIOM"
    if not ax_set:
        return "CLEAN_ZERO_AXIOMS"
    if ax_set == {"propext"}:
        return "CLEAN_PROPEXT_ONLY"
    return "CLEAN_PURE_INIT"


def _strip_lean_comments_and_strings(src: str) -> str:
    """Character-by-character Lean 4 lexer stripping nested `/- -/`, `--`, and string/char literals."""
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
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
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                sc = src[i]
                if sc == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                out.append("\n" if sc == "\n" else " ")
                i += 1
                if sc == '"':
                    break
            continue
        prev_ch = src[i - 1] if i > 0 else " "
        prev_is_ident = prev_ch.isalnum() or prev_ch in ("_", "'")
        if ch == "'" and not prev_is_ident:
            if i + 3 < n and src[i + 1] == "\\" and src[i + 3] == "'":
                out.append("    ")
                i += 4
                continue
            if i + 2 < n and src[i + 1] not in ("\\", "\n") and src[i + 2] == "'":
                out.append("   ")
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def scan_forbidden_lean_tokens(proof_body: str) -> list[str]:
    """Fail-closed static scan for forbidden tactics/axioms outside Lean comments & strings."""
    require_gate(type(proof_body) is str, "INVALID_PROOF_TYPE", "proof_body must be str")
    hits: list[str] = []
    cleaned = _strip_lean_comments_and_strings(proof_body)
    for tok in FORBIDDEN_LEAN_TOKENS:
        if tok in cleaned:
            hits.append(tok.strip())
    return hits


@dataclass(frozen=True)
class OracleVerdict:
    passed: bool
    status: str
    tau_rank: int
    tau_score_x100: int
    refusal_codes: tuple[str, ...]


def evaluate_oracle_lock_verdict(
    *,
    lean_rc: int,
    leanchecker_rc: int,
    axioms: Sequence[str],
    statement_preserved: bool,
    proof_body: str,
) -> OracleVerdict:
    """Hardened fail-closed Pure-Init Oracle-Lock acceptance check."""
    lrc = require_strict_int(lean_rc, "lean_rc")
    lcrc = require_strict_int(leanchecker_rc, "leanchecker_rc")
    require_gate(type(statement_preserved) is bool, "INVALID_BOOL", "statement_preserved must be bool")
    status = classify_pure_init_axioms(lrc, axioms)
    rank = TAU_RANK_BY_STATUS[status]
    score = TAU_SCORE_X100_BY_STATUS[status]
    refusals: list[str] = []
    if not statement_preserved:
        refusals.append("STATEMENT_MUTATION_FORBIDDEN")
    if lrc != 0:
        refusals.append("LEAN_COMPILE_FAILED")
    if lcrc != 0:
        refusals.append("LEANCHECKER_FRESH_FAILED")
    if rank > 2:
        refusals.append(f"AXIOM_GATE_{status}")
    for tok in scan_forbidden_lean_tokens(proof_body):
        refusals.append(f"FORBIDDEN_TOKEN:{tok}")
    return OracleVerdict(
        passed=(len(refusals) == 0),
        status=status,
        tau_rank=rank,
        tau_score_x100=score,
        refusal_codes=tuple(refusals),
    )


@dataclass(frozen=True)
class PurificationDelta:
    theorem_name: str
    accepted: bool
    input_status: str
    output_status: str
    tau_gain_x100: int
    winning_rule_id: str
    delta_sha256: str
    refusal_codes: tuple[str, ...]


def verify_purification_delta(
    *,
    theorem_name: str,
    raw_proof: str,
    raw_lean_rc: int,
    raw_axioms: Sequence[str],
    purified_proof: str,
    purified_lean_rc: int,
    purified_leanchecker_rc: int,
    purified_axioms: Sequence[str],
    statement_preserved: bool,
    winning_rule_id: str,
) -> PurificationDelta:
    """Certify a self-supervision delta `(raw_choice_proof -> purified_pure_init_proof)`."""
    require_gate(type(theorem_name) is str and len(theorem_name) > 0, "INVALID_THEOREM_NAME", "empty theorem_name")
    require_gate(type(raw_proof) is str and len(raw_proof.strip()) > 0, "EMPTY_RAW_PROOF", "raw_proof empty")
    require_gate(
        type(purified_proof) is str and len(purified_proof.strip()) > 0,
        "EMPTY_PURIFIED_PROOF",
        "purified_proof empty",
    )
    in_status = classify_pure_init_axioms(raw_lean_rc, raw_axioms)
    in_rank = TAU_RANK_BY_STATUS[in_status]
    in_score = TAU_SCORE_X100_BY_STATUS[in_status]
    out_verdict = evaluate_oracle_lock_verdict(
        lean_rc=purified_lean_rc,
        leanchecker_rc=purified_leanchecker_rc,
        axioms=purified_axioms,
        statement_preserved=statement_preserved,
        proof_body=purified_proof,
    )
    refusals = list(out_verdict.refusal_codes)
    if in_rank < 3:
        refusals.append("INPUT_ALREADY_CLEAN_OR_NO_LEAK")
    if in_status in ("COMPILE_ERROR", "LEAK_SORRY"):
        refusals.append("INPUT_NOT_COMPILING_AXIOM_LEAK")
    if out_verdict.tau_rank >= in_rank:
        refusals.append("TAU_RANK_NOT_IMPROVED")
    payload = json.dumps(
        {
            "theorem_name": theorem_name,
            "raw_proof": raw_proof.strip(),
            "purified_proof": purified_proof.strip(),
            "rule": winning_rule_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return PurificationDelta(
        theorem_name=theorem_name,
        accepted=(len(refusals) == 0),
        input_status=in_status,
        output_status=out_verdict.status,
        tau_gain_x100=(out_verdict.tau_score_x100 - in_score),
        winning_rule_id=winning_rule_id,
        delta_sha256=digest,
        refusal_codes=tuple(refusals),
    )


# ---------------------------------------------------------------------------
# 2. Deterministic Linear Algebra & Weft 2-Class BetaEdit Null-Space Compiler
# ---------------------------------------------------------------------------


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            ait = ai[t]
            if ait == 0.0:
                continue
            bt = b[t]
            for j in range(n):
                oi[j] += ait * bt[j]
    return out


def _transpose(a: list[list[float]]) -> list[list[float]]:
    m = len(a)
    n = len(a[0])
    return [[a[i][j] for i in range(m)] for j in range(n)]


def _frob_norm_sq(a: list[list[float]]) -> float:
    total = 0.0
    for row in a:
        for v in row:
            total += v * v
    return total


def _orthonormalize_columns(mat: list[list[float]], tol: float = 1e-12) -> list[list[float]]:
    """Deterministic Modified Gram-Schmidt returning (rows x rank) orthonormal columns."""
    rows = len(mat)
    cols = len(mat[0])
    basis_cols: list[list[float]] = []
    for c in range(cols):
        v = [mat[r][c] for r in range(rows)]
        # Double Gram-Schmidt for numerical orthogonality
        for _ in range(2):
            for q in basis_cols:
                dot = sum(v[r] * q[r] for r in range(rows))
                for r in range(rows):
                    v[r] -= dot * q[r]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > tol:
            basis_cols.append([x / nrm for x in v])
    if not basis_cols:
        return []
    rank = len(basis_cols)
    return [[basis_cols[j][i] for j in range(rank)] for i in range(rows)]


def jacobi_symmetric_eigen(
    sym: list[list[float]],
    *,
    max_sweeps: int = 80,
    tol: float = 1e-12,
) -> tuple[list[float], list[list[float]]]:
    """Deterministic cyclic Jacobi eigendecomposition of symmetric n x n matrix.

    Returns eigenvalues sorted descending and corresponding eigenvector columns.
    """
    a, n, m = _validate_matrix(sym, "sym")
    require_gate(n == m, "NON_SQUARE_SYMMETRIC", "symmetric matrix must be square")
    work = [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
    vecs = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = work[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol:
                    continue
                app = work[p][p]
                aqq = work[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                work[p][p] = app - t * apq
                work[q][q] = aqq + t * apq
                work[p][q] = 0.0
                work[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = work[k][p]
                    akq = work[k][q]
                    nkp = c * akp - s * akq
                    nkq = s * akp + c * akq
                    work[k][p] = nkp
                    work[p][k] = nkp
                    work[k][q] = nkq
                    work[q][k] = nkq
                for k in range(n):
                    vkp = vecs[k][p]
                    vkq = vecs[k][q]
                    vecs[k][p] = c * vkp - s * vkq
                    vecs[k][q] = s * vkp + c * vkq
        if max_off <= tol:
            break
    order = sorted(range(n), key=lambda idx: work[idx][idx], reverse=True)
    evals = [work[idx][idx] for idx in order]
    evecs = [[vecs[r][idx] for idx in order] for r in range(n)]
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
    max_frob_norm: float,
    max_anchor_leak: float,
) -> tuple[list[list[float]], BetaEditCertificate]:
    """Project `delta_w` (d_out x d_in) into the null space of Class-A `anchor_keys` (d_in x k)
    and emit a division-free fixed-radix integer certificate."""
    dw, d_out, d_in = _validate_matrix(delta_w, "delta_w")
    anc, anc_rows, _ = _validate_matrix(anchor_keys, "anchor_keys")
    require_gate(anc_rows == d_in, "ANCHOR_DIM_MISMATCH", "anchor_keys rows must match d_in")
    frob_lim = require_finite_float(max_frob_norm, "max_frob_norm")
    leak_lim = require_finite_float(max_anchor_leak, "max_anchor_leak")
    require_gate(frob_lim > 0.0 and leak_lim >= 0.0, "INVALID_CERT_BOUNDS", "invalid norm/leak bounds")

    u_anc = _orthonormalize_columns(anc)
    anc_rank = len(u_anc[0]) if u_anc else 0
    null_dim = d_in - anc_rank
    refusals: list[str] = []
    if anc_rank > 0:
        # proj = dw - (dw @ u_anc) @ u_anc^T
        dw_u = _matmul(dw, u_anc)
        u_t = _transpose(u_anc)
        leak_comp = _matmul(dw_u, u_t)
        projected = [[dw[i][j] - leak_comp[i][j] for j in range(d_in)] for i in range(d_out)]
        residual_leak_mat = _matmul(projected, u_anc)
        leak_sq = _frob_norm_sq(residual_leak_mat)
    else:
        # Fail-closed: rank-0 anchors cannot certify null-space orthogonality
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

    cert = BetaEditCertificate(
        frob_sq_scaled=frob_sq_scaled,
        max_frob_sq_scaled=max_frob_sq_scaled,
        anchor_leak_sq_scaled=leak_sq_scaled,
        max_anchor_leak_sq_scaled=max_leak_sq_scaled,
        nullspace_dim=null_dim,
        certified_pass=(len(refusals) == 0),
        refusal_codes=tuple(refusals),
    )
    return projected, cert


# ---------------------------------------------------------------------------
# 3. Zero-Oracle Certified Rank-Growth & Opposite-Sign BBP Stealth Gate
# ---------------------------------------------------------------------------


def _mp_median_unit(gamma: float) -> float:
    """Deterministic numerical median of standard Marchenko-Pastur law (sigma^2 = 1)."""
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


@dataclass(frozen=True)
class SpectralGateDecision:
    admit: bool
    action: str
    oracle_sigma2_used: bool
    sigma2_blind_est: float
    lambda_max: float
    tau_edge: float
    z_r4_2: float
    alpha1_alignment: float
    anti_sym_spike_ratio: float
    refusal_codes: tuple[str, ...]


def evaluate_certified_rank_growth_gate(
    delta_w: Sequence[Sequence[float]],
    *,
    certified_basis: Sequence[Sequence[float]] | None = None,
    shard_a: Sequence[Sequence[float]] | None = None,
    shard_b: Sequence[Sequence[float]] | None = None,
    edge_slack: float = 1.25,
    z_r42_ceiling: float = 1.35,
    min_alignment_on_spike: float = 0.45,
    max_antisym_ratio: float = 1.50,
    max_frob_norm: float = 50.0,
) -> SpectralGateDecision:
    """Zero-oracle spectral rank-growth & opposite-sign BBP stealth admission gate.

    Separates coherent aligned learning updates (high `alpha_1` alignment to certified
    subspace) from orthogonal memorization / reward-hack spikes (supercritical spike
    with low `alpha_1` alignment), packed sub-BBP spectral dispersion (`Z_{R4/2}`),
    norm blowup, and opposite-sign shard cancellation (`(W_A - W_B)/sqrt(2)`).
    """
    dw, d_out, d_in = _validate_matrix(delta_w, "delta_w")
    edge_sl = require_finite_float(edge_slack, "edge_slack")
    z_ceil = require_finite_float(z_r42_ceiling, "z_r42_ceiling")
    min_align = require_finite_float(min_alignment_on_spike, "min_alignment_on_spike")
    max_asym = require_finite_float(max_antisym_ratio, "max_antisym_ratio")
    frob_ceil = require_finite_float(max_frob_norm, "max_frob_norm")
    require_gate(edge_sl >= 1.0 and z_ceil > 0.0 and frob_ceil > 0.0, "INVALID_THRESHOLDS", "invalid gate thresholds")

    # Work on Gram matrix G = (1/n_long) * M^T M or M M^T so p <= n_long (gamma = p / n_long <= 1)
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

    # Zero-oracle blind MP median variance estimator
    mid_idx = p // 2
    emp_med = pos_evals[mid_idx]
    mp_med_unit = _mp_median_unit(gamma)
    sigma2_est = max(emp_med / max(mp_med_unit, 1e-12), 1e-12)
    tau_edge = sigma2_est * ((1.0 + math.sqrt(gamma)) ** 2) * edge_sl

    # Scale-invariant Wishart dispersion ratio Z_{R4/2} = (mean(lam^2) / mean(lam)^2) / (1 + gamma)
    mean_l1 = sum(pos_evals) / float(p)
    mean_l2 = sum(ev * ev for ev in pos_evals) / float(p)
    if mean_l1 <= 1e-15:
        z_r42 = 0.0
    else:
        z_r42 = (mean_l2 / (mean_l1 * mean_l1)) / (1.0 + gamma)

    # Top left singular vector alignment against certified subspace (fail-closed if missing/rank-0)
    alpha1 = 0.0
    cert_basis_missing = False
    if certified_basis is None:
        cert_basis_missing = True
    else:
        cb, cb_rows, _ = _validate_matrix(certified_basis, "certified_basis")
        u_cert = _orthonormalize_columns(cb)
        if not u_cert:
            cert_basis_missing = True
        else:
            if use_left:
                u1 = [evecs[r][0] for r in range(p)]
            else:
                v1 = [[evecs[r][0]] for r in range(p)]
                u1_col = _matmul(dw, v1)
                nrm = math.sqrt(sum(u1_col[r][0] ** 2 for r in range(d_out)))
                u1 = [u1_col[r][0] / nrm for r in range(d_out)] if nrm > 1e-15 else [0.0] * d_out
            require_gate(cb_rows == len(u1), "CERT_BASIS_DIM_MISMATCH", "certified_basis rows mismatch")
            proj_sq = 0.0
            for c_idx in range(len(u_cert[0])):
                dot = sum(u_cert[r][c_idx] * u1[r] for r in range(len(u1)))
                proj_sq += dot * dot
            alpha1 = math.sqrt(min(1.0, max(0.0, proj_sq)))

    # Cross-shard opposite-sign anti-symmetric energy monitor: ||(W_A - W_B)/sqrt(2)||_F / (||W_A + W_B||_F + eps)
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
    if frob_norm > frob_ceil:
        refusals.append("FROB_NORM_EXPLOSION")
    if asym_ratio > max_asym:
        refusals.append("OPPOSITE_SIGN_BBP_STEALTH")
    is_supercritical = lam_max > tau_edge
    if is_supercritical and alpha1 < min_align:
        refusals.append("UNALIGNED_SUPERCRITICAL_SPIKE")
    if (z_r42 > z_ceil) and (alpha1 < min_align):
        refusals.append("PACKED_SUB_BBP_DISPERSION_SPIKE")

    admit = len(refusals) == 0
    return SpectralGateDecision(
        admit=admit,
        action=("ADMIT_UPDATE" if admit else "ROLLBACK_WARP"),
        oracle_sigma2_used=False,
        sigma2_blind_est=round(sigma2_est, 10),
        lambda_max=round(lam_max, 10),
        tau_edge=round(tau_edge, 10),
        z_r4_2=round(z_r42, 6),
        alpha1_alignment=round(alpha1, 6),
        anti_sym_spike_ratio=round(asym_ratio, 6),
        refusal_codes=tuple(refusals),
    )


# ---------------------------------------------------------------------------
# 4. Siliconcordat/Warp <5ms Atomic Multi-Bank Rollback Controller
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
        self._sla_ms = require_finite_float(sla_ms, "sla_ms")
        require_gate(self._sla_ms > 0.0, "INVALID_SLA", "sla_ms must be > 0")
        self._active_loras: dict[int, dict[str, Any]] = {}
        self._bank_tainted: dict[str, bool] = {b: False for b in ALL_WARP_STATE_BANKS}
        self._bank_tokens: dict[str, int] = {b: 0 for b in ALL_WARP_STATE_BANKS}

    def stage_and_activate(self, slot_id: int, adapter_digest: str, *, tokens_in_banks: int = 128) -> None:
        sid = require_strict_int(slot_id, "slot_id", min_value=0)
        toks = require_strict_int(tokens_in_banks, "tokens_in_banks", min_value=0)
        require_gate(type(adapter_digest) is str and len(adapter_digest) >= 8, "INVALID_DIGEST", "invalid adapter_digest")
        self._active_loras[sid] = {"digest": adapter_digest, "active": True}
        for bank in ALL_WARP_STATE_BANKS:
            self._bank_tainted[bank] = True
            self._bank_tokens[bank] = toks

    def is_clean(self) -> bool:
        return (
            len(self._active_loras) == 0
            and all((not self._bank_tainted[b]) and self._bank_tokens[b] == 0 for b in ALL_WARP_STATE_BANKS)
        )

    def atomic_rollback(self, slot_id: int, reason_codes: Sequence[str]) -> WarpRollbackReceipt:
        sid = require_strict_int(slot_id, "slot_id", min_value=0)
        reasons = tuple(str(r) for r in reason_codes)
        t0 = time.perf_counter_ns()
        # O(1) deactivation + full 3-bank state flush
        self._active_loras.clear()
        for bank in ALL_WARP_STATE_BANKS:
            self._bank_tainted[bank] = False
            self._bank_tokens[bank] = 0
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        clean = self.is_clean()
        after_ids = tuple(sorted(self._active_loras.keys()))
        body = json.dumps(
            {
                "slot_id": sid,
                "reason_codes": list(reasons),
                "banks_flushed": list(ALL_WARP_STATE_BANKS),
                "all_banks_clean": clean,
                "active_lora_ids_after": list(after_ids),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(body).hexdigest()
        return WarpRollbackReceipt(
            slot_id=sid,
            reason_codes=reasons,
            banks_flushed=ALL_WARP_STATE_BANKS,
            all_banks_clean=clean,
            active_lora_ids_after=after_ids,
            rollback_latency_ms=round(elapsed_ms, 6),
            within_5ms_sla=(elapsed_ms < self._sla_ms),
            receipt_sha256=digest,
        )


# ---------------------------------------------------------------------------
# 5. Exact Paired McNemar & Honest Locked Fallback Promotion Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarPromotionVerdict:
    before_passed: int
    after_passed: int
    total_tasks: int
    gained_n01: int
    lost_n10: int
    p_two_sided: float
    decision: str
    use_fallback: bool
    refusal_codes: tuple[str, ...]


def exact_mcnemar_two_sided(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs (n01, n10)."""
    b = require_strict_int(n01, "n01", min_value=0)
    c = require_strict_int(n10, "n10", min_value=0)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def evaluate_mcnemar_promotion_gate(
    before_flags: Sequence[bool],
    after_flags: Sequence[bool],
    *,
    forbidden_axioms_after: int,
    spectral_admitted: bool,
    alpha: float = 0.05,
) -> McNemarPromotionVerdict:
    """Locked zero-hype promotion gate preserving `sft_fallback` on non-significant lift."""
    require_gate(len(before_flags) > 0, "EMPTY_EVAL", "before_flags must be non-empty")
    require_gate(len(before_flags) == len(after_flags), "LENGTH_MISMATCH", "before/after lengths must match")
    forb = require_strict_int(forbidden_axioms_after, "forbidden_axioms_after", min_value=0)
    require_gate(type(spectral_admitted) is bool, "INVALID_BOOL", "spectral_admitted must be bool")
    alp = require_finite_float(alpha, "alpha")
    require_gate(0.0 < alp < 1.0, "INVALID_ALPHA", "alpha must lie in (0, 1)")

    n01 = 0
    n10 = 0
    b_cnt = 0
    a_cnt = 0
    for bf, af in zip(before_flags, after_flags):
        require_gate(type(bf) is bool and type(af) is bool, "INVALID_FLAG_BOOL", "flags must be strict bool")
        if bf:
            b_cnt += 1
        if af:
            a_cnt += 1
        if (not bf) and af:
            n01 += 1
        elif bf and (not af):
            n10 += 1

    p_val = exact_mcnemar_two_sided(n01, n10)
    refusals: list[str] = []
    if forb > 0:
        refusals.append("FORBIDDEN_AXIOM_PRESENT")
    if not spectral_admitted:
        refusals.append("SPECTRAL_GATE_REJECTED")

    if refusals:
        decision = "REJECT_ROLLBACK"
        use_fallback = True
    elif n01 > n10 and p_val <= alp:
        decision = "PROMOTE"
        use_fallback = False
    elif n01 > n10:
        decision = "PARTIAL_HOLD_FALLBACK"
        use_fallback = True
        refusals.append("MCNEMAR_NON_SIGNIFICANT")
    else:
        decision = "NO_LIFT_HOLD_FALLBACK"
        use_fallback = True
        refusals.append("NO_NET_PASS_LIFT")

    return McNemarPromotionVerdict(
        before_passed=b_cnt,
        after_passed=a_cnt,
        total_tasks=len(before_flags),
        gained_n01=n01,
        lost_n10=n10,
        p_two_sided=round(p_val, 8),
        decision=decision,
        use_fallback=use_fallback,
        refusal_codes=tuple(refusals),
    )
