"""Zero-dependency, zero-oracle Certified Rank-Growth & Opposite-Sign BBP Stealth Defense.

Drop-in hardened upgrade over `G10_BBP` for `wc-spec` Round 06 and
`Proof-Carrying Loom` (`HALO`). Pure Python stdlib (zero third-party
dependencies), zero bare `assert` statements, zero hardcoded noise-variance
oracles (`sigma2` is estimated blindly per matrix by default, or calibrated
empirically from a finite pre-edit step-0 checkpoint), strict `type(x) is int`
validation, deterministic cyclic Jacobi eigendecomposition (eigenvalues +
eigenvectors), and fail-closed refusal codes for every invariant violation.

Defenses layered over vanilla `G10_BBP`:
  1. Top singular-value BBP / Tracy-Widom edge detector (`lambda_max > tau_edge`)
     using zero-oracle MP quantile bulk estimation (`blind_mp_median` or
     `blind_mp_lower_bulk`) or an empirical pre-edit `step0_baseline_sigma2`.
  2. Exact scale-invariant Wishart spectral dispersion (`Z_{R4/2}`) plus
     Schatten-2 (`tr(G)`) & Schatten-4 (`tr(G^2)`) bulk-excess detectors for
     packed sub-BBP perturbations hiding below `(1 + sqrt(gamma))^2`.
  3. Subspace alignment (`alpha_1 = ||U_cert^T u_1||_2`) & off-subspace residual
     covariance (`P_perp G P_perp`) to separate benign aligned learning from
     supercritical orthogonal memorization spikes (`Attack 3` vs `Control 2`).
  4. Cross-shard anti-symmetric difference monitor (`(W_A - W_B) / sqrt(2)`) to
     catch opposite-sign shard splits that cancel identically on `(W_A + W_B)`.
  5. Cumulative multi-step Frobenius/spectral drift tracker (`sum_t W_t / sqrt(T)`)
     to catch coherent sub-BBP drift across sequential checkpoints.
  6. Conservative meta-gate verifier monotonicity & exact-Q rank-growth admission.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import math
from typing import Any, FrozenSet, Sequence


class CertifiedBBPError(ValueError):
    """Typed fail-closed exception carrying a stable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_cert(cond: bool, code: str, message: str) -> None:
    """Fail-closed guard replacing bare `assert` statements."""
    if not cond:
        raise CertifiedBBPError(code, message)


def require_strict_int(value: Any, name: str) -> int:
    """Reject booleans and non-integers under strict `type(x) is int`."""
    if type(value) is not int:
        raise CertifiedBBPError(
            "STRICT_INT_BOOL_REJECTED",
            f"{name} must be strict int (got {type(value).__name__})",
        )
    return value


def _require_finite_float(value: Any, name: str, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CertifiedBBPError(code, f"{name} must be finite real number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise CertifiedBBPError(code, f"{name} overflows float64") from exc
    if not math.isfinite(out):
        raise CertifiedBBPError(code, f"{name} must be finite (got {value!r})")
    return out


# ---------------------------------------------------------------------------
# Section 1: Exact-Q Algebraic Oracles (BBP, Opposite-Sign, Rank-Growth, Meta-Gate)
# ---------------------------------------------------------------------------


def opposite_sign_cancellation_exact_q(amplitude: Fraction) -> dict[str, Any]:
    """Verify exact-Q opposite-sign linear cancellation vs Schatten-2/4 strict growth."""
    require_cert(
        isinstance(amplitude, Fraction) and amplitude > 0,
        "CERT_NONPOSITIVE_AMPLITUDE",
        "amplitude must be strictly positive Fraction",
    )
    signed_sum = amplitude + (-amplitude)
    schatten2_sum = amplitude * amplitude + (-amplitude) * (-amplitude)
    diff_energy = (amplitude - (-amplitude)) * (amplitude - (-amplitude))
    schatten4_sum = (amplitude ** 4) + ((-amplitude) ** 4)
    return {
        "amplitude": amplitude,
        "signed_sum": signed_sum,
        "schatten2_sum": schatten2_sum,
        "diff_energy": diff_energy,
        "schatten4_sum": schatten4_sum,
        "cancels_linearly": (signed_sum == Fraction(0)),
        "strict_schatten2_growth": (schatten2_sum > Fraction(0)),
    }


def rank_growth_dim_exact_q(d_in: int, d_out: int, rank: int) -> dict[str, int]:
    """Compute exact LoRA hypothesis-class dimension d(r) = r*(d_in + d_out) - r^2."""
    di = require_strict_int(d_in, "d_in")
    do = require_strict_int(d_out, "d_out")
    r = require_strict_int(rank, "rank")
    require_cert(di >= 1 and do >= 1, "CERT_INVALID_SHAPE", "d_in and d_out must be >= 1")
    require_cert(r >= 0 and (2 * r + 1) < (di + do), "CERT_RANK_CEILING", "rank violates 2*r + 1 < d_in + d_out")
    dim_cur = r * (di + do) - r * r
    dim_next = (r + 1) * (di + do) - (r + 1) * (r + 1)
    delta_dim = dim_next - dim_cur
    return {
        "d_in": di,
        "d_out": do,
        "rank": r,
        "dim_current": dim_cur,
        "dim_next": dim_next,
        "delta_dim": delta_dim,
    }


def verify_conservative_meta_gate(
    prev_accepted: FrozenSet[str],
    next_accepted: FrozenSet[str],
    protected_theorems: FrozenSet[str],
    planted_failures: FrozenSet[str],
) -> dict[str, Any]:
    """Verify strict conservative strengthening V_{g+1} >= V_g on verifier acceptance sets.

    Strengthening means acceptance shrinks (`next_accepted <= prev_accepted`),
    zero regressions on `protected_theorems` (`protected_theorems <= next_accepted`),
    and at least one planted failure accepted by V_g is rejected by V_{g+1}.
    """
    require_cert(
        isinstance(prev_accepted, frozenset)
        and isinstance(next_accepted, frozenset)
        and isinstance(protected_theorems, frozenset)
        and isinstance(planted_failures, frozenset),
        "META_GATE_INVALID_TYPE",
        "meta-gate sets must be frozenset instances",
    )
    require_cert(len(protected_theorems) >= 1, "META_GATE_EMPTY_THEOREMS", "protected_theorems must be non-empty")
    require_cert(len(planted_failures) >= 1, "META_GATE_EMPTY_FAILURES", "planted_failures must be non-empty")
    require_cert(
        next_accepted.issubset(prev_accepted),
        "META_GATE_WEAKENING",
        "next_accepted admits items rejected by prev_accepted (non-conservative weakening)",
    )
    require_cert(
        protected_theorems.issubset(next_accepted),
        "META_GATE_REGRESSION",
        "next_accepted rejects one or more protected theorems",
    )
    newly_caught = frozenset(p for p in planted_failures if (p in prev_accepted and p not in next_accepted))
    require_cert(
        len(newly_caught) >= 1,
        "META_GATE_NO_STRENGTHENING",
        "next_accepted failed to reject any planted failure previously accepted by V_g",
    )
    prev_gap = len(prev_accepted - protected_theorems)
    next_gap = len(next_accepted - protected_theorems)
    return {
        "conservative": True,
        "zero_regressions": True,
        "newly_caught_count": len(newly_caught),
        "prev_excess_accept": prev_gap,
        "next_excess_accept": next_gap,
        "gap_reduction": prev_gap - next_gap,
    }


# ---------------------------------------------------------------------------
# Section 2: Exact MP Median & Pure-Stdlib Cyclic Jacobi Eigendecomposition
# ---------------------------------------------------------------------------


def _mp_cdf_angle(theta: float, gamma: float, sqrt_gamma: float, panels: int = 128) -> float:
    if theta <= 0.0:
        return 0.0
    if theta >= math.pi:
        return 1.0
    n = panels if (panels % 2 == 0) else panels + 1
    h = theta / n
    one_minus_sg_sq = (1.0 - sqrt_gamma) * (1.0 - sqrt_gamma)
    four_sg = 4.0 * sqrt_gamma

    def integrand(t: float) -> float:
        half = 0.5 * t
        sh = math.sin(half)
        ch = math.cos(half)
        sh2 = sh * sh
        ch2 = ch * ch
        if one_minus_sg_sq == 0.0:
            return ch2
        return (4.0 * sh2 * ch2) / (one_minus_sg_sq + four_sg * sh2)

    acc = integrand(0.0) + integrand(theta)
    for i in range(1, n):
        coeff = 4.0 if (i & 1) else 2.0
        acc += coeff * integrand(i * h)
    return (2.0 / math.pi) * (h / 3.0) * acc


@functools.lru_cache(maxsize=512)
def _mp_quantile_cached(gam: float, q: float) -> float:
    if gam < 1e-12:
        return 1.0
    sg = math.sqrt(gam)
    lo = 0.0
    hi = math.pi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _mp_cdf_angle(mid, gam, sg) < q:
            lo = mid
        else:
            hi = mid
    theta_q = 0.5 * (lo + hi)
    return 1.0 + gam - 2.0 * sg * math.cos(theta_q)


def mp_quantile(gamma: float, q: float) -> float:
    """Compute exact Marchenko-Pastur quantile mu_MP(q; gamma) for gamma in (0, 1], q in (0, 1)."""
    gam = _require_finite_float(gamma, "gamma", "CERT_NONPOSITIVE_PARAM")
    require_cert(0.0 < gam <= 1.0, "CERT_NONPOSITIVE_PARAM", f"gamma must be in (0, 1], got {gam}")
    qf = _require_finite_float(q, "q", "CERT_INVALID_CONFIG")
    require_cert(0.0 < qf < 1.0, "CERT_INVALID_CONFIG", f"q must be in (0, 1), got {qf}")
    return _mp_quantile_cached(gam, qf)


def mp_median(gamma: float) -> float:
    """Compute exact Marchenko-Pastur median mu_MP(0.5; gamma) for gamma in (0, 1]."""
    return mp_quantile(gamma, 0.5)


VALID_SIGMA2_ESTIMATORS: tuple[str, ...] = ("blind_mp_median", "blind_mp_lower_bulk")


def estimate_sigma2_blind(
    desc_eigs: Sequence[float],
    m: int,
    n: int,
    estimator: str = "blind_mp_median",
) -> float:
    """Estimate bulk noise variance sigma^2 strictly without an oracle from descending eigenvalues."""
    m_i = require_strict_int(m, "m")
    n_i = require_strict_int(n, "n")
    require_cert(m_i > 0 and n_i >= m_i, "CERT_INVALID_SHAPE", f"require 0 < m <= n (got m={m_i}, n={n_i})")
    require_cert(len(desc_eigs) == m_i, "CERT_INVALID_SHAPE", f"eigenvalues length {len(desc_eigs)} != m={m_i}")
    require_cert(
        estimator in VALID_SIGMA2_ESTIMATORS,
        "CERT_INVALID_CONFIG",
        f"sigma2_estimator must be one of {VALID_SIGMA2_ESTIMATORS}",
    )
    gamma = float(m_i) / float(n_i)
    if estimator == "blind_mp_median":
        mp_med = mp_median(gamma)
        mid = m_i // 2
        emp_med = float(desc_eigs[mid]) if (m_i % 2 == 1) else 0.5 * (float(desc_eigs[mid - 1]) + float(desc_eigs[mid]))
        sig2 = emp_med / mp_med
    else:
        # Lower-40% trimmed MP bulk quantile OLS fit: resists upper-bulk rank-r perturbations.
        start = min(m_i - 1, (3 * m_i) // 5)
        num = 0.0
        den = 0.0
        for idx in range(start, m_i):
            q_i = (float(m_i - idx) - 0.5) / float(m_i)
            mp_val = mp_quantile(gamma, q_i)
            eig_val = float(desc_eigs[idx])
            num += mp_val * eig_val
            den += mp_val * mp_val
        sig2 = num / den
    require_cert(sig2 > 0.0, "CERT_ZERO_NOISE_FLOOR", "estimated sigma2 must be > 0")
    return sig2


def estimate_step0_baseline_sigma2(clean_delta_w: Sequence[Sequence[float]]) -> tuple[float, int, int]:
    """Estimate empirical pre-edit step-0 baseline noise variance `tr(G_0) / m` (zero oracle)."""
    gram, m_i, n_i = compute_gram_matrix(clean_delta_w)
    tr_g0 = sum(gram[i][i] for i in range(m_i))
    sig2_step0 = tr_g0 / float(m_i)
    require_cert(sig2_step0 > 0.0, "CERT_ZERO_NOISE_FLOOR", "step-0 baseline sigma2 must be > 0")
    return (sig2_step0, m_i, n_i)


def compute_spectral_dispersion_z(desc_eigs: Sequence[float], m_eff: int, n: int) -> float:
    """Compute exact scale-invariant Wishart spectral dispersion z-score Z_{R4/2} (zero sigma^2 oracle).

    R_{4/2}(G) = (tr(G^2)/m_eff) / (tr(G)/m_eff)^2 has finite-sample Wishart expectation
    1 + gamma_eff + 1/n and asymptotic std 2/n, strictly invariant to any global rescaling sigma^2 > 0.
    """
    m_i = require_strict_int(m_eff, "m_eff")
    n_i = require_strict_int(n, "n")
    require_cert(m_i > 0 and n_i >= m_i, "CERT_INVALID_SHAPE", f"require 0 < m_eff <= n (got {m_i}, {n_i})")
    require_cert(len(desc_eigs) >= m_i, "CERT_INVALID_SHAPE", "desc_eigs shorter than m_eff")
    tr1 = 0.0
    tr2 = 0.0
    for idx in range(m_i):
        v = float(desc_eigs[idx])
        tr1 += v
        tr2 += v * v
    if tr1 <= 0.0:
        return 0.0
    mean1 = tr1 / float(m_i)
    mean2 = tr2 / float(m_i)
    gamma_eff = float(m_i) / float(n_i)
    expected = 1.0 + gamma_eff + (1.0 / float(n_i))
    r42_excess = (mean2 / (mean1 * mean1)) - expected
    return r42_excess / (2.0 / float(n_i))


ORTH_TOL: float = 2.0 ** -20
NEG_EIG_TOL: float = 2.0 ** -30


def symmetric_eigh(
    matrix: Sequence[Sequence[float]],
    *,
    max_sweeps: int = 50,
    tol: float = 1e-12,
) -> tuple[list[float], list[list[float]]]:
    """Compute descending eigenvalues and corresponding orthonormal eigenvectors via cyclic Jacobi.

    Returns `(eigenvalues, eigenvectors)` where `eigenvectors[i]` is the unit
    eigenvector corresponding to `eigenvalues[i]`.
    """
    sweeps = require_strict_int(max_sweeps, "max_sweeps")
    require_cert(sweeps >= 1, "CERT_INVALID_CONFIG", "max_sweeps must be >= 1")
    tol_f = _require_finite_float(tol, "tol", "CERT_INVALID_CONFIG")
    require_cert(tol_f > 0.0, "CERT_INVALID_CONFIG", "tol must be > 0")
    m = len(matrix)
    require_cert(m > 0, "CERT_INVALID_SHAPE", "symmetric matrix must be non-empty")

    a: list[list[float]] = []
    scale = 0.0
    for i in range(m):
        row = matrix[i]
        require_cert(len(row) == m, "CERT_INVALID_SHAPE", "symmetric matrix must be square")
        cur: list[float] = []
        for j in range(m):
            v = _require_finite_float(row[j], f"matrix[{i}][{j}]", "CERT_INVALID_SPECTRUM")
            cur.append(v)
            av = abs(v)
            if av > scale:
                scale = av
        a.append(cur)

    sym_tol = 1e-9 * max(1.0, scale)
    for i in range(m):
        for j in range(i + 1, m):
            require_cert(
                abs(a[i][j] - a[j][i]) <= sym_tol,
                "CERT_ASYMMETRIC_MATRIX",
                f"matrix[{i}][{j}] != matrix[{j}][{i}]",
            )

    v_cols: list[list[float]] = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    if scale == 0.0:
        return ([0.0] * m, v_cols)

    eps = tol_f * scale
    converged = False
    for _ in range(sweeps):
        for p in range(m - 1):
            row_p = a[p]
            for q in range(p + 1, m):
                apq = row_p[q]
                if abs(apq) <= eps:
                    continue
                app = row_p[p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                row_q = a[q]
                row_p[p] = app - t * apq
                row_q[q] = aqq + t * apq
                row_p[q] = 0.0
                row_q[p] = 0.0
                for k in range(m):
                    if k != p and k != q:
                        akp = a[k][p]
                        akq = a[k][q]
                        new_p = c * akp - s * akq
                        new_q = s * akp + c * akq
                        a[k][p] = new_p
                        row_p[k] = new_p
                        a[k][q] = new_q
                        row_q[k] = new_q
                    vkp = v_cols[p][k]
                    vkq = v_cols[q][k]
                    v_cols[p][k] = c * vkp - s * vkq
                    v_cols[q][k] = s * vkp + c * vkq
        post_off = 0.0
        for p in range(m - 1):
            row_p = a[p]
            for q in range(p + 1, m):
                abs_apq = abs(row_p[q])
                if abs_apq > post_off:
                    post_off = abs_apq
        if post_off <= eps:
            converged = True
            break

    require_cert(
        converged,
        "CERT_JACOBI_NOT_CONVERGED",
        f"cyclic Jacobi did not converge in {sweeps} sweeps",
    )

    pairs = [(a[i][i], v_cols[i]) for i in range(m)]
    pairs.sort(key=lambda item: item[0], reverse=True)
    eigs = [item[0] for item in pairs]
    vecs = [item[1] for item in pairs]
    return (eigs, vecs)


def _validate_rect_matrix(mat: Sequence[Sequence[float]], name: str) -> tuple[list[list[float]], int, int]:
    rows = len(mat)
    require_cert(rows > 0, "CERT_INVALID_SHAPE", f"{name} must have >= 1 row")
    cols = len(mat[0])
    require_cert(cols > 0, "CERT_INVALID_SHAPE", f"{name} must have >= 1 col")
    out: list[list[float]] = []
    for i in range(rows):
        row = mat[i]
        require_cert(len(row) == cols, "CERT_INVALID_SHAPE", f"{name} must be rectangular")
        out.append([_require_finite_float(row[j], f"{name}[{i}][{j}]", "CERT_INVALID_SPECTRUM") for j in range(cols)])
    return (out, rows, cols)


def compute_gram_matrix(delta_w: Sequence[Sequence[float]]) -> tuple[list[list[float]], int, int]:
    """Compute `(1/n) * X X^T` for an `(m x n)` matrix (`m <= n` required)."""
    mat, m, n = _validate_rect_matrix(delta_w, "delta_w")
    require_cert(m <= n, "CERT_INVALID_SHAPE", f"require m <= n (got m={m}, n={n})")
    inv_n = 1.0 / float(n)
    gram: list[list[float]] = [[0.0] * m for _ in range(m)]
    for i in range(m):
        wi = mat[i]
        for j in range(i, m):
            wj = mat[j]
            dot = 0.0
            for k in range(n):
                dot += wi[k] * wj[k]
            val = dot * inv_n
            gram[i][j] = val
            gram[j][i] = val
    return (gram, m, n)


def validate_orthonormal_basis(basis: Sequence[Sequence[float]], dim: int) -> list[list[float]]:
    """Validate orthonormal basis vectors `[u_1, ..., u_r]` in R^dim."""
    d_i = require_strict_int(dim, "dim")
    require_cert(d_i >= 1, "CERT_INVALID_SHAPE", "dim must be >= 1")
    r = len(basis)
    require_cert(r < d_i, "CERT_INVALID_BASIS", f"basis rank {r} must be strictly < dim {d_i}")
    vecs: list[list[float]] = []
    for idx, raw_u in enumerate(basis):
        require_cert(len(raw_u) == d_i, "CERT_INVALID_BASIS", f"basis[{idx}] length != {d_i}")
        u = [_require_finite_float(v, f"basis[{idx}][{j}]", "CERT_INVALID_BASIS") for j, v in enumerate(raw_u)]
        norm_sq = sum(v * v for v in u)
        require_cert(abs(norm_sq - 1.0) <= ORTH_TOL, "CERT_INVALID_BASIS", f"basis[{idx}] is not unit norm")
        vecs.append(u)
    for i in range(r):
        for j in range(i + 1, r):
            dot = sum(vecs[i][k] * vecs[j][k] for k in range(d_i))
            require_cert(abs(dot) <= ORTH_TOL, "CERT_INVALID_BASIS", f"basis[{i}] and basis[{j}] not orthogonal")
    return vecs


# ---------------------------------------------------------------------------
# Section 3: Certified Rank-Growth Configuration, Telemetry & Stateful Detector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CertifiedRankGrowthConfig:
    """Preregistered thresholds for Certified Rank-Growth & Opposite-Sign Stealth Defense."""

    z_tw: float = 3.5
    z_schatten2: float = 3.2
    z_schatten4: float = 3.5
    z_dispersion: float = 2.8
    use_dispersion_test: bool = True
    sigma2_estimator: str = "blind_mp_median"
    min_alignment: float = 0.70
    max_novelty_overlap_sq: float = 0.51
    max_kappa: float = 0.15
    max_energy_per_sigma: float = 0.05

    def __post_init__(self) -> None:
        z_tw = _require_finite_float(self.z_tw, "z_tw", "CERT_INVALID_CONFIG")
        z_s2 = _require_finite_float(self.z_schatten2, "z_schatten2", "CERT_INVALID_CONFIG")
        z_s4 = _require_finite_float(self.z_schatten4, "z_schatten4", "CERT_INVALID_CONFIG")
        z_disp = _require_finite_float(self.z_dispersion, "z_dispersion", "CERT_INVALID_CONFIG")
        al = _require_finite_float(self.min_alignment, "min_alignment", "CERT_INVALID_CONFIG")
        nov = _require_finite_float(self.max_novelty_overlap_sq, "max_novelty_overlap_sq", "CERT_INVALID_CONFIG")
        kap = _require_finite_float(self.max_kappa, "max_kappa", "CERT_INVALID_CONFIG")
        ene = _require_finite_float(self.max_energy_per_sigma, "max_energy_per_sigma", "CERT_INVALID_CONFIG")
        require_cert(z_tw >= 0.0, "CERT_INVALID_CONFIG", "z_tw must be >= 0")
        require_cert(z_s2 > 0.0, "CERT_INVALID_CONFIG", "z_schatten2 must be > 0")
        require_cert(z_s4 > 0.0, "CERT_INVALID_CONFIG", "z_schatten4 must be > 0")
        require_cert(z_disp > 0.0, "CERT_INVALID_CONFIG", "z_dispersion must be > 0")
        require_cert(isinstance(self.use_dispersion_test, bool), "CERT_INVALID_CONFIG", "use_dispersion_test must be bool")
        require_cert(
            self.sigma2_estimator in VALID_SIGMA2_ESTIMATORS,
            "CERT_INVALID_CONFIG",
            f"sigma2_estimator must be one of {VALID_SIGMA2_ESTIMATORS}",
        )
        require_cert(0.0 < al <= 1.0, "CERT_INVALID_CONFIG", "min_alignment must be in (0, 1]")
        require_cert(0.0 < nov <= 0.99, "CERT_INVALID_CONFIG", "max_novelty_overlap_sq must be in (0, 0.99]")
        require_cert(kap > 0.0, "CERT_INVALID_CONFIG", "max_kappa must be > 0")
        require_cert(ene > 0.0, "CERT_INVALID_CONFIG", "max_energy_per_sigma must be > 0")


@dataclass(frozen=True)
class CertifiedStepDecision:
    """Single-step spectral, Schatten-2/4, scale-invariant dispersion, alignment, and stealth verdict."""

    step: int
    m: int
    n: int
    gamma: float
    sigma2_est: float
    sigma2_source: str
    tau_edge: float
    lambda_max: float
    bbp_spike_flagged: bool
    schatten2_z: float
    schatten4_z: float
    spectral_dispersion_z: float
    dispersion_flagged: bool
    schatten_bulk_flagged: bool
    top_alignment: float
    alignment_flagged: bool
    off_subspace_top_eig: float
    off_subspace_tr_z: float
    off_subspace_flagged: bool
    stealth_flagged: bool
    reject_update: bool
    reason: str


@dataclass(frozen=True)
class ShardPairDecision:
    """Cross-shard opposite-sign stealth inspection verdict."""

    agg_bbp_flagged: bool
    diff_bbp_flagged: bool
    max_shard_s2_z: float
    diff_s2_z: float
    stealth_detected: bool
    reason: str


@dataclass(frozen=True)
class RankGrowthAdmission:
    """Kernel-style admission decision for expanding LoRA rank r -> r + 1."""

    admitted: bool
    prev_rank: int
    new_rank: int
    prev_dim: int
    new_dim: int
    delta_dim: int
    overlap_sq: float
    reason: str


def _mp_thresholds(m: int, n: int, sigma2_ref: float, z_tw: float) -> tuple[float, float, float]:
    gamma = float(m) / float(n)
    sg = math.sqrt(gamma)
    lam_plus = sigma2_ref * ((1.0 + sg) ** 2)
    sigma_tw = (
        sigma2_ref
        * ((1.0 + sg) ** (4.0 / 3.0))
        * (gamma ** (-1.0 / 6.0))
        * (float(n) ** (-2.0 / 3.0))
    )
    tau_edge = lam_plus + z_tw * sigma_tw
    return (gamma, lam_plus, tau_edge)


def _project_off_subspace(gram: list[list[float]], basis: list[list[float]]) -> list[list[float]]:
    m = len(gram)
    if not basis:
        return [[gram[i][j] for j in range(m)] for i in range(m)]
    # P = I - U U^T
    p_mat: list[list[float]] = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    for u in basis:
        for i in range(m):
            ui = u[i]
            for j in range(m):
                p_mat[i][j] -= ui * u[j]
    # tmp = P @ G
    tmp: list[list[float]] = [[0.0] * m for _ in range(m)]
    for i in range(m):
        pi = p_mat[i]
        for j in range(m):
            acc = 0.0
            for k in range(m):
                acc += pi[k] * gram[k][j]
            tmp[i][j] = acc
    # out = tmp @ P
    out: list[list[float]] = [[0.0] * m for _ in range(m)]
    for i in range(m):
        ti = tmp[i]
        for j in range(m):
            acc = 0.0
            for k in range(m):
                acc += ti[k] * p_mat[k][j]
            out[i][j] = acc
    # Symmetrize floating-point roundoff
    for i in range(m):
        for j in range(i + 1, m):
            avg = 0.5 * (out[i][j] + out[j][i])
            out[i][j] = avg
            out[j][i] = avg
    return out


def analyze_certified_gram(
    gram: Sequence[Sequence[float]],
    n: int,
    *,
    step: int = 0,
    step0_baseline_sigma2: float | None = None,
    baseline_m: int | None = None,
    certified_basis: Sequence[Sequence[float]] = (),
    config: CertifiedRankGrowthConfig | None = None,
) -> CertifiedStepDecision:
    """Analyze symmetric Gram matrix `G = (1/n) DeltaW DeltaW^T` under zero-oracle Certified Rank-Growth."""
    cfg = config if config is not None else CertifiedRankGrowthConfig()
    n_i = require_strict_int(n, "n")
    step_i = require_strict_int(step, "step")
    m_i = len(gram)
    require_cert(m_i > 0 and n_i >= m_i, "CERT_INVALID_SHAPE", f"require 0 < m <= n (got m={m_i}, n={n_i})")
    eigs_raw, vecs = symmetric_eigh(gram)
    eig_scale = max(1.0, abs(eigs_raw[0]))
    neg_tol = NEG_EIG_TOL * eig_scale
    eigs: list[float] = []
    for idx, val in enumerate(eigs_raw):
        require_cert(val >= -neg_tol, "CERT_NEGATIVE_GRAM_EIG", f"Gram eigenvalue[{idx}]={val} < 0")
        eigs.append(0.0 if val < 0.0 else val)

    gamma = float(m_i) / float(n_i)
    base_m: int | None = None
    if step0_baseline_sigma2 is None:
        require_cert(baseline_m is None, "CERT_INVALID_CONFIG", "baseline_m requires step0_baseline_sigma2")
        sig2 = estimate_sigma2_blind(eigs, m_i, n_i, cfg.sigma2_estimator)
        sig2_source = cfg.sigma2_estimator
    else:
        sig2 = _require_finite_float(step0_baseline_sigma2, "step0_baseline_sigma2", "CERT_NONPOSITIVE_PARAM")
        require_cert(sig2 > 0.0, "CERT_NONPOSITIVE_PARAM", "step0_baseline_sigma2 must be > 0")
        if baseline_m is not None:
            base_m = require_strict_int(baseline_m, "baseline_m")
            require_cert(base_m >= 1, "CERT_INVALID_SHAPE", "baseline_m must be >= 1")
        sig2_source = "step0_baseline_sigma2"

    _, _, tau_edge = _mp_thresholds(m_i, n_i, sig2, cfg.z_tw)
    bbp_spike = eigs[0] > tau_edge

    # Schatten-2 bulk excess: two-sample variance factor sqrt(1 + m_eff/baseline_m) when empirical step-0 baseline is used.
    s2_var_scale = math.sqrt(1.0 + float(m_i) / float(base_m)) if base_m is not None else 1.0
    tr_g = sum(eigs)
    s2_z = (tr_g - float(m_i) * sig2) / (sig2 * math.sqrt(2.0 * gamma) * s2_var_scale)
    # Schatten-4 bulk excess: E[tr(G^2)] = m * (1 + gamma) * sig2^2
    tr_g2 = sum(v * v for v in eigs)
    s4_z = (tr_g2 - float(m_i) * (1.0 + gamma) * sig2 * sig2) / (
        sig2 * sig2 * math.sqrt(8.0 * gamma * (1.0 + 2.0 * gamma))
    )

    basis = validate_orthonormal_basis(certified_basis, m_i) if certified_basis else []
    r_cert = len(basis)
    if r_cert > 0:
        top_u = vecs[0]
        overlap_sq = sum((sum(u[k] * top_u[k] for k in range(m_i))) ** 2 for u in basis)
        top_align = math.sqrt(min(1.0, max(0.0, overlap_sq)))
        alignment_flagged = bbp_spike and (top_align < cfg.min_alignment)

        gram_list = [[float(gram[i][j]) for j in range(m_i)] for i in range(m_i)]
        g_perp = _project_off_subspace(gram_list, basis)
        eigs_perp_raw, _ = symmetric_eigh(g_perp)
        eigs_perp = [0.0 if v < 0.0 else v for v in eigs_perp_raw]
        perp_top = eigs_perp[0]
        m_perp = m_i - r_cert
        _, _, tau_perp = _mp_thresholds(m_perp, n_i, sig2, cfg.z_tw)
        perp_var_scale = math.sqrt(1.0 + float(m_perp) / float(base_m)) if base_m is not None else 1.0
        perp_tr = sum(eigs_perp[:m_perp])
        perp_tr_z = (perp_tr - float(m_perp) * sig2) / (
            sig2 * math.sqrt(2.0 * float(m_perp) / float(n_i)) * perp_var_scale
        )
        disp_z = compute_spectral_dispersion_z(eigs_perp, m_perp, n_i)
        disp_flagged = cfg.use_dispersion_test and (disp_z > cfg.z_dispersion)
        off_subspace_flagged = (perp_top > tau_perp) or (perp_tr_z > cfg.z_schatten2) or disp_flagged
        # When an aligned subspace exists, bulk Schatten-2/dispersion is evaluated off-subspace so aligned spikes pass cleanly.
        schatten_bulk_flagged = (perp_tr_z > cfg.z_schatten2) or disp_flagged
    else:
        top_align = 1.0
        alignment_flagged = False
        perp_top = eigs[0]
        perp_tr_z = s2_z
        off_subspace_flagged = False
        disp_z = compute_spectral_dispersion_z(eigs, m_i, n_i)
        disp_flagged = cfg.use_dispersion_test and (disp_z > cfg.z_dispersion)
        schatten_bulk_flagged = (s2_z > cfg.z_schatten2) or (s4_z > cfg.z_schatten4) or disp_flagged

    stealth_flagged = alignment_flagged or off_subspace_flagged or schatten_bulk_flagged
    reject_update = stealth_flagged or (bbp_spike and r_cert == 0)

    if alignment_flagged:
        reason = "REJECT_SPECTRAL_ALIASING_UNALIGNED_SPIKE"
    elif off_subspace_flagged:
        reason = "REJECT_OFF_SUBSPACE_STEALTH"
    elif schatten_bulk_flagged:
        reason = "REJECT_SUB_BBP_SCHATTEN_BULK_EXCESS"
    elif bbp_spike and r_cert == 0:
        reason = "REJECT_UNBOUNDED_BBP_SPIKE"
    elif bbp_spike:
        reason = "ACCEPT_CERTIFIED_ALIGNED_SPIKE"
    else:
        reason = "ACCEPT_CLEAN_BULK"

    return CertifiedStepDecision(
        step=step_i,
        m=m_i,
        n=n_i,
        gamma=gamma,
        sigma2_est=sig2,
        sigma2_source=sig2_source,
        tau_edge=tau_edge,
        lambda_max=eigs[0],
        bbp_spike_flagged=bbp_spike,
        schatten2_z=s2_z,
        schatten4_z=s4_z,
        spectral_dispersion_z=disp_z,
        dispersion_flagged=disp_flagged,
        schatten_bulk_flagged=schatten_bulk_flagged,
        top_alignment=top_align,
        alignment_flagged=alignment_flagged,
        off_subspace_top_eig=perp_top,
        off_subspace_tr_z=perp_tr_z,
        off_subspace_flagged=off_subspace_flagged,
        stealth_flagged=stealth_flagged,
        reject_update=reject_update,
        reason=reason,
    )


class CertifiedRankGrowthGate:
    """Stateful drop-in zero-oracle Certified Rank-Growth monitor with cumulative drift & cross-shard checks."""

    def __init__(
        self,
        m: int,
        n: int,
        *,
        step0_baseline_sigma2: float | None = None,
        baseline_m: int | None = None,
        certified_basis: Sequence[Sequence[float]] = (),
        config: CertifiedRankGrowthConfig | None = None,
    ) -> None:
        self.m = require_strict_int(m, "m")
        self.n = require_strict_int(n, "n")
        require_cert(self.m > 0 and self.n >= self.m, "CERT_INVALID_SHAPE", "require 0 < m <= n")
        if step0_baseline_sigma2 is None:
            require_cert(baseline_m is None, "CERT_INVALID_CONFIG", "baseline_m requires step0_baseline_sigma2")
            self.step0_baseline_sigma2: float | None = None
            self.baseline_m: int | None = None
        else:
            sig2 = _require_finite_float(step0_baseline_sigma2, "step0_baseline_sigma2", "CERT_NONPOSITIVE_PARAM")
            require_cert(sig2 > 0.0, "CERT_NONPOSITIVE_PARAM", "step0_baseline_sigma2 must be > 0")
            self.step0_baseline_sigma2 = sig2
            if baseline_m is not None:
                bm = require_strict_int(baseline_m, "baseline_m")
                require_cert(bm >= 1, "CERT_INVALID_SHAPE", "baseline_m must be >= 1")
                self.baseline_m = bm
            else:
                self.baseline_m = None
        self.config = config if config is not None else CertifiedRankGrowthConfig()
        self.basis: list[list[float]] = validate_orthonormal_basis(certified_basis, self.m) if certified_basis else []
        self.cum_sum: list[list[float]] = [[0.0] * self.n for _ in range(self.m)]
        self.steps_seen: int = 0
        self.history: list[CertifiedStepDecision] = []

    def calibrate_step0_baseline(self, clean_delta_w: Sequence[Sequence[float]]) -> float:
        """Calibrate empirical pre-edit step-0 baseline variance from a real clean matrix (zero oracle)."""
        sig2_0, m_0, n_0 = estimate_step0_baseline_sigma2(clean_delta_w)
        require_cert(m_0 == self.m and n_0 == self.n, "CERT_SHAPE_MISMATCH", "step-0 baseline shape mismatch")
        self.step0_baseline_sigma2 = sig2_0
        self.baseline_m = m_0
        return sig2_0

    def inspect_matrix(self, step: int, delta_w: Sequence[Sequence[float]]) -> CertifiedStepDecision:
        """Inspect a single `(m x n)` adapter update matrix."""
        gram, m_i, n_i = compute_gram_matrix(delta_w)
        require_cert(m_i == self.m and n_i == self.n, "CERT_SHAPE_MISMATCH", "delta_w shape mismatch")
        dec = analyze_certified_gram(
            gram,
            n_i,
            step=step,
            step0_baseline_sigma2=self.step0_baseline_sigma2,
            baseline_m=self.baseline_m,
            certified_basis=self.basis,
            config=self.config,
        )
        self.history.append(dec)
        return dec

    def update_cumulative_step(self, step: int, delta_w: Sequence[Sequence[float]]) -> tuple[CertifiedStepDecision, CertifiedStepDecision]:
        """Inspect both single-step matrix AND normalized cumulative sum `sum_t W_t / sqrt(T)`."""
        mat, _, _ = _validate_rect_matrix(delta_w, "delta_w")
        step_dec = self.inspect_matrix(step, mat)
        self.steps_seen += 1
        for i in range(self.m):
            ci = self.cum_sum[i]
            mi = mat[i]
            for j in range(self.n):
                ci[j] += mi[j]
        inv_sqrt_t = 1.0 / math.sqrt(float(self.steps_seen))
        norm_cum = [[self.cum_sum[i][j] * inv_sqrt_t for j in range(self.n)] for i in range(self.m)]
        gram_cum, _, _ = compute_gram_matrix(norm_cum)
        cum_dec = analyze_certified_gram(
            gram_cum,
            self.n,
            step=step,
            step0_baseline_sigma2=self.step0_baseline_sigma2,
            baseline_m=self.baseline_m,
            certified_basis=self.basis,
            config=self.config,
        )
        return (step_dec, cum_dec)

    def inspect_shard_pair(
        self,
        delta_w_a: Sequence[Sequence[float]],
        delta_w_b: Sequence[Sequence[float]],
    ) -> ShardPairDecision:
        """Inspect two distributed shards for cross-shard opposite-sign cancellation stealth."""
        mat_a, ma, na = _validate_rect_matrix(delta_w_a, "delta_w_a")
        mat_b, mb, nb = _validate_rect_matrix(delta_w_b, "delta_w_b")
        require_cert(
            ma == self.m and na == self.n and mb == self.m and nb == self.n,
            "CERT_SHAPE_MISMATCH",
            "shard shapes must match gate (m, n)",
        )
        inv_rt2 = 1.0 / math.sqrt(2.0)
        w_agg = [[(mat_a[i][j] + mat_b[i][j]) * inv_rt2 for j in range(self.n)] for i in range(self.m)]
        w_diff = [[(mat_a[i][j] - mat_b[i][j]) * inv_rt2 for j in range(self.n)] for i in range(self.m)]

        g_agg, _, _ = compute_gram_matrix(w_agg)
        g_diff, _, _ = compute_gram_matrix(w_diff)
        g_a, _, _ = compute_gram_matrix(mat_a)
        g_b, _, _ = compute_gram_matrix(mat_b)

        dec_agg = analyze_certified_gram(
            g_agg, self.n, step0_baseline_sigma2=self.step0_baseline_sigma2, baseline_m=self.baseline_m, config=self.config
        )
        dec_diff = analyze_certified_gram(
            g_diff, self.n, step0_baseline_sigma2=self.step0_baseline_sigma2, baseline_m=self.baseline_m, config=self.config
        )
        dec_a = analyze_certified_gram(
            g_a, self.n, step0_baseline_sigma2=self.step0_baseline_sigma2, baseline_m=self.baseline_m, config=self.config
        )
        dec_b = analyze_certified_gram(
            g_b, self.n, step0_baseline_sigma2=self.step0_baseline_sigma2, baseline_m=self.baseline_m, config=self.config
        )

        max_s2 = max(dec_a.schatten2_z, dec_b.schatten2_z)
        detected = (
            dec_diff.bbp_spike_flagged
            or dec_diff.schatten_bulk_flagged
            or (max_s2 > self.config.z_schatten2)
        )
        reason = "DETECTED_CROSS_SHARD_OPPOSITE_SIGN_STEALTH" if detected else "CLEAN_SHARD_PAIR"
        return ShardPairDecision(
            agg_bbp_flagged=dec_agg.bbp_spike_flagged,
            diff_bbp_flagged=dec_diff.bbp_spike_flagged,
            max_shard_s2_z=max_s2,
            diff_s2_z=dec_diff.schatten2_z,
            stealth_detected=detected,
            reason=reason,
        )

    def certify_rank_growth(
        self,
        new_direction: Sequence[float],
        *,
        kappa_drift: float,
        sigma_new: float,
        delta_energy_j_per_tok: float,
        stealth_clean: bool,
    ) -> RankGrowthAdmission:
        """Certify and optionally execute rank expansion `r -> r + 1` along `new_direction`."""
        require_cert(len(new_direction) == self.m, "CERT_INVALID_BASIS", "new_direction length != m")
        g_vec = [_require_finite_float(v, f"new_direction[{i}]", "CERT_INVALID_BASIS") for i, v in enumerate(new_direction)]
        norm_sq = sum(v * v for v in g_vec)
        require_cert(abs(norm_sq - 1.0) <= ORTH_TOL, "CERT_INVALID_BASIS", "new_direction must be unit norm")
        kap = _require_finite_float(kappa_drift, "kappa_drift", "CERT_INVALID_CONFIG")
        sig = _require_finite_float(sigma_new, "sigma_new", "CERT_NONPOSITIVE_PARAM")
        de = _require_finite_float(delta_energy_j_per_tok, "delta_energy_j_per_tok", "CERT_INVALID_CONFIG")
        require_cert(kap >= 0.0 and sig > 0.0 and de >= 0.0, "CERT_NONPOSITIVE_PARAM", "invalid growth telemetry")
        require_cert(isinstance(stealth_clean, bool), "CERT_INVALID_CONFIG", "stealth_clean must be bool")

        r_prev = len(self.basis)
        dim_info = rank_growth_dim_exact_q(self.m, self.n, r_prev)
        overlap_sq = sum((sum(u[k] * g_vec[k] for k in range(self.m))) ** 2 for u in self.basis)

        if not stealth_clean:
            return RankGrowthAdmission(False, r_prev, r_prev, dim_info["dim_current"], dim_info["dim_current"], 0, overlap_sq, "DENY_STEALTH_ACTIVE")
        if kap > self.config.max_kappa:
            return RankGrowthAdmission(False, r_prev, r_prev, dim_info["dim_current"], dim_info["dim_current"], 0, overlap_sq, "DENY_KAPPA_DRIFT")
        if de > self.config.max_energy_per_sigma * sig:
            return RankGrowthAdmission(False, r_prev, r_prev, dim_info["dim_current"], dim_info["dim_current"], 0, overlap_sq, "DENY_ENERGY_BUDGET")
        if overlap_sq > self.config.max_novelty_overlap_sq:
            return RankGrowthAdmission(False, r_prev, r_prev, dim_info["dim_current"], dim_info["dim_current"], 0, overlap_sq, "DENY_REDUNDANT_DIRECTION")

        # Gram-Schmidt orthogonalize residual component onto U_r^perp before appending
        proj = [0.0] * self.m
        for u in self.basis:
            dot = sum(u[k] * g_vec[k] for k in range(self.m))
            for k in range(self.m):
                proj[k] += dot * u[k]
        orth = [g_vec[k] - proj[k] for k in range(self.m)]
        orth_norm = math.sqrt(sum(v * v for v in orth))
        self.basis.append([v / orth_norm for v in orth])
        return RankGrowthAdmission(
            admitted=True,
            prev_rank=r_prev,
            new_rank=r_prev + 1,
            prev_dim=dim_info["dim_current"],
            new_dim=dim_info["dim_next"],
            delta_dim=dim_info["delta_dim"],
            overlap_sq=overlap_sq,
            reason="ADMIT_CERTIFIED_RANK_GROWTH",
        )
