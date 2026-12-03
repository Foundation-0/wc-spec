"""Arm A: Exact spiky-row threshold analysis and bit-rate-adjusted SIH-LQ evaluation.

Honest adversarial verification of Tencent `hy4`'s Prompt A claims:
  1. Exact rational derivation of the NVFP4_g16 spiky-row crossover (checking
     `p_c = 36/37`, `kappa_c = 57.588`, group-0 deadzone boundary `64/71`,
     exact E4M3 ceil-waste constants, and the omitted group-max bias term).
  2. Support-Isolated Hybrid Lattice Quantizer (`SIH-LQ`): isolating top-k
     outlier coordinate(s) in `I_k` + orthogonal bulk rotation (`U_64` /
     `Had.16.3`) + scalar (`NVFP4_g16`, `INT4_g16`, `INT4_g64`) vs lattice
     (`E_8`, `BW_16^int`) quantization.
  3. Full bit-rate overhead accounting (outlier index mask + spike precision
     + pad lane) on BOTH synthetic heavy-tailed spike sweeps AND moment-matched
     `synthetic_proxy` (`256 x 1024`, zero file I/O) `L2_gate_proj` / bulk
     heavy-tail projections (`Y = W X`).
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any

import numpy as np

# Canonical Sloane Class-III Had.16.3 row negative-entry bitmasks (matches wc-opti R05).
HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

# Exact F4 (FP4 E2M1) magnitude codebook.
F4_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RATE_SLOPE_DB_PER_BIT: float = 20.0 * math.log10(2.0)


class SIHLQError(ValueError):
    """Typed fail-closed exception carrying a stable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_sihlq(cond: bool, code: str, message: str) -> None:
    """Fail-closed guard replacing bare `assert` statements."""
    if not cond:
        raise SIHLQError(code, message)


def require_strict_int(value: Any, name: str) -> int:
    """Reject booleans and non-integers under strict `type(x) is int`."""
    if type(value) is not int:
        raise SIHLQError(
            "STRICT_INT_BOOL_REJECTED",
            f"{name} must be strict int (got {type(value).__name__})",
        )
    return value


def require_finite_float(value: Any, name: str, code: str = "SIHLQ_NONFINITE") -> float:
    """Reject booleans, non-numbers, NaN, and Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SIHLQError(code, f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise SIHLQError(code, f"{name} must be finite (got {value!r})")
    return out


# ---------------------------------------------------------------------------
# Section 1: Exact-Q Rational Analysis of Spiky-Row Crossover & Bit-Rate Math
# ---------------------------------------------------------------------------


def analyze_spiky_threshold_exact_q(
    n_lanes: int = 64,
    group_size: int = 16,
    alpha_bulk: Fraction = Fraction(1, 90),
) -> dict[str, Any]:
    """Compute exact rational spike/kurtosis thresholds and E4M3 ceil-waste sums.

    Checks `hy4`'s Eq. (6) thresholds (`p_c = 36/37`, `kappa_c = 57.588`) against:
      - exact group-0 background deadzone boundary (`64/71` for 63 bg coords vs `48/53` for 60),
      - exact `U_64` Voronoi-cell saturation threshold (`36/37`),
      - exact first-order `Id` vs `U_64` crossover (`p_flip` from equating MSEs),
      - exact E4M3 consecutive-ratio sums (`sum(rho_k - 1)` and `sum(rho_k^2 - 1)`).
    """
    n_i = require_strict_int(n_lanes, "n_lanes")
    g_i = require_strict_int(group_size, "group_size")
    require_sihlq(g_i >= 2 and g_i < n_i, "SIHLQ_INVALID_DIM", "group_size must satisfy 2 <= group_size < n_lanes")
    require_sihlq(n_i >= 16 and (n_i % g_i) == 0, "SIHLQ_INVALID_DIM", "n_lanes must be >= 16 and divisible by group_size")
    require_sihlq(
        isinstance(alpha_bulk, Fraction) and Fraction(0) < alpha_bulk < Fraction(1),
        "SIHLQ_INVALID_ALPHA",
        "alpha_bulk must be a Fraction in (0, 1)",
    )

    bg_total = n_i - 1
    bg_grp0 = g_i - 1
    bg_other = n_i - g_i

    # Deadzone condition in group 0: 6 * sqrt(eps / (bg_total * p)) <= 1/4
    # <=> 36 * eps / (bg_total * p) <= 1/16 <=> eps / p <= bg_total / 576
    ratio_deadzone_exact = Fraction(bg_total, 576)
    p_deadzone_exact = Fraction(1) / (Fraction(1) + ratio_deadzone_exact)
    # hy4 used 60 instead of 63 -> eps/p <= 60/576 = 5/48 => p >= 48/53
    p_deadzone_hy4 = Fraction(48, 53)

    # U_64 Voronoi cell boundary around q=6: 6 * sqrt(eps / p) <= 1 <=> eps/p <= 1/36 => p >= 36/37
    p_voronoi_hy4 = Fraction(36, 37)
    eps_voronoi_hy4 = Fraction(1) - p_voronoi_hy4
    # Excess kurtosis for spike p + uniform bg eps over bg_total coords:
    # kappa(p) = n * (p^2 + eps^2 / bg_total) - 3
    kappa_voronoi = Fraction(n_i) * (p_voronoi_hy4 ** 2 + (eps_voronoi_hy4 ** 2) / Fraction(bg_total)) - Fraction(3)
    chi_voronoi = Fraction(n_i // g_i - 1) * (p_voronoi_hy4 ** 2)
    gini_voronoi = p_voronoi_hy4 - Fraction(1, n_i)

    # First-order MSE crossover equating D_Id(eps) = (bg_grp0/bg_total + (bg_other/bg_total)*alpha_bulk)*eps
    # against bulk U_64 MSE D_U64 = alpha_bulk:
    c_id_slope = Fraction(bg_grp0, bg_total) + Fraction(bg_other, bg_total) * alpha_bulk
    eps_flip_asymp = alpha_bulk / c_id_slope
    p_flip_asymp = Fraction(1) - eps_flip_asymp
    kappa_flip_asymp = Fraction(n_i) * (p_flip_asymp ** 2 + (eps_flip_asymp ** 2) / Fraction(bg_total)) - Fraction(3)

    # Exact E4M3 normal consecutive ratios rho_k = (9+k)/(8+k) for k=0..7
    e4m3_sum_delta = sum(Fraction(1, 8 + k) for k in range(8))
    e4m3_sum_delta_sq = sum(Fraction(9 + k, 8 + k) ** 2 - Fraction(1) for k in range(8))
    ln2 = math.log(2.0)

    return {
        "n_lanes": n_i,
        "group_size": g_i,
        "p_deadzone_exact_q": str(p_deadzone_exact),
        "p_deadzone_exact_f": float(p_deadzone_exact),
        "p_deadzone_hy4_q": str(p_deadzone_hy4),
        "p_deadzone_hy4_f": float(p_deadzone_hy4),
        "p_voronoi_hy4_q": str(p_voronoi_hy4),
        "p_voronoi_hy4_f": float(p_voronoi_hy4),
        "kappa_voronoi_q": str(kappa_voronoi),
        "kappa_voronoi_f": float(kappa_voronoi),
        "chi_voronoi_q": str(chi_voronoi),
        "chi_voronoi_f": float(chi_voronoi),
        "gini_voronoi_q": str(gini_voronoi),
        "gini_voronoi_f": float(gini_voronoi),
        "alpha_bulk_q": str(alpha_bulk),
        "c_id_slope_q": str(c_id_slope),
        "p_flip_asymp_q": str(p_flip_asymp),
        "p_flip_asymp_f": float(p_flip_asymp),
        "kappa_flip_asymp_f": float(kappa_flip_asymp),
        "e4m3_sum_rho_minus_1_q": str(e4m3_sum_delta),
        "e4m3_e_delta_exact": float(e4m3_sum_delta) / ln2,
        "e4m3_sum_rho_sq_minus_1_q": str(e4m3_sum_delta_sq),
        "e4m3_e_delta_sq_exact": float(e4m3_sum_delta_sq) / (2.0 * ln2),
        "mxfp8_e_delta_sq_exact": 3.0 / (2.0 * ln2),
        "mxfp8_waste_db": 10.0 * math.log10(3.0 / (2.0 * ln2)),
    }


def compute_sihlq_row_bpw(
    k_outliers: int,
    spike_bits: int,
    bulk_bpw: float = 4.5,
    block_size: int = 64,
    pad_bulk_to_block: bool = True,
) -> dict[str, float]:
    """Compute exact bits-per-weight for row-wise per-block SIH-LQ."""
    k_i = require_strict_int(k_outliers, "k_outliers")
    sp_i = require_strict_int(spike_bits, "spike_bits")
    b_i = require_strict_int(block_size, "block_size")
    bulk_f = require_finite_float(bulk_bpw, "bulk_bpw")
    require_sihlq(b_i >= 16 and (b_i & (b_i - 1)) == 0, "SIHLQ_INVALID_BLOCK", "block_size must be a power of 2 >= 16")
    require_sihlq(1 <= k_i < b_i, "SIHLQ_INVALID_K", f"k_outliers must be in [1, {b_i - 1}]")
    require_sihlq(sp_i in (8, 9, 12, 16, 32), "SIHLQ_INVALID_SPIKE_BITS", "spike_bits must be in {8, 9, 12, 16, 32}")
    require_sihlq(bulk_f > 0.0, "SIHLQ_INVALID_BPW", "bulk_bpw must be > 0")

    idx_bits_per_outlier = int(math.ceil(math.log2(b_i)))
    idx_bits_fixed = k_i * idx_bits_per_outlier
    idx_bits_comb = int(math.ceil(math.log2(math.comb(b_i, k_i))))
    bulk_lanes = b_i if pad_bulk_to_block else (b_i - k_i)
    total_bits_fixed = bulk_lanes * bulk_f + k_i * sp_i + idx_bits_fixed
    total_bits_comb = bulk_lanes * bulk_f + k_i * sp_i + idx_bits_comb
    bpw_fixed = total_bits_fixed / float(b_i)
    bpw_comb = total_bits_comb / float(b_i)
    return {
        "bpw_fixed_index": bpw_fixed,
        "bpw_comb_index": bpw_comb,
        "delta_bpw_vs_bulk": bpw_fixed - bulk_f,
        "rate_penalty_db": RATE_SLOPE_DB_PER_BIT * (bpw_fixed - bulk_f),
        "idx_bits_fixed": float(idx_bits_fixed),
        "idx_bits_comb": float(idx_bits_comb),
    }


def compute_sihlq_col_bpw(
    k_cols: int,
    n_rows: int,
    n_cols: int,
    spike_bits: int = 16,
    bulk_bpw: float = 4.5,
    block_size: int = 64,
) -> dict[str, float]:
    """Compute exact bits-per-weight for column-wise (shared-index) SIH-LQ."""
    k_i = require_strict_int(k_cols, "k_cols")
    m_i = require_strict_int(n_rows, "n_rows")
    n_i = require_strict_int(n_cols, "n_cols")
    sp_i = require_strict_int(spike_bits, "spike_bits")
    b_i = require_strict_int(block_size, "block_size")
    bulk_f = require_finite_float(bulk_bpw, "bulk_bpw")
    require_sihlq(m_i >= 1 and n_i >= b_i, "SIHLQ_INVALID_SHAPE", "n_rows >= 1 and n_cols >= block_size required")
    require_sihlq(1 <= k_i < n_i, "SIHLQ_INVALID_K", f"k_cols must be in [1, {n_i - 1}]")
    require_sihlq(sp_i in (8, 16, 32), "SIHLQ_INVALID_SPIKE_BITS", "spike_bits must be in {8, 16, 32}")
    require_sihlq(bulk_f > 0.0, "SIHLQ_INVALID_BPW", "bulk_bpw must be > 0")
    require_sihlq(b_i >= 16 and (b_i & (b_i - 1)) == 0, "SIHLQ_INVALID_BLOCK", "block_size must be a power of 2 >= 16")

    n_bulk = n_i - k_i
    n_pad = (b_i - (n_bulk % b_i)) % b_i
    idx_bits_per_weight = float(k_i * int(math.ceil(math.log2(n_i)))) / float(m_i * n_i)
    bpw = (float(k_i * sp_i) + float(n_bulk + n_pad) * bulk_f) / float(n_i) + idx_bits_per_weight
    return {
        "bpw": bpw,
        "n_pad_cols": float(n_pad),
        "idx_bits_per_weight": idx_bits_per_weight,
        "delta_bpw_vs_bulk": bpw - bulk_f,
        "rate_penalty_db": RATE_SLOPE_DB_PER_BIT * (bpw - bulk_f),
    }


def rate_adjusted_sqnr_db(raw_sqnr_db: float, bpw: float, ref_bpw: float = 4.5) -> float:
    """Adjust raw SQNR to matched `ref_bpw` via exact 6.0206 dB/bit rate-distortion slope."""
    raw_f = require_finite_float(raw_sqnr_db, "raw_sqnr_db")
    bpw_f = require_finite_float(bpw, "bpw")
    ref_f = require_finite_float(ref_bpw, "ref_bpw")
    require_sihlq(bpw_f > 0.0 and ref_f > 0.0, "SIHLQ_INVALID_BPW", "bpw and ref_bpw must be > 0")
    return raw_f - RATE_SLOPE_DB_PER_BIT * (bpw_f - ref_f)


# ---------------------------------------------------------------------------
# Section 2: Hardware-Faithful Scalar & Lattice Quantizers + Orthogonal Ops
# ---------------------------------------------------------------------------


def _build_e4m3_positive_table() -> np.ndarray:
    vals: list[float] = []
    for m in range(1, 8):
        vals.append(float(m) * (2.0 ** -9))
    for e in range(1, 16):
        for m in range(8):
            if e == 15 and m == 7:
                continue
            vals.append((2.0 ** (e - 7)) * (1.0 + float(m) / 8.0))
    return np.array(sorted(vals), dtype=np.float64)


E4M3_POS: np.ndarray = _build_e4m3_positive_table()


def e4m3_round(x: np.ndarray, mode: str = "nearest") -> np.ndarray:
    """Round positive array `x` onto the IEEE/NVIDIA FP8 E4M3FN normal+subnormal grid."""
    require_sihlq(mode in ("nearest", "ceil", "ideal"), "SIHLQ_INVALID_MODE", f"Unknown mode={mode!r}")
    if mode == "ideal":
        return np.array(x, dtype=np.float64, copy=True)
    idx = np.searchsorted(E4M3_POS, x, side="left")
    hi = np.clip(idx, 0, len(E4M3_POS) - 1)
    if mode == "ceil":
        return E4M3_POS[hi]
    lo = np.clip(idx - 1, 0, len(E4M3_POS) - 1)
    v_lo = E4M3_POS[lo]
    v_hi = E4M3_POS[hi]
    return np.where(np.abs(x - v_lo) <= np.abs(v_hi - x), v_lo, v_hi)


def quantize_f4_scalar(y: np.ndarray) -> np.ndarray:
    """Exact nearest-neighbor quantization onto F4 = {0, +/-0.5, +/-1, +/-1.5, +/-2, +/-3, +/-4, +/-6}."""
    ay = np.abs(y)
    q = np.zeros_like(ay)
    q = np.where(ay >= 0.25, 0.5, q)
    q = np.where(ay >= 0.75, 1.0, q)
    q = np.where(ay >= 1.25, 1.5, q)
    q = np.where(ay >= 1.75, 2.0, q)
    q = np.where(ay >= 2.50, 3.0, q)
    q = np.where(ay >= 3.50, 4.0, q)
    q = np.where(ay >= 5.00, 6.0, q)
    return np.where(y < 0.0, -q, q)


def quantize_nvfp4(x: np.ndarray, group_size: int = 16, scale_mode: str = "nearest") -> np.ndarray:
    """Two-level hardware-faithful NVFP4 (FP4 E2M1 + FP8 E4M3 micro-scale + FP32 row scale)."""
    g_i = require_strict_int(group_size, "group_size")
    require_sihlq(g_i in (8, 16, 64), "SIHLQ_INVALID_GROUP", f"Unsupported group_size={g_i}")
    require_sihlq(x.ndim == 2 and x.shape[1] % g_i == 0, "SIHLQ_INVALID_SHAPE", "x must be 2D with K % group_size == 0")
    m, k = x.shape
    row_amax = np.max(np.abs(x), axis=-1, keepdims=True)
    g_scale = np.maximum(row_amax / (6.0 * 448.0), 1e-12)
    xb = x.reshape(m, k // g_i, g_i)
    b_amax = np.max(np.abs(xb), axis=-1, keepdims=True)
    s_raw = np.clip(b_amax / (6.0 * g_scale[:, :, None]), 0.0, 448.0)
    s_fp8 = np.where(s_raw > 0.0, e4m3_round(s_raw, mode=scale_mode), 0.0)
    eff_s = np.maximum(s_fp8 * g_scale[:, :, None], 1e-12)
    return (quantize_f4_scalar(xb / eff_s) * eff_s).reshape(m, k)


def quantize_int4_g16(x: np.ndarray) -> np.ndarray:
    """Symmetric uniform INT4 [-7, 7] with FP8 E4M3 group-16 scale (4.50 bpw)."""
    require_sihlq(x.ndim == 2 and x.shape[1] % 16 == 0, "SIHLQ_INVALID_SHAPE", "x must be 2D with K % 16 == 0")
    m, k = x.shape
    row_amax = np.max(np.abs(x), axis=-1, keepdims=True)
    g_scale = np.maximum(row_amax / (7.0 * 448.0), 1e-12)
    xb = x.reshape(m, k // 16, 16)
    b_amax = np.max(np.abs(xb), axis=-1, keepdims=True)
    s_raw = np.clip(b_amax / (7.0 * g_scale[:, :, None]), 0.0, 448.0)
    s_fp8 = np.where(s_raw > 0.0, e4m3_round(s_raw, mode="nearest"), 0.0)
    eff_s = np.maximum(s_fp8 * g_scale[:, :, None], 1e-12)
    q = np.clip(np.round(xb / eff_s), -7.0, 7.0)
    return (q * eff_s).reshape(m, k)


def quantize_int4_g64(x: np.ndarray) -> np.ndarray:
    """Symmetric uniform INT4 [-7, 7] with per-64 FP16 scale (4.25 bpw)."""
    require_sihlq(x.ndim == 2 and x.shape[1] % 64 == 0, "SIHLQ_INVALID_SHAPE", "x must be 2D with K % 64 == 0")
    m, k = x.shape
    xb = x.reshape(m, k // 64, 64)
    scale = np.maximum(np.max(np.abs(xb), axis=-1, keepdims=True) / 7.0, 1e-12)
    scale = scale.astype(np.float16).astype(np.float64)
    scale = np.maximum(scale, 1e-12)
    q = np.clip(np.round(xb / scale), -7.0, 7.0)
    return (q * scale).reshape(m, k)


def quantize_fp8_shared_scale(x: np.ndarray, row_global_scale: np.ndarray) -> np.ndarray:
    """Honest 8-bit signed FP8 E4M3 quantization sharing a single per-row FP32 global scale."""
    require_sihlq(x.ndim == 2 and row_global_scale.shape == (x.shape[0], 1), "SIHLQ_INVALID_SHAPE", "scale shape mismatch")
    gs = np.maximum(row_global_scale, 1e-12)
    ax = np.clip(np.abs(x) / gs, 0.0, 448.0)
    q = np.where(ax > 0.0, e4m3_round(ax, mode="nearest"), 0.0)
    return np.where(x < 0.0, -q, q) * gs


def quantize_fp16(x: np.ndarray) -> np.ndarray:
    """IEEE FP16 roundtrip."""
    return x.astype(np.float16).astype(np.float64)


def _cvp_d_n(u: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane closest point in D_n (even integer coordinate sum)."""
    z = np.round(u)
    parity = (np.sum(z.astype(np.int64), axis=-1) & 1) != 0
    if not bool(np.any(parity)):
        return z
    err = u - z
    idx = np.argmax(np.abs(err), axis=-1)
    flat_z = z.reshape(-1, u.shape[-1])
    flat_err = err.reshape(-1, u.shape[-1])
    flat_par = parity.reshape(-1)
    flat_idx = idx.reshape(-1)
    bad = np.nonzero(flat_par)[0]
    sel_j = flat_idx[bad]
    step = np.where(flat_err[bad, sel_j] >= 0.0, 1.0, -1.0)
    flat_z[bad, sel_j] += step
    return flat_z.reshape(u.shape)


def cvp_e8(x: np.ndarray) -> np.ndarray:
    """Exact closest lattice point in E_8 = D_8 U (D_8 + 1/2) (det = 1)."""
    require_sihlq(x.shape[-1] == 8, "SIHLQ_INVALID_SHAPE", "E_8 CVP requires last dim == 8")
    c0 = _cvp_d_n(x)
    c1 = _cvp_d_n(x - 0.5) + 0.5
    d0 = np.sum((x - c0) ** 2, axis=-1, keepdims=True)
    d1 = np.sum((x - c1) ** 2, axis=-1, keepdims=True)
    return np.where(d0 <= d1, c0, c1)


def _build_rm14_codewords() -> np.ndarray:
    gens = (
        [1] * 16,
        [(j >> 0) & 1 for j in range(16)],
        [(j >> 1) & 1 for j in range(16)],
        [(j >> 2) & 1 for j in range(16)],
        [(j >> 3) & 1 for j in range(16)],
    )
    rows: list[list[int]] = []
    for mask in range(32):
        cw = [0] * 16
        for bit in range(5):
            if (mask >> bit) & 1:
                for j in range(16):
                    cw[j] ^= gens[bit][j]
        rows.append(cw)
    return np.array(rows, dtype=np.float64)


RM14_CODEWORDS: np.ndarray = _build_rm14_codewords()


def cvp_bw16_int(x: np.ndarray) -> np.ndarray:
    """Exact closest lattice point in BW_16^int = 2*D_16 + RM(1,4) (det = 2^12)."""
    require_sihlq(x.ndim == 2 and x.shape[1] == 16, "SIHLQ_INVALID_SHAPE", "BW_16 CVP requires shape (N, 16)")
    u = (x[:, None, :] - RM14_CODEWORDS[None, :, :]) * 0.5
    z = _cvp_d_n(u)
    cand = 2.0 * z + RM14_CODEWORDS[None, :, :]
    dist = np.sum((x[:, None, :] - cand) ** 2, axis=-1)
    best = np.argmin(dist, axis=-1)
    return cand[np.arange(x.shape[0]), best, :]


def quantize_e8_g16(x: np.ndarray) -> np.ndarray:
    """Clipped 4-bit E_8 lattice quantizer with FP8 E4M3 group-16 scale (4.50 bpw)."""
    require_sihlq(x.ndim == 2 and x.shape[1] % 16 == 0, "SIHLQ_INVALID_SHAPE", "x must be 2D with K % 16 == 0")
    m, k = x.shape
    row_amax = np.max(np.abs(x), axis=-1, keepdims=True)
    g_scale = np.maximum(row_amax / (7.0 * 448.0), 1e-12)
    xb16 = x.reshape(m, k // 16, 16)
    b_amax = np.max(np.abs(xb16), axis=-1, keepdims=True)
    s_raw = np.clip(b_amax / (7.0 * g_scale[:, :, None]), 0.0, 448.0)
    s_fp8 = np.where(s_raw > 0.0, e4m3_round(s_raw, mode="nearest"), 0.0)
    eff_s = np.maximum(s_fp8 * g_scale[:, :, None], 1e-12)
    y = np.clip(xb16 / eff_s, -7.0, 7.0)
    z8 = cvp_e8(y.reshape(-1, 8))
    return (z8.reshape(m, k // 16, 16) * eff_s).reshape(m, k)


def quantize_bw16_g16(x: np.ndarray) -> np.ndarray:
    """Clipped 4-bit BW_16^int lattice quantizer with FP8 E4M3 group-16 scale (nominal 4.50 bpw).

    Volume-matched radius `r_lat = 7 * 2^(12/16) ~ 11.7726` satisfies continuous
    hypercube lattice volume `(2*r_lat)^16 / det(BW_16^int) = 14^16 ~ 2^60.92 < 2^64`
    (4.00 bpw lattice index + 0.50 bpw E4M3 group-16 scale = 4.50 bpw).
    Codebook boundary note: unconstrained `cvp_bw16_int` on `[-r_lat, r_lat]^16` can
    project boundary coordinates out to `|z_i| = 13`, so strict 64-bit hardware packing
    requires a spherical/Voronoi-shell codebook index (or `|z_i| <= 12` boundary clamp),
    unlike `E_8` where `15^8/2 + 16^8/2 = 3.43e9 < 2^32` fits strictly in 32 bits per 8D
    vector; `SIH-Col + NVFP4` dominates without any lattice codebook indexing.
    """
    require_sihlq(x.ndim == 2 and x.shape[1] % 16 == 0, "SIHLQ_INVALID_SHAPE", "x must be 2D with K % 16 == 0")
    m, k = x.shape
    vol_root = 2.0 ** (12.0 / 16.0)
    r_lat = 7.0 * vol_root
    row_amax = np.max(np.abs(x), axis=-1, keepdims=True)
    g_scale = np.maximum(row_amax / (r_lat * 448.0), 1e-12)
    xb16 = x.reshape(m, k // 16, 16)
    b_amax = np.max(np.abs(xb16), axis=-1, keepdims=True)
    s_raw = np.clip(b_amax / (r_lat * g_scale[:, :, None]), 0.0, 448.0)
    s_fp8 = np.where(s_raw > 0.0, e4m3_round(s_raw, mode="nearest"), 0.0)
    eff_s = np.maximum(s_fp8 * g_scale[:, :, None], 1e-12)
    y = np.clip(xb16 / eff_s, -r_lat, r_lat)
    z16 = cvp_bw16_int(y.reshape(-1, 16))
    return (z16.reshape(m, k // 16, 16) * eff_s).reshape(m, k)


def check_bw16_f4_inclusion_bug(seed: int = 20261203, n_samples: int = 256) -> dict[str, Any]:
    """Verify whether `0.5 * BW_16^(12)` coordinates lie in `F4` and check `r_lat` boundary excursion."""
    n_i = require_strict_int(n_samples, "n_samples")
    require_sihlq(n_i >= 1, "SIHLQ_INVALID_N", "n_samples must be >= 1")
    rng = np.random.default_rng(seed)
    pts = np.clip(rng.normal(0.0, 4.5, size=(n_i, 16)), -12.0, 12.0)
    lat = cvp_bw16_int(pts)
    in_box = np.all(np.abs(lat) <= 12.0, axis=-1)
    half_coords = np.abs(lat[in_box]) * 0.5
    f4_set = set(F4_LEVELS)
    total_coords = int(half_coords.size)
    outside_f4 = int(sum(1 for val in half_coords.ravel() if float(val) not in f4_set))
    vecs_with_violation = int(
        sum(
            1
            for row in half_coords
            if any(float(val) not in f4_set for val in row)
        )
    )
    n_in_box = int(half_coords.shape[0])

    # Explicit boundary audit on [-r_lat, r_lat]^16 confirming unconstrained CVP can reach |z_i| = 13
    # Deterministic witness: [r_lat, 1, ..., 1] in [-r_lat, r_lat]^16 projects to [13, 1, ..., 1] in BW_16^int.
    r_lat = 7.0 * (2.0 ** (12.0 / 16.0))
    boundary_witness = np.array([[r_lat] + [1.0] * 15], dtype=np.float64)
    boundary_witness_lat = cvp_bw16_int(boundary_witness)
    max_abs_on_rlat_box = int(np.max(np.abs(boundary_witness_lat)))

    return {
        "n_in_box": n_in_box,
        "total_coords": total_coords,
        "coords_outside_f4": outside_f4,
        "coord_violation_rate": float(outside_f4) / float(max(total_coords, 1)),
        "vectors_violating_f4": vecs_with_violation,
        "vector_violation_rate": float(vecs_with_violation) / float(max(n_in_box, 1)),
        "hy4_f4_inclusion_claim_valid": (outside_f4 == 0 and n_in_box > 0),
        "r_lat_box_radius": round(r_lat, 6),
        "boundary_witness_max_abs_coord": max_abs_on_rlat_box,
        "e8_exact_32bit_count_fits": ((15 ** 8) // 2 + (16 ** 8) // 2) < (1 << 32),
    }


def build_walsh(n: int) -> np.ndarray:
    """Build normalized n x n Walsh-Hadamard orthogonal matrix."""
    n_i = require_strict_int(n, "n")
    require_sihlq(n_i > 0 and (n_i & (n_i - 1)) == 0, "SIHLQ_INVALID_DIM", f"n={n_i} must be power of 2")
    h = np.empty((n_i, n_i), dtype=np.float64)
    sc = 1.0 / math.sqrt(float(n_i))
    for r in range(n_i):
        for c in range(n_i):
            h[r, c] = -sc if ((r & c).bit_count() & 1) else sc
    return h


def build_had163() -> np.ndarray:
    """Build canonical Sloane Class-III Had.16.3 orthogonal matrix."""
    h = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            h[r, c] = -0.25 if ((mask >> c) & 1) else 0.25
    return h


def build_rotation_bank() -> dict[str, np.ndarray]:
    """Build orthogonal block rotations matching wc-opti Round 05."""
    h4 = build_walsh(4)
    had163 = build_had163()
    u64 = np.kron(h4, had163)
    h16_blk = np.kron(np.eye(4, dtype=np.float64), had163)
    return {"h4": h4, "had163": had163, "u64": u64, "h16_blk": h16_blk}


def _rot_blocks(w: np.ndarray, q: np.ndarray) -> np.ndarray:
    m, k = w.shape
    b = q.shape[0]
    return (w.reshape(-1, b) @ q.T).reshape(m, k)


def _unrot_blocks(w: np.ndarray, q: np.ndarray, wrong_inv: bool = False) -> np.ndarray:
    m, k = w.shape
    b = q.shape[0]
    inv_q = q.T if wrong_inv else q
    return (w.reshape(-1, b) @ inv_q).reshape(m, k)


def _geomean_norm(v: np.ndarray) -> np.ndarray:
    clamped = np.maximum(v, 1e-30)
    return clamped / math.exp(float(np.mean(np.log(clamped))))


# ---------------------------------------------------------------------------
# Section 3: Synthetic Spiky-Row Sweep & Moment-Matched Synthetic Proxy Benchmark
# ---------------------------------------------------------------------------


def run_synthetic_spiky_sweep(seed: int = 20261203, n_rows: int = 256) -> dict[str, Any]:
    """Run synthetic 64-lane spiky-row sweep across uniform, Gaussian, and Laplace backgrounds."""
    n_i = require_strict_int(n_rows, "n_rows")
    require_sihlq(n_i >= 16, "SIHLQ_INVALID_N", "n_rows must be >= 16")
    ops = build_rotation_bank()
    u64 = ops["u64"]
    h16_blk = ops["h16_blk"]
    rng = np.random.default_rng(seed)

    p_grid = [0.0, 0.2, 0.5, 0.7, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 36.0 / 37.0, 0.98, 0.985, 0.99, 0.995]
    regimes: dict[str, Any] = {}

    for bg_name in ("uniform_const", "gaussian", "laplace"):
        rows_out: list[dict[str, float]] = []
        for p in p_grid:
            eps = 1.0 - p
            if p == 0.0:
                if bg_name == "uniform_const":
                    w = rng.choice(np.array([-1.0, 1.0]), size=(n_i, 64)) * math.sqrt(1.0 / 64.0)
                elif bg_name == "gaussian":
                    raw = rng.standard_normal((n_i, 64))
                    w = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
                else:
                    raw = rng.laplace(0.0, 1.0, size=(n_i, 64))
                    w = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
                bg = w[:, 1:].copy()
            else:
                if bg_name == "uniform_const":
                    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_i, 63))
                    bg = signs * math.sqrt(eps / 63.0)
                elif bg_name == "gaussian":
                    raw = rng.standard_normal((n_i, 63))
                    bg = raw / np.linalg.norm(raw, axis=-1, keepdims=True) * math.sqrt(eps)
                else:
                    raw = rng.laplace(0.0, 1.0, size=(n_i, 63))
                    bg = raw / np.linalg.norm(raw, axis=-1, keepdims=True) * math.sqrt(eps)
                w = np.empty((n_i, 64), dtype=np.float64)
                w[:, 0] = math.sqrt(p)
                w[:, 1:] = bg
            sig_pow = float(np.sum(w ** 2))
            kappa = float(np.mean(64.0 * np.sum(w ** 4, axis=-1) / (np.sum(w ** 2, axis=-1) ** 2) - 3.0))

            w_id = quantize_nvfp4(w, 16, "nearest")
            w_h16 = _unrot_blocks(quantize_nvfp4(_rot_blocks(w, h16_blk), 16, "nearest"), h16_blk)
            w_u64 = _unrot_blocks(quantize_nvfp4(_rot_blocks(w, u64), 16, "nearest"), u64)

            # SIH-Row(k=1): lane 0 isolated (honest shared-scale FP8 vs FP16), 63 bg + 1 pad in U_64 + NVFP4 / BW16
            w_bulk = np.zeros((n_i, 64), dtype=np.float64)
            w_bulk[:, 1:] = bg
            bulk_nv = _unrot_blocks(quantize_nvfp4(_rot_blocks(w_bulk, u64), 16, "nearest"), u64)
            bulk_bw = _unrot_blocks(quantize_bw16_g16(_rot_blocks(w_bulk, u64)), u64)

            # Honest shared-scale FP8 on spike (single tensor scale across all spikes + jittered row scale)
            # Simulate realistic multi-block row where global scale is set by 1.07x spike amax (typical E4M3 misalignment).
            row_gs = np.full((n_i, 1), 1.07 / 448.0, dtype=np.float64)
            sp_fp8 = quantize_fp8_shared_scale(w[:, :1], row_gs)[:, 0]
            sp_fp16 = quantize_fp16(w[:, 0])

            w_sih_fp8_nv = bulk_nv.copy()
            w_sih_fp8_nv[:, 0] = sp_fp8
            w_sih_fp16_nv = bulk_nv.copy()
            w_sih_fp16_nv[:, 0] = sp_fp16
            w_sih_fp16_bw = bulk_bw.copy()
            w_sih_fp16_bw[:, 0] = sp_fp16

            def _sqnr(wh: np.ndarray) -> float:
                err = float(np.sum((w - wh) ** 2))
                return 10.0 * math.log10(sig_pow / max(err, 1e-30))

            sq_id = _sqnr(w_id)
            sq_h16 = _sqnr(w_h16)
            sq_u64 = _sqnr(w_u64)
            sq_sih_fp8 = _sqnr(w_sih_fp8_nv)
            sq_sih_fp16 = _sqnr(w_sih_fp16_nv)
            sq_sih_bw = _sqnr(w_sih_fp16_bw)

            bpw_fp8 = compute_sihlq_row_bpw(1, 8, 4.5)["bpw_fixed_index"]
            bpw_fp16 = compute_sihlq_row_bpw(1, 16, 4.5)["bpw_fixed_index"]

            rows_out.append({
                "p": round(p, 6),
                "kappa": round(kappa, 4),
                "sqnr_id_db": round(sq_id, 4),
                "sqnr_h16_db": round(sq_h16, 4),
                "sqnr_u64_db": round(sq_u64, 4),
                "delta_id_minus_u64_db": round(sq_id - sq_u64, 4),
                "delta_id_minus_h16_db": round(sq_id - sq_h16, 4),
                "sih_row_fp8_raw_db": round(sq_sih_fp8, 4),
                "sih_row_fp8_net_db": round(rate_adjusted_sqnr_db(sq_sih_fp8, bpw_fp8, 4.5), 4),
                "sih_row_fp16_nvfp4_raw_db": round(sq_sih_fp16, 4),
                "sih_row_fp16_nvfp4_net_db": round(rate_adjusted_sqnr_db(sq_sih_fp16, bpw_fp16, 4.5), 4),
                "sih_row_fp16_bw16_raw_db": round(sq_sih_bw, 4),
                "sih_row_fp16_bw16_net_db": round(rate_adjusted_sqnr_db(sq_sih_bw, bpw_fp16, 4.5), 4),
            })

        # Find highest p where Id - U64 crosses from <= 0 to > 0 (monotone tail flip)
        last_neg_p = None
        first_tail_pos_p = None
        for r in rows_out:
            if r["delta_id_minus_u64_db"] <= 0.0:
                last_neg_p = r["p"]
                first_tail_pos_p = None
            elif first_tail_pos_p is None:
                first_tail_pos_p = r["p"]
        regimes[bg_name] = {
            "last_nonpos_p": last_neg_p,
            "first_monotone_pos_p": first_tail_pos_p,
            "at_p_36_37": next(r for r in rows_out if abs(r["p"] - 36.0 / 37.0) < 1e-4),
            "at_p_0995": rows_out[-1],
            "sweep": rows_out,
        }
    return regimes


VALID_PROXY_REGIMES: tuple[str, ...] = (
    "l2_gate_proj_synthetic_proxy",
    "bulk_heavy_tail_synthetic_proxy",
)


def _build_synthetic_proxy_projection(
    regime: str,
    seed: int = 20261203,
    n_rows: int = 256,
    n_cols: int = 1024,
    t_cal: int = 384,
    t_eval: int = 384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic moment-matched `synthetic_proxy` matrix (zero file I/O)."""
    require_sihlq(regime in VALID_PROXY_REGIMES, "SIHLQ_INVALID_REGIME", f"Unknown regime={regime!r}")
    rng = np.random.default_rng(seed)
    if regime == "l2_gate_proj_synthetic_proxy":
        # Moment-matched synthetic_proxy (zero file I/O) targeting published Round 05
        # Qwen3-14B L2_gate_proj summary moments:
        #   sigma_cv ~ 24.31, w_rms_cv ~ 0.180, kappa_sigma ~ 8.19e6, corr(log sig, log w^2) ~ +0.917.
        # Note: real Qwen3-14B L2_gate_proj has K=5120 (vs synthetic proxy K=1024).
        log_sig = rng.normal(0.0, 0.90, size=n_cols)
        sig = np.exp(log_sig)
        sig[17] = 3.01 * float(np.sum(sig))
        sig[n_cols - 25] = sig[17] / 7.12e6
        ls = np.log(sig)
        ls_n = (ls - np.mean(ls)) / np.std(ls)
        rho = 0.945
        lw = rho * ls_n + math.sqrt(1.0 - rho ** 2) * rng.standard_normal(n_cols)
        w_rms_target = np.exp(0.160 * lw)
        w = rng.standard_normal((n_rows, n_cols)) * w_rms_target[None, :]
    else:
        # Moment-matched synthetic_proxy (zero file I/O) mimicking heavy-tailed bulk LLM projection:
        # sigma_cv ~ 7, moderate outlier channels, Student-t(5) heavy-tailed weights.
        log_sig = rng.normal(0.0, 1.45, size=n_cols)
        sig = np.exp(log_sig)
        for idx in (3, 67, 131, 259, 387, 515, 643, 771):
            if idx < n_cols:
                sig[idx] *= 45.0
        ls = np.log(sig)
        ls_n = (ls - np.mean(ls)) / np.std(ls)
        lw = 0.5 * ls_n + math.sqrt(0.75) * rng.standard_normal(n_cols)
        w_rms_target = np.exp(0.12 * lw)
        w = (rng.standard_t(df=5.0, size=(n_rows, n_cols)) / math.sqrt(5.0 / 3.0)) * w_rms_target[None, :]
    x_cal = rng.standard_normal((t_cal, n_cols)) * np.sqrt(sig)[None, :]
    x_eval = rng.standard_normal((t_eval, n_cols)) * np.sqrt(sig)[None, :]
    return w, x_cal, x_eval


def evaluate_calibrated_projection(
    regime: str,
    seed: int = 20261203,
    n_rows: int = 256,
    n_cols: int = 1024,
) -> dict[str, Any]:
    """Evaluate Id, U_64, Had.16.3, D*+Id/U_64, and D*+SIH-LQ on a `synthetic_proxy` (zero file I/O)."""
    m_i = require_strict_int(n_rows, "n_rows")
    k_i = require_strict_int(n_cols, "n_cols")
    require_sihlq(m_i >= 16 and k_i >= 64 and (k_i % 64) == 0, "SIHLQ_INVALID_SHAPE", "require m >= 16, k >= 64, k % 64 == 0")
    ops = build_rotation_bank()
    u64 = ops["u64"]
    h16_blk = ops["h16_blk"]
    w, x_cal, x_eval = _build_synthetic_proxy_projection(regime, seed=seed, n_rows=m_i, n_cols=k_i)

    # Use 1e-8 numerical floor so deep tail channels (~1e-7 of max) preserve true kappa_sigma without distortion.
    x_sq = np.mean(x_cal ** 2, axis=0)
    sigma = x_sq + 1e-8 * float(np.mean(x_sq))
    w_sq = np.mean(w ** 2, axis=0)
    w_rms = np.sqrt(w_sq + 1e-8 * float(np.mean(w_sq)))

    stats = {
        "provenance": "synthetic_proxy",
        "file_io_performed": False,
        "shape": [m_i, k_i],
        "sigma_cv": round(float(np.std(sigma) / np.mean(sigma)), 4),
        "w_rms_cv": round(float(np.std(w_rms) / np.mean(w_rms)), 4),
        "kappa_sigma": round(float(np.max(sigma) / np.min(sigma)), 2),
        "corr_log_sigma_log_wsq": round(float(np.corrcoef(np.log(sigma), np.log(w_sq + 1e-8 * float(np.mean(w_sq))))[0, 1]), 4),
    }
    if regime == "l2_gate_proj_synthetic_proxy":
        stats["target_reference"] = {
            "description": "Published Round 05 Qwen3-14B L2_gate_proj summary moments (zero file I/O)",
            "target_sigma_cv": 24.3055,
            "target_w_rms_cv": 0.1798,
            "target_kappa_sigma": 8189204.94,
            "target_corr_log_sigma_log_wsq": 0.9169,
            "real_model_k_cols": 5120,
            "real_model_sih_col_k1_spike_overhead_bpw": round(16.0 / 5120.0, 6),
            "proxy_sih_col_k1_spike_overhead_bpw": round(16.0 / float(k_i), 6),
        }

    d_s14 = _geomean_norm(sigma ** 0.25)
    d_star = _geomean_norm((sigma ** 0.25) * (w_rms ** -0.5))
    y_eval = x_eval @ w.T
    y_pow = float(np.sum(y_eval ** 2))
    ref_bpw = 4.50

    results: dict[str, dict[str, float]] = {}

    def _record(name: str, w_eff: np.ndarray, bpw: float) -> None:
        err = float(np.sum((x_eval @ (w_eff - w).T) ** 2))
        rel_mse = err / max(y_pow, 1e-30)
        raw_sqnr = 10.0 * math.log10(y_pow / max(err, 1e-30))
        net_sqnr = rate_adjusted_sqnr_db(raw_sqnr, bpw, ref_bpw)
        net_rel_mse = rel_mse * (4.0 ** (bpw - ref_bpw))
        results[name] = {
            "bpw": round(bpw, 6),
            "raw_sqnr_db": round(raw_sqnr, 4),
            "net_sqnr_db": round(net_sqnr, 4),
            "raw_rel_mse": float(f"{rel_mse:.6e}"),
            "net_rel_mse": float(f"{net_rel_mse:.6e}"),
        }

    # Baselines (NVFP4_g16 = 4.50 bpw, INT4_g16 = 4.50 bpw, INT4_g64 = 4.25 bpw, NVFP4_g8 = 5.00 bpw)
    _record("id_nvfp4_g16", quantize_nvfp4(w, 16), 4.50)
    _record("u64_nvfp4_g16", _unrot_blocks(quantize_nvfp4(_rot_blocks(w, u64), 16), u64), 4.50)
    _record("s14_id_nvfp4_g16", quantize_nvfp4(w * d_s14, 16) / d_s14, 4.50)
    _record("d_star_id_nvfp4_g16", quantize_nvfp4(w * d_star, 16) / d_star, 4.50)
    _record("d_star_had163_nvfp4_g16", _unrot_blocks(quantize_nvfp4(_rot_blocks(w * d_star, h16_blk), 16), h16_blk) / d_star, 4.50)
    _record("d_star_u64_nvfp4_g16", _unrot_blocks(quantize_nvfp4(_rot_blocks(w * d_star, u64), 16), u64) / d_star, 4.50)
    _record("d_star_u64_int4_g16", _unrot_blocks(quantize_int4_g16(_rot_blocks(w * d_star, u64)), u64) / d_star, 4.50)
    _record("d_star_u64_int4_g64", _unrot_blocks(quantize_int4_g64(_rot_blocks(w * d_star, u64)), u64) / d_star, 4.25)
    _record("d_star_u64_nvfp4_g8_ref", _unrot_blocks(quantize_nvfp4(_rot_blocks(w * d_star, u64), 8), u64) / d_star, 5.00)
    _record("d_star_u64_e8_g16", _unrot_blocks(quantize_e8_g16(_rot_blocks(w * d_star, u64)), u64) / d_star, 4.50)
    _record("d_star_u64_bw16_g16", _unrot_blocks(quantize_bw16_g16(_rot_blocks(w * d_star, u64)), u64) / d_star, 4.50)
    # R5 negative control: wrong inverse U_64^T instead of U_64
    _record("r5_d_star_u64_wrong_inv", _unrot_blocks(quantize_nvfp4(_rot_blocks(w * d_star, u64), 16), u64, wrong_inv=True) / d_star, 4.50)

    ws = w * d_star
    # Shared per-row FP32 global scale for honest 8-bit FP8 spike quantization
    ws_row_gs = np.maximum(np.max(np.abs(ws), axis=-1, keepdims=True) / 448.0, 1e-12)

    # Row-wise per-64-block SIH-LQ (literal hy4 T1 = diag(1, U_64), k=1 and k=2)
    for k_row in (1, 2):
        for sp_fmt, sp_bits in (("fp8", 8), ("fp16", 16)):
            for bq_name, bq_fn, bulk_bpw in (
                ("nvfp4_g16", lambda a: quantize_nvfp4(a, 16), 4.50),
                ("int4_g64", quantize_int4_g64, 4.25),
                ("e8_g16", quantize_e8_g16, 4.50),
                ("bw16_g16", quantize_bw16_g16, 4.50),
            ):
                if k_row == 2 and (sp_fmt == "fp8" or bq_name in ("int4_g64", "e8_g16")):
                    continue
                w_out = np.zeros_like(ws)
                rows_idx = np.arange(m_i)[:, None]
                for blk in range(k_i // 64):
                    sub = ws[:, blk * 64 : (blk + 1) * 64]
                    top_idx = np.argpartition(np.abs(sub), -k_row, axis=-1)[:, -k_row:]
                    sp_vals = sub[rows_idx, top_idx]
                    if sp_fmt == "fp8":
                        sp_q = quantize_fp8_shared_scale(sp_vals, ws_row_gs)
                    else:
                        sp_q = quantize_fp16(sp_vals)
                    bulk = sub.copy()
                    bulk[rows_idx, top_idx] = 0.0
                    bulk_hat = _unrot_blocks(bq_fn(_rot_blocks(bulk, u64)), u64)
                    bulk_hat[rows_idx, top_idx] = sp_q
                    w_out[:, blk * 64 : (blk + 1) * 64] = bulk_hat
                bpw_info = compute_sihlq_row_bpw(k_row, sp_bits, bulk_bpw)
                _record(f"d_star_sih_row_k{k_row}_{sp_fmt}_{bq_name}", w_out / d_star, bpw_info["bpw_fixed_index"])

    # Column-wise (shared-index) SIH-LQ: calibration-selected top-k_col channels (zero eval leakage!)
    imp = sigma * (w_rms ** 2)
    for k_col in (1, 4, 8):
        top_cols = np.argsort(imp)[-k_col:]
        mask = np.ones(k_i, dtype=bool)
        mask[top_cols] = False
        bulk_cols = np.nonzero(mask)[0]
        n_bulk = int(len(bulk_cols))
        n_pad = (64 - (n_bulk % 64)) % 64
        for bq_name, bq_fn, bulk_bpw in (
            ("nvfp4_g16", lambda a: quantize_nvfp4(a, 16), 4.50),
            ("int4_g64", quantize_int4_g64, 4.25),
            ("e8_g16", quantize_e8_g16, 4.50),
            ("bw16_g16", quantize_bw16_g16, 4.50),
        ):
            if k_col == 8 and bq_name in ("int4_g64", "e8_g16"):
                continue
            w_bulk = np.zeros((m_i, n_bulk + n_pad), dtype=np.float64)
            w_bulk[:, :n_bulk] = ws[:, bulk_cols]
            w_bulk_hat = _unrot_blocks(bq_fn(_rot_blocks(w_bulk, u64)), u64)[:, :n_bulk]
            w_out = np.empty_like(ws)
            w_out[:, bulk_cols] = w_bulk_hat
            w_out[:, top_cols] = quantize_fp16(ws[:, top_cols])
            bpw_info = compute_sihlq_col_bpw(k_col, m_i, k_i, 16, bulk_bpw)
            _record(f"d_star_sih_col_k{k_col}_fp16_{bq_name}", w_out / d_star, bpw_info["bpw"])

    return {
        "regime": regime,
        "provenance": "synthetic_proxy",
        "file_io_performed": False,
        "stats": stats,
        "operators": results,
    }


def run_arm_a_study(seed: int = 20261203) -> dict[str, Any]:
    """Run complete Arm A adversarial verification suite."""
    return {
        "exact_q_thresholds": analyze_spiky_threshold_exact_q(),
        "bw16_f4_inclusion_check": check_bw16_f4_inclusion_bug(seed=seed),
        "synthetic_spiky_sweep": run_synthetic_spiky_sweep(seed=seed, n_rows=256),
        "l2_gate_proj_synthetic_proxy": evaluate_calibrated_projection("l2_gate_proj_synthetic_proxy", seed=seed),
        "bulk_heavy_tail_synthetic_proxy": evaluate_calibrated_projection("bulk_heavy_tail_synthetic_proxy", seed=seed + 1),
    }
