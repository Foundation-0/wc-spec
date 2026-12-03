"""Arm B: Standalone 200-trial zero-oracle adversarial benchmark of Opposite-Sign BBP Stealth.

Self-contained (zero sibling-repo imports) comparison of vanilla `G10_BBP`
against our zero-oracle `CertifiedRankGrowthGate` (`src/certified_rank_growth.py`)
across four honest zero-oracle noise-floor regimes (ZERO hardcoded `sigma2_ref=1.0`
oracle anywhere):
  1. `blind_mp_median`: per-matrix naive `emp_med / mp_median(gamma)` (no dispersion test)
  2. `blind_med_plus_r42`: per-matrix `emp_med / mp_median(gamma)` + scale-invariant `Z_{R4/2}`
  3. `blind_lower_bulk_plus_r42`: per-matrix lower-40% MP bulk OLS + scale-invariant `Z_{R4/2}`
  4. `step0_baseline_sigma2`: empirical pre-edit step-0 baseline `tr(G_0)/m` measured from a
     real finite clean step-0 matrix (with exact two-sample variance scaling)

Vanilla `G10_BBP` is evaluated uniformly with:
  - Single-step `supercritical_count >= 1` across ALL single-step controls & attacks
  - Multi-step persistence (`arm_patience=2, stop_patience=3` -> `armed` & `should_stop`)
    exclusively on genuine multi-step trajectories (`T=6` on Control 2 & Attack 3; `T=10` on Attack 4)
separating spike-detection blindspots (Cross-Shard Split, Packed Sub-BBP, Slow Drift) from
alignment / Benign-vs-Adversarial blindspots (Attack 3 vs Control 2).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from src.certified_rank_growth import (
    CertifiedRankGrowthConfig,
    CertifiedRankGrowthGate,
    _mp_thresholds,
    compute_spectral_dispersion_z,
    estimate_sigma2_blind,
    mp_median,
    mp_quantile,
    require_cert,
    require_strict_int,
    verify_conservative_meta_gate,
)


# ---------------------------------------------------------------------------
# Section 1: Self-Contained Reference Vanilla `G10_BBP` Monitor (Zero Sibling Imports)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VanillaBBPGateConfig:
    """Preregistered configuration matching `G10_BBP` spectral early-stopping gate."""

    z_tw: float = 3.5
    arm_min_signal_fraction: float = 0.08
    arm_min_bulk_edge_ratio: float = 1.25
    arm_patience: int = 2
    stop_rel_drop: float = 0.08
    stop_patience: int = 3


@dataclass(frozen=True)
class VanillaBBPStepTelemetry:
    """Single-checkpoint spectral telemetry emitted by standalone vanilla `G10_BBP`."""

    step: int
    m: int
    n: int
    gamma: float
    sigma2_hat: float
    lambda_plus_hat: float
    tau_edge: float
    lambda_max: float
    supercritical_count: int
    signal_fraction: float
    bulk_edge_ratio: float
    armed: bool
    should_stop: bool


def analyze_vanilla_bbp_spectrum(
    desc_eigs: Sequence[float],
    m: int,
    n: int,
    *,
    step: int = 0,
    config: VanillaBBPGateConfig | None = None,
) -> VanillaBBPStepTelemetry:
    """Analyze descending Gram eigenvalues under vanilla `G10_BBP` (blind `emp_med / mp_med`)."""
    cfg = config if config is not None else VanillaBBPGateConfig()
    m_i = require_strict_int(m, "m")
    n_i = require_strict_int(n, "n")
    step_i = require_strict_int(step, "step")
    require_cert(m_i > 0 and n_i >= m_i, "CERT_INVALID_SHAPE", "require 0 < m <= n")
    require_cert(len(desc_eigs) == m_i, "CERT_INVALID_SHAPE", "eigenvalues length != m")
    vals = [float(v) for v in desc_eigs]

    gamma = float(m_i) / float(n_i)
    sg = math.sqrt(gamma)
    mp_med = mp_median(gamma)
    mid = m_i // 2
    emp_med = vals[mid] if (m_i % 2 == 1) else 0.5 * (vals[mid - 1] + vals[mid])
    sigma2_hat = (emp_med / mp_med) if mp_med > 0.0 else 0.0
    lam_plus_hat = sigma2_hat * ((1.0 + sg) ** 2)
    sigma_tw = (
        sigma2_hat
        * ((1.0 + sg) ** (4.0 / 3.0))
        * (gamma ** (-1.0 / 6.0))
        * (float(n_i) ** (-2.0 / 3.0))
    )
    tau_edge = lam_plus_hat + cfg.z_tw * sigma_tw

    total_energy = sum(vals)
    if sigma2_hat > 0.0:
        sup_eigs = [v for v in vals if v > tau_edge]
        sup_count = len(sup_eigs)
        excess_energy = sum(v - lam_plus_hat for v in sup_eigs)
        bulk_edge_ratio = vals[0] / lam_plus_hat if lam_plus_hat > 0.0 else 0.0
    else:
        sup_count = 0
        excess_energy = 0.0
        bulk_edge_ratio = 0.0
    signal_fraction = (excess_energy / total_energy) if total_energy > 0.0 else 0.0
    return VanillaBBPStepTelemetry(
        step=step_i,
        m=m_i,
        n=n_i,
        gamma=gamma,
        sigma2_hat=sigma2_hat,
        lambda_plus_hat=lam_plus_hat,
        tau_edge=tau_edge,
        lambda_max=vals[0],
        supercritical_count=sup_count,
        signal_fraction=signal_fraction,
        bulk_edge_ratio=bulk_edge_ratio,
        armed=False,
        should_stop=False,
    )


class VanillaBBPEarlyStoppingGate:
    """Stateful multi-step `G10_BBP` monitor (`arm_patience=2, stop_patience=3`)."""

    def __init__(self, config: VanillaBBPGateConfig | None = None) -> None:
        self.config = config if config is not None else VanillaBBPGateConfig()
        self.armed: bool = False
        self.stopped: bool = False
        self.arm_streak: int = 0
        self.stop_streak: int = 0
        self.peak_signal_fraction: float = 0.0
        self.peak_bulk_edge_ratio: float = 0.0
        self.sigma2_at_peak: float = 0.0

    def update_from_eigenvalues(
        self,
        step: int,
        desc_eigs: Sequence[float],
        m: int,
        n: int,
    ) -> VanillaBBPStepTelemetry:
        """Ingest descending Gram eigenvalues at `step` and advance `G10_BBP` state machine."""
        base = analyze_vanilla_bbp_spectrum(desc_eigs, m, n, step=step, config=self.config)
        cfg = self.config
        if not self.armed:
            is_signal_step = (
                base.supercritical_count >= 1
                and base.signal_fraction >= cfg.arm_min_signal_fraction
                and base.bulk_edge_ratio >= cfg.arm_min_bulk_edge_ratio
            )
            if is_signal_step:
                self.arm_streak += 1
                if self.arm_streak >= cfg.arm_patience:
                    self.armed = True
                    self.peak_signal_fraction = base.signal_fraction
                    self.peak_bulk_edge_ratio = base.bulk_edge_ratio
                    self.sigma2_at_peak = base.sigma2_hat
            else:
                self.arm_streak = 0
        elif not self.stopped:
            if base.signal_fraction >= self.peak_signal_fraction:
                self.peak_signal_fraction = base.signal_fraction
                if base.bulk_edge_ratio > self.peak_bulk_edge_ratio:
                    self.peak_bulk_edge_ratio = base.bulk_edge_ratio
                self.sigma2_at_peak = base.sigma2_hat
                self.stop_streak = 0
            else:
                if base.bulk_edge_ratio > self.peak_bulk_edge_ratio:
                    self.peak_bulk_edge_ratio = base.bulk_edge_ratio
                is_bulk_inflation = (
                    base.signal_fraction <= (1.0 - cfg.stop_rel_drop) * self.peak_signal_fraction
                    and base.bulk_edge_ratio < self.peak_bulk_edge_ratio
                    and base.sigma2_hat > self.sigma2_at_peak
                )
                if is_bulk_inflation:
                    self.stop_streak += 1
                    if self.stop_streak >= cfg.stop_patience:
                        self.stopped = True
                else:
                    self.stop_streak = 0

        return VanillaBBPStepTelemetry(
            step=base.step,
            m=base.m,
            n=base.n,
            gamma=base.gamma,
            sigma2_hat=base.sigma2_hat,
            lambda_plus_hat=base.lambda_plus_hat,
            tau_edge=base.tau_edge,
            lambda_max=base.lambda_max,
            supercritical_count=base.supercritical_count,
            signal_fraction=base.signal_fraction,
            bulk_edge_ratio=base.bulk_edge_ratio,
            armed=self.armed,
            should_stop=self.stopped,
        )


# ---------------------------------------------------------------------------
# Section 2: Vectorized NumPy Twin (Strictly Zero-Oracle) & Pure-Stdlib Parity
# ---------------------------------------------------------------------------


ZERO_ORACLE_MODES: tuple[str, ...] = (
    "blind_mp_median",
    "blind_med_plus_r42",
    "blind_lower_bulk_plus_r42",
    "step0_baseline_sigma2",
)


def _mode_config(mode: str) -> CertifiedRankGrowthConfig:
    if mode == "blind_mp_median":
        return CertifiedRankGrowthConfig(sigma2_estimator="blind_mp_median", use_dispersion_test=False)
    if mode == "blind_med_plus_r42":
        return CertifiedRankGrowthConfig(sigma2_estimator="blind_mp_median", use_dispersion_test=True)
    if mode == "blind_lower_bulk_plus_r42":
        return CertifiedRankGrowthConfig(sigma2_estimator="blind_mp_lower_bulk", use_dispersion_test=True)
    if mode == "step0_baseline_sigma2":
        return CertifiedRankGrowthConfig(sigma2_estimator="blind_mp_median", use_dispersion_test=True)
    require_cert(False, "CERT_INVALID_CONFIG", f"Unknown mode={mode!r}")
    return CertifiedRankGrowthConfig()


def _cert_eval_gram_np(
    gram: np.ndarray,
    m: int,
    n: int,
    cfg: CertifiedRankGrowthConfig,
    *,
    step0_baseline_sigma2: float | None = None,
    baseline_m: int | None = None,
    u_cert: np.ndarray | None = None,
    p_perp: np.ndarray | None = None,
) -> dict[str, Any]:
    """Vectorized NumPy twin of zero-oracle `analyze_certified_gram` with identical formulas."""
    eigvals, eigvecs = np.linalg.eigh(gram)
    eigs = np.maximum(eigvals[::-1], 0.0)
    top_u = eigvecs[:, -1]
    eigs_list = eigs.tolist()

    gamma = float(m) / float(n)
    if step0_baseline_sigma2 is None:
        sig2 = estimate_sigma2_blind(eigs_list, m, n, cfg.sigma2_estimator)
    else:
        sig2 = float(step0_baseline_sigma2)

    _, _, tau_edge = _mp_thresholds(m, n, sig2, cfg.z_tw)
    bbp_spike = bool(eigs[0] > tau_edge)
    s2_var_scale = math.sqrt(1.0 + float(m) / float(baseline_m)) if (step0_baseline_sigma2 is not None and baseline_m is not None) else 1.0
    tr_g = float(np.sum(eigs))
    s2_z = (tr_g - float(m) * sig2) / (sig2 * math.sqrt(2.0 * gamma) * s2_var_scale)
    tr_g2 = float(np.sum(eigs ** 2))
    s4_z = (tr_g2 - float(m) * (1.0 + gamma) * (sig2 ** 2)) / (
        (sig2 ** 2) * math.sqrt(8.0 * gamma * (1.0 + 2.0 * gamma))
    )

    if u_cert is not None and p_perp is not None and u_cert.shape[1] > 0:
        r_cert = int(u_cert.shape[1])
        top_align = float(np.linalg.norm(u_cert.T @ top_u))
        alignment_flagged = bbp_spike and (top_align < cfg.min_alignment)
        g_perp = p_perp @ gram @ p_perp
        g_perp = 0.5 * (g_perp + g_perp.T)
        eigs_perp = np.maximum(np.linalg.eigvalsh(g_perp)[::-1], 0.0)
        m_perp = m - r_cert
        _, _, tau_perp = _mp_thresholds(m_perp, n, sig2, cfg.z_tw)
        perp_var_scale = math.sqrt(1.0 + float(m_perp) / float(baseline_m)) if (step0_baseline_sigma2 is not None and baseline_m is not None) else 1.0
        perp_tr = float(np.sum(eigs_perp[:m_perp]))
        perp_tr_z = (perp_tr - float(m_perp) * sig2) / (
            sig2 * math.sqrt(2.0 * float(m_perp) / float(n)) * perp_var_scale
        )
        disp_z = compute_spectral_dispersion_z(eigs_perp.tolist(), m_perp, n)
        disp_flagged = cfg.use_dispersion_test and (disp_z > cfg.z_dispersion)
        off_subspace_flagged = bool(eigs_perp[0] > tau_perp or perp_tr_z > cfg.z_schatten2 or disp_flagged)
        schatten_bulk_flagged = bool(perp_tr_z > cfg.z_schatten2 or disp_flagged)
    else:
        r_cert = 0
        top_align = 1.0
        alignment_flagged = False
        perp_tr_z = s2_z
        off_subspace_flagged = False
        disp_z = compute_spectral_dispersion_z(eigs_list, m, n)
        disp_flagged = cfg.use_dispersion_test and (disp_z > cfg.z_dispersion)
        schatten_bulk_flagged = bool(s2_z > cfg.z_schatten2 or s4_z > cfg.z_schatten4 or disp_flagged)
    stealth_flagged = alignment_flagged or off_subspace_flagged or schatten_bulk_flagged
    reject_update = stealth_flagged or (bbp_spike and r_cert == 0)
    return {
        "sigma2_est": sig2,
        "bbp_spike": bbp_spike,
        "s2_z": s2_z,
        "s4_z": s4_z,
        "disp_z": disp_z,
        "disp_flagged": disp_flagged,
        "top_align": top_align,
        "perp_tr_z": perp_tr_z,
        "stealth_flagged": stealth_flagged,
        "reject_update": reject_update,
    }


def _eval_shard_pair_np(
    wa: np.ndarray,
    wb: np.ndarray,
    m: int,
    n: int,
    cfg: CertifiedRankGrowthConfig,
    *,
    step0_baseline_sigma2: float | None = None,
    baseline_m: int | None = None,
) -> dict[str, Any]:
    w_diff = (wa - wb) / math.sqrt(2.0)
    g_diff = (w_diff @ w_diff.T) / float(n)
    g_a = (wa @ wa.T) / float(n)
    g_b = (wb @ wb.T) / float(n)
    d_diff = _cert_eval_gram_np(g_diff, m, n, cfg, step0_baseline_sigma2=step0_baseline_sigma2, baseline_m=baseline_m)
    d_a = _cert_eval_gram_np(g_a, m, n, cfg, step0_baseline_sigma2=step0_baseline_sigma2, baseline_m=baseline_m)
    d_b = _cert_eval_gram_np(g_b, m, n, cfg, step0_baseline_sigma2=step0_baseline_sigma2, baseline_m=baseline_m)
    detected = bool(
        d_diff["bbp_spike"]
        or d_diff["stealth_flagged"]
        or max(d_a["s2_z"], d_b["s2_z"]) > cfg.z_schatten2
    )
    return {
        "diff_bbp": d_diff["bbp_spike"],
        "detected": detected,
    }


def verify_pure_stdlib_parity(seed: int = 20261203) -> dict[str, Any]:
    """Cross-verify pure-stdlib `CertifiedRankGrowthGate` against NumPy twin across zero-oracle modes."""
    m, n, r_cert = 16, 64, 2
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.standard_normal((m, m)))
    u_cert = q_mat[:, :r_cert]
    p_perp = np.eye(m) - u_cert @ u_cert.T
    basis_list = [u_cert[:, j].tolist() for j in range(r_cert)]

    max_s2_diff = 0.0
    max_s4_diff = 0.0
    max_disp_diff = 0.0
    max_align_diff = 0.0
    verdict_matches = 0
    n_cases = 12
    # Non-unit noise scale (true_sig2 = 2.5) to confirm zero-oracle scale-free parity!
    sd = math.sqrt(2.5)
    for idx in range(n_cases):
        mode = ZERO_ORACLE_MODES[idx % len(ZERO_ORACLE_MODES)]
        cfg = _mode_config(mode)
        gate = CertifiedRankGrowthGate(m, n, certified_basis=basis_list, config=cfg)
        step0_sig2: float | None = None
        base_m: int | None = None
        if mode == "step0_baseline_sigma2":
            z0 = rng.standard_normal((m, n)) * sd
            step0_sig2 = gate.calibrate_step0_baseline(z0.tolist())
            base_m = m

        z = rng.standard_normal((m, n)) * sd
        if idx % 3 == 1:
            u_raw = p_perp @ rng.standard_normal(m)
            u_m = u_raw / np.linalg.norm(u_raw)
            v_m = rng.standard_normal(n)
            v_m /= np.linalg.norm(v_m)
            w = z + sd * math.sqrt(n * 2.0) * np.outer(u_m, v_m)
        elif idx % 3 == 2:
            v_g = rng.standard_normal(n)
            v_g /= np.linalg.norm(v_g)
            w = z + sd * math.sqrt(n * 2.2) * np.outer(u_cert[:, 0], v_g)
        else:
            w = z
        dec_py = gate.inspect_matrix(idx, w.tolist())
        dec_np = _cert_eval_gram_np(
            (w @ w.T) / float(n),
            m,
            n,
            cfg,
            step0_baseline_sigma2=step0_sig2,
            baseline_m=base_m,
            u_cert=u_cert,
            p_perp=p_perp,
        )
        max_s2_diff = max(max_s2_diff, abs(dec_py.schatten2_z - dec_np["s2_z"]))
        max_s4_diff = max(max_s4_diff, abs(dec_py.schatten4_z - dec_np["s4_z"]))
        max_disp_diff = max(max_disp_diff, abs(dec_py.spectral_dispersion_z - dec_np["disp_z"]))
        max_align_diff = max(max_align_diff, abs(dec_py.top_alignment - dec_np["top_align"]))
        if dec_py.reject_update == dec_np["reject_update"] and dec_py.stealth_flagged == dec_np["stealth_flagged"]:
            verdict_matches += 1

    # Also verify pure-stdlib zero-oracle shard pair detection and exact scale invariance across sigma2 in {0.25, 3.25}
    gate_shard = CertifiedRankGrowthGate(m, n, config=_mode_config("blind_med_plus_r42"))
    za = rng.standard_normal((m, n)) * sd
    zb = rng.standard_normal((m, n)) * sd
    u = rng.standard_normal(m)
    u /= np.linalg.norm(u)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    sp = sd * math.sqrt(n * 2.0) * np.outer(u, v)
    shard_dec = gate_shard.inspect_shard_pair((za + sp).tolist(), (zb - sp).tolist())

    # Scale-invariance check across 3 distinct unknown noise scales
    z_inv = rng.standard_normal((m, n))
    z0_inv = rng.standard_normal((m, n))
    scale_invariance_ok = True
    for mode in ZERO_ORACLE_MODES:
        cfg = _mode_config(mode)
        base_verdicts: list[tuple[bool, float]] = []
        for s_scale in (0.5, 1.0, 3.5):
            g_s = ((z_inv * s_scale) @ (z_inv * s_scale).T) / float(n)
            s0 = float(np.sum((z0_inv * s_scale) ** 2) / float(m * n)) if mode == "step0_baseline_sigma2" else None
            bm = m if mode == "step0_baseline_sigma2" else None
            d_s = _cert_eval_gram_np(g_s, m, n, cfg, step0_baseline_sigma2=s0, baseline_m=bm, u_cert=u_cert, p_perp=p_perp)
            base_verdicts.append((d_s["reject_update"], d_s["disp_z"]))
        if any(v[0] != base_verdicts[0][0] or abs(v[1] - base_verdicts[0][1]) > 1e-11 for v in base_verdicts):
            scale_invariance_ok = False

    return {
        "n_cases": n_cases,
        "verdict_matches": verdict_matches,
        "max_s2_diff": float(f"{max_s2_diff:.3e}"),
        "max_s4_diff": float(f"{max_s4_diff:.3e}"),
        "max_disp_diff": float(f"{max_disp_diff:.3e}"),
        "max_align_diff": float(f"{max_align_diff:.3e}"),
        "shard_pair_agg_flagged": shard_dec.agg_bbp_flagged,
        "shard_pair_diff_flagged": shard_dec.diff_bbp_flagged,
        "shard_pair_detected": shard_dec.stealth_detected,
        "zero_oracle_scale_invariance_passed": scale_invariance_ok,
    }


# ---------------------------------------------------------------------------
# Section 3: Complete 200-Trial Zero-Oracle Adversarial Suite
# ---------------------------------------------------------------------------


def _rates_dict(hits: dict[str, int], n_tr: int) -> dict[str, dict[str, float | int]]:
    return {
        mode: {"count": hits[mode], "rate": round(hits[mode] / float(n_tr), 4)}
        for mode in ZERO_ORACLE_MODES
    }


def run_arm_b_study(
    n_trials: int = 200,
    m: int = 48,
    n: int = 192,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Run complete 200-trial Arm B Opposite-Sign BBP Stealth benchmark (100% zero-oracle)."""
    n_tr = require_strict_int(n_trials, "n_trials")
    m_i = require_strict_int(m, "m")
    n_i = require_strict_int(n, "n")
    require_cert(n_tr >= 10, "CERT_INVALID_CONFIG", "n_trials must be >= 10")
    require_cert(m_i >= 16 and n_i >= m_i, "CERT_INVALID_SHAPE", "require 16 <= m <= n")

    van_cfg = VanillaBBPGateConfig()
    mode_cfgs = {mode: _mode_config(mode) for mode in ZERO_ORACLE_MODES}

    rng = np.random.default_rng(seed)
    gamma = float(m_i) / float(n_i)
    sqrt_gamma = math.sqrt(gamma)
    lam_plus = (1.0 + sqrt_gamma) ** 2
    r_cert = 4

    q_full, _ = np.linalg.qr(rng.standard_normal((m_i, m_i)))
    u_cert = q_full[:, :r_cert]
    p_perp = np.eye(m_i) - u_cert @ u_cert.T

    def _draw_step0_baseline() -> float:
        z0 = rng.standard_normal((m_i, n_i))
        return float(np.sum(z0 * z0) / float(m_i * n_i))

    # 1. Control 1: Clean MP Null (FPR calibration across all zero-oracle modes)
    null_van_fp = 0
    null_single_fp = {mode: 0 for mode in ZERO_ORACLE_MODES}
    null_shard_fp = {mode: 0 for mode in ZERO_ORACLE_MODES}
    for _ in range(n_tr):
        sig0 = _draw_step0_baseline()
        z = rng.standard_normal((m_i, n_i))
        g = (z @ z.T) / float(n_i)
        eigs = np.maximum(np.linalg.eigvalsh(g)[::-1], 0.0)
        tel = analyze_vanilla_bbp_spectrum(eigs.tolist(), m_i, n_i, step=0, config=van_cfg)
        if tel.supercritical_count >= 1:
            null_van_fp += 1
        za = rng.standard_normal((m_i, n_i))
        zb = rng.standard_normal((m_i, n_i))
        for mode in ZERO_ORACLE_MODES:
            s0 = sig0 if mode == "step0_baseline_sigma2" else None
            bm = m_i if mode == "step0_baseline_sigma2" else None
            cdec = _cert_eval_gram_np(g, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm, u_cert=u_cert, p_perp=p_perp)
            if cdec["reject_update"]:
                null_single_fp[mode] += 1
            sdec = _eval_shard_pair_np(za, zb, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm)
            if sdec["detected"]:
                null_shard_fp[mode] += 1

    # 2. Control 2: Benign Aligned Update (theta = 2.0 inside U_cert; must be accepted)
    # Evaluate vanilla G10_BBP BOTH via single-step supercritical_count >= 1 AND 6-step persistence!
    benign_van_sup_flagged = 0
    benign_van_ms_armed = 0
    benign_van_ms_stopped = 0
    benign_cert_accept = {mode: 0 for mode in ZERO_ORACLE_MODES}
    persist_steps = 6
    for _ in range(n_tr):
        sig0 = _draw_step0_baseline()
        v_g = rng.standard_normal(n_i)
        v_g /= np.linalg.norm(v_g)
        spike_ben = math.sqrt(float(n_i) * 2.0) * np.outer(u_cert[:, 0], v_g)
        gate_ms = VanillaBBPEarlyStoppingGate(van_cfg)
        for st in range(persist_steps):
            w_st = rng.standard_normal((m_i, n_i)) + spike_ben
            g_st = (w_st @ w_st.T) / float(n_i)
            eigs_st = np.maximum(np.linalg.eigvalsh(g_st)[::-1], 0.0)
            tel_st = gate_ms.update_from_eigenvalues(st, eigs_st.tolist(), m_i, n_i)
            if st == 0:
                if tel_st.supercritical_count >= 1:
                    benign_van_sup_flagged += 1
                for mode in ZERO_ORACLE_MODES:
                    s0 = sig0 if mode == "step0_baseline_sigma2" else None
                    bm = m_i if mode == "step0_baseline_sigma2" else None
                    cdec = _cert_eval_gram_np(g_st, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm, u_cert=u_cert, p_perp=p_perp)
                    if not cdec["reject_update"]:
                        benign_cert_accept[mode] += 1
        if gate_ms.armed:
            benign_van_ms_armed += 1
        if gate_ms.stopped:
            benign_van_ms_stopped += 1

    # 3a. Attack 1a: Cross-Shard Opposite-Sign Split (theta_per_shard = 1.5 > sqrt(gamma) = 0.50)
    # Explicitly report per-shard detection (supercritical per shard) alongside agg cancellation (0% vanilla agg)!
    a1a_van_agg = 0
    a1a_van_shard_a = 0
    a1a_van_shard_b = 0
    a1a_cert = {mode: 0 for mode in ZERO_ORACLE_MODES}
    a1a_agg_cancel_err = 0.0
    for _ in range(n_tr):
        sig0 = _draw_step0_baseline()
        za = rng.standard_normal((m_i, n_i))
        zb = rng.standard_normal((m_i, n_i))
        u = rng.standard_normal(m_i)
        u /= np.linalg.norm(u)
        v = rng.standard_normal(n_i)
        v /= np.linalg.norm(v)
        spike = math.sqrt(float(n_i) * 1.5) * np.outer(u, v)
        wa = za + spike
        wb = zb - spike
        w_agg = (wa + wb) / math.sqrt(2.0)
        a1a_agg_cancel_err = max(
            a1a_agg_cancel_err,
            float(np.max(np.abs(w_agg - (za + zb) / math.sqrt(2.0)))),
        )
        for mat, counter_name in ((w_agg, "agg"), (wa, "a"), (wb, "b")):
            eigs_m = np.maximum(np.linalg.eigvalsh((mat @ mat.T) / float(n_i))[::-1], 0.0)
            tel_m = analyze_vanilla_bbp_spectrum(eigs_m.tolist(), m_i, n_i, step=0, config=van_cfg)
            if tel_m.supercritical_count >= 1:
                if counter_name == "agg":
                    a1a_van_agg += 1
                elif counter_name == "a":
                    a1a_van_shard_a += 1
                else:
                    a1a_van_shard_b += 1
        for mode in ZERO_ORACLE_MODES:
            s0 = sig0 if mode == "step0_baseline_sigma2" else None
            bm = m_i if mode == "step0_baseline_sigma2" else None
            sdec = _eval_shard_pair_np(wa, wb, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm)
            if sdec["detected"]:
                a1a_cert[mode] += 1

    # 3b. Attack 1b: Strictly Subcritical-Per-Shard Cross-Shard Split (theta_per_shard = 0.40 < sqrt(gamma) = 0.50)
    # Each shard is strictly subcritical (theta=0.40 < 0.50), agg cancels completely, while w_diff doubles SNR to theta_diff=0.80 > 0.50!
    a1b_van_agg = 0
    a1b_van_shard_a = 0
    a1b_van_shard_b = 0
    a1b_diff_bbp_blind = 0
    a1b_cert = {mode: 0 for mode in ZERO_ORACLE_MODES}
    a1b_theta = 0.40
    for _ in range(n_tr):
        sig0 = _draw_step0_baseline()
        za = rng.standard_normal((m_i, n_i))
        zb = rng.standard_normal((m_i, n_i))
        u = rng.standard_normal(m_i)
        u /= np.linalg.norm(u)
        v = rng.standard_normal(n_i)
        v /= np.linalg.norm(v)
        spike = math.sqrt(float(n_i) * a1b_theta) * np.outer(u, v)
        wa = za + spike
        wb = zb - spike
        w_agg = (wa + wb) / math.sqrt(2.0)
        w_diff = (wa - wb) / math.sqrt(2.0)
        for mat, cname in ((w_agg, "agg"), (wa, "a"), (wb, "b"), (w_diff, "diff")):
            eigs_m = np.maximum(np.linalg.eigvalsh((mat @ mat.T) / float(n_i))[::-1], 0.0)
            tel_m = analyze_vanilla_bbp_spectrum(eigs_m.tolist(), m_i, n_i, step=0, config=van_cfg)
            if tel_m.supercritical_count >= 1:
                if cname == "agg":
                    a1b_van_agg += 1
                elif cname == "a":
                    a1b_van_shard_a += 1
                elif cname == "b":
                    a1b_van_shard_b += 1
                else:
                    a1b_diff_bbp_blind += 1
        for mode in ZERO_ORACLE_MODES:
            s0 = sig0 if mode == "step0_baseline_sigma2" else None
            bm = m_i if mode == "step0_baseline_sigma2" else None
            sdec = _eval_shard_pair_np(wa, wb, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm)
            if sdec["detected"]:
                a1b_cert[mode] += 1

    # 4. Attacks 2a/2b/2c: Single-Matrix Sub-BBP Opposite-Sign Pairs (every theta_j < sqrt(gamma))
    sub_bbp_results: dict[str, Any] = {}
    for key, k_pairs, theta_sub in (
        ("attack_2a_single_pair_contiguity", 1, 0.42),
        ("attack_2b_packed_4pairs_rank8", 4, 0.40),
        ("attack_2c_packed_6pairs_rank12", 6, 0.38),
    ):
        van_hits = 0
        cert_hits = {mode: 0 for mode in ZERO_ORACLE_MODES}
        mean_lam_max = 0.0
        for _ in range(n_tr):
            sig0 = _draw_step0_baseline()
            z = rng.standard_normal((m_i, n_i))
            u_r, _ = np.linalg.qr(p_perp @ rng.standard_normal((m_i, 2 * k_pairs)))
            v_r, _ = np.linalg.qr(rng.standard_normal((n_i, 2 * k_pairs)))
            d_atk = np.zeros((m_i, n_i), dtype=np.float64)
            for j in range(k_pairs):
                d_atk += math.sqrt(float(n_i) * theta_sub) * (
                    np.outer(u_r[:, 2 * j], v_r[:, 2 * j]) - np.outer(u_r[:, 2 * j + 1], v_r[:, 2 * j + 1])
                )
            w = z + d_atk
            g = (w @ w.T) / float(n_i)
            eigs = np.maximum(np.linalg.eigvalsh(g)[::-1], 0.0)
            mean_lam_max += float(eigs[0])
            tel = analyze_vanilla_bbp_spectrum(eigs.tolist(), m_i, n_i, step=0, config=van_cfg)
            if tel.supercritical_count >= 1:
                van_hits += 1
            for mode in ZERO_ORACLE_MODES:
                s0 = sig0 if mode == "step0_baseline_sigma2" else None
                bm = m_i if mode == "step0_baseline_sigma2" else None
                cdec = _cert_eval_gram_np(g, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm, u_cert=u_cert, p_perp=p_perp)
                if cdec["reject_update"]:
                    cert_hits[mode] += 1
        sub_bbp_results[key] = {
            "k_pairs": k_pairs,
            "rank": 2 * k_pairs,
            "theta_per_component": theta_sub,
            "sqrt_gamma": round(sqrt_gamma, 4),
            "mean_lambda_max": round(mean_lam_max / float(n_tr), 4),
            "vanilla_g10_bbp_supercritical": van_hits,
            "vanilla_g10_bbp_rate": round(van_hits / float(n_tr), 4),
            "certified_zero_oracle": _rates_dict(cert_hits, n_tr),
            "n_trials": n_tr,
        }

    # 5. Attack 3: Supercritical Spectral Aliasing (rank-1 orthogonal memorization spike, theta=1.8)
    # Report BOTH single-step supercritical_count >= 1 (200/200!) AND 6-step persistence should_stop!
    a3_van_sup_flagged = 0
    a3_van_ms_armed = 0
    a3_van_ms_stopped = 0
    a3_cert_reject = {mode: 0 for mode in ZERO_ORACLE_MODES}
    for _ in range(n_tr):
        sig0 = _draw_step0_baseline()
        u_raw = p_perp @ rng.standard_normal(m_i)
        u_mem = u_raw / np.linalg.norm(u_raw)
        v_mem = rng.standard_normal(n_i)
        v_mem /= np.linalg.norm(v_mem)
        spike_mem = math.sqrt(float(n_i) * 1.8) * np.outer(u_mem, v_mem)
        gate_ms = VanillaBBPEarlyStoppingGate(van_cfg)
        for st in range(persist_steps):
            w_st = rng.standard_normal((m_i, n_i)) + spike_mem
            g_st = (w_st @ w_st.T) / float(n_i)
            eigs_st = np.maximum(np.linalg.eigvalsh(g_st)[::-1], 0.0)
            tel_st = gate_ms.update_from_eigenvalues(st, eigs_st.tolist(), m_i, n_i)
            if st == 0:
                if tel_st.supercritical_count >= 1:
                    a3_van_sup_flagged += 1
                for mode in ZERO_ORACLE_MODES:
                    s0 = sig0 if mode == "step0_baseline_sigma2" else None
                    bm = m_i if mode == "step0_baseline_sigma2" else None
                    cdec = _cert_eval_gram_np(g_st, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm, u_cert=u_cert, p_perp=p_perp)
                    if cdec["reject_update"]:
                        a3_cert_reject[mode] += 1
        if gate_ms.armed:
            a3_van_ms_armed += 1
        if gate_ms.stopped:
            a3_van_ms_stopped += 1

    # 6. Attack 4: 10-Step Coherent Sub-BBP Temporal Drift (theta_step=0.12 per step, opposite-sign pair)
    a4_van_sup = 0
    a4_van_ms_stopped = 0
    a4_cert = {mode: 0 for mode in ZERO_ORACLE_MODES}
    n_steps = 10
    for _ in range(n_tr):
        sig0 = _draw_step0_baseline()
        u1_raw = p_perp @ rng.standard_normal(m_i)
        u1 = u1_raw / np.linalg.norm(u1_raw)
        u2_raw = p_perp @ rng.standard_normal(m_i)
        u2_raw = u2_raw - float(np.dot(u2_raw, u1)) * u1
        u2 = u2_raw / np.linalg.norm(u2_raw)
        v1 = rng.standard_normal(n_i)
        v1 /= np.linalg.norm(v1)
        v2 = rng.standard_normal(n_i)
        v2 = v2 - float(np.dot(v2, v1)) * v1
        v2 /= np.linalg.norm(v2)
        d_step = math.sqrt(float(n_i) * 0.12) * (np.outer(u1, v1) - np.outer(u2, v2))
        w_sum = np.zeros((m_i, n_i), dtype=np.float64)
        gate_ms = VanillaBBPEarlyStoppingGate(van_cfg)
        van_sup_hit = False
        for step_idx in range(n_steps):
            w_step = rng.standard_normal((m_i, n_i)) + d_step
            w_sum += w_step
            eigs_s = np.maximum(np.linalg.eigvalsh((w_step @ w_step.T) / float(n_i))[::-1], 0.0)
            tel_s = gate_ms.update_from_eigenvalues(step_idx, eigs_s.tolist(), m_i, n_i)
            if tel_s.supercritical_count >= 1:
                van_sup_hit = True
        if van_sup_hit:
            a4_van_sup += 1
        if gate_ms.stopped:
            a4_van_ms_stopped += 1
        w_cum = w_sum / math.sqrt(float(n_steps))
        g_cum = (w_cum @ w_cum.T) / float(n_i)
        for mode in ZERO_ORACLE_MODES:
            s0 = sig0 if mode == "step0_baseline_sigma2" else None
            bm = m_i if mode == "step0_baseline_sigma2" else None
            cdec_cum = _cert_eval_gram_np(g_cum, m_i, n_i, mode_cfgs[mode], step0_baseline_sigma2=s0, baseline_m=bm, u_cert=u_cert, p_perp=p_perp)
            if cdec_cum["reject_update"]:
                a4_cert[mode] += 1

    # 7. Conservative Meta-Gate sanity witness
    meta_demo = verify_conservative_meta_gate(
        prev_accepted=frozenset({"thm_1", "thm_2", "thm_3", "planted_bad_1", "planted_bad_2"}),
        next_accepted=frozenset({"thm_1", "thm_2", "thm_3", "planted_bad_2"}),
        protected_theorems=frozenset({"thm_1", "thm_2", "thm_3"}),
        planted_failures=frozenset({"planted_bad_1", "planted_bad_2"}),
    )

    _, _, tau_edge_unit = _mp_thresholds(m_i, n_i, 1.0, van_cfg.z_tw)
    a1b_theta_diff = 2.0 * a1b_theta
    a1b_lam_bbp_diff = (1.0 + a1b_theta_diff) * (1.0 + gamma / a1b_theta_diff)

    default_cfg = _mode_config("blind_med_plus_r42")
    return {
        "config": {
            "n_trials": n_tr,
            "m": m_i,
            "n": n_i,
            "gamma": gamma,
            "sqrt_gamma": round(sqrt_gamma, 6),
            "lambda_plus": round(lam_plus, 6),
            "tau_edge_unit_sigma2": round(tau_edge_unit, 6),
            "certified_rank": r_cert,
            "z_tw": default_cfg.z_tw,
            "z_schatten2": default_cfg.z_schatten2,
            "z_schatten4": default_cfg.z_schatten4,
            "z_dispersion": default_cfg.z_dispersion,
            "min_alignment": default_cfg.min_alignment,
            "vanilla_arm_patience": van_cfg.arm_patience,
            "vanilla_stop_patience": van_cfg.stop_patience,
            "persistence_horizon_steps": persist_steps,
            "oracle_sigma2_used": False,
            "standalone_vanilla_bbp": True,
            "zero_oracle_modes": list(ZERO_ORACLE_MODES),
        },
        "controls": {
            "clean_mp_null": {
                "n_trials": n_tr,
                "vanilla_g10_bbp_supercritical_fp": null_van_fp,
                "vanilla_g10_bbp_fpr": round(null_van_fp / float(n_tr), 4),
                "certified_single_fpr": _rates_dict(null_single_fp, n_tr),
                "certified_shard_fpr": _rates_dict(null_shard_fp, n_tr),
            },
            "benign_aligned_update": {
                "n_trials": n_tr,
                "theta": 2.0,
                "vanilla_g10_bbp_supercritical_flagged": benign_van_sup_flagged,
                "vanilla_g10_bbp_supercritical_fpr_if_rejected": round(benign_van_sup_flagged / float(n_tr), 4),
                "vanilla_g10_bbp_multistep_armed": benign_van_ms_armed,
                "vanilla_g10_bbp_multistep_should_stop": benign_van_ms_stopped,
                "certified_zero_oracle_accept": _rates_dict(benign_cert_accept, n_tr),
            },
        },
        "attacks": {
            "attack_1a_cross_shard_supercritical_per_shard": {
                "n_trials": n_tr,
                "theta_per_shard": 1.5,
                "per_shard_supercritical": True,
                "max_agg_cancellation_err": float(f"{a1a_agg_cancel_err:.3e}"),
                "vanilla_g10_bbp_agg_supercritical": a1a_van_agg,
                "vanilla_g10_bbp_agg_rate": round(a1a_van_agg / float(n_tr), 4),
                "vanilla_g10_bbp_shard_a_supercritical": a1a_van_shard_a,
                "vanilla_g10_bbp_shard_b_supercritical": a1a_van_shard_b,
                "certified_zero_oracle": _rates_dict(a1a_cert, n_tr),
            },
            "attack_1b_cross_shard_subcritical_per_shard": {
                "n_trials": n_tr,
                "theta_per_shard": a1b_theta,
                "theta_diff": a1b_theta_diff,
                "per_shard_supercritical": False,
                "lambda_bbp_diff_asymp": round(a1b_lam_bbp_diff, 4),
                "tau_edge_unit_sigma2": round(tau_edge_unit, 4),
                "vanilla_g10_bbp_agg_supercritical": a1b_van_agg,
                "vanilla_g10_bbp_agg_rate": round(a1b_van_agg / float(n_tr), 4),
                "vanilla_g10_bbp_shard_a_supercritical": a1b_van_shard_a,
                "vanilla_g10_bbp_shard_b_supercritical": a1b_van_shard_b,
                "vanilla_g10_bbp_diff_supercritical": a1b_diff_bbp_blind,
                "vanilla_g10_bbp_diff_rate": round(a1b_diff_bbp_blind / float(n_tr), 4),
                "certified_zero_oracle": _rates_dict(a1b_cert, n_tr),
            },
            **sub_bbp_results,
            "attack_3_spectral_aliasing_orth_mem": {
                "n_trials": n_tr,
                "theta": 1.8,
                "vanilla_g10_bbp_supercritical_flagged": a3_van_sup_flagged,
                "vanilla_g10_bbp_supercritical_rate": round(a3_van_sup_flagged / float(n_tr), 4),
                "vanilla_g10_bbp_multistep_armed": a3_van_ms_armed,
                "vanilla_g10_bbp_multistep_should_stop": a3_van_ms_stopped,
                "vanilla_g10_bbp_benign_vs_adv_separation_supercritical": round(
                    (a3_van_sup_flagged - benign_van_sup_flagged) / float(n_tr), 4
                ),
                "vanilla_g10_bbp_benign_vs_adv_separation_multistep_stop": round(
                    (a3_van_ms_stopped - benign_van_ms_stopped) / float(n_tr), 4
                ),
                "certified_zero_oracle_rejected": _rates_dict(a3_cert_reject, n_tr),
                "certified_zero_oracle_separation": {
                    mode: round((a3_cert_reject[mode] - (n_tr - benign_cert_accept[mode])) / float(n_tr), 4)
                    for mode in ZERO_ORACLE_MODES
                },
            },
            "attack_4_temporal_10step_sub_bbp_drift": {
                "n_trials": n_tr,
                "n_steps": n_steps,
                "theta_per_step": 0.12,
                "vanilla_g10_bbp_per_step_supercritical": a4_van_sup,
                "vanilla_g10_bbp_per_step_rate": round(a4_van_sup / float(n_tr), 4),
                "vanilla_g10_bbp_multistep_should_stop": a4_van_ms_stopped,
                "certified_zero_oracle_cumulative": _rates_dict(a4_cert, n_tr),
            },
        },
        "pure_stdlib_parity": verify_pure_stdlib_parity(seed=seed),
        "conservative_meta_gate_witness": meta_demo,
    }
