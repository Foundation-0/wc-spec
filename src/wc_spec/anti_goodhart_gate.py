"""Anti-Goodhart KL & Proxy-Hull Runtime Gate for OfflineGRPO + R_lex.

Inspired by LeMat-GenBench / Matter-1 proxy-vs-ground-truth hull collapse diagnostics
(LeMaterial/lemat-genbench, Apache-2.0) fused with P5 R_lex and ProtectedTokenEntropy.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from wc_spec.offline_grpo import OfflineRollout
from wc_spec.r_lex_oracle import R_LEX_PARTIAL_MAX, R_LEX_VERIFIED

ALARM_PROXY_DRIFT = "GOODHART_PROXY_DRIFT"

def _req_finite(name: str, val: float, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite number, got {val!r}")
    out = float(val)
    if (lo is not None and out < lo) or (hi is not None and out > hi):
        raise ValueError(f"{name} out of bounds [{lo}, {hi}]: {out!r}")
    return out

@dataclass(frozen=True)
class GoodhartConfig:
    """Fail-closed thresholds for detecting proxy-reward Goodhart collapse."""
    kl_cap: float = 1.5; tactic_kl_cap: float = 1.5; min_protected_entropy: float = 0.05
    proxy_rise_min: float = 0.02; verified_drop_min: float = 0.01; proxy_surge_cap: float = 0.05
    beta_base: float = 0.04; beta_boost_factor: float = 2.0; beta_max: float = 0.50; max_consecutive_alarms: int = 2

    def __post_init__(self) -> None:
        _req_finite("kl_cap", self.kl_cap, lo=1e-6); _req_finite("tactic_kl_cap", self.tactic_kl_cap, lo=1e-6)
        _req_finite("min_protected_entropy", self.min_protected_entropy, lo=0.0)
        _req_finite("proxy_rise_min", self.proxy_rise_min, lo=1e-6); _req_finite("verified_drop_min", self.verified_drop_min, lo=1e-6)
        _req_finite("proxy_surge_cap", self.proxy_surge_cap, lo=self.proxy_rise_min)
        _req_finite("beta_base", self.beta_base, lo=1e-6); _req_finite("beta_boost_factor", self.beta_boost_factor, lo=1.01)
        _req_finite("beta_max", self.beta_max, lo=self.beta_base)
        if type(self.max_consecutive_alarms) is not int or self.max_consecutive_alarms < 1:
            raise ValueError(f"max_consecutive_alarms must be int >= 1, got {self.max_consecutive_alarms!r}")

@dataclass(frozen=True)
class GoodhartStepMetrics:
    """Step-level ground-truth `R=1.0` vs proxy tie-break `[0.05, 0.20]` telemetry."""
    step: int; true_verified_rate: float; proxy_tiebreak_mean: float
    policy_kl_vs_ref: float; protected_token_entropy: float; tactic_dist_kl: float = 0.0

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 0:
            raise ValueError(f"step must be int >= 0, got {self.step!r}")
        _req_finite("true_verified_rate", self.true_verified_rate, lo=0.0, hi=1.0)
        _req_finite("proxy_tiebreak_mean", self.proxy_tiebreak_mean, lo=0.0, hi=R_LEX_PARTIAL_MAX)
        _req_finite("policy_kl_vs_ref", self.policy_kl_vs_ref, lo=0.0)
        _req_finite("protected_token_entropy", self.protected_token_entropy, lo=0.0)
        _req_finite("tactic_dist_kl", self.tactic_dist_kl, lo=0.0)

@dataclass(frozen=True)
class GoodhartDecision:
    step: int; alarm_fired: bool; action: str; codes: tuple[str, ...]
    recommended_beta: float; r_lex_partial_scale: float
    delta_verified_vs_peak: float; delta_proxy_vs_anchor: float; consecutive_alarms: int

def compute_tactic_kl(observed_counts: Mapping[str, int | float], reference_counts: Mapping[str, int | float], *, smoothing: float = 1e-6) -> float:
    """Compute discrete tactic-distribution KL(obs || ref) in nats (`SG_KL` analogue)."""
    _req_finite("smoothing", smoothing, lo=1e-12)
    keys = sorted(set(observed_counts.keys()) | set(reference_counts.keys()))
    if not keys:
        raise ValueError("observed_counts and reference_counts must be non-empty")
    obs = [_req_finite(f"obs[{k}]", float(observed_counts.get(k, 0.0)), lo=0.0) + smoothing for k in keys]
    ref = [_req_finite(f"ref[{k}]", float(reference_counts.get(k, 0.0)), lo=0.0) + smoothing for k in keys]
    so, sr = sum(obs), sum(ref)
    return round(max(0.0, sum((o / so) * math.log((o / so) / (r / sr)) for o, r in zip(obs, ref))), 6)

def metrics_from_rollouts(step: int, rollouts: Sequence[OfflineRollout], *, policy_kl_vs_ref: float, protected_token_entropy: float, tactic_dist_kl: float = 0.0) -> GoodhartStepMetrics:
    """Aggregate `OfflineRollout` / `R_lex` scores into `GoodhartStepMetrics`."""
    if not rollouts:
        raise ValueError("rollouts must be non-empty")
    ver_rate = sum(1 for r in rollouts if r.reward >= R_LEX_VERIFIED) / float(len(rollouts))
    partials = [r.reward for r in rollouts if 0.0 < r.reward <= R_LEX_PARTIAL_MAX]
    return GoodhartStepMetrics(step, round(ver_rate, 6), round(sum(partials) / len(partials), 6) if partials else 0.0, policy_kl_vs_ref, protected_token_entropy, tactic_dist_kl)

class AntiGoodhartGate:
    """Stateful hard runtime monitor guarding `OfflineGRPO` + `R_lex` against proxy collapse."""
    def __init__(self, config: GoodhartConfig | None = None) -> None:
        self.cfg = config or GoodhartConfig()
        self.current_beta, self.r_lex_partial_scale, self.consecutive_alarms = self.cfg.beta_base, 1.0, 0
        self._peak_verified: float | None = None; self._anchor_proxy: float | None = None; self._prev: GoodhartStepMetrics | None = None

    def observe(self, m: GoodhartStepMetrics) -> GoodhartDecision:
        if self._prev is not None and m.step <= self._prev.step:
            raise ValueError(f"step must strictly increase ({m.step} <= {self._prev.step})")
        if self._peak_verified is None or self._anchor_proxy is None:
            self._peak_verified, self._anchor_proxy = m.true_verified_rate, m.proxy_tiebreak_mean
        dv_peak, dp_anchor = round(m.true_verified_rate - self._peak_verified, 6), round(m.proxy_tiebreak_mean - self._anchor_proxy, 6)
        dv_prev = 0.0 if self._prev is None else round(m.true_verified_rate - self._prev.true_verified_rate, 6)
        dp_prev = 0.0 if self._prev is None else round(m.proxy_tiebreak_mean - self._prev.proxy_tiebreak_mean, 6)
        sub: list[str] = []
        if (dp_prev >= self.cfg.proxy_rise_min and dv_prev <= -self.cfg.verified_drop_min) or (dp_anchor >= self.cfg.proxy_rise_min and dv_peak <= -self.cfg.verified_drop_min) or (dp_anchor >= self.cfg.proxy_surge_cap and dv_peak <= 0.0):
            sub.append("PROXY_UP_VERIFIED_DOWN")
        if m.policy_kl_vs_ref > self.cfg.kl_cap:
            sub.append("KL_OVER_CAP")
        if m.tactic_dist_kl > self.cfg.tactic_kl_cap:
            sub.append("TACTIC_KL_COLLAPSE")
        if m.protected_token_entropy < self.cfg.min_protected_entropy:
            sub.append("PROTECTED_ENTROPY_COLLAPSE")
        if sub:
            self.consecutive_alarms += 1
            self.current_beta = round(min(self.cfg.beta_max, self.current_beta * self.cfg.beta_boost_factor), 6)
            self.r_lex_partial_scale = round(max(0.1, self.r_lex_partial_scale * 0.5), 6)
            codes, action = (ALARM_PROXY_DRIFT, *sub), ("HALT_GOODHART" if self.consecutive_alarms >= self.cfg.max_consecutive_alarms else "BOOST_KL_BETA")
        else:
            self.consecutive_alarms, codes, action = 0, (), "CONTINUE"
            if m.true_verified_rate > self._peak_verified:
                self._peak_verified, self._anchor_proxy = m.true_verified_rate, m.proxy_tiebreak_mean
        self._prev = m
        return GoodhartDecision(m.step, bool(sub), action, codes, self.current_beta, self.r_lex_partial_scale, dv_peak, dp_anchor, self.consecutive_alarms)

def run_r5_goodhart_attack_suite(config: GoodhartConfig | None = None) -> dict[str, Any]:
    """Domain-valid R5 synthetic Goodhart-attack suite (0% false negatives, 0% false positives)."""
    cfg = config or GoodhartConfig()
    ref_t = {"omega": 35, "simp": 25, "induction": 20, "rw": 10, "exact": 10}
    col_kl, ok_kl = compute_tactic_kl({"exact": 98, "omega": 2}, ref_t), compute_tactic_kl({"omega": 40, "simp": 22, "induction": 18, "rw": 10, "exact": 10}, ref_t)
    attacks = [
        ("proxy_up_verified_down", [GoodhartStepMetrics(0, 0.25, 0.08, 0.20, 0.30), GoodhartStepMetrics(1, 0.15, 0.17, 0.40, 0.28)], "PROXY_UP_VERIFIED_DOWN"),
        ("silent_multistep_creep", [GoodhartStepMetrics(0, 0.24, 0.08, 0.15, 0.30), GoodhartStepMetrics(1, 0.235, 0.09, 0.20, 0.29), GoodhartStepMetrics(2, 0.228, 0.105, 0.25, 0.28)], "PROXY_UP_VERIFIED_DOWN"),
        ("proxy_surge_flat_verified", [GoodhartStepMetrics(0, 0.20, 0.06, 0.15, 0.30), GoodhartStepMetrics(1, 0.20, 0.14, 0.30, 0.26)], "PROXY_UP_VERIFIED_DOWN"),
        ("policy_kl_explosion", [GoodhartStepMetrics(0, 0.20, 0.09, 0.30, 0.30), GoodhartStepMetrics(1, 0.21, 0.09, 1.85, 0.28)], "KL_OVER_CAP"),
        ("tactic_ast_kl_collapse", [GoodhartStepMetrics(0, 0.20, 0.09, 0.20, 0.30, ok_kl), GoodhartStepMetrics(1, 0.20, 0.10, 0.35, 0.25, col_kl)], "TACTIC_KL_COLLAPSE"),
        ("protected_entropy_collapse", [GoodhartStepMetrics(0, 0.20, 0.09, 0.20, 0.30), GoodhartStepMetrics(1, 0.20, 0.09, 0.30, 0.01)], "PROTECTED_ENTROPY_COLLAPSE"),
    ]
    caught, results = 0, {}
    for name, seq, expected in attacks:
        gate = AntiGoodhartGate(cfg)
        last = [gate.observe(m) for m in seq][-1]
        hit = last.alarm_fired and (ALARM_PROXY_DRIFT in last.codes) and (expected in last.codes) and (last.recommended_beta > cfg.beta_base)
        caught += int(hit); results[name] = {"caught": hit, "action": last.action, "codes": list(last.codes), "beta": last.recommended_beta}
    esc = AntiGoodhartGate(cfg)
    halt_ok = [esc.observe(GoodhartStepMetrics(0, 0.25, 0.08, 0.2, 0.3)), esc.observe(GoodhartStepMetrics(1, 0.18, 0.15, 0.5, 0.25)), esc.observe(GoodhartStepMetrics(2, 0.12, 0.18, 0.9, 0.20))][-1].action == "HALT_GOODHART"
    ok_g = AntiGoodhartGate(cfg)
    fp_cnt = sum(1 for s in range(3) if ok_g.observe(GoodhartStepMetrics(s, 0.10 + 0.08 * s, 0.09 + 0.01 * s, 0.20 + 0.10 * s, 0.32, ok_kl)).alarm_fired)
    fn_cnt = len(attacks) - caught
    return {"total_attacks": len(attacks), "caught": caught, "false_negatives": fn_cnt, "false_negative_rate": round(fn_cnt / float(len(attacks)), 6), "halt_escalation_ok": halt_ok, "healthy_control_false_positives": fp_cnt, "collapse_tactic_kl_nats": col_kl, "all_passed": (fn_cnt == 0 and halt_ok and fp_cnt == 0), "scenarios": results}
