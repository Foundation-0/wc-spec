"""P5b: Contractive Riccati (`< phi^-1`) `K=2` Adaptive Halting Controller."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

PHI_INV: float = (math.sqrt(5.0) - 1.0) / 2.0
DEFAULT_RHO_LIMIT: float = 0.618
_ZERO_NORM_EPS: float = 1e-12


@dataclass(frozen=True)
class HaltDecision:
    """Deterministic Riccati halting outcome for one trajectory or REPL episode."""

    halted_at_k: int
    max_k: int
    reason: str
    rho_hat: float
    g3_bound: float
    rel_residual: float
    cos_align: float
    contraction_ok: bool
    compute_saved_frac: float


def g3_sensitivity_bound(rho: float) -> float:
    """Return 3-loop sensitivity bound `G_3(rho) = 1 + rho + rho^2` (`< 2` iff `rho < phi^-1`)."""
    val = float(rho)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"rho must be finite and >= 0, got {rho!r}")
    return 1.0 + val + val * val


def _to_float_vec(state: Any) -> list[float]:
    flat = state.detach().cpu().reshape(-1).tolist() if (hasattr(state, "detach") and hasattr(state, "reshape")) else list(state)
    vec = [float(x) for x in flat]
    if not vec or any(not math.isfinite(v) for v in vec):
        raise ValueError("state vector must be non-empty and finite")
    return vec


def compute_step_contraction(h_prev: Any, h_curr: Any, h_next: Any) -> tuple[float, float, float]:
    """Compute `(rho_hat, rel_residual, cos_align)` with zero-norm damping (`<= 1e-12 -> 0.0`)."""
    v0, v1, v2 = _to_float_vec(h_prev), _to_float_vec(h_curr), _to_float_vec(h_next)
    if not (len(v0) == len(v1) == len(v2)):
        raise ValueError("state vectors must have equal dimension")
    n_d0 = math.sqrt(sum((b - a) ** 2 for a, b in zip(v0, v1)))
    n_d1 = math.sqrt(sum((c - b) ** 2 for b, c in zip(v1, v2)))
    n_v1 = math.sqrt(sum(b * b for b in v1))
    n_v2 = math.sqrt(sum(c * c for c in v2))
    rho_hat = 0.0 if n_d0 <= _ZERO_NORM_EPS else (n_d1 / n_d0)
    rel_res = 0.0 if n_v2 <= _ZERO_NORM_EPS else (n_d1 / n_v2)
    denom = n_v1 * n_v2
    cos_align = 1.0 if denom <= _ZERO_NORM_EPS else max(-1.0, min(1.0, sum(b * c for b, c in zip(v1, v2)) / denom))
    return rho_hat, rel_res, cos_align


class RiccatiHaltController:
    """Adaptive `K=2` halting controller enforcing `rho_hat < phi^-1` contraction."""

    def __init__(
        self, *, min_k: int = 2, max_k: int = 5, tau_res: float = 0.08,
        tau_cos: float = 0.985, rho_limit: float = DEFAULT_RHO_LIMIT,
    ) -> None:
        if type(min_k) is not int or type(max_k) is not int or min_k < 2 or max_k < min_k:
            raise ValueError(f"require int 2 <= min_k <= max_k, got min_k={min_k!r}, max_k={max_k!r}")
        if not (0.0 < rho_limit < PHI_INV):
            raise ValueError(f"rho_limit must satisfy 0 < rho_limit < phi^-1 ({PHI_INV:.6f}), got {rho_limit!r}")
        if not (math.isfinite(tau_res) and tau_res >= 0.0 and math.isfinite(tau_cos) and -1.0 <= tau_cos <= 1.0):
            raise ValueError("invalid tau_res or tau_cos threshold")
        self.min_k, self.max_k = min_k, max_k
        self.tau_res, self.tau_cos, self.rho_limit = float(tau_res), float(tau_cos), float(rho_limit)

    def _decision(self, k: int, reason: str, rho: float, res: float, cos: float, ok: bool) -> HaltDecision:
        return HaltDecision(
            halted_at_k=k, max_k=self.max_k, reason=reason, rho_hat=round(rho, 6),
            g3_bound=round(g3_sensitivity_bound(rho), 6), rel_residual=round(res, 6),
            cos_align=round(cos, 6), contraction_ok=ok, compute_saved_frac=round((self.max_k - k) / float(self.max_k), 6),
        )

    def evaluate_loop_trajectory(
        self, states: Sequence[Any], *, verified_at_step: Sequence[bool] | None = None
    ) -> HaltDecision:
        """Evaluate `[h_0, h_1, ..., h_K]` and halt at earliest `k >= min_k` satisfying contraction."""
        max_steps = min(len(states) - 1, self.max_k)
        if max_steps < self.min_k:
            raise ValueError(f"trajectory requires at least {self.min_k + 1} states, got {len(states)}")
        if verified_at_step is not None and len(verified_at_step) < max_steps:
            raise ValueError("verified_at_step length must cover trajectory steps")
        last_rho, last_res, last_cos, last_ok = 0.0, 0.0, 1.0, True
        for k in range(1, max_steps + 1):
            if verified_at_step is not None and bool(verified_at_step[k - 1]):
                if k >= 2:
                    last_rho, last_res, last_cos = compute_step_contraction(states[k - 2], states[k - 1], states[k])
                    last_ok = last_rho < self.rho_limit
                return self._decision(k, "VERIFIED_EARLY_HALT", last_rho, last_res, last_cos, last_ok)
            if k < self.min_k:
                continue
            rho, rel_res, cos_align = compute_step_contraction(states[k - 2], states[k - 1], states[k])
            c_ok = rho < self.rho_limit
            last_rho, last_res, last_cos, last_ok = rho, rel_res, cos_align, c_ok
            if c_ok and (rel_res <= self.tau_res or cos_align >= self.tau_cos):
                return self._decision(k, "RICCATI_CONVERGED", rho, rel_res, cos_align, True)
        return self._decision(max_steps, "MAX_K_REACHED" if last_ok else "CONTRACTION_GUARD_MAX_K", last_rho, last_res, last_cos, last_ok)

    def evaluate_repl_turns(self, turn_rewards: Sequence[float], turn_states: Sequence[Any]) -> HaltDecision:
        """Multi-turn Lean REPL controller: halt on `R_lex >= 1.0`, else Riccati contraction."""
        return self.evaluate_loop_trajectory(turn_states, verified_at_step=[float(r) >= 1.0 for r in turn_rewards])
