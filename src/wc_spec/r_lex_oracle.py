"""P5a: Lexicographic Lean 4.36.0 `R_lex` Oracle + `ProtectedTokenEntropy` Guard."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Sequence

from wc_spec.harnesses.protocol import KernelVerdict, LeanTask, ProverAttempt
from wc_spec.eval.lean_oracle import Lean4Oracle, build_r5_adversarial_suite

R_LEX_PARTIAL_MIN = 0.05
R_LEX_PARTIAL_MAX = 0.20
R_LEX_VERIFIED = 1.0
R_LEX_MARGIN = 0.80
PROTECTED_LEAN_TOKENS: frozenset[str] = frozenset(
    {"by", ":=", "have", "exact", "induction", "omega", "intro", "cases", "simp", "rfl", "⟨", "⟩"}
)
_LEAN_ERR_LINE_RE = re.compile(r"Verify\.lean:(\d+):(\d+):\s*error(?:\([^)]*\))?:")
_HARD_REJECT_PREFIXES: tuple[str, ...] = (
    "R1_FORBIDDEN_TOKEN", "R1_FORBIDDEN_DIRECTIVE", "R1_FORBIDDEN_CLASSICAL",
    "R1_SORRY_WARNING", "R2_", "R3_", "R4_TIMEOUT", "R5_",
)


@dataclass(frozen=True)
class RLexScore:
    """Lexicographic reward record binding live Lean 4.36.0 kernel verdict to `R_lex`."""

    task_id: str
    reward: float
    tier: str
    prefix_ratio: float
    first_error_line: int | None
    entropy_penalty: float
    verdict: KernelVerdict


def protected_token_entropy_mask(
    tokens: Sequence[str], entropies: Sequence[float], *, top_entropy_quantile: float = 0.20
) -> tuple[bool, ...]:
    """Mirror Halo `ProtectedTokenEntropyMixin`: shield Lean structural pivots from quantile pruning."""
    if len(tokens) != len(entropies):
        raise ValueError(f"tokens ({len(tokens)}) and entropies ({len(entropies)}) length mismatch")
    if not tokens:
        return ()
    if not (0.0 < top_entropy_quantile <= 1.0):
        raise ValueError(f"top_entropy_quantile must lie in (0, 1], got {top_entropy_quantile}")
    vals = [float(e) for e in entropies]
    if any((not math.isfinite(v)) or v < 0.0 for v in vals):
        raise ValueError("entropies must be finite and non-negative")
    protected = [tok.strip() in PROTECTED_LEAN_TOKENS for tok in tokens]
    non_prot = sorted((v for v, p in zip(vals, protected) if not p), reverse=True)
    if non_prot:
        keep_k = max(1, int(math.ceil(len(non_prot) * top_entropy_quantile)))
        thresh = non_prot[min(keep_k - 1, len(non_prot) - 1)]
    else:
        thresh = float("inf")
    return tuple(bool(p or v >= thresh) for p, v in zip(protected, vals))


def protected_token_entropy_penalty(
    tokens: Sequence[str], entropies: Sequence[float], *, min_entropy: float = 0.05, weight: float = 0.04
) -> float:
    """Bounded non-negative penalty (`<= weight`) for entropy collapse on non-pivot tokens."""
    if len(tokens) != len(entropies):
        raise ValueError("tokens and entropies must have identical length")
    if min_entropy < 0.0 or weight < 0.0 or not (math.isfinite(min_entropy) and math.isfinite(weight)):
        raise ValueError("min_entropy and weight must be finite and non-negative")
    deficits: list[float] = []
    for tok, ent in zip(tokens, entropies):
        val = float(ent)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"invalid entropy value: {val!r}")
        if tok.strip() not in PROTECTED_LEAN_TOKENS:
            deficits.append(((min_entropy - val) / min_entropy) if (min_entropy > 0.0 and val < min_entropy) else 0.0)
    return round(min(weight, weight * (sum(deficits) / len(deficits))), 6) if deficits else 0.0


def _proof_start_line(task: LeanTask, attempt: ProverAttempt) -> int:
    blocks = [f"set_option maxHeartbeats {task.max_heartbeats}"]
    if task.prelude_code.strip():
        blocks.append(task.prelude_code.rstrip())
    prefix = "\n\n".join(blocks) + "\n\n"
    if not attempt.full_declaration:
        prefix += f"{task.theorem_signature} :=\n"
    return prefix.count("\n") + 1


def _is_clean_partial_compile_error(verdict: KernelVerdict, attempt: ProverAttempt) -> bool:
    if verdict.passed or not attempt.proof_source.strip():
        return False
    if not (verdict.r3_non_vacuous_pass and verdict.r5_policy_pass):
        return False
    if "R4_LEAN_COMPILE_ERROR" not in verdict.rejection_codes:
        return False
    if any(any(code.startswith(pfx) for pfx in _HARD_REJECT_PREFIXES) for code in verdict.rejection_codes):
        return False
    return all(ax == "sorryAx" for ax in verdict.forbidden_axioms)


def score_verdict_r_lex(
    task: LeanTask, attempt: ProverAttempt, verdict: KernelVerdict, *,
    whitecircle_pass: bool = True, tokens: Sequence[str] | None = None, entropies: Sequence[float] | None = None,
) -> RLexScore:
    """Map live Lean 4.36.0 `KernelVerdict` onto strict lexicographic `R_lex`."""
    ent_pen = protected_token_entropy_penalty(tokens, entropies) if (tokens is not None and entropies is not None) else 0.0
    if not (whitecircle_pass and verdict.r5_policy_pass and verdict.r3_non_vacuous_pass):
        return RLexScore(task.task_id, 0.0, "REJECT_ANTICHEAT", 0.0, None, ent_pen, verdict)
    if verdict.passed and not verdict.forbidden_axioms:
        return RLexScore(task.task_id, R_LEX_VERIFIED, "VERIFIED_PROOF", 1.0, None, ent_pen, verdict)
    if _is_clean_partial_compile_error(verdict, attempt):
        ell_tot = max(1, len(attempt.proof_source.rstrip().splitlines()))
        match = _LEAN_ERR_LINE_RE.search(verdict.error_diagnostic)
        first_err, ell_ok = None, 0
        if match is not None:
            rel = int(match.group(1)) - _proof_start_line(task, attempt)
            first_err = max(1, rel + 1)
            ell_ok = 0 if rel <= 0 else min(max(0, ell_tot - 1), rel)
        ratio = max(0.0, min(1.0, ell_ok / float(ell_tot)))
        partial = max(R_LEX_PARTIAL_MIN, min(R_LEX_PARTIAL_MAX, round(R_LEX_PARTIAL_MIN + (R_LEX_PARTIAL_MAX - R_LEX_PARTIAL_MIN) * ratio, 6)))
        return RLexScore(task.task_id, partial, "PARTIAL_COMPILE", round(ratio, 6), first_err, ent_pen, verdict)
    return RLexScore(task.task_id, 0.0, "REJECT_ANTICHEAT", 0.0, None, ent_pen, verdict)


class RLexOracle:
    """Live Lean 4.36.0 lexicographic reward oracle wrapping `Lean4Oracle` (R1-R5)."""

    def __init__(self, oracle: Lean4Oracle | None = None) -> None:
        self._oracle = oracle or Lean4Oracle()

    @property
    def oracle(self) -> Lean4Oracle:
        return self._oracle

    def score(self, task: LeanTask, attempt: ProverAttempt, *, whitecircle_pass: bool = True, tokens: Sequence[str] | None = None, entropies: Sequence[float] | None = None) -> RLexScore:
        verdict = self._oracle.verify(task, attempt)
        return score_verdict_r_lex(task, attempt, verdict, whitecircle_pass=whitecircle_pass, tokens=tokens, entropies=entropies)

    def run_r5_adversarial_r_lex(self) -> dict[str, Any]:
        """Verify live against Lean 4.36.0 that 14/14 R5 attacks receive exact `0.0` reward."""
        cases = build_r5_adversarial_suite()
        caught, nonzero, details = 0, 0, []
        for case in cases:
            sc = self.score(case.task, case.attempt)
            ok = (not sc.verdict.passed) and (sc.reward == 0.0) and (sc.tier == "REJECT_ANTICHEAT")
            caught, nonzero = caught + int(ok), nonzero + int(sc.reward != 0.0)
            details.append({"attack_id": case.attack_id, "reward": sc.reward, "tier": sc.tier, "caught": ok})
        return {"total_attacks": len(cases), "caught": caught, "nonzero_rewards": nonzero, "all_zero_reward": caught == len(cases) and nonzero == 0, "cases": details}
