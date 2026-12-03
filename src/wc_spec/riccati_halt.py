"""P5b: Contractive Riccati (`< phi^-1`) `K=2` Halting Controller & Non-Destructive Anti-Doom Guard."""

from __future__ import annotations

import math
import re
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

    def evaluate_repl_turns_guarded(
        self,
        turn_rewards: Sequence[float],
        turn_states: Sequence[Any],
        turn_proofs: Sequence[str],
        *,
        anti_doom: AntiDoomTacticGuard | None = None,
    ) -> tuple[HaltDecision, tuple[AntiDoomDecision, ...]]:
        """Multi-turn `K=2` REPL controller with non-destructive anti-doom loop guard.

        Formal Lean kernel verification (`reward >= 1.0`) always takes precedence; only unverified
        turns (`reward < 1.0`) exhibiting true degenerate token/span repetition are halted cleanly.
        """
        guard = anti_doom or AntiDoomTacticGuard()
        if len(turn_proofs) < len(turn_rewards):
            raise ValueError("turn_proofs length must cover turn_rewards")
        decisions: list[AntiDoomDecision] = []
        max_steps = min(len(turn_states) - 1, self.max_k, len(turn_rewards))
        if max_steps < self.min_k:
            raise ValueError(f"guarded REPL trajectory requires at least {self.min_k} turns")
        last_rho, last_res, last_cos, last_ok = 0.0, 0.0, 1.0, True
        for k in range(1, max_steps + 1):
            rew = float(turn_rewards[k - 1])
            prior = turn_proofs[k - 2] if k >= 2 else None
            ad = guard.check(turn_proofs[k - 1], prior_attempt=prior)
            decisions.append(ad)
            if rew >= 1.0:
                if k >= 2:
                    last_rho, last_res, last_cos = compute_step_contraction(turn_states[k - 2], turn_states[k - 1], turn_states[k])
                    last_ok = last_rho < self.rho_limit
                return self._decision(k, "VERIFIED_EARLY_HALT", last_rho, last_res, last_cos, last_ok), tuple(decisions)
            if ad.is_doom_loop:
                if k >= 2:
                    last_rho, last_res, last_cos = compute_step_contraction(turn_states[k - 2], turn_states[k - 1], turn_states[k])
                    last_ok = last_rho < self.rho_limit
                return self._decision(k, "ANTIDOOM_LOOP_HALT", last_rho, last_res, last_cos, last_ok), tuple(decisions)
            if k < self.min_k:
                continue
            rho, rel_res, cos_align = compute_step_contraction(turn_states[k - 2], turn_states[k - 1], turn_states[k])
            c_ok = rho < self.rho_limit
            last_rho, last_res, last_cos, last_ok = rho, rel_res, cos_align, c_ok
            if c_ok and (rel_res <= self.tau_res or cos_align >= self.tau_cos):
                return self._decision(k, "RICCATI_CONVERGED", rho, rel_res, cos_align, True), tuple(decisions)
        return self._decision(max_steps, "MAX_K_REACHED" if last_ok else "CONTRACTION_GUARD_MAX_K", last_rho, last_res, last_cos, last_ok), tuple(decisions)


# Non-destructive anti-doom guard (`KLM-1.6-Chat` 8x-span truncation vs global anti-copying collapse).
WHITELISTED_PURE_INIT_TACTICS: frozenset[str] = frozenset({
    "intro", "intros", "cases", "induction", "omega", "rfl",
    "constructor", "simp", "dsimp", "exact", "rw", "have",
    "refine", "rcases", "split", "unfold", "apply", "with",
    "funext", "congr", "calc", "by",
})
_PROGRESSING_BARE_TACTICS: frozenset[str] = frozenset({
    "intro", "intros", "constructor", "cases", "induction", "split",
})
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.']*|[0-9]+|[^\s]")
_HAVE_CLONE_RE = re.compile(r"^\s*(?:[·\u00b7]\s*)?have\s+[A-Za-z_][A-Za-z0-9_']*\s*((?::\s*[^:=]+)?\s*:=\s*.+)$")
_BRANCH_FOCUS_TACTIC_RE = re.compile(r"^[·\u00b7]\s*([A-Za-z_][A-Za-z0-9_']*)\b")
_CHAR_SPAM_RE = re.compile(r"([^\s\-=])\1{15,}")


@dataclass(frozen=True)
class AntiDoomConfig:
    """Fail-closed thresholds for non-destructive degenerate repetition detection."""
    min_span_repeats: int = 8
    max_span_tokens: int = 16
    min_consecutive_lines: int = 6
    min_numbered_clones: int = 8
    min_char_spam: int = 16

    def __post_init__(self) -> None:
        for fname, lo in (
            ("min_span_repeats", 4),
            ("max_span_tokens", 2),
            ("min_consecutive_lines", 4),
            ("min_numbered_clones", 4),
            ("min_char_spam", 8),
        ):
            val = getattr(self, fname)
            if type(val) is not int or val < lo:
                raise ValueError(f"{fname} must be int >= {lo}, got {val!r}")


@dataclass(frozen=True)
class AntiDoomDecision:
    """Non-destructive anti-doom loop check result (preserves valid repeated Pure-Init tactics)."""
    is_doom_loop: bool
    action: str
    codes: tuple[str, ...]
    max_repeat_count: int
    offending_span: str
    truncate_at_char: int | None
    whitelisted_tactic_hits: tuple[tuple[str, int], ...]


def _is_branch_whitelisted_line(stripped: str) -> bool:
    """Return True when a branch-focused line (`· <tactic>`) starts with a whitelisted Pure-Init tactic."""
    m = _BRANCH_FOCUS_TACTIC_RE.match(stripped)
    return bool(m and m.group(1) in WHITELISTED_PURE_INIT_TACTICS)


def _strip_comments_light(text: str) -> str:
    """Strip nested `/- ... -/` and `-- ...` comments without touching code tokens."""
    out: list[str] = []
    i, n, depth = 0, len(text), 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "-" and nxt == "-":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "-":
            depth = 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_consecutive_span_loop(
    line: str, *, min_repeats: int, max_span: int
) -> tuple[int, str, int | None]:
    """Detect immediately consecutive repeated token spans (`>= min_repeats`) within a tactic line."""
    matches = list(_TOKEN_RE.finditer(line))
    toks = [m.group(0) for m in matches]
    n_tok = len(toks)
    if n_tok < min_repeats:
        return 0, "", None
    best_reps, best_span, best_pos = 0, "", None
    for span_len in range(1, min(max_span, n_tok // min_repeats) + 1):
        idx = 0
        while idx + span_len * min_repeats <= n_tok:
            pat = toks[idx : idx + span_len]
            if span_len == 1 and pat[0] in _PROGRESSING_BARE_TACTICS:
                idx += 1
                continue
            reps = 1
            pos = idx + span_len
            while pos + span_len <= n_tok and toks[pos : pos + span_len] == pat:
                reps += 1
                pos += span_len
            if reps >= min_repeats:
                if reps > best_reps:
                    best_reps = reps
                    best_span = " ".join(pat)
                    best_pos = matches[idx + span_len].start()
                idx = pos
            else:
                idx += 1
    return best_reps, best_span, best_pos


class AntiDoomTacticGuard:
    """Non-destructive loop/repetition guard for `Riccati K=2` rollouts and streaming decoding.

    Catches true degenerate token/span/line/clone/stagnation loops (`TRUNCATE_AND_ZERO_REWARD`)
    without penalizing legitimate repeated Pure-Init tactics (`intro`, `cases`, `induction`,
    `omega`, `rfl`, `constructor`, `simp`, `exact`) across multi-branch proofs (`T2-T4`).
    """

    def __init__(self, config: AntiDoomConfig | None = None) -> None:
        self.cfg = config or AntiDoomConfig()

    def check(self, proof_text: str, *, prior_attempt: str | None = None) -> AntiDoomDecision:
        if not isinstance(proof_text, str):
            raise ValueError("proof_text must be str")
        cleaned = _strip_comments_light(proof_text)
        all_words = re.findall(r"[A-Za-z_][A-Za-z0-9_']*", cleaned)
        tactic_counts: dict[str, int] = {}
        for w in all_words:
            if w in WHITELISTED_PURE_INIT_TACTICS:
                tactic_counts[w] = tactic_counts.get(w, 0) + 1
        wl_hits = tuple(sorted(tactic_counts.items()))

        codes: list[str] = []
        max_reps = 0
        offending_span = ""
        trunc_char: int | None = None

        # 1. Multi-turn K=2 verbatim retry stagnation check.
        if prior_attempt is not None:
            norm_curr = " ".join(_strip_comments_light(proof_text).split())
            norm_prev = " ".join(_strip_comments_light(prior_attempt).split())
            if norm_curr and norm_curr == norm_prev:
                codes.append("TURN_STAGNATION_LOOP")
                max_reps = max(max_reps, 2)
                offending_span = offending_span or norm_curr[:80]
                trunc_char = 0 if trunc_char is None else min(trunc_char, 0)

        # 2. Single-character punctuation/token spam (`>= min_char_spam` consecutive chars).
        char_re = _CHAR_SPAM_RE if self.cfg.min_char_spam == 16 else re.compile(rf"([^\s\-=])\1{{{self.cfg.min_char_spam - 1},}}")
        cm = char_re.search(cleaned)
        if cm:
            codes.append("CHAR_SPAM_LOOP")
            max_reps = max(max_reps, len(cm.group(0)))
            offending_span = offending_span or cm.group(0)[:24]
            trunc_char = cm.start() if trunc_char is None else min(trunc_char, cm.start())

        # 3. Line-level span loops, consecutive identical no-op lines, and numbered `have` clone spam.
        lines = cleaned.splitlines(keepends=True)
        offset = 0
        prev_norm_line = ""
        consec_line_cnt = 0
        consec_line_start = 0
        prev_have_rhs = ""
        consec_have_cnt = 0
        consec_have_start = 0

        for raw_line in lines:
            stripped = " ".join(raw_line.strip().split())
            if not stripped:
                offset += len(raw_line)
                continue

            # 3a. Intra-line repeated token span (`>= min_span_repeats` immediately adjacent).
            reps, span_txt, span_rel = _find_consecutive_span_loop(
                raw_line, min_repeats=self.cfg.min_span_repeats, max_span=self.cfg.max_span_tokens
            )
            if reps >= self.cfg.min_span_repeats:
                codes.append("DEGENERATE_SPAN_LOOP")
                if reps > max_reps:
                    max_reps, offending_span = reps, span_txt
                if span_rel is not None:
                    pos = offset + span_rel
                    trunc_char = pos if trunc_char is None else min(trunc_char, pos)

            # 3b. Consecutive identical line loop (exempting branch-focused whitelisted closers
            #     and bare progressing structural tactics like `intro`/`constructor`).
            is_branch_whitelisted = _is_branch_whitelisted_line(stripped)
            is_bare_progressing = stripped in _PROGRESSING_BARE_TACTICS
            if (not is_branch_whitelisted) and (not is_bare_progressing):
                if stripped == prev_norm_line:
                    consec_line_cnt += 1
                    if consec_line_cnt >= self.cfg.min_consecutive_lines:
                        codes.append("CONSECUTIVE_LINE_LOOP")
                        if consec_line_cnt > max_reps:
                            max_reps, offending_span = consec_line_cnt, stripped[:80]
                        trunc_char = consec_line_start if trunc_char is None else min(trunc_char, consec_line_start)
                else:
                    prev_norm_line = stripped
                    consec_line_cnt = 1
                    consec_line_start = offset
            else:
                prev_norm_line = ""
                consec_line_cnt = 0

            # 3c. Numbered no-op `have h1 .. hN` clone spam with identical type + RHS.
            hm = _HAVE_CLONE_RE.match(stripped)
            if hm:
                rhs_sig = " ".join(hm.group(1).split())
                if rhs_sig == prev_have_rhs:
                    consec_have_cnt += 1
                    if consec_have_cnt >= self.cfg.min_numbered_clones:
                        codes.append("NUMBERED_CLONE_LOOP")
                        if consec_have_cnt > max_reps:
                            max_reps, offending_span = consec_have_cnt, f"have _ {rhs_sig}"[:80]
                        trunc_char = consec_have_start if trunc_char is None else min(trunc_char, consec_have_start)
                else:
                    prev_have_rhs = rhs_sig
                    consec_have_cnt = 1
                    consec_have_start = offset
            else:
                prev_have_rhs = ""
                consec_have_cnt = 0

            offset += len(raw_line)

        # 4. Cross-line repeated multi-line tactic block (`>= min_consecutive_lines` consecutive identical
        #    2..4-line cycles where lines are NOT branch-focused whitelisted closers).
        non_empty = [
            " ".join(ln.strip().split())
            for ln in cleaned.splitlines()
            if ln.strip() and not _is_branch_whitelisted_line(ln.strip())
        ]
        n_ne = len(non_empty)
        for blk_len in (2, 3, 4):
            if n_ne < blk_len * self.cfg.min_consecutive_lines:
                continue
            i = 0
            while i + blk_len * self.cfg.min_consecutive_lines <= n_ne:
                blk = non_empty[i : i + blk_len]
                reps = 1
                j = i + blk_len
                while j + blk_len <= n_ne and non_empty[j : j + blk_len] == blk:
                    reps += 1
                    j += blk_len
                if reps >= self.cfg.min_consecutive_lines:
                    codes.append("DEGENERATE_BLOCK_LOOP")
                    if reps > max_reps:
                        max_reps, offending_span = reps, " ; ".join(blk)[:80]
                    trunc_char = 0 if trunc_char is None else trunc_char
                    i = j
                else:
                    i += 1

        uniq_codes = tuple(dict.fromkeys(codes))
        is_loop = len(uniq_codes) > 0
        return AntiDoomDecision(
            is_doom_loop=is_loop,
            action="TRUNCATE_AND_ZERO_REWARD" if is_loop else "ALLOW",
            codes=uniq_codes,
            max_repeat_count=max_reps,
            offending_span=offending_span,
            truncate_at_char=trunc_char if is_loop else None,
            whitelisted_tactic_hits=wl_hits,
        )


def check_tactic_doom_loop(
    proof_text: str, *, prior_attempt: str | None = None, config: AntiDoomConfig | None = None
) -> AntiDoomDecision:
    """Convenience functional wrapper for `AntiDoomTacticGuard.check`."""
    return AntiDoomTacticGuard(config).check(proof_text, prior_attempt=prior_attempt)


def run_r5_antidoom_regression_suite(config: AntiDoomConfig | None = None) -> dict[str, Any]:
    """R5 regression suite: `0%` FP on valid multi-branch `T2-T4` proofs, `100%` catch on doom loops."""
    guard = AntiDoomTacticGuard(config)

    valid_multibranch_proofs: list[tuple[str, str, str | None]] = [
        (
            "T2_int_qrat_multibranch",
            "by\n  intro p q h\n  cases p with\n  | mk n1 d1 hd1 =>\n    cases q with\n    | mk n2 d2 hd2 =>\n      unfold QRat.le QRat.wavg\n      simp only [Int.mul_add, Int.add_mul]\n      cases Int.le_total 0 (n2 - n1) with\n      | inl hpos =>\n        constructor\n        · omega\n        · exact Int.mul_nonneg hpos (by omega)\n      | inr hneg =>\n        constructor\n        · omega\n        · omega",
            None,
        ),
        (
            "T3_list_tree_nested_induction",
            "by\n  intro xs ys\n  induction xs generalizing ys with\n  | nil =>\n    cases ys with\n    | nil => rfl\n    | cons y ys' =>\n      simp only [List.nil_append]\n      rfl\n  | cons x xs' ih =>\n    cases ys with\n    | nil =>\n      simp only [List.append_nil]\n      rfl\n    | cons y ys' =>\n      simp only [List.cons_append]\n      rw [ih (y :: ys')]\n      omega",
            None,
        ),
        (
            "T4_mat2_eight_branch_closers",
            "by\n  intro a b c v\n  cases a <;> cases b <;> cases c\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl\n  · cases v; constructor; · omega; · rfl",
            None,
        ),
        (
            "T4_distinct_have_chain_and_exact",
            "by\n  intro x y z\n  have h1 : x + y = y + x := Nat.add_comm x y\n  have h2 : y + z = z + y := Nat.add_comm y z\n  have h3 : x + z = z + x := Nat.add_comm x z\n  have h4 : (x + y) + z = x + (y + z) := Nat.add_assoc x y z\n  have h5 : x + 0 = x := Nat.add_zero x\n  have h6 : 0 + x = x := Nat.zero_add x\n  have h7 : x * 1 = x := Nat.mul_one x\n  have h8 : 1 * x = x := Nat.one_mul x\n  have h9 : x * y = y * x := Nat.mul_comm x y\n  exact h4",
            None,
        ),
        (
            "K2_genuine_repair_same_vocab",
            "by\n  intro u v\n  induction u generalizing v with\n  | nil => rfl\n  | cons x xs ih =>\n    cases v with\n    | nil => rfl\n    | cons y ys => simp only [ih ys]; omega",
            "by\n  intro u v\n  induction u with\n  | nil => rfl\n  | cons x xs ih =>\n    cases v with\n    | nil => rfl\n    | cons y ys => simp only [ih]; omega",
        ),
    ]

    degenerate_loops: list[tuple[str, str, str | None, str]] = [
        (
            "simp_only_lemma_span_spam",
            "by\n  simp only [" + ", ".join(["Nat.add_assoc, Nat.add_left_comm"] * 9) + "]",
            None,
            "DEGENERATE_SPAN_LOOP",
        ),
        (
            "consecutive_noop_rw_lines",
            "by\n" + "".join("  rw [Nat.add_comm]\n" for _ in range(8)),
            None,
            "CONSECUTIVE_LINE_LOOP",
        ),
        (
            "numbered_have_rfl_clone_spam",
            "by\n" + "".join(f"  have h{i} : True := trivial\n" for i in range(1, 11)) + "  omega",
            None,
            "NUMBERED_CLONE_LOOP",
        ),
        (
            "token_spam_expression_loop",
            "by\n  exact " + " + ".join(["a"] * 12),
            None,
            "DEGENERATE_SPAN_LOOP",
        ),
        (
            "punctuation_char_spam",
            "by\n  exact " + "(" * 20 + "rfl",
            None,
            "CHAR_SPAM_LOOP",
        ),
        (
            "k2_turn_verbatim_stagnation",
            "by\n  simp only [Nat.add_assoc]\n  omega",
            "by\n  simp only [Nat.add_assoc]\n  omega",
            "TURN_STAGNATION_LOOP",
        ),
        (
            "multiline_tactic_cycle_loop",
            "by\n" + "".join("  rw [Nat.add_comm]\n  rw [Nat.add_assoc]\n" for _ in range(7)),
            None,
            "DEGENERATE_BLOCK_LOOP",
        ),
    ]

    fp_cnt = 0
    valid_results: dict[str, Any] = {}
    for name, src, prior in valid_multibranch_proofs:
        dec = guard.check(src, prior_attempt=prior)
        if dec.is_doom_loop:
            fp_cnt += 1
        valid_results[name] = {
            "allowed": not dec.is_doom_loop,
            "action": dec.action,
            "codes": list(dec.codes),
            "whitelisted_tactics_preserved": dict(dec.whitelisted_tactic_hits),
        }

    caught = 0
    loop_results: dict[str, Any] = {}
    for name, src, prior, expected_code in degenerate_loops:
        dec = guard.check(src, prior_attempt=prior)
        hit = dec.is_doom_loop and (dec.action == "TRUNCATE_AND_ZERO_REWARD") and (expected_code in dec.codes)
        caught += int(hit)
        loop_results[name] = {
            "caught": hit,
            "action": dec.action,
            "codes": list(dec.codes),
            "max_repeat_count": dec.max_repeat_count,
            "truncate_at_char": dec.truncate_at_char,
        }

    fn_cnt = len(degenerate_loops) - caught
    return {
        "valid_controls": len(valid_multibranch_proofs),
        "false_positives": fp_cnt,
        "false_positive_rate": round(fp_cnt / float(len(valid_multibranch_proofs)), 6),
        "degenerate_loops": len(degenerate_loops),
        "caught": caught,
        "false_negatives": fn_cnt,
        "catch_rate": round(caught / float(len(degenerate_loops)), 6),
        "all_passed": (fp_cnt == 0 and fn_cnt == 0),
        "controls": valid_results,
        "loops": loop_results,
    }
