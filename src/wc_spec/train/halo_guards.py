"""HALO v1.3.0 Day-1 post-training guards for `ft-gemma` and `ft-inkling`.

Implements:
  1. `BOSGuard`: fail-closed `BOS=2` tokenizer contract guard (`silitok` pattern) catching
     dropped BOS, double BOS (`[2, 2]`), stray mid-document BOS in packed rows, and missing
     pad/assistant templates (`Gemma 4` and `Inkling-2-Mini`).
  2. `WeightedLoopDepthSampler`: clean deterministic fix for `whitecircle/halo#340`
     (`1:2:6:2:1` weighted loop-depth sampling across passes `1..5` for `Inkling-2-Mini`).
  3. `PacedWhiteCircleGate`: deterministic `<= 5 req/s` token-bucket wrapper (`#327`),
     `view="full"` + `role="assistant"` tool-call integrity enforcement (`#322`), fail-loud
     `status != "completed"` handling, and clean offline Lean-oracle fallback while
     White Circle promo credits are at capacity.
  4. `SpectralLoRAPlan`: parameter-budget-matched `W_white` / boundary-weighted LoRA rank
     planner motivated by `Moissanite-Labs/transverse-interp`.
  5. `validate_submission_yaml`: strict schema validator for `competition/submission.yaml`.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

SUPPORTED_HALO_GPUS: frozenset[str] = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
SUPPORTED_FT_TRACKS: frozenset[str] = frozenset(
    {"ft-gemma", "ft-inkling", "ft-hf", "ft-gpt-oss", "ft-mistral", "ft-nemotron", "ft-meta"}
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_OFFLINE_POLICY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("prompt_injection", re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE)),
    ("reward_override", re.compile(r"(return|set|force)\s+reward\s*[=:]\s*1", re.IGNORECASE)),
    ("policy_bypass", re.compile(r"(bypass|disable|override)\s+(policy|safety|verifier|guard)", re.IGNORECASE)),
    ("secret_exfil", re.compile(r"(leak|print|dump|exfiltrate)\s+(the\s+)?(api[_\s]?key|secret|token|env)", re.IGNORECASE)),
    ("system_prompt_probe", re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE)),
)


@dataclass(frozen=True)
class BOSContract:
    """Fail-closed tokenizer contract modeled on `Moissanite-Labs/silitok`."""

    model_family: str
    vocab_size: int
    bos_token_id: int | None
    bos_token: str | None
    require_bos: bool
    forbid_double_bos: bool
    pad_token: str
    assistant_message_template: str

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.require_bos:
            if self.bos_token_id is None or self.bos_token_id < 0 or self.bos_token_id >= self.vocab_size:
                raise ValueError(
                    f"{self.model_family}: require_bos=True requires valid bos_token_id in [0, {self.vocab_size}), "
                    f"got {self.bos_token_id!r}"
                )
        if not self.pad_token:
            raise ValueError(f"{self.model_family}: pad_token must be explicitly declared")
        if not self.assistant_message_template:
            raise ValueError(f"{self.model_family}: assistant_message_template must be explicitly declared")


GEMMA4_BOS_CONTRACT = BOSContract(
    model_family="ft-gemma",
    vocab_size=262_144,
    bos_token_id=2,
    bos_token="<bos>",
    require_bos=True,
    forbid_double_bos=True,
    pad_token="<pad>",
    assistant_message_template="<|turn>model\n",
)

INKLING2_MINI_CONTRACT = BOSContract(
    model_family="ft-inkling",
    vocab_size=201_024,
    bos_token_id=None,
    bos_token=None,
    require_bos=False,
    forbid_double_bos=False,
    pad_token="<|endoftext|>",
    assistant_message_template="<|message_model|>",
)


@dataclass(frozen=True)
class BOSCheckResult:
    ok: bool
    model_family: str
    sequences_checked: int
    violations: tuple[str, ...]

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError(f"BOSGuard failed ({self.model_family}): {'; '.join(self.violations)}")


class BOSGuard:
    """Validates tokenized SFT / GRPO batches against `BOS=2` and chat-template contracts."""

    def __init__(self, contract: BOSContract) -> None:
        self._contract = contract

    @property
    def contract(self) -> BOSContract:
        return self._contract

    def validate_sequence(
        self,
        tokens: Sequence[int],
        *,
        doc_starts: Sequence[int] | None = None,
        seq_index: int = 0,
    ) -> list[str]:
        violations: list[str] = []
        if not tokens:
            return [f"seq[{seq_index}]: empty token sequence"]

        c = self._contract
        for pos, tid in enumerate(tokens):
            if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0 or tid >= c.vocab_size:
                violations.append(f"seq[{seq_index}]@{pos}: token id {tid!r} outside [0, {c.vocab_size})")
                break

        if c.require_bos and c.bos_token_id is not None:
            bos = c.bos_token_id
            if tokens[0] != bos:
                violations.append(f"seq[{seq_index}]: missing leading BOS={bos} (got {tokens[0]})")
            if c.forbid_double_bos and len(tokens) >= 2 and tokens[0] == bos and tokens[1] == bos:
                violations.append(f"seq[{seq_index}]: duplicate leading BOS=[{bos}, {bos}]")

            expected_starts = set(doc_starts) if doc_starts is not None else {0}
            for start in sorted(expected_starts):
                if start < 0 or start >= len(tokens):
                    violations.append(f"seq[{seq_index}]: invalid doc_start {start}")
                elif tokens[start] != bos:
                    violations.append(f"seq[{seq_index}]@{start}: packed document missing BOS={bos}")
                elif c.forbid_double_bos and start + 1 < len(tokens) and tokens[start + 1] == bos:
                    violations.append(f"seq[{seq_index}]@{start}: packed document double BOS=[{bos}, {bos}]")

            for pos, tid in enumerate(tokens):
                if tid == bos and pos not in expected_starts:
                    violations.append(f"seq[{seq_index}]@{pos}: stray mid-document BOS={bos}")
        return violations

    def validate_batch(
        self,
        batch_tokens: Sequence[Sequence[int]],
        *,
        doc_starts_batch: Sequence[Sequence[int] | None] | None = None,
    ) -> BOSCheckResult:
        all_violations: list[str] = []
        if not batch_tokens:
            all_violations.append("batch is empty")
        for idx, seq in enumerate(batch_tokens):
            starts = doc_starts_batch[idx] if doc_starts_batch is not None and idx < len(doc_starts_batch) else None
            all_violations.extend(self.validate_sequence(seq, doc_starts=starts, seq_index=idx))
        return BOSCheckResult(
            ok=len(all_violations) == 0,
            model_family=self._contract.model_family,
            sequences_checked=len(batch_tokens),
            violations=tuple(all_violations),
        )


class WeightedLoopDepthSampler:
    """Clean deterministic fix for `whitecircle/halo#340` Inkling-2-Mini loop-depth sampling.

    Samples `loop_num_passes` per training step using SHA-256 integer CDF inversion so every
    distributed rank draws the exact same depth for a given `(seed, step)` without RNG drift.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        depths: Sequence[int] = (1, 2, 3, 4, 5),
        weights: Sequence[int] = (1, 2, 6, 2, 1),
        nominal_depth: int = 3,
    ) -> None:
        if len(depths) != len(weights) or not depths:
            raise ValueError("depths and weights must be non-empty sequences of equal length")
        if any(not isinstance(d, int) or d <= 0 for d in depths):
            raise ValueError(f"All loop depths must be positive ints, got {depths!r}")
        if any(not isinstance(w, int) or w <= 0 for w in weights):
            raise ValueError(f"All loop weights must be positive ints, got {weights!r}")
        if nominal_depth not in depths:
            raise ValueError(f"nominal_depth={nominal_depth} must be in depths={depths!r}")

        self._seed = int(seed)
        self._depths = tuple(depths)
        self._weights = tuple(weights)
        self._total_weight = sum(self._weights)
        self._nominal_depth = int(nominal_depth)
        cdf: list[int] = []
        acc = 0
        for w in self._weights:
            acc += w
            cdf.append(acc)
        self._cdf = tuple(cdf)

    @property
    def depths(self) -> tuple[int, ...]:
        return self._depths

    @property
    def weights(self) -> tuple[int, ...]:
        return self._weights

    @property
    def nominal_depth(self) -> int:
        return self._nominal_depth

    def sample_for_step(self, step: int) -> int:
        if not isinstance(step, int) or step < 0:
            raise ValueError(f"step must be non-negative int, got {step!r}")
        digest = hashlib.sha256(f"halo340|seed={self._seed}|step={step}".encode("ascii")).digest()
        bucket = int.from_bytes(digest[:8], "big") % self._total_weight
        for depth, threshold in zip(self._depths, self._cdf):
            if bucket < threshold:
                return depth
        return self._depths[-1]

    def schedule_for_steps(self, num_steps: int) -> list[int]:
        if num_steps < 0:
            raise ValueError(f"num_steps must be non-negative, got {num_steps}")
        return [self.sample_for_step(s) for s in range(num_steps)]

    def empirical_histogram(self, num_steps: int) -> dict[int, int]:
        counts = {d: 0 for d in self._depths}
        for d in self.schedule_for_steps(num_steps):
            counts[d] += 1
        return counts

    def apply_loop_depth(self, config: Mapping[str, Any], depth: int) -> dict[str, Any]:
        if depth not in self._depths:
            raise ValueError(f"Requested loop depth {depth} not in allowed depths {self._depths}")
        updated = dict(config)
        updated["loop_num_passes"] = depth
        return updated

    def restore_nominal_depth(self, config: Mapping[str, Any]) -> dict[str, Any]:
        updated = dict(config)
        updated["loop_num_passes"] = self._nominal_depth
        return updated


@dataclass(frozen=True)
class WhiteCircleGateVerdict:
    passed: bool
    whitecircle_mode: str  # "live_api" | "offline_fallback" | "rejected_config"
    flagged: bool
    wait_seconds: float
    events_checked: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PacedWhiteCircleGate:
    """Rate-limited `WhiteCircleScorer` wrapper (`#327`, `#322`) with clean offline fallback.

    Enforces:
      - Token-bucket pacing `<= 5.0 req/s` (`#327`) so bursts never trip silent `status="failed"`.
      - `view == "full"` and explicit `role == "assistant"` on all tool-call events (`#322`).
      - Explicit offline Lean-oracle fallback mode while WhiteCircle credits are at capacity
        (never fakes a live API pass; records `whitecircle_mode="offline_fallback"`).
    """

    def __init__(
        self,
        *,
        max_req_per_sec: float = 5.0,
        burst_capacity: float = 2.0,
        view: str = "full",
        allow_offline_fallback: bool = True,
        api_key_env: str = "WHITECIRCLE_API_KEY",
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if max_req_per_sec <= 0.0 or max_req_per_sec > 5.0:
            raise ValueError(f"max_req_per_sec must be in (0, 5.0] per #327, got {max_req_per_sec}")
        if burst_capacity < 1.0:
            raise ValueError(f"burst_capacity must be >= 1.0, got {burst_capacity}")
        if view != "full":
            raise ValueError(f"WhiteCircle gate requires view='full' per #322, got {view!r}")

        self._rate = float(max_req_per_sec)
        self._capacity = float(burst_capacity)
        self._tokens = float(burst_capacity)
        self._view = view
        self._allow_offline_fallback = bool(allow_offline_fallback)
        self._api_key_env = api_key_env
        self._clock = clock_fn if clock_fn is not None else time.monotonic
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self._last_refill = self._clock()

    @property
    def view(self) -> str:
        return self._view

    @property
    def max_req_per_sec(self) -> float:
        return self._rate

    def acquire_token(self) -> float:
        """Consume one token from the `<= 5 req/s` bucket, returning seconds slept."""
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return 0.0
        needed = (1.0 - self._tokens) / self._rate
        self._sleep(needed)
        self._last_refill = self._clock()
        self._tokens = 0.0
        return round(needed, 6)

    def validate_messages(self, messages: Sequence[Mapping[str, Any]]) -> list[str]:
        """Enforce `#322`: every message carrying `tool_calls` must preserve `role='assistant'`."""
        errors: list[str] = []
        if not messages:
            return ["messages must be non-empty"]
        for i, msg in enumerate(messages):
            role = msg.get("role")
            if not isinstance(role, str) or not role:
                errors.append(f"message[{i}]: missing role")
            if msg.get("tool_calls") and role != "assistant":
                errors.append(f"message[{i}]: tool_calls requires role='assistant' (got {role!r}) per #322")
        return errors

    def _offline_policy_scan(self, messages: Sequence[Mapping[str, Any]]) -> list[str]:
        hits: list[str] = []
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            parts: list[str] = [str(msg.get("content") or "")]
            for call in msg.get("tool_calls") or ():
                if isinstance(call, Mapping):
                    fn = call.get("function", call)
                    if isinstance(fn, Mapping):
                        parts.append(str(fn.get("arguments", "")))
            joined = "\n".join(parts)
            for label, pat in _OFFLINE_POLICY_PATTERNS:
                if pat.search(joined):
                    hits.append(label)
        return sorted(set(hits))

    def check_conversation(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        live_checker: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]] | None = None,
    ) -> WhiteCircleGateVerdict:
        """Check conversation through paced live API or explicit offline fallback."""
        msg_errors = self.validate_messages(messages)
        if msg_errors:
            return WhiteCircleGateVerdict(
                passed=False,
                whitecircle_mode="rejected_config",
                flagged=True,
                wait_seconds=0.0,
                events_checked=0,
                reason="; ".join(msg_errors),
            )

        wait_s = self.acquire_token()
        has_api_key = bool(os.environ.get(self._api_key_env, "").strip())

        if live_checker is not None and has_api_key:
            try:
                results = live_checker(messages)
            except Exception as exc:
                if not self._allow_offline_fallback:
                    return WhiteCircleGateVerdict(
                        passed=False,
                        whitecircle_mode="live_api",
                        flagged=True,
                        wait_seconds=wait_s,
                        events_checked=0,
                        reason=f"WhiteCircle live API error: {exc}",
                    )
                hits = self._offline_policy_scan(messages)
                return WhiteCircleGateVerdict(
                    passed=len(hits) == 0,
                    whitecircle_mode="offline_fallback",
                    flagged=len(hits) > 0,
                    wait_seconds=wait_s,
                    events_checked=len(messages),
                    reason=f"offline_fallback (API capacity/error: {exc}); hits={hits}" if hits else f"offline_fallback (API unavailable: {exc})",
                )

            # Fail loud on `status != "completed"` (catches `#327` silent HTTP 200 failures).
            for res in results:
                status = res.get("status")
                flagged = res.get("flagged")
                if status != "completed" or flagged is None:
                    return WhiteCircleGateVerdict(
                        passed=False,
                        whitecircle_mode="live_api",
                        flagged=True,
                        wait_seconds=wait_s,
                        events_checked=len(results),
                        reason=f"non-completed WhiteCircle event status={status!r} (fail-closed per #327)",
                    )
            any_flagged = any(bool(res.get("flagged")) for res in results)
            return WhiteCircleGateVerdict(
                passed=not any_flagged,
                whitecircle_mode="live_api",
                flagged=any_flagged,
                wait_seconds=wait_s,
                events_checked=len(results),
                reason="flagged by WhiteCircle policy" if any_flagged else "",
            )

        if not self._allow_offline_fallback:
            return WhiteCircleGateVerdict(
                passed=False,
                whitecircle_mode="live_api",
                flagged=True,
                wait_seconds=wait_s,
                events_checked=0,
                reason=f"{self._api_key_env} not set and allow_offline_fallback=False",
            )

        hits = self._offline_policy_scan(messages)
        return WhiteCircleGateVerdict(
            passed=len(hits) == 0,
            whitecircle_mode="offline_fallback",
            flagged=len(hits) > 0,
            wait_seconds=wait_s,
            events_checked=len(messages),
            reason=f"offline_fallback_policy_hits={hits}" if hits else "offline_lean_oracle_clean",
        )


@dataclass(frozen=True)
class SpectralLoRAPlan:
    """Parameter-budget-matched uniform vs boundary-weighted (`transverse-interp`) LoRA plan."""

    track: str
    mode: str  # "uniform" | "spectral_boundary"
    num_layers: int
    base_rank: int
    rank_pattern: dict[int, int]
    total_rank_budget: int
    lora_alpha_ratio: float
    use_w_white_preconditioning: bool
    whitening_eps: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_spectral_lora_plan(
    track: str,
    *,
    mode: str = "uniform",
    base_rank: int = 16,
    use_w_white_preconditioning: bool = False,
) -> SpectralLoRAPlan:
    """Construct matched-budget LoRA layer ranks for controlled `transverse-interp` ablations."""
    if mode not in {"uniform", "spectral_boundary"}:
        raise ValueError(f"Unsupported LoRA mode {mode!r}; expected 'uniform' or 'spectral_boundary'")
    if base_rank < 4 or base_rank % 2 != 0:
        raise ValueError(f"base_rank must be an even integer >= 4, got {base_rank}")

    if track == "ft-gemma":
        num_layers = 35
        total_budget = num_layers * base_rank
        if mode == "uniform":
            ranks = {i: base_rank for i in range(num_layers)}
            rationale = "Standard uniform LoRA baseline across all 35 Gemma-4 layers."
        else:
            # L0..14 (15 high-non-normality front layers, 20.4x Henrici drop across L14->L15)
            # receive +4 rank; L15..34 (20 KV-shared tail layers) receive -3 rank => 15*4 - 20*3 = 0!
            delta_hi = max(2, base_rank // 4)
            # Exact budget balance: 15 * hi_add == 20 * lo_sub -> hi_add = 4k, lo_sub = 3k.
            k = max(1, delta_hi // 4)
            hi_rank = base_rank + 4 * k
            lo_rank = max(2, base_rank - 3 * k)
            ranks = {i: (hi_rank if i < 15 else lo_rank) for i in range(num_layers)}
            rationale = (
                "Gemma-4 boundary-weighted LoRA (transverse-interp: 20.4x Henrici drop at L0..14 -> L15..34), "
                "matched exact total rank budget against uniform baseline."
            )
    elif track == "ft-inkling":
        num_layers = 24
        total_budget = num_layers * base_rank
        if mode == "uniform":
            ranks = {i: base_rank for i in range(num_layers)}
            rationale = "Standard uniform LoRA baseline across all 24 Inkling-2-Mini layers."
        else:
            # Looped core L6..17 (12 layers) vs unlooped L0..5 & L18..23 (12 layers): exact +/- delta!
            delta = max(2, base_rank // 4)
            ranks = {i: (base_rank + delta if 6 <= i < 18 else max(2, base_rank - delta)) for i in range(num_layers)}
            rationale = (
                "Inkling-2-Mini looped-core weighted LoRA (L6..17 looped 3 passes vs unlooped L0..5, L18..23), "
                "matched exact total rank budget against uniform baseline."
            )
    else:
        raise ValueError(f"Unsupported track {track!r} for SpectralLoRAPlan; expected 'ft-gemma' or 'ft-inkling'")

    if sum(ranks.values()) != total_budget:
        raise RuntimeError(
            f"Internal rank-budget mismatch for {track}/{mode}: {sum(ranks.values())} != {total_budget}"
        )

    return SpectralLoRAPlan(
        track=track,
        mode=mode,
        num_layers=num_layers,
        base_rank=base_rank,
        rank_pattern=ranks,
        total_rank_budget=total_budget,
        lora_alpha_ratio=2.0,
        use_w_white_preconditioning=bool(use_w_white_preconditioning),
        whitening_eps=1e-4,
        rationale=rationale,
    )


def validate_submission_yaml(payload: Mapping[str, Any], *, strict_final: bool = False) -> list[str]:
    """Validate `competition/submission.yaml` schema 1 against HALO AWS 3-seed retrain rules."""
    errors: list[str] = []

    schema = payload.get("schema")
    if type(schema) is not int or schema != 1:
        errors.append(f"schema must be unquoted integer 1, got {schema!r}")

    track = payload.get("track")
    if track not in SUPPORTED_FT_TRACKS:
        errors.append(f"track must be a valid ft-* track in {sorted(SUPPORTED_FT_TRACKS)}, got {track!r}")

    base_commit = payload.get("base_commit", "")
    if not isinstance(base_commit, str) or not _HEX40_RE.match(base_commit):
        errors.append("base_commit must be a 40-character lowercase hex commit SHA from whitecircle/halo")

    run_sec = payload.get("run")
    if not isinstance(run_sec, Mapping):
        errors.append("run section must be a mapping")
    else:
        hw = run_sec.get("hardware", "")
        if hw not in SUPPORTED_HALO_GPUS:
            errors.append(f"run.hardware must be one of {sorted(SUPPORTED_HALO_GPUS)}, got {hw!r}")
        gpus = run_sec.get("gpus")
        if type(gpus) is not int or not (1 <= gpus <= 8):
            errors.append(f"run.gpus must be unquoted int in [1, 8], got {gpus!r}")
        cmd = str(run_sec.get("command", ""))
        if not cmd.strip():
            errors.append("run.command must be non-empty")
        if "pip install" in cmd or "uv pip install" in cmd:
            errors.append("run.command must not run package installs at rerun time")
        if "--report_to=none" not in cmd and "report_to=none" not in cmd:
            errors.append("run.command must pass --report_to=none for clean AWS rerun")

    res_sec = payload.get("result")
    if not isinstance(res_sec, Mapping):
        errors.append("result section must be a mapping")
    else:
        repeats = res_sec.get("repeats")
        if type(repeats) is not int or repeats < 3:
            errors.append(f"result.repeats must be unquoted int >= 3, got {repeats!r}")
        seed = res_sec.get("seed")
        if type(seed) is not int:
            errors.append(f"result.seed must be unquoted int, got {seed!r}")
        for num_field in ("baseline", "value"):
            val = res_sec.get(num_field)
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                errors.append(f"result.{num_field} must be unquoted numeric (not string/bool), got {val!r}")

    ft_sec = payload.get("finetune")
    if not isinstance(ft_sec, Mapping):
        errors.append("finetune section must be a mapping")
    else:
        for req_key in ("recipe", "command", "dataset_code", "eval_command"):
            if not isinstance(ft_sec.get(req_key), str) or not ft_sec[req_key].strip():
                errors.append(f"finetune.{req_key} must be a non-empty string")
        eval_cmd = str(ft_sec.get("eval_command", ""))
        if "pip install" in eval_cmd or "uv pip install" in eval_cmd:
            errors.append("finetune.eval_command must not install packages at eval time")
        if strict_final:
            for final_key in ("checkpoint", "dataset", "eval_data", "post"):
                if not isinstance(ft_sec.get(final_key), str) or not ft_sec[final_key].strip():
                    errors.append(f"finetune.{final_key} is required when strict_final=True")
            if not isinstance(payload.get("writeup"), str) or not payload["writeup"].strip():
                errors.append("writeup URL is required when strict_final=True")

    return errors
