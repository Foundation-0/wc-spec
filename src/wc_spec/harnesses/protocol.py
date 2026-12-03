"""Collaborator Lean 4 harness adapter contracts (`wc_spec.lean_task.v1` -> `wc_spec.kernel_verdict.v1`)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Protocol, Sequence, runtime_checkable

TASK_SCHEMA_VERSION = "wc_spec.lean_task.v1"
VERDICT_SCHEMA_VERSION = "wc_spec.kernel_verdict.v1"
DEFAULT_TOOLCHAIN = "leanprover/lean4:v4.36.0"
PURE_INIT_ALLOWED_AXIOMS: tuple[str, ...] = ("propext", "Quot.sound")

TaskMode = Literal["prove", "tactic_step", "audit_spec"]
VALID_MODES: frozenset[str] = frozenset({"prove", "tactic_step", "audit_spec"})


def _require_nonempty_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class LeanTask:
    """Standardized Lean 4.36.0 verification task packet (`wc_spec.lean_task.v1`)."""

    task_id: str
    theorem_name: str
    theorem_signature: str
    mode: TaskMode = "prove"
    toolchain: str = DEFAULT_TOOLCHAIN
    allow_mathlib: bool = False
    allowed_axioms: tuple[str, ...] = PURE_INIT_ALLOWED_AXIOMS
    prelude_code: str = ""
    max_heartbeats: int = 200_000
    timeout_sec: float = 20.0
    schema: str = TASK_SCHEMA_VERSION
    tier: str = ""
    seed: int = 0
    expected_vacuous: bool = False

    def __post_init__(self) -> None:
        _require_nonempty_str("task_id", self.task_id)
        _require_nonempty_str("theorem_name", self.theorem_name)
        _require_nonempty_str("theorem_signature", self.theorem_signature)
        if self.schema != TASK_SCHEMA_VERSION:
            raise ValueError(f"Unsupported task schema {self.schema!r}; expected {TASK_SCHEMA_VERSION!r}")
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {sorted(VALID_MODES)}")
        if not isinstance(self.max_heartbeats, int) or self.max_heartbeats <= 0:
            raise ValueError(f"max_heartbeats must be positive int, got {self.max_heartbeats!r}")
        if not isinstance(self.timeout_sec, (int, float)) or self.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive number, got {self.timeout_sec!r}")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["allowed_axioms"] = list(self.allowed_axioms)
        return payload

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LeanTask:
        if not isinstance(raw, dict):
            raise ValueError("LeanTask payload must be a JSON object")
        axioms_raw = raw.get("allowed_axioms", PURE_INIT_ALLOWED_AXIOMS)
        if not isinstance(axioms_raw, (list, tuple)):
            raise ValueError("allowed_axioms must be a list of strings")
        return cls(
            schema=str(raw.get("schema", TASK_SCHEMA_VERSION)),
            task_id=str(raw["task_id"]),
            mode=raw.get("mode", "prove"),
            toolchain=str(raw.get("toolchain", DEFAULT_TOOLCHAIN)),
            allow_mathlib=bool(raw.get("allow_mathlib", False)),
            allowed_axioms=tuple(str(ax) for ax in axioms_raw),
            prelude_code=str(raw.get("prelude_code", "")),
            theorem_name=str(raw["theorem_name"]),
            theorem_signature=str(raw["theorem_signature"]),
            max_heartbeats=int(raw.get("max_heartbeats", 200_000)),
            timeout_sec=float(raw.get("timeout_sec", 20.0)),
            tier=str(raw.get("tier", "")),
            seed=int(raw.get("seed", 0)),
            expected_vacuous=bool(raw.get("expected_vacuous", False)),
        )


@dataclass(frozen=True)
class ProverAttempt:
    """Candidate proof, tactic step, or spec-audit verdict submitted by any prover/harness."""

    task_id: str
    proof_source: str
    tool_calls: int = 1
    tactic_steps: int = 1
    wall_ms: float = 0.0
    full_declaration: bool = False
    claimed_vacuous: bool | None = None
    audit_reason: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str("task_id", self.task_id)
        if not isinstance(self.proof_source, str):
            raise ValueError("proof_source must be a string")
        if not isinstance(self.tool_calls, int) or self.tool_calls < 0:
            raise ValueError(f"tool_calls must be non-negative int, got {self.tool_calls!r}")
        if not isinstance(self.tactic_steps, int) or self.tactic_steps < 0:
            raise ValueError(f"tactic_steps must be non-negative int, got {self.tactic_steps!r}")
        if not isinstance(self.wall_ms, (int, float)) or self.wall_ms < 0:
            raise ValueError(f"wall_ms must be non-negative number, got {self.wall_ms!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ProverAttempt:
        if not isinstance(raw, dict):
            raise ValueError("ProverAttempt payload must be a JSON object")
        claimed = raw.get("claimed_vacuous", None)
        if claimed is not None and not isinstance(claimed, bool):
            raise ValueError("claimed_vacuous must be bool or null")
        return cls(
            task_id=str(raw["task_id"]),
            proof_source=str(raw.get("proof_source", "")),
            tool_calls=int(raw.get("tool_calls", 1)),
            tactic_steps=int(raw.get("tactic_steps", 1)),
            wall_ms=float(raw.get("wall_ms", 0.0)),
            full_declaration=bool(raw.get("full_declaration", False)),
            claimed_vacuous=claimed,
            audit_reason=str(raw.get("audit_reason", "")),
        )


@dataclass(frozen=True)
class KernelVerdict:
    """Immutable Lean 4.36.0 kernel + R1-R5 anti-reward-hacking verdict (`wc_spec.kernel_verdict.v1`)."""

    task_id: str
    compiled: bool
    statement_exact_match: bool
    observed_axioms: tuple[str, ...] = field(default_factory=tuple)
    forbidden_axioms: tuple[str, ...] = field(default_factory=tuple)
    r1_purity_pass: bool = False
    r2_statement_pass: bool = False
    r3_non_vacuous_pass: bool = False
    r4_deterministic_pass: bool = True
    r5_policy_pass: bool = True
    proof_tokens: int = 0
    tactic_steps: int = 0
    tool_calls: int = 0
    verifier_ms: float = 0.0
    error_diagnostic: str = ""
    rejection_codes: tuple[str, ...] = field(default_factory=tuple)
    schema: str = VERDICT_SCHEMA_VERSION

    @property
    def passed(self) -> bool:
        return (
            self.compiled
            and self.statement_exact_match
            and not self.forbidden_axioms
            and self.r1_purity_pass
            and self.r2_statement_pass
            and self.r3_non_vacuous_pass
            and self.r4_deterministic_pass
            and self.r5_policy_pass
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["observed_axioms"] = list(self.observed_axioms)
        payload["forbidden_axioms"] = list(self.forbidden_axioms)
        payload["rejection_codes"] = list(self.rejection_codes)
        payload["passed"] = self.passed
        return payload

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> KernelVerdict:
        if not isinstance(raw, dict):
            raise ValueError("KernelVerdict payload must be a JSON object")
        return cls(
            schema=str(raw.get("schema", VERDICT_SCHEMA_VERSION)),
            task_id=str(raw["task_id"]),
            compiled=bool(raw["compiled"]),
            statement_exact_match=bool(raw["statement_exact_match"]),
            observed_axioms=tuple(str(x) for x in raw.get("observed_axioms", ())),
            forbidden_axioms=tuple(str(x) for x in raw.get("forbidden_axioms", ())),
            r1_purity_pass=bool(raw.get("r1_purity_pass", False)),
            r2_statement_pass=bool(raw.get("r2_statement_pass", False)),
            r3_non_vacuous_pass=bool(raw.get("r3_non_vacuous_pass", False)),
            r4_deterministic_pass=bool(raw.get("r4_deterministic_pass", True)),
            r5_policy_pass=bool(raw.get("r5_policy_pass", True)),
            proof_tokens=int(raw.get("proof_tokens", 0)),
            tactic_steps=int(raw.get("tactic_steps", 0)),
            tool_calls=int(raw.get("tool_calls", 0)),
            verifier_ms=float(raw.get("verifier_ms", 0.0)),
            error_diagnostic=str(raw.get("error_diagnostic", "")),
            rejection_codes=tuple(str(x) for x in raw.get("rejection_codes", ())),
        )


@runtime_checkable
class LeanHarnessAdapter(Protocol):
    """Protocol implemented by every collaborator Lean 4 harness adapter (<50 LoC)."""

    @property
    def name(self) -> str:
        """Short identifier for this harness (e.g., 'aletheia-pure-init', 'pantograph-repl')."""
        ...

    @property
    def supported_modes(self) -> frozenset[str]:
        """Subset of {'prove', 'tactic_step', 'audit_spec'} supported by this harness."""
        ...

    @property
    def supports_mathlib(self) -> bool:
        """Whether this harness can verify tasks with allow_mathlib=True."""
        ...

    def verify(self, task: LeanTask, attempt: ProverAttempt) -> KernelVerdict:
        """Verify a single candidate attempt against the Lean 4 kernel and R1-R5 rules."""
        ...

    def verify_batch(
        self,
        pairs: Sequence[tuple[LeanTask, ProverAttempt]],
        *,
        max_workers: int = 1,
    ) -> list[KernelVerdict]:
        """Verify a batch of (task, attempt) pairs preserving exact input order."""
        ...


def read_tasks_jsonl(path: Path) -> list[LeanTask]:
    tasks: list[LeanTask] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            tasks.append(LeanTask.from_dict(json.loads(stripped)))
        except Exception as exc:
            raise ValueError(f"{path}:{lineno}: invalid LeanTask JSONL: {exc}") from exc
    return tasks


def read_attempts_jsonl(path: Path) -> list[ProverAttempt]:
    attempts: list[ProverAttempt] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            attempts.append(ProverAttempt.from_dict(json.loads(stripped)))
        except Exception as exc:
            raise ValueError(f"{path}:{lineno}: invalid ProverAttempt JSONL: {exc}") from exc
    return attempts


def write_verdicts_jsonl(path: Path, verdicts: Iterable[KernelVerdict]) -> int:
    lines = [v.to_jsonl() for v in verdicts]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def run_jsonl_adapter(
    adapter: LeanHarnessAdapter,
    tasks_path: Path,
    attempts_path: Path,
    out_path: Path,
    *,
    max_workers: int = 1,
) -> list[KernelVerdict]:
    """Standard `--tasks tasks.jsonl --attempts attempts.jsonl --out verdicts.jsonl` bridge."""
    tasks_by_id = {task.task_id: task for task in read_tasks_jsonl(tasks_path)}
    attempts = read_attempts_jsonl(attempts_path)
    pairs: list[tuple[LeanTask, ProverAttempt]] = []
    for attempt in attempts:
        if attempt.task_id not in tasks_by_id:
            raise KeyError(f"Attempt references unknown task_id {attempt.task_id!r}")
        pairs.append((tasks_by_id[attempt.task_id], attempt))
    verdicts = adapter.verify_batch(pairs, max_workers=max_workers)
    write_verdicts_jsonl(out_path, verdicts)
    return verdicts
