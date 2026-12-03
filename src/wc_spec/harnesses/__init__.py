"""Pluggable collaborator Lean 4 harness adapter protocol and reference adapters."""

from __future__ import annotations

from wc_spec.harnesses.aletheia_pure_init import (
    AletheiaPureInitAdapter,
    ExternalSubprocessAdapter,
)
from wc_spec.harnesses.protocol import (
    DEFAULT_TOOLCHAIN,
    PURE_INIT_ALLOWED_AXIOMS,
    TASK_SCHEMA_VERSION,
    VERDICT_SCHEMA_VERSION,
    KernelVerdict,
    LeanHarnessAdapter,
    LeanTask,
    ProverAttempt,
    read_attempts_jsonl,
    read_tasks_jsonl,
    run_jsonl_adapter,
    write_verdicts_jsonl,
)

__all__ = [
    "AletheiaPureInitAdapter",
    "DEFAULT_TOOLCHAIN",
    "ExternalSubprocessAdapter",
    "KernelVerdict",
    "LeanHarnessAdapter",
    "LeanTask",
    "PURE_INIT_ALLOWED_AXIOMS",
    "ProverAttempt",
    "TASK_SCHEMA_VERSION",
    "VERDICT_SCHEMA_VERSION",
    "read_attempts_jsonl",
    "read_tasks_jsonl",
    "run_jsonl_adapter",
    "write_verdicts_jsonl",
]
