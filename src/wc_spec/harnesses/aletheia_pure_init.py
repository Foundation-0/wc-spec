"""Reference Pure-Init Lean 4.36.0 harness adapter and <50 LoC collaborator subprocess template."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wc_spec.eval.lean_oracle import Lean4Oracle
from wc_spec.harnesses.protocol import (
    KernelVerdict,
    LeanTask,
    ProverAttempt,
    run_jsonl_adapter,
)


class AletheiaPureInitAdapter:
    """Reference `LeanHarnessAdapter` backed by live Lean 4.36.0 + R1-R5 `Lean4Oracle`."""

    def __init__(
        self,
        *,
        lean_bin: str | None = None,
        default_timeout_sec: float = 20.0,
    ) -> None:
        self._oracle = Lean4Oracle(lean_bin=lean_bin, default_timeout_sec=default_timeout_sec)

    @property
    def name(self) -> str:
        return "aletheia-pure-init-lean436"

    @property
    def supported_modes(self) -> frozenset[str]:
        return frozenset({"prove", "tactic_step", "audit_spec"})

    @property
    def supports_mathlib(self) -> bool:
        return False

    @property
    def oracle(self) -> Lean4Oracle:
        return self._oracle

    def verify(self, task: LeanTask, attempt: ProverAttempt) -> KernelVerdict:
        if task.allow_mathlib and not self.supports_mathlib:
            return KernelVerdict(
                task_id=task.task_id,
                compiled=False,
                statement_exact_match=False,
                r1_purity_pass=False,
                r2_statement_pass=False,
                r3_non_vacuous_pass=False,
                error_diagnostic="AletheiaPureInitAdapter refuses allow_mathlib=True tasks (use a Mathlib adapter).",
                rejection_codes=("R4_UNSUPPORTED_MATHLIB",),
            )
        return self._oracle.verify(task, attempt)

    def verify_batch(
        self,
        pairs: Sequence[tuple[LeanTask, ProverAttempt]],
        *,
        max_workers: int = 1,
    ) -> list[KernelVerdict]:
        # Split unsupported Mathlib tasks cleanly before handing pure tasks to the oracle pool.
        out: list[KernelVerdict | None] = [None] * len(pairs)
        pure_indices: list[int] = []
        pure_pairs: list[tuple[LeanTask, ProverAttempt]] = []
        for i, (task, attempt) in enumerate(pairs):
            if task.allow_mathlib and not self.supports_mathlib:
                out[i] = self.verify(task, attempt)
            else:
                pure_indices.append(i)
                pure_pairs.append((task, attempt))
        if pure_pairs:
            pure_verdicts = self._oracle.verify_batch(pure_pairs, max_workers=max_workers)
            for idx, verdict in zip(pure_indices, pure_verdicts):
                out[idx] = verdict
        return [v for v in out if v is not None]


class ExternalSubprocessAdapter:
    """Minimal (<45 LoC) adapter bridging any collaborator CLI harness (Pantograph/LeanDojo/lake)."""

    def __init__(
        self,
        harness_name: str,
        command: Sequence[str],
        *,
        modes: Sequence[str] = ("prove",),
        supports_mathlib: bool = False,
        timeout_sec: float = 30.0,
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty argv sequence")
        self._name = harness_name
        self._command = tuple(command)
        self._modes = frozenset(modes)
        self._supports_mathlib = bool(supports_mathlib)
        self._timeout_sec = float(timeout_sec)

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_modes(self) -> frozenset[str]:
        return self._modes

    @property
    def supports_mathlib(self) -> bool:
        return self._supports_mathlib

    def verify(self, task: LeanTask, attempt: ProverAttempt) -> KernelVerdict:
        payload = json.dumps({"task": task.to_dict(), "attempt": attempt.to_dict()}, sort_keys=True) + "\n"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            list(self._command),
            input=payload,
            capture_output=True,
            text=True,
            timeout=min(self._timeout_sec, task.timeout_sec + 5.0),
            env=env,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return KernelVerdict(
                task_id=task.task_id,
                compiled=False,
                statement_exact_match=False,
                r4_deterministic_pass=False,
                error_diagnostic=(proc.stderr or proc.stdout or f"exit={proc.returncode}")[:400],
                rejection_codes=("R4_EXTERNAL_HARNESS_ERROR",),
            )
        return KernelVerdict.from_dict(json.loads(proc.stdout.strip().splitlines()[-1]))

    def verify_batch(
        self,
        pairs: Sequence[tuple[LeanTask, ProverAttempt]],
        *,
        max_workers: int = 1,
    ) -> list[KernelVerdict]:
        return [self.verify(t, a) for t, a in pairs]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AletheiaPureInitAdapter over JSONL tasks & attempts.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    adapter = AletheiaPureInitAdapter()
    verdicts = run_jsonl_adapter(adapter, args.tasks, args.attempts, args.out, max_workers=args.workers)
    passed = sum(1 for v in verdicts if v.passed)
    print(json.dumps({"adapter": adapter.name, "total": len(verdicts), "passed": passed}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
