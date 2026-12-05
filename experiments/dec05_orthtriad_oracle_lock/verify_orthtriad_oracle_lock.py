#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic verifier for the 38/38 Pure-Init Lean 4.36.0 OrthTriad Oracle-Lock bundle.

Runs P435 G1..G6 + P438 C1/C2/C4 anti-bypass guards, 16 R5 negative controls, and
(by default) isolated temp-dir live Lean 4.36.0 `lake build` + `leanchecker --fresh RC=0`
+ `VerifyAxioms.lean` (`38/38` literal `[]` axioms) while keeping `.lake=0` in git.

Safe under `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error` (`0` bare asserts).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BUNDLE_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wc_spec.eval.oracle_lock_p435_p438 import (  # noqa: E402
    OracleLockError,
    canonical_json_bytes,
    verify_orthtriad_bundle,
)

PINNED_BUNDLE_DIGESTS: dict[str, str] = {
    "CausalEndocrineGate.lean": "ce694fd821154b18ca38d0815d0aa1b14a94f870e88815e9c1baa0223c1cb5d4",
    "MultiChannelQSIContraction.lean": "07ebb952f55058b78312c0e85ae6dadd302ee859865096fe14b4f7af4b285ae4",
    "QuorumQuenchingSafety.lean": "35bac7942f53fd92d7a6ff674ad83193ed005387ce338538d17fa69e64df68a0",
    "VerifyAxioms.lean": "c09bf5eea282b2312656a3d6bdc525bd10d55a94debf423db0f7ccf5f631e26b",
    "lake-manifest.json": "910eeb5dc6a5569dd0671a12eda65b4de95a816a475424f9b4c66c467f09ace8",
    "lakefile.toml": "d1344ad200002b527fcc169a68cdd19a5af90e906a9bd260a66407bf32348cd0",
    "lean-toolchain": "582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a",
}


def run_check(*, live_lean: bool = True, write_verdict: Path | None = None) -> dict[str, Any]:
    verdict = verify_orthtriad_bundle(BUNDLE_DIR, PINNED_BUNDLE_DIGESTS, live_lean=live_lean)
    if write_verdict is not None:
        write_verdict.write_bytes(canonical_json_bytes(verdict))
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify 38/38 Lean 4.36.0 OrthTriad Oracle-Lock bundle.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        default=True,
        help="Run full G1..G6 + R5 + isolated live Lean 4.36.0 build/leanchecker/VerifyAxioms (default).",
    )
    mode.add_argument(
        "--static-only",
        action="store_true",
        help="Run static G1..G6 + R5 without invoking live Lean (marks live_lean_verified=false).",
    )
    parser.add_argument(
        "--write-verdict",
        type=Path,
        default=None,
        help="Optional path to write canonical STAGE1_VERDICT.json.",
    )
    args = parser.parse_args(argv)
    live_lean = not bool(args.static_only)
    try:
        verdict = run_check(live_lean=live_lean, write_verdict=args.write_verdict)
    except OracleLockError as exc:
        err_obj = {"overall_pass": False, "error_code": exc.code, "error_message": exc.message}
        sys.stdout.write(json.dumps(err_obj, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(verdict).decode("utf-8"))
    return 0 if verdict.get("overall_pass") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
