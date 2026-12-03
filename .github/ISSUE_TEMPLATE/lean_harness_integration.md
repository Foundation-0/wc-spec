---
name: Lean Harness Integration
about: Register a collaborator Lean 4 harness, proof dataset, or verifier adapter for SFT/RLVR training & eval
title: "[Lean Harness] "
labels: enhancement
assignees: ""
---

## Harness Overview
- **Author / Maintainer:** <!-- @github-handle -->
- **Lean Toolchain Version:** <!-- e.g., leanprover/lean4:v4.36.0 -->
- **Imports / Dependencies:** <!-- Pure-Init (packages=[]) vs Mathlib / external Lake packages -->
- **Repository / Package Link (if public):** <!-- URL and SPDX license -->

## Capabilities & Interface
- **Execution Mode:** <!-- batch lake build / persistent REPL / Pantograph / standalone lean --stdin -->
- **Throughput & Parallelism (CPU cores / container):** <!-- proofs/sec, memory footprint per worker -->
- **Outputs Returned:** <!-- pass/fail, error diagnostics, tactic state, Lean.collectAxioms list, proof token count -->

## Compatibility with `R1–R5` Gate
- [ ] Runs `Lean.collectAxioms` (or strict static + kernel check) to catch `sorryAx`, `Classical.choice` (if disallowed), `native_decide`, and `unsafe`
- [ ] Verifies exact theorem statement AST equality against the target goal (blocks goal-rewriting / vacuity)
- [ ] Supports adapter JSONL schema (`docs/EVAL_AND_CONTAMINATION_PROTOCOL.md`)
- [ ] Tested deterministic replay with fixed timeout and zero network access inside sandbox

## Proposed Integration Plan
<!-- Describe how this harness contributes training trajectories (SFT), RLVR verifier workers (Modal/Baseten), or unseen eval problems. -->
