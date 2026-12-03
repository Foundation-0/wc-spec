# Preregistration: Round 01 — Day-1 Live Modal `1x H100` Zero-Shot vs 1-Seed LoRA SFT Baseline

> **Repository:** `Foundation-0/wc-spec` (`ft-gemma` track)
> **Anchored Commit:** `ea81084b0f07` (building on `282b8f1`)
> **Backfill Note:** Retrospectively structured into `weft-loom` experiment format from committed Day-1 artifacts (`results/DAY1_MODAL_FT_SMOKE.md` and `results/day1_modal_ft_metrics.json`, SHA-256 `f6ce4c9b40292f69eaae04028ed30d1bc2dc61fbae97e32c1353a28b384b0549`) with zero retroactive metric edits (`UTC 2026-12-03T06:33Z`).
> **Hardware & Budget Cap:** Remote Modal `1x NVIDIA H100 80GB HBM3` (`timeout=900s`, strict `<= $5.00` budget cap, `0` local GPU usage)
> **Container & Tooling Pins:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `trl 1.14.2`), persistent Volume `wc-spec-hf-uv-cache`, live Lean `4.36.0` (`commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`, Release, Pure-`Init` only)

---

## 1. Scientific Hypothesis & Motivation

Before scaling to `OfflineGRPO` or `14B–31B` models, Round 01 establishes a clean, contamination-proof baseline for `google/gemma-4-E4B-it` (`ft-gemma`) on fresh Pure-`Init` Lean `4.36.0` theorem proving.

**Primary Hypothesis:**
1. Zero-shot `google/gemma-4-E4B-it` will exhibit near-zero solve rates and substantial surface failure modes (`sorry` escape hatches, Mathlib tactic hallucinations, inline prose leaks, and extra declarations) on unseen parametric Pure-`Init` Lean `4.36.0` tasks, proving zero pretraining contamination.
2. A frugal 1-seed (`seed=42`) language-model-only uniform LoRA SFT pass (`r=16, alpha=32, dropout=0.05`, assistant-only loss, `0`-leak `ground0` corpus, strict `BOS=2` contract) inside the pinned HALO Hopper container will lock in Pure-`Init` syntactic discipline (`sorry/Mathlib/prose -> 0`, `omega` adoption up) and produce our first verified kernel pass while establishing the exact Day-1 floor for Round-02 `OfflineGRPO + P4` RLVR.

---

## 2. Locked Data & Contamination Contract

- **Training Split (`0`-leak `ground0` corpus):** `4,266` verified Pure-`Init` pairs extracted from public `Foundation-0` / `Moissanite-Labs` Lean repositories, yielding `2,008` clean `<= 1024`-token tactic examples (`784` skipped as too long, `0` prefix-mismatch skipped).
- **Held-Out Evaluation Benchmark:** `120` unseen parametrically generated Pure-`Init` Lean `4.36.0` theorems (`seeds = [42, 1337, 2026]`, `4` difficulty tiers `T1..T4` x `10` theorems/seed, `benchmark_fingerprint_sha256 = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`).
- **Disjointness Invariant:** `exact_ast_matches == 0` and `ngram_overlaps (n=13) == 0` between all training declarations and all `120` held-out evaluation tasks.
- **Live Verification Protocol:** `120 x 4 = 480` Zero-Shot + `120 x 4 = 480` Post-SFT = `960` live CPU Lean `4.36.0` kernel verifications (`AletheiaPureInitAdapter` + `R1–R5` anti-cheat + `#print axioms`; allowlist `<= [propext, Quot.sound]`).

---

## 3. Preregistered Acceptance & Integrity Gates

| Gate | Requirement | Reporting Commitment |
|---|---|---|
| **G1 — Zero Anti-Cheat False-Pass** | `14/14` R5 adversarial attacks + `3/3` live kernel axiom tripwires caught (`0.0%` false-pass); `0` forbidden axioms on all passed proofs | Fail-closed |
| **G2 — Benchmark & Disjointness Lock** | Exact `120`-task benchmark fingerprint `5cf85359...`, exact `T1..T4` (`30` each) and seed (`40` each) sum parity, `0` AST / `0` 13-gram overlap | Fail-closed |
| **G3 — Gemma-4 `BOS=2` & LM-Only LoRA** | `0` dropped-BOS / double-BOS / mid-sequence `BOS=2` violations across all checked sequences; `0` vision/audio trainable parameters | Fail-closed |
| **G4 — Primary Efficacy & Behavioral Shift** | Report exact Zero-Shot vs Post-SFT `pass@1`, `pass@4`, unbiased `pass@4`, `R1`/`R2` rejects, Mathlib hallucinations, prose leaks, `omega` usage, and loss trajectory honestly | No cherry-picking |
| **G5 — Frugal Spend & Artifact Hygiene** | Total Modal cloud spend `<= $5.00`; `0` local GPU usage; `WEIGHTS=0` in git (LoRA checkpoint persisted only on `/wc_cache`); JSON `< 100 KB`; `0` secrets/host paths/CRLF/`__pycache__` | Fail-closed |
