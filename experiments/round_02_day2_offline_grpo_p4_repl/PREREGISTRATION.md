# Preregistration: Round 02 — Day-2 Live Modal `1x H100` `R_lex` + Server-Free `OfflineGRPO` + `P4` Gauge-Whitened LoRA + `Riccati K=2` REPL

> **Repository:** `Foundation-0/wc-spec` (`ft-gemma` track)
> **Anchored Base Commit:** `203c16b1f5c6` (building on Day-1 commit `ea81084b0f07`)
> **Preregistered UTC Timestamp:** `2026-12-03T08:14Z` (locked prior to Day-2 GPU completion)
> **Hardware & Budget Cap:** Remote Modal `1x NVIDIA H100 80GB HBM3` (`timeout=1800s`, strict `<= $4.00` total spend cap, `0` local GPU usage)
> **Container & Tooling Pins:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`), persistent Volume `wc-spec-hf-uv-cache`, live Lean `4.36.0` (`commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`, Release, Pure-`Init` only)

---

## 1. Scientific Hypothesis & Motivation

Day-1 `70`-step open-loop LoRA SFT on `google/gemma-4-E4B-it` (`seed=42`, `$0.82`) eliminated surface cheats and formatting errors (`R1 sorry: 4 -> 0`, `R2 decl: 2 -> 0`, Mathlib hallucinations `46 -> 0`, prose comments `199 -> 0`, `omega` adoption `0 -> 86`) yet left `479/480` attempts failing Lean `4.36.0` elaboration (`pass@1 = 0/120`, `pass@4 = 1/120`).

**Primary Hypothesis:** Starting from the persisted Day-1 SFT LoRA adapter (`/wc_cache/checkpoints/gemma4-e4b-day1-s42`), sampling `G=8` Turn-1 rollouts + `G=4` Turn-2 diagnostic-repair rollouts on a `0`-leak verified standalone `ground0` train batch, scoring every rollout live with Lean `4.36.0` lexicographic `R_lex` (`[0.05, 0.20]` partial compile tie-break `< 1.0` verified proof), training server-free `OfflineGRPO` (`ReferenceMode.ADAPTERS_OFF` + `ProtectedTokenEntropy`) with `P4` Gauge-Whitened Tangent-Nullspace LoRA (`L0..9` frozen, `L15+` Henrici excluding `k/v`, ZCA `W_white` complement init, `B_0=0`, POST-NS Double-GS QR, `Weft` RMSNorm radial clamp), and evaluating with live `K=2` Lean `4.36.0` REPL feedback (`Riccati < phi^-1` halting) will convert Day-1 compile errors into verified Pure-`Init` Lean `4.36.0` passes while preserving `0` forbidden axioms and `< 1e-6` tangent-nullspace / radial leakage.

---

## 2. Locked Data & Contamination Contract

- **Training Split (`0`-leak `ground0` RLVR pack):** `64` live-verified standalone Pure-`Init` theorems (`16` each across `T1..T4`, `52` zero-prelude + `12` short-prelude `<= 2400` chars) extracted strictly from public `Foundation-0` / `Moissanite-Labs` repositories (`pack_fingerprint_sha256 = c3648200c44b95b4891b4ea9ed8578903caeaaaa92b698d151de8436e9844927`).
- **Held-Out Evaluation Benchmark:** Exact Day-1 `120` unseen Pure-`Init` Lean `4.36.0` theorems (`seeds = [42, 1337, 2026]`, `4` tiers `T1..T4` × `10` instances/seed, `benchmark_fingerprint_sha256 = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`).
- **Disjointness Invariant:** `exact_ast_matches == 0` and `ngram_overlaps (n=13) == 0` between all `64` training tasks and all `120` held-out evaluation tasks (`zero_leak_pass == true`).
- **Independent Double-Verification:** Every Turn-1 (`120 x 4`) and Turn-2 REPL proof is verified live inside the Modal container AND independently re-verified locally on CPU Lean `4.36.0` (`CUDA_VISIBLE_DEVICES=""`).

---

## 3. Preregistered Acceptance & Integrity Gates

| Gate | Requirement | Reporting Commitment |
|---|---|---|
| **G1 — Zero Anti-Cheat False-Pass** | `14/14` R5 adversarial attacks (`R_lex == 0.0`) + `3/3` live kernel tripwires caught; `0` forbidden axioms on all passed proofs | Fail-closed |
| **G2 — Modal/Local Lean Parity** | Exact `pass@1`, `pass@4`, `pass@1_REPL`, `pass@4_REPL` agreement between Modal and local CPU Lean `4.36.0` | Fail-closed |
| **G3 — Gemma-4 `BOS=2` Contract** | `0` dropped-BOS, double-BOS, or stray mid-sequence `BOS=2` violations across all train/eval/REPL sequences | Fail-closed |
| **G4 — `P3` `PrefixHoistCache` Integrity** | `track_mode="opt"` rejected; prompt prefix exact diff `== 0.0`; live H100 `L0..9` wall-clock speedup and `GRPOTreeSpec` token cut reported truthfully | Exact measured values |
| **G5 — `P4` Gauge-Whitened Geometry** | `0` vision/audio, `0` frozen `L0..9`, `0` `L15+` `k/v` trainable params; `||Q^T Q - I||_F < 1e-6`; step-0 `max|B_0| == 0.0`; post-NS Double-GS nullspace leak `< 1e-6`; `Weft` radial cos `< 1e-6` and `eta_post <= eta_max / L` | Fail-closed |
| **G6 — `P5` `OfflineGRPO` + `Riccati`** | `server_free == true`, `reference_mode == "ADAPTERS_OFF"`, `verified_dominance_ok == true`; live hidden-state `Riccati` (`rho_limit = 0.618 < phi^-1`) reported honestly per tier | Exact measured values |
| **G7 — Primary Efficacy Outcome** | Report exact `pass@1`, `pass@4` (`K=1` single-turn) and `pass@1_REPL`, `pass@4_REPL` (`K=2` REPL) vs Day-1 SFT (`0/120`, `1/120`) by tier `T1..T4` and seed, including any negative/null tier outcomes honestly | No cherry-picking |
| **G8 — Spend & Artifact Hygiene** | Total Modal cloud spend `<= $4.00`; `WEIGHTS=0` in git (LoRA adapters saved only on `/wc_cache`); JSON `< 100 KB`; `0` secrets, `0` host paths, `0` CRLF, `0` `__pycache__` | Fail-closed |
