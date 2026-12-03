# Convergence Map: Unnormalized Gram-Schmidt, Dyadic $H_4/H_{16}$ Gauges, & `P4` Conditioning

> **Context:** Cross-repo synthesis bridging [`Moissanite-Labs/transverse-interp#6`](https://github.com/Moissanite-Labs/transverse-interp/pull/6) (fraction-free unnormalized Gram-Schmidt, $H_4/H_{16}$ exact dyadic scaling, and 17 Pure-`Init` Lean `4.36.0` verified bridge theorems) into `Foundation-0/wc-spec` (`P4` `gauge_whitened_lora.py`, `actgra_lora.py`, `T2–T4` RLVR tasks, and `T4` multi-turn REPL budgets).

---

## 1. Exact Diagnosis of Round-02 `P4` High-$\kappa$ BF16 Floor (`6.28e-05`)

On live `Gemma-4-E4B` (`Round 02`), `P4` (`src/wc_spec/gauge_whitened_lora.py`) achieved `max_qr_orth_err = 6.60e-08` (`< 1e-6`) and cut BF16 Newton-Schulz nullspace leak **`57.6x`** (`0.001943 -> 3.37e-05`), yet plateaued at `max_post_step_nullspace_leak = 6.28e-05` and `max_radial_cos = 2.55e-05`.

Controlled CPU tomography (`d=128, k=32` across $\kappa(V) \in [1, 9.5 \times 10^5]$, plus `d=2048, k=64, r=16`) isolates the exact root cause:

| $\kappa(V)$ | FP32 CGS `||Q^T Q - I||_F` | FP32 MGS | FP32 Double-GS | FP64->FP32 Double-GS | BF16 Double-GS | FP64->BF16 Cast Floor |
|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | `5.03e-07` | `3.84e-07` | `4.23e-07` | `1.07e-07` | `5.74e-03` | `6.77e-03` |
| `16.0` | `5.44e-06` | `1.22e-06` | `4.60e-07` | `1.04e-07` | `2.36e-02` | `7.05e-03` |
| `1.0e3` | `1.07e-02` | `2.79e-05` | `4.54e-07` | `1.12e-07` | `2.47e-02` | `6.90e-03` |
| `9.5e5` | **`1.23e+01`** | **`1.17e-02`** | **`5.23e-07`** | **`1.04e-07`** | `2.43e-02` | `7.23e-03` |

- **Root Cause:** FP64 `project_post_ns_double_gs` already delivers `5.577e-08` in FP32 (`d=2048, k=64, r=16`), while **BF16 adapter storage/cast-back immediately re-injects `~2.90e-04` (`~u_bf16 / sqrt(d)`) nullspace leak**.
- **Exact Remedy for Stage-3 (`31B` `gemma-4-31B-it`):**
  1. Keep LoRA / `GaugeWhitenedActGRA` master weights in FP32 (or `RoundingRemainder4Bit` BF16 + 4-bit stochastic carry remainder, `src/wc_spec/actgra_lora.py`) and project post-NS in FP64->FP32 before BF16 forward cast.
  2. Apply **unnormalized $U D^{-1} U^\top$ FP64 projection** (zero $\sqrt{\cdot}$ intermediate rounding on $Q_{\mathrm{keep}}$) and **metric-consistent ZCA Gram-Schmidt** ($\langle u, v \rangle_G = u^\top G v$, $G = W_{\mathrm{white}}^\top W_{\mathrm{white}}$) to restore full $GL(d)$ pullback gauge-invariance under $\kappa_{64} \approx 9.5 \times 10^5$ anisotropy.
  3. Prefer **dyadic $H_4$ ($D=4I_4$, scale $2^{-1}$) and $H_{16} = H_4 \otimes H_4$ ($D=16I_{16}$, scale $2^{-2}$)** over $H_8$/$H_{32}$ when pre-rotating before BF16 quantization: $H_4$ and $H_{16}$ have **`0.0` BF16 entrywise error** (pure IEEE-754 exponent decrement), whereas $H_8/\sqrt{8}$ incurs `3.777e-05` BF16 mantissa rounding.

---

## 2. Clean-Room Pure-`Init` Lean `4.36.0` `T2–T4` RLVR Proof Patterns

Derived from the 17 Pure-`Init` Lean `4.36.0` bridge theorems (`0` `sorry`, `0` `Classical.choice`, `packages=[]`, axioms strictly `<= [propext, Quot.sound]`):

- **`T2` (`Int` & `QRat` Constructive Inequalities):**
  1. *Fraction-Free Integer GS Orthogonality:* `u · (||u||^2 v - (u · v) u) = 0` — zero division, closes via `simp only [Vec2.dot, ...]; omega`.
  2. *Simplex Pell `QRat` Weighted-Average Bounds:* `QRat.le (QRat.mk 1 (d+1) _) (QRat.mk (d+1) (d+1+2m) _)` via `Int.mul_le_mul` + `omega` whenever $2m < d(d+1)$.
  3. *Cauchy-Schwarz Residual Nonnegativity:* `0 <= ||u||^2 ||v||^2 - (u · v)^2` via `Int.le_total` + `Int.mul_nonneg`.
- **`T3` (Inductive Multi-Vector GS Orthogonality):** `List.induction` on `gsProjList` preserving orthogonality to every prior basis vector.
- **`T4` (`Mat2` / `Mat4` Invariant Subspaces & Hadamard Scaling):** Unnormalized $H_2$ / $H_4$ exact Gram scaling (`Mat2.mul H2^T H2 = 2 I_2`, `simp only [...]; omega`, `0` axioms) plus shear / `powApply` invariants.

---

## 3. Explicit `NO_FORCED_BRIDGE` Walls

| Candidate Idea | Exact Obstruction | Verdict |
|---|---|---|
| Pre-NS `Double-GS` in BF16 `Muon` | 5-step BF16 quintic NS re-injects $O(5\kappa^2 \epsilon_{\text{bf16}}) \sim 10^{-2}$ nullspace leak | **`NO_FORCED_BRIDGE` (`NON_COMMUTATIVE_BF16_TRAP`)** |
| Standalone analytical weight edits outside `halo launch` | Competition rules require 3-seed reproducible `halo launch` training | **`NO_FORCED_BRIDGE` (`TERMS_COMPLIANCE`)** |
| External `OrderedCharZeroField` imports inside standalone RLVR tasks | Standalone tasks enforce `<= 2400`-char self-contained Pure-`Init` preludes | **`NO_FORCED_BRIDGE` (`CONTEXT_PRELUDE_CAP`)** |
| Training on held-out seeds `(42, 1337, 2026)` or `5cf85359...` templates | Must preserve `0` AST & `0` 13-gram overlap via `check_contamination` | **`NO_FORCED_BRIDGE` (`ZERO_LEAK_GATE`)** |

---

## 4. Actionable Build Tasks for `wc-spec` Teammates

1. **`P4` Exact-Projector & Master-FP32 Upgrade:** Add optional `mahalanobis_metric` + unnormalized `U D^{-1} U^T` FP64 projector + FP32 / `RoundingRemainder4Bit` master weights (`src/wc_spec/gauge_whitened_lora.py`, `src/wc_spec/actgra_lora.py`); kill gate: live BF16 step leak `< 1e-06` and `tests/test_spec_synth_v2.py` + `tests/test_spec_converge_v3.py` PASS (`3x -I -B`).
2. **Zero-Leak `T2–T4` GS/Hadamard/Pell RLVR Task Generator:** Add `0`-overlap `T2`/`T4` fraction-free GS, `H_2`/`H_4` scaling, and `QRat` Pell tasks into `src/wc_spec/data/ground0_rlvr_tasks.py`; kill gate: live `RLexOracle` PASS, `0` forbidden axioms, `14/14` R5 caught, `0` AST/13-gram overlap vs `5cf85359...`.
3. **`T3–T4` Multi-Turn REPL Context Unblock (Delivered in `src/wc_spec/lean_prompts.py`):** `max_new_tokens = 1536` and `riccati_max_length >= 2560..3072` for `T3–T4` (`ProofBlockEarlyStopper` early-stopping on closed ```lean``` blocks) cure Round-02's `768`-token `T4` suffix truncation.
