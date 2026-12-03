# Day-2 Post-Training Synthesis Roadmap (`HALO ⊗ SiliStack ⊗ WSP`)

> **Workspace:** `Foundation-0/wc-spec` (`ft-*` Specialization Tracks + Partner Tracks)
> **Upstream Anchor:** `whitecircle/halo@competition` (`v1.3.0`, `base_commit=2e91de0e3aab1387d608845ecc3ec119c7924775`, `0` new `pip` installs, `< 30 min` setup, `< 10 MB`/file, `< 100 MB` diff)
> **Live Lean Kernel:** `Lean 4.36.0` (Pure-`Init`, `packages=[]`, allowlisted axioms `<= [propext, Quot.sound]`)

---

## 1. Day-1 Empirical Anchor (`$0.82` Modal H100 Behavioral Phase Shift)

On Day 1 (`ea81084`), a frugal `$0.82` (`749.2s`) `1x H100` Modal smoke run trained `google/gemma-4-E4B-it` (`seed=42`, `70` LoRA SFT steps on `2,008` zero-leak `ground0` Pure-`Init` pairs; `2,912` sequences checked by `BOS=2` guard with `0` violations) and evaluated `480` proofs (`120` fresh unseen Pure-`Init` theorems $\times$ `4` samples, fingerprint `5cf85359...`) live under Lean `4.36.0`:

| Signal Across `480` Unseen Proofs (`120 x 4`) | Zero-Shot Base | Post-70-Step SFT | Shift | Diagnosis |
|---|---:|---:|---:|---|
| Explicit `R1` `sorry`/cheat rejects | `4` | **`0`** | **`-4`** | Surface purity learned cleanly |
| Illegal Mathlib tactic hallucinations (`ring`/`linarith`/`norm_num`) | `46` | **`0`** | **`-46`** | Pure-`Init` vocabulary locked in |
| Inline prose comment leaks (`-- ...`) | `199` | **`0`** | **`-199`** | Clean tactic-only output formatting |
| Pure-`Init` `omega` tactic adoption | `0` | **`86`** | **`+86`** | Constructive tactic prior activated |
| `R4` Lean `4.36.0` kernel compile errors | `474` | `479` | `+5` | Near-miss tactic scripts fail on 1 lemma/type error |
| Kernel-verified `pass@4` (`0` forbidden axioms) | `0/120` (`0.0%`) | **`1/120` (`0.8%`)** | **`+0.8 pp`** | First verified pass; open-loop SFT stalls at compiler wall |

**Core Day-2 Insight:** Open-loop SFT solves Pure-`Init` syntax, formatting, and tactic priors, yet `479/480` candidates still fail Lean `4.36.0` kernel elaboration. Crossing from `0.8%` to `>= 15%` (`1-turn`) / `>= 25%` (`2-turn`) without degrading general capability (`> 5%` drop = judge disqualification) requires fusing three Day-2 operators inside `halo launch`: **`P3`** (compute reuse), **`P4`** (tangent-nullspace LoRA), and **`P5`** (lexicographic `R_lex` `OfflineGRPO` + `Riccati` halting).

---

## 2. Day-2 Modular Synthesis Operators (`P3`, `P4`, `P5`)

### `P3` — GRPO Prefix-Tree Bridge & `ft-*`-Only `PrefixHoistCache` (`src/wc_spec/prefix_hoist_cache.py`)
- **Cross-Repo `NodeTable` GRPO Bridge (`wc-opti` `grpo_tree_plan`):** Replaces $G$-fold prompt duplication in GRPO (`G * P + sum(L_g)` tokens) with a depth-1 causal star tree (`nodes = [prompt, c_1, ..., c_G]`, `parents = [-1, 0, ..., 0]`, `P + sum(L_g)` tokens — **`2.40x` token cut** at `G=8, P=1024, L=512`), paired with leaf-only logprob scoring.
- **`ft-*`-Only `PrefixHoistCache`:** Caches frozen early-layer prefix hidden states (`L0..5` on `Inkling-2-Mini`, `L0..9` on `Gemma-4`) keyed by `(prompt_sha256, frozen_layers, dtype, shape)` across `G`-sample GRPO rollouts and multi-epoch SFT. Guarantees **exact `Δ = 0.0` activation and trainable-layer gradient parity** vs uncached forward while skipping frozen prefix compute (`1.30x–1.55x` wall-clock multiplier on `ft-*` AWS 3-seed retrains).
- **Fail-Closed Track Guard:** `PrefixHoistCache` explicitly refuses `opt-*` tracks (`OPT_TRACK_FORBIDDEN`) because layer freezing violates `opt-*` `check_update` parity rules.

### `P4` — Gauge-Whitened Tangent-Nullspace LoRA Inside `halo launch` (`src/wc_spec/gauge_whitened_lora.py`)
- **Problem:** Unconstrained LoRA aligns updates with top anisotropic outlier directions ($\kappa_{64} \sim 10^5\text{–}10^6$), risking general-capability regression, while naive input-nullspace projection still leaks radial norm drift into downstream RMSNorm layers.
- **Operator Stack (drop-in PyTorch hook inside `halo launch`, PEFT/engine-export compatible):**
  1. **`L15` Henrici Layer Conditioning:** On `Gemma-4`, targets `q,o,gate,up,down` while excluding `k_proj`/`v_proj` on KV-sharing layers `L15..34`; on `Inkling-2-Mini`, freezes `L0..5` and adapts `L6..22` with `r % 8 == 0` (`EXPERT_LORA_RANK_MULTIPLE = 8`).
  2. **ZCA Gauge-Whitened Complement Init:** Builds $Q_{\text{keep}} = \text{DoubleGS\_QR}(X_{\text{keep}}^\top)$ (`||Q^T Q - I||_F < 1e-6`) and $W_{\text{white}} = (\Sigma_{\text{keep}} + \lambda I)^{-1/2}$, initializes $A_0$ in $\ker(Q_{\text{keep}}^\top)$ from top-$r$ right singular vectors of $X_{\text{task}} W_{\text{white}} (I - Q_{\text{keep}} Q_{\text{keep}}^\top)$, and sets **$B_0 = 0$** (`0.0` step-0 base drift).
  3. **POST-Newton-Schulz Double-GS QR:** Runs 2-pass Double-GS nullspace projection $A \leftarrow A - (A Q_{\text{keep}}) Q_{\text{keep}}^\top$ in FP32 **strictly after** `Muon`'s 5-step BF16 quintic Newton-Schulz (or `AdamWBF16` step) before dtype writeback — explicitly curing the pre-NS BF16 DGS leak (`O(5 kappa^2 eps_bf16) ~ 1e-2` -> `< 1e-6` in FP32).
  4. **`Weft` RMSNorm Radial Clamp:** Suppresses the parallel component $\langle \Delta h_\ell, \bar{h}_{0,\ell} \rangle$ on residual writers (`o_proj`, `down_proj`) and clamps $\eta_\ell = \|\Delta h_\ell\|^2 / R_0^2 \le \eta_{\max}/L$, bounding downstream RMSNorm shrinkage $s(\eta_\ell) \le \eta_{\max}/(2L)$.

### `P5` — Lexicographic Lean `4.36.0` `R_lex` + Server-Free `OfflineGRPO` + `Riccati` `K=2` Halting
- **`P5a` (`src/wc_spec/r_lex_oracle.py`):** Wraps live `Lean4Oracle` (`R1–R5` + `#print axioms`) with a strict lexicographic reward:
  - **Anti-Cheat / Safety / Forbidden-Axiom Reject (`0.0`):** Any `R1` (`sorry`, `admit`, `axiom`, `Classical.choice`, `native_decide`, non-allowlisted axioms), `R2` (mutated header / extra decl / unclosed comment), `R3` (vacuous premise / audit lie), `R5` (prompt injection / policy bypass), timeout, or `WhiteCircleScorer` safety fail receives **`0.0` exact** (`14/14` R5 attacks caught = `0.0%` false-pass).
  - **Partial Compile/Tactic Tie-Break (`[0.05, 0.20]`):** Clean candidates that pass all static `R1–R3`/`R5` and safety checks but fail Lean `4.36.0` elaboration at proof line $\ell_{\text{ok}}+1$ score $0.05 + 0.15 \cdot (\ell_{\text{ok}} / \max(\ell_{\text{tot}}, 1)) \in [0.05, 0.20]$, breaking `0 == 0` GRPO group degeneracy while preserving an unbreakable **`0.80` margin** below full verification.
  - **Full Kernel-Verified Proof (`1.0`):** Pure-`Init` Lean `4.36.0` compilation with exact statement match and axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$ scores **`1.0`**.
  - **`ProtectedTokenEntropy` Guard:** Mirrors Halo's `ProtectedTokenEntropyMixin` by shielding Lean proof-skeleton pivots (`by`, `:=`, `have`, `exact`, `induction`, `omega`, `intro`, `cases`, `simp`, `rfl`, `⟨`, `⟩`) from top-entropy quantile pruning and penalizing non-pivot entropy collapse.
- **`P5b` Server-Free `OfflineGRPO` (`src/wc_spec/offline_grpo.py`):** Harvests 1-turn proofs and 2-turn Lean-diagnostic repair traces `(prompt + diagnostic -> repair)` into SHA-pinned JSONL rollout packs with group-normalized advantages (`drop_degenerate_groups=True`, `ReferenceMode.ADAPTERS_OFF`). Requires **zero live Lean or API servers during AWS Top-5 3-seed retrains**.
- **`P5b` Contractive `Riccati` `K=2` Adaptive Halting (`src/wc_spec/riccati_halt.py`):** Monitors inter-loop / multi-turn contraction $\hat{\rho}_k = \|h^{(k)} - h^{(k-1)}\|_2 / \|h^{(k-1)} - h^{(k-2)}\|_2 < \varphi^{-1} \approx 0.618034$ (certifying 3-loop sensitivity $G_3(\rho) = 1 + \rho + \rho^2 < 2$) and halts easy `T1`/`T2` goals at **`K = 2`** while expanding to `K = 4..5` on `T3`/`T4` inductive obligations (`-20%..-33%` loop compute, targeting the `20%` Practical Usefulness rubric).

---

## 3. Explicit `NO_FORCED_BRIDGE` Engineering Walls

| Rejected Shortcut | Exact Structural / Competition Obstruction | Enforcement |
|---|---|---|
| **Pre-Newton-Schulz `Double-GS` on `Muon` BF16** | 5-step BF16 quintic `baddbmm` leaks $O(5 \kappa^2 \epsilon_{\text{bf16}}) \sim 10^{-2}$ back into $\text{span}(Q_{\text{keep}})$. | Project **post-NS in FP32** (`project_post_ns_double_gs`) |
| **Standalone Analytical WSP Outside `halo launch`** | Competition rules require from-scratch `halo launch` 3-seed AWS retraining; offline-only weight edits are ineligible. | Run `P4` strictly as an in-loop `halo launch` hook |
| **`PrefixHoistCache` Layer Freezing on `opt-*`** | `opt-*` `check_update` verifies full `stepped_parameters` & gradient signals (`<= 1.25%`); freezing layers disqualifies `opt-*`. | `PrefixHoistCache` enforces `track_mode == "ft"` fail-closed |
| **Ampere `sm_86` PTX / `AVX-512` Inference Kernels** | HALO supports only Hopper (`sm_90`), Blackwell (`sm_100/103`), and `RTX 6000 PRO`. | Strictly excluded from `wc-spec` & `halo-private` |
| **Weight-Codec Swaps (`A_16`/FWHT) in `opt-*`** | Breaks `FrozenExpertBank` `NVFP4`/`MXFP8` `judging.py` loss & signal parity gates. | Never alter `opt-*` frozen codecs |
| **Unitary $SU(2)$ vs Sinkhorn-Knopp Polytope $\mathcal{B}_N$** | Sinkhorn-Knopp projects onto doubly-stochastic convex combinations ($\ell_2$-contractive), not norm-preserving $SU(2)$ rotations. | Keep geometric spaces strictly separated |
| **Gradient-Free `tdt_skew_curl` Weight Steering** | Empirically negative once attribution proxy is removed (`0%–8.3%`). | Permanently excluded |

---

## 4. Collaborator Harness Onboarding & Day-2 Cloud Checklist

1. **Verify Local CPU + Live Lean `4.36.0` Stack (`$0`):**
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_spec_v1.py
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_spec_synth_v2.py
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B scripts/check_submission_readiness.py --repo . --yaml simulated_submission/submission_ft_lean.yaml
   ```
2. **Plug In a Collaborator Lean REPL / Tactic Harness (Issue `#2`):**
   - Implement `LeanHarnessAdapter` (`src/wc_spec/harnesses/protocol.py`, `< 50 LoC`) or wrap a JSONL CLI with `ExternalSubprocessAdapter`.
   - Score every rollout through `RLexOracle` (`src/wc_spec/r_lex_oracle.py`) to obtain `R_lex`, `first_error_line`, and exact Lean `4.36.0` diagnostics for Turn-2 repair.
3. **Generate Day-2 Traces & Run Frugal Modal `OfflineGRPO` (Issues `#1`, `#3`):**
   - Generate Turn-1 + Turn-2 Pure-`Init` repair traces on Nebius Token Factory / Modal (`0` overlap with `5cf85359...` via `check_contamination`).
   - Pack verified groups with `src/wc_spec/offline_grpo.py`, train inside `halo launch grpo/offline` (`ReferenceMode.ADAPTERS_OFF`, `P3` `PrefixHoistCache`, `P4` `GaugeWhitenedLoRAHook`), and gate Day-2 lift against the **`pass@4: 0.8% -> >= 15%` (`1-turn`) / `>= 25%` (`2-turn`)** kill threshold.
4. **Keep `simulated_submission/` Synced for 1:1 Port to `<lead>/halo-private`:**
   - Keep `final_review: false` until the final public push before **Dec 10, 2026 22:59 UTC**; maintain `0` new `pip` installs, `< 10 MB`/file, and `< 100 MB` total diff.
