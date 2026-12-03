# Preregistration: Round 02b — `14B–32B` HALO Lean `4.36.0` Scale Ladder & Frontier Ceiling

> **Experiment IDs:** `EXP-HALO-SCALE-01` (Executed) & `EXP-TI-SCALE-01` (Queued, reuses cached BF16 weights)
> **Locked Timestamp (UTC):** `2026-12-03T08:10:00Z` (locked prior to live Modal `H200` and Nebius Token Factory execution)
> **Preregistration Lock Digests (`SHA-256`):**
> - `EXP-HALO-SCALE-01`: `e1e38f8d4d9de948497b6c6a96b6ea2b9c4383d0ebf15fdea1908aa91ab25054`
> - `EXP-TI-SCALE-01`: `17a7d806e72a7bdc290a636379aa83c46354a106a716fb5440374912587dda31`
> **Upstream HALO Anchor:** `whitecircle/halo@competition` (`v1.3.0`, `base_commit=2e91de0e3aab1387d608845ecc3ec119c7924775`)
> **Benchmark Anchor:** `120` contamination-proof Pure-`Init` Lean `4.36.0` theorems (`seeds=[42, 1337, 2026]`, `T1–T4` $\times$ `30` each, `SHA-256 = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`, allowlisted axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$)

---

## 1. Scientific Motivation

Small `4B`-active models (`google/gemma-4-E4B-it`) score **`0/120` (`0.0%`)** zero-shot on our contamination-proof Pure-`Init` Lean `4.36.0` benchmark (`1/120` `pass@4` after 70-step Day-1 SFT; `4/120` `pass@4` after Day-2 `OfflineGRPO` + `P4` LoRA, `0/30` across `T2–T4`), starving RLVR/GRPO of positive reward signal beyond `T1`. Using remote Hopper `1x NVIDIA H200 141GB` cloud compute (Modal, persistent volume `wc-spec-scale-cache`) and frontier API access (Nebius Token Factory), we preregister a controlled scale ladder to:

1. **Map the `4B -> 14B/26B/31B -> Frontier` capability curve** on the exact same `120`-theorem Pure-`Init` Lean `4.36.0` benchmark under strict `R1–R5` kernel + `#print axioms` verification (`14/14` adversarial R5 attacks + `3/3` kernel tripwires = `0.0%` false-pass).
2. **Identify the winning ungated official HALO `14B–31B` base model** for Stage-3 `R_lex` `OfflineGRPO` + `P4` Gauge-Whitened LoRA while caching BF16 weights persistently on `wc-spec-scale-cache` (`$0` re-download).
3. **Measure live `Riccati K=2` multi-turn Lean REPL recovery** (`K=1` early halt on verified Turn-1 greedy proofs; Turn-2 compiler-diagnostic repair on failures).
4. **Queue `EXP-TI-SCALE-01`** to reuse the exact cached `14B–31B` BF16 weights on Modal `H200` for `W_white` cross-family alignment, Henrici non-normality, and `PolymerLean` / `Had.16.3` interpretability scale-up.

---

## 2. Locked Arms & Protocol

### 2.1 `EXP-HALO-SCALE-01` — Stage A (Live Scale Ladder)
- **`4B` Anchors:** `google/gemma-4-E4B-it` (`ft-gemma`) — Day-1 zero-shot (`0/120`), Day-1 70-step SFT (`1/120` `pass@4`), Day-2 `OfflineGRPO` + `P4` (`4/120` `pass@4`, `0/120` `pass@1`).
- **Official HALO `14B–31B` Arms (Modal `1x H200 141GB`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, BF16, volume `wc-spec-scale-cache`, cap `<= $4.00`, hard timeout `1800s`):**
  1. `Qwen/Qwen3-14B` (`ft-hf`, `14.77B` dense, `29.5 GB` BF16, `flash_attention_2`)
  2. `google/gemma-4-26B-A4B-it` (`ft-gemma`, `25.81B` total / `4B` active MoE, `51.6 GB` BF16, `sdpa`)
  3. `google/gemma-4-31B-it` (`ft-gemma`, `31.27B` dense, `62.5 GB` BF16, `sdpa`)
  - Decoding: `enable_thinking=False`, `max_new_tokens=384`, Turn-1 `1` deterministic greedy (`seed=42`) + `3` sampled (`temp=0.6`, `top_p=0.95`, `top_k=64`, `seed=1042`) for `pass@1` & `pass@4`; Turn-2 greedy repair (`seed=2042`) on live sanitized Lean `4.36.0` compiler diagnostics for Turn-1 failures (`Riccati K=2` REPL); `GEMMA4_BOS_CONTRACT` enforced on every Gemma 4 prompt.
- **Frontier Ceiling Arms (Nebius Token Factory, cap `<= $1.00`, `pass@1`, `temp=0.0`):**
  1. `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` (direct proof, `enable_thinking=False`, `max_tokens=512`)
  2. `zai-org/GLM-5.4` (reasoning enabled, `max_tokens=2560`)

### 2.2 `EXP-HALO-SCALE-01` — Stage B (Queued Stage-3 Post-Training)
- Train the winning `14B–31B` HALO base model (weights pre-cached on `wc-spec-scale-cache`) across `3` seeds (`42, 1337, 2026`) with `P5` `R_lex` server-free `OfflineGRPO` + `P4` Gauge-Whitened Tangent-Nullspace LoRA vs matched-budget uniform LoRA + `P3` `PrefixHoistCache` + `Riccati K=2` REPL.

### 2.3 `EXP-TI-SCALE-01` — Interpretability Scale-Up (Queued, `$0` Weight Re-Download)
- Reuse cached `Qwen/Qwen3-14B`, `google/gemma-4-26B-A4B-it`, and `google/gemma-4-31B-it` BF16 weights on Modal `1x H200` (`<= $2.50` cap) to test layerwise `PR`/$\kappa_{64}$/Henrici non-normality across KV-sharing & MoE transitions, `W_white` ZCA/polar vs unwhitened orthogonal vs linear cross-family alignment (`14B <-> 26B/31B`), and `PolymerLean` / `Had.16.3` vs `Block-H4` spectral stability.

---

## 3. Controls & Falsifiable Kill Gates

| Experiment | Gate / Control | Threshold / Action |
|---|---|---|
| `EXP-HALO-SCALE-01` | **Oracle Anti-Cheat (`R1–R5`)** | `14/14` R5 adversarial attacks + `3/3` kernel tripwires caught (`0.0%` false-pass); `0` forbidden axioms (`sorryAx`/`Classical.choice`/`native_decide`) on every verified proof. |
| `EXP-HALO-SCALE-01` | **Zero Contamination** | `0` AST and `0` 13-gram overlap between any training data and the `120` held-out theorems (`5cf85359...`). |
| `EXP-HALO-SCALE-01` | **Stage-A Kill Gate** | Pause raw RLVR and synthesize frontier SFT traces first if all `14B–31B` models score `< 2/120` `pass@4` AND `< 3/120` `K=2 REPL` (or Frontier ceiling `< 15/120`). |
| `EXP-HALO-SCALE-01` | **Stage-B Kill Gate** | Require `>= +10 pp` `pass@4` or `>= +15 pp` `K=2 REPL` over zero-shot base (`p < 0.05`, 3 seeds) AND `< 2%` general-capability drop; kill `P4` if uniform LoRA matches or beats `P4` on both Lean uplift and retention. |
| `EXP-TI-SCALE-01` | **`W_white` Scale Gate** | `FALSIFIED_AT_SCALE` if `W_white` closes `< 50%` of linear-vs-orthogonal NMSE gap across `14B <-> 26B/31B` (shuffled-token null `<= 5%`). |
| `EXP-TI-SCALE-01` | **Henrici Scale Gate** | `FALSIFIED_AT_SCALE` if `Gemma-4-26B/31B` fails `>= 2.0x` Henrici non-normality drop across KV-sharing layer transition. |
| `EXP-TI-SCALE-01` | **`PolymerLean` / `Had.16.3` Gate** | `FALSIFIED_AT_SCALE` if `Had.16.3` fails to beat `Block-H4` peak drop at `14B–31B`; preserve any `G1`/`G3` obstructions transparently. |
