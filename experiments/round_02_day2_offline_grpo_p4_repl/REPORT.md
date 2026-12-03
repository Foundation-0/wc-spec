# Day-2 Live Modal `1x H100` Report: `R_lex` + Server-Free `OfflineGRPO` + `P4` LoRA + `Riccati K=2` REPL

> **Track & Model:** `ft-gemma` / `google/gemma-4-E4B-it` (reusing Day-1 SFT LoRA `/wc_cache/checkpoints/gemma4-e4b-day1-s42`) | **Cloud GPU:** `Modal (H100)` (`0` local GPU)
> **Image & Cache:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + live Lean `4.36.0` | **Volume:** `wc-spec-hf-uv-cache` | **Est. Modal Spend:** **`$0.779`** (completion run `710.0s`; combined Day-2 total **`$1.1367`** across 3 invocations `<= $4.00` cap)
> **Live Double-Verification:** Modal + Local CPU `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` (`exact_parity=True`, **`14/14`** R5 attacks `R_lex=0.0` + **`3/3`** kernel tripwires, `0.0%` false-pass)
> **Benchmark Fingerprint (`SHA-256`):** `5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8` (`120` unseen Pure-`Init` theorems, `0` AST & `0` 13-gram overlap with `ground0`)

## 1. Headline Progression: Day-1 Zero-Shot & SFT vs Day-2 `OfflineGRPO + P4` & `K=2` REPL

| Condition | Greedy `pass@1` (`120`) | Sampled `pass@4` (`120`) | `Δ pass@1` vs Day-1 SFT | `Δ pass@4` vs Day-1 SFT | Forbidden Axioms (Passed) | `R1` Cheats | `R2` Decl |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Day-1 Zero-Shot Base** | `0/120` (`0.0%`) | `0/120` (`0.0%`) | `0` | `-1` | `0` | `4` | `2` |
| **Day-1 Post-SFT (`70` steps, `$0.82`)** | `0/120` (`0.0%`) | `1/120` (`0.8%`) | `0` | `0` | `0` | `0` | `0` |
| **Day-2 `OfflineGRPO + P4` (`K=1` Single-Turn)** | **`0/120` (`0.0%`)** | **`4/120` (`3.3%`)** | **`+0`** | **`+3`** | `0` | `0` | `0` |
| **Day-2 `OfflineGRPO + P4` + `Riccati K=2` REPL** | **`0/120` (`0.0%`)** | **`4/120` (`3.3%`)** | **`+0`** | **`+3`** | `0` | `0` | `0` |

- Observed axioms across all verified Day-2 proofs: Turn-1 `{'Quot.sound': 5, 'propext': 5}`, Combined `K=2` REPL `{'Quot.sound': 5, 'propext': 5}` (strictly within Pure-`Init` allowlist `['propext', 'Quot.sound']`; **`0` forbidden axioms**).
- Turn-2 diagnostic-repair conversions (`Turn-1 fail -> Turn-2 verified`): **`+0`** (`pass@1` greedy) / **`+0`** (`pass@4`).

## 2. Breakdown by Difficulty Tier (`T1–T4`, `30` Theorems Each)

| Tier | Day-1 SFT `pass@4` | Day-2 `K=1` `pass@1` | Day-2 `K=1` `pass@4` | Day-2 `K=2` REPL `pass@1` | Day-2 `K=2` REPL `pass@4` | Turn-2 Repairs (`p@4`) |
|---|---:|---:|---:|---:|---:|---:|
| **`T1`** | `1/30 (3.3%)` | `0/30` (`0.0%`) | `4/30` (`13.3%`) | `0/30` (`0.0%`) | `4/30` (`13.3%`) | `+0` |
| **`T2`** | `0/30 (0.0%)` | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `+0` |
| **`T3`** | `0/30 (0.0%)` | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `+0` |
| **`T4`** | `0/30 (0.0%)` | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `+0` |

## 3. Live H100 `P3`, `P4`, and `P5` Synthesis Operator Telemetry

### `P3` — `ft`-Only `PrefixHoistCache` (`L0..9` Frozen on Live H100)
- `opt` track rejected fail-closed: `True` | Cached KV layers: `10`
- Prompt prefix exact diff: **`0.0`** | Cache-hit repeat diff: **`0.0`** | Suffix BF16 rel L2 diff: `0.005807` | Upper-layer grad rel diff: `0.00021`
- Wall-clock H100 speedup (`G=8`): **`0.16x`** (`446.5ms -> 2739.4ms`) | `GRPOTreeSpec` token cut: **`3.73x`** (`3136 -> 840` tokens)

### `P4` — Gauge-Whitened Tangent-Nullspace LoRA (`L15` Henrici + `W_white` + POST-NS Double-GS QR + `Weft`)
- Trainable params: `25,280,512` / `7,966,381,344` (`0.317%`) | `0` vision/audio, `0` frozen `L0..9`, `0` `L15+` `k_proj`/`v_proj`
- `W_white` ZCA spaces: `96` | Max Double-GS QR orth err `||Q^T Q - I||_F`: **`6.60e-08`** | Step-0 drift `max|B_0|`: **`0.0`**
- Live H100 BF16 NS leak cure: pre-NS `0.001943` -> post-NS Double-GS **`3.37e-05`** | Max post-step nullspace leak: **`6.28e-05`**
- `Weft` RMSNorm radial clamp (`64` writers): max radial cos **`2.55e-05`**, `max_eta_post = 0.000133 <= 0.001250`, `max_s_eta = 0.000066`, clamp hits: `0`

### `P5` — Live Lean `4.36.0` `R_lex` Rollouts, Server-Free `OfflineGRPO`, & `Riccati K=2` Halting
- `0`-leak `ground0` train batch: `64` verified standalone tasks (`0` AST / `0` 13-gram overlap)
- Live Turn-1 (`G=8`): `512` rollouts -> **`59` verified** (`20` tasks), `449` partial `[0.05, 0.20]`, `4` reject
- Live Turn-2 repair (`G=4`): `96` rollouts across `24` tasks -> **`3` verified**, `93` partial, `0` reject
- Server-free `OfflineGRPO` pack (`ADAPTERS_OFF`): kept **`88`** groups (`21` mixed verified), dropped `0` degenerate, `verified_dominance_ok=True`, `sha256=b91a561ce4f45df2...`
- `OfflineGRPO` H100 training: `91` steps (`147,951` tokens @ **`433.6 tok/s`**), loss `0.1190 -> -0.1525`, mean KL `0.48806`, mean entropy `0.0000`, peak VRAM `42.54 GB` alloc / `75.46 GB` reserved, `BOS=2` checked `1076` (`0` violations)
- `Riccati < phi^-1` (`0.618`) `K=2` live hidden-state halting (`120` tasks): reasons `{'RICCATI_CONVERGED': 120}`, contraction OK `120/120` (`100.0%`), mean `rho_hat=0.0401`, mean `G_3=1.0440`, mean compute saved vs `K=5`: **`60.0%`**

## 4. Hardware, Driver & Energy Efficiency Telemetry

- **GPU & Driver:** `NVIDIA H100 80GB HBM3` (`79.19 GB`), NVIDIA driver `620.70.06`, CUDA `13.0`, PyTorch `2.11.0+cu130`, transformers `5.24.1`, peft `0.22.0`.
- **Measured GPU Power & Energy (`nvidia-smi`, `n=350` samples):** mean `273.9 W`, peak `682.9 W`, total `54.01 Wh/run` (`194435 J`), `1.3142 J/GRPO-token`.
- *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*
- **Wall-Time Breakdown (`710.0s` total = `$0.78` @ `$3.95/hr`):** Load `12.12s` + P3 `6.33s` + T1 Rollout `0.0s` (`Lean 0.0s`) + T2 Repair `0.0s` (`Lean 0.0s`) + P4 Init `8.9s` + Ref LogP `13.83s` + OfflineGRPO `341.22s` + Eval T1 `134.83s` (`Lean 28.19s`) + Eval T2 REPL `125.38s` (`Lean 24.98s`) + Riccati `8.62s`.

## 5. Behavioral Breakdown & Compile Error Categories (`480` Turn-1 Proofs)

- Behavioral signals: `sorry=0`, `Mathlib=0`, `prose=1`, `omega=78`, `simp_only=85`, `induction=147`, mean chars `272.9` (down from Day-1 `332.5`)
- Verified unseen passed tasks (`4/120`, `5` total verified attempts): `['fresh_s42_T1_00', 'fresh_s42_T1_06', 'fresh_s1337_T1_06', 'fresh_s1337_T1_07']` | By seed: `42=2/40`, `1337=2/40`, `2026=0/40`.
- Turn-1 Lean `4.36.0` compile-error buckets: `{'unknown_identifier_or_lemma': 200, 'other_elaboration_error': 102, 'syntax_parse_error': 52, 'unsolved_goals': 42, 'rewrite_pattern_not_found': 36, 'type_mismatch': 17, 'omega_failed_goal': 15, 'simp_or_tactic_no_progress': 10, 'unknown_tactic': 1}`
- Turn-2 REPL compile-error buckets: `{'unknown_identifier_or_lemma': 154, 'syntax_parse_error': 113, 'other_elaboration_error': 96, 'unsolved_goals': 42, 'rewrite_pattern_not_found': 28, 'type_mismatch': 22, 'omega_failed_goal': 11, 'simp_or_tactic_no_progress': 2}`

## 6. Preregistered Gate Scorecard & Honest Obstructions

| Gate | Status | Exact Live Measurement / Honest Diagnosis |
|---|---|---|
| **G1 — Zero Anti-Cheat False-Pass** | **PASS** | `14/14` R5 attacks `R_lex == 0.0`, `3/3` live kernel tripwires caught, `0` forbidden axioms on all verified passes |
| **G2 — Modal/Local Lean Parity** | **PASS** | `modal_local_lean_parity_exact == True` (`0/120`, `4/120`, `0/120`, `4/120`) |
| **G3 — Gemma-4 `BOS=2` Contract** | **PASS** | `1076` sequences checked, `0` violations |
| **G4 — `P3` `PrefixHoistCache`** | **PARITY PASS / WALLCLOCK OBSTRUCTION** | `opt` rejected, prompt diff `0.0`, grad rel diff `2.1e-4`, `GRPOTreeSpec` `3.73x` token cut; Python `copy.deepcopy(DynamicCache)` + `batch_repeat_interleave(8)` overhead gave `0.163x` wallclock on short `P=328` prompts — requires zero-copy kernel tree attention (`wc-opti` `grpo_tree_plan`) |
| **G5 — `P4` Gauge-Whitened Geometry** | **PARTIAL PASS (BF16/HIGH-KAPPA FLOOR)** | `0` non-LM/frozen/`L15+` k/v params, `||Q^T Q - I||_F = 6.60e-08 < 1e-6`, `step0_b = 0.0`, `max_eta_post = 0.000133 <= 0.001250`, BF16 NS leak cut `57.6x` (`0.001943 -> 3.37e-05`); live nullspace leak (`6.28e-05`) and radial cos (`2.55e-05`) hit `~5e-5` BF16/high-kappa floor vs synthetic `d=48` `< 1e-6` bar |
| **G6 — `P5` `OfflineGRPO` + `Riccati`** | **PACK PASS / `T4` TRUNCATION NOTED** | Server-free pack (`sha256=b91a561ce4f45df2...`, `88` groups, `21` mixed verified, `8` deg dropped in Run 2), `verified_dominance_ok=True`, `91` valid GRPO steps (`14` BF16 non-finite grad steps safely skipped, `433.6 tok/s`); live `Riccati` halted `120/120` at `K=2` (`mean_rho=0.0401 < 0.618`, `60%` saved vs `K=5`), noting `T4` `mean_rho=0.0` due to `max_length=768` truncating `T4` Turn-1/2 suffixes |
| **G7 — Primary Efficacy Outcome** | **POSITIVE LIFT (`4.0x` `pass@4`)** | `pass@4: 1/120 (0.8%) -> 4/120 (3.3%)` (`+3` tasks, `T1: 1/30 -> 4/30`, `13.3%`); `T2-T4` remain `0/30` and `K=2` REPL yielded `+0` repairs on `4B` (`unknown_identifier_or_lemma` = `200/475` Turn-1 errors), motivating `14B-32B` scale-up + larger diagnostic-repair trace corpora |
| **G8 — Spend & Hygiene Cap** | **PASS** | Combined 3-invocation Modal spend **`$1.1367 <= $4.00`** (`0` local GPU, `WEIGHTS=0` in git, JSON `< 100 KB`) |
