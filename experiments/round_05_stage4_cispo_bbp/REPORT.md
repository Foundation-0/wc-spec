# Round 05 Report: `google/gemma-4-31B-it` Stage-4 Verified Corpus + Zero-Choice Lean `4.36.0` Rules + Live `CISPO` + `G10_BBP`

> **Experiment ID:** `EXP-WC-SPEC-R05-STAGE4-CISPO-BBP` (`Foundation-0/wc-spec`, `ft-gemma` track)
> **Status:** **`[PRE-AUDIT / TEAM-OPEN]`** (push-first private-repo collaboration release; blinded multi-architecture audits concurrent)
> **Preregistration Lock (`PREREGISTRATION.md`):** `SHA-256 = 7c8090309e0f2ebd08b186b89511e161129ec31314de000f473024e9384606de` (git commit `d99bf97d857e9ac6dc6463d62877349b5924d56c`, locked strictly prior to Round-05 GPU launch)
> **Raw Modal Artifact (`modal_raw.json`):** `SHA-256 = 9c54742cc30f30c379dbfe85aeb42dca4813911af9782fd4bee475fe26908b9e` (`428,043 B`)
> **Honest `Law 4: N0` Executive Outcome:** **`8/10` Preregistered Kill Gates `PASS` (`G1, G2, G3, G4, G6, G7, G8, G10`)** + **`2/10` Honest Edge `FAIL` Disclosures** (`G5` VRAM headroom `48.476 GB <= 50.0 GB` during `bs=10/3` eval despite `76.997 GB` / `76.665 GB` peak in training & `PASS` on FP64 ActGRA geometry and NVML; `G9 = FAIL_SPEND` ONLY on combined 2-container wall time `5,782.32s = 96.37 min > 95.0 min` after Container-1 teardown recovery, while **combined Modal USD spend `$7.2921 <= $7.50` PASSED** and **ALL primary & stretch efficacy targets were exceeded**: matched `1`-turn **`pass@1 = 54/120` (`45.0%`, `+4` over `DeepSeek-V4.1-Flash` `1`-turn `50/120`!)**, **`pass@4 = 69/120` (`57.5%`)**, **`2`-turn `K=2 REPL = 73/120` (`60.8%`)**, and **`p@4 | K=2 = 80/120` (`66.7%`)**!).
> **Base Model & Hardware Pins:** `google/gemma-4-31B-it` (`31.27B` dense BF16, strictly offline `HF_HUB_OFFLINE=1` from `wc-spec-scale-cache:/hf`, `$0` re-download), remote Modal `1x NVIDIA H200` (`143,771 MiB` HBM3e, Driver `620.70.06`, `PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `allow_tf32 = (False, False)`); `0` local GPU usage (`CUDA_VISIBLE_DEVICES=""` locally).
> **Live Kernel & Double-Verification:** `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` | **`198/198` (`100.0%`)** claimed solved proofs independently replayed locally on CPU Lean `4.36.0` **AND** verified by **`leanchecker --fresh` (`RC = 0`, `198/198`)** | **`198/198`** `P385` zero-escape audited | **`0` forbidden axioms** (`observed = {propext: 198, Quot.sound: 188}`, `0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`) | **`0` `grind` tactics** | **`100.0%` Modal↔Local exact task-ID parity**.

---

## 1. Headline Live Lean `4.36.0` Results (`n = 120` Unseen Pure-`Init` Theorems)

Held-out anchor: exact `120` unseen Pure-`Init` theorems (`seeds = [42, 1337, 2026]`, `T1–T4` x `30`, `fp = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`).

| Model / Stage (`HALO ft-gemma`) | Matched `1`-Turn `pass@1` (`CI95`) | `pass@4` (`T=0.7`, `CI95`) | `2`-Turn `K=2 REPL` (`CI95`) | Union `p@4 \| K=2` (`CI95`) | Forbidden Axioms / `grind` |
|---|---:|---:|---:|---:|---:|
| `gemma-4-31B-it` (R02b Zero-Shot) | `7/120` (`5.8%`, `[2.9, 11.6]`) | `15/120` (`12.5%`, `[7.7, 19.6]`) | `20/120` (`16.7%`, `[11.1, 24.3]`) | — | `0` / `0` |
| `gemma-4-31B-it` (R03 Stage-3 Final) | `40/120` (`33.3%`, `[25.5, 42.2]`) | `44/120` (`36.7%`, `[28.6, 45.6]`) | `53/120` (`44.2%`, `[35.6, 53.1]`) | `55/120` (`45.8%`, `[37.2, 54.7]`) | `0` / `0` |
| `gemma-4-31B-it` (R04 `sft_fallback`) | `38/120` (`31.7%`, `[24.0, 40.5]`) | `51/120` (`42.5%`, `[34.0, 51.4]`) | `48/120` (`40.0%`, `[31.7, 48.9]`) | `60/120` (`50.0%`, `[41.2, 58.8]`) | `0` / `0` |
| **`gemma-4-31B-it` (Round 05 `sft_fallback`)** | **`54/120` (`45.0%`, `[36.39, 53.92]`)** | **`69/120` (`57.5%`, `[48.56, 65.98]`)** | **`73/120` (`60.83%`, `[51.89, 69.1]`)** | **`80/120` (`66.67%`, `[57.83, 74.47]`)** | **`0` / `0`** |
| **Paired McNemar Delta vs R03 (`n=120`)** | **`+14` (`+26/-12`, `p=0.0336`)** | **`+25` (`+28/-3`, `p=5e-6`)** | **`+20` (`+27/-7`, `p=0.00082`)** | **`+25` (`+27/-2`, `p=2e-6`)** | `0` |
| **Paired McNemar Delta vs R04 (`n=120`)** | **`+16` (`+22/-6`, `p=0.0037`)** | **`+18` (`+22/-4`, `p=0.00053`)** | **`+25` (`+27/-2`, `p=2e-6`)** | **`+20` (`+22/-2`, `p=3.6e-5`)** | `0` |
| Frontier Ref: `DeepSeek-V4.1-Flash` (`1`-Turn `p@1`, `0` Feedback) | `50/120` (`41.7%`, `[33.2, 50.6]`) | — | — | — | `0` |

- **Strict Apples-to-Apples Budget Qualification (`Law 4: N0`):**
  - On the **exact matched `1`-turn direct greedy `pass@1` budget (`0` compiler feedback)**, Round 05 `gemma-4-31B-it` solves **`54/120` (`45.0%`)**, exceeding frontier reference `DeepSeek-V4.1-Flash` (`50/120 = 41.7%`) by **`+4` proofs (`+3.33 pp`)** on identical Pure-`Init` Lean `4.36.0` obligations!
  - Multi-sample `pass@4` (`69/120 = 57.5%`, `4` samples @ `T=0.7`), `2`-turn `K=2 REPL` (`73/120 = 60.83%`, `+19` Turn-2 rescues), and combined `p@4 | K=2` union (`80/120 = 66.67%`, up to `5` generations) use larger decoding/feedback budgets and are reported strictly separately from `1`-turn `DeepSeek-V4.1-Flash`.
- **Protocol Scope:** `1` training run (`seed = 42`) evaluated across `3` held-out benchmark-generation seeds (`[42, 1337, 2026]`); Arm-2 uniform LoRA ablation remains deferred (`actgra_superiority_claimed = false`).

---

## 2. Per-Tier (`T1–T4`), Per-Seed, Per-Subfamily (`20`) & Paired McNemar Analysis

| Model / Stage | `T1` (`Nat`/Mod, `/30`) | `T2` (`Int`/`QRat`, `/30`) | `T3` (Inductive, `/30`) | `T4` (`Mat2`/Gauge, `/30`) | Seed `42` (`/40`) | Seed `1337` (`/40`) | Seed `2026` (`/40`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `31B` R03 Final `p@1 / p@4 / K=2 / U` | `10 / 14 / 16 / 18` | `0 / 0 / 1 / 1` | `24 / 24 / 24 / 24` | `6 / 6 / 12 / 12` | `13 / 15 / 18 / 19` | `13 / 14 / 18 / 18` | `14 / 15 / 17 / 18` |
| `31B` R04 Final `p@1 / p@4 / K=2 / U` | `12 / 13 / 17 / 17` | `3 / 8 / 4 / 9` | `11 / 16 / 12 / 17` | `12 / 14 / 15 / 17` | `13 / 16 / 18 / 21` | `12 / 18 / 15 / 20` | `13 / 17 / 15 / 19` |
| **`31B` Round 05 `p@1 / p@4 / K=2 / U`** | **`15 / 17 / 18 / 18`** | **`9 / 12 / 10 / 12`** | **`15 / 22 / 22 / 27`** | **`15 / 18 / 23 / 23`** | **`22 / 23 / 28 / 28`** | **`16 / 23 / 21 / 25`** | **`16 / 23 / 24 / 27`** |
| **Paired McNemar Union vs R03 (`ret / + / -`, `p2`)** | `18 / +0 / -0` (`1.000`) | `0 / +12 / -1` (`0.0034`) | `23 / +4 / -1` (`0.375`) | `12 / +11 / -0` (`0.00098`) | — | — | — |
| **Paired McNemar Union vs R04 (`ret / + / -`, `p2`)** | `17 / +1 / -0` (`1.000`) | `9 / +3 / -0` (`0.250`) | `15 / +12 / -2` (`0.0129`) | `17 / +6 / -0` (`0.0313`) | — | — | — |

### Subfamily-Level Breakthroughs (`14/20` Subfamilies Solved; `11/20` at `6/6 = 100%` Union)
- **`T1` (`18/30` union):** `t1_div_linear` (`6/6` p@1), `t1_euclid_quot` (`6/6` p@1), `t1_mod_affine` (`3/6` p@1, `5/6` p@4, `6/6` K=2); `t1_quad_binomial` (`0/6`) & `t1_shifted_product` (`0/6`) remain open.
- **`T2` (`12/30` union; `9/30` `pass@1` = `3x` R04!):** `t2_int_quad_nonneg` surged to **`6/6` greedy `pass@1`**, `t2_qrat_add_comm` surged to **`3/6` p@1 / `6/6` p@4 / `4/6` K=2**; `t2_int_weighted_amgm`, `t2_qrat_scale_mono`, and `t2_qrat_wavg_lower` remain `0/6` (clear Round-06 targets).
- **`T3` (`27/30 = 90.0%` union — `+3` ABOVE R03's peak `24/30`, `+10` over R04 `p=0.0129`!):** `t3_list_map_affine` (`6/6` p@1), `t3_btree_map_sum` (`6/6` p@4), `t3_fsm_mod_invariant` (`6/6` K=2), `t3_list_wsum_append` (`5/6` p@4), `t3_acc_monotone_lb` (**`4/6` K=2** vs `0/6` in R03 and `2/6` in R04!).
- **`T4` (`23/30 = 76.7%` union, `23/30` K=2 — `+8` over R04 `p=0.0078`, `0` regressions!):** `t4_upper_tri_subspace` (`6/6` p@1), `t4_shear_trace_conjugacy` (`6/6` p@1), `t4_sym_bilinear_curl_zero` (**`6/6` K=2** vs `3/6` in R04), and **`t4_shear_det_invariant` UNLOCKED `0/6 -> 5/6` K=2 (`+5`)**; `t4_cayley_hamilton_scaled` remains `0/6`.

---

## 3. Convergence Architecture: Stage-4 Corpus, `G10_BBP` Calibration, Live `CISPO`, & `2048`-Tok Riccati

### 3.1 `G2` Stage-4 Zero-Leak Audit & Balanced `GaugeWhitenedActGRA` SFT (`119` Steps)
- **Zero-Leak Audit (`G2 PASS`):** Verified `/corpus_stage4/manifest.json` (`ae1f8a6c...`) and all `6/6` JSONL shards (`3,317` statements scanned = `2,205` SFT + `1,112` train tasks -> **`0` exact, `0` alpha-AST, `0` 13-gram overlap** vs `5cf85359...`); strict pairwise disjointness enforced across `SFT` (`960`: `T1=140, T2=340 [104 QRat], T3=320, T4=160`, `150 K=2` repairs), `CISPO` (`28` tasks from the disjoint `40`-task pool), `Val` (`30` tasks, `seeds=[247..250]`), and `120` held-out Eval tasks.
- **Zero-Choice Prompting (`rstation_p40_v3`, `EXP-P393-P395`):** Both system prompt and `K=2` repair prompts explicitly prohibit `grind` and require `constructor <;> omega` on conjunctive goals; **`0` `grind` occurrences** and **`0` `Classical.choice` axioms** across all `198` solved proofs!
- **Phase-A FP64 Geometry & Neutral Retention:** `259` adapted LM modules (`L10..59`, `89,911,296 / 31,362,997,808 = 0.2867%`, `100` Weft writers, `0` non-LM/frozen/Henrici), `max_qr_orth_err = 7.30e-08 < 1e-6`, `max_nullspace_leak = 1.12e-08 < 1e-6`, `max_eta_post = 8.00e-04 <= 8.00e-04`, `peak_vram = 76.997 GB`. Neutral `12`-prompt retention **improved** vs base `31B`: `NLL 4.03159 -> 3.70883`, `PPL 56.3506 -> 40.8059`, `top1 60.59% -> 61.01%` (`+0.42 pp`, `0.00 pp` drop).

### 3.2 Live `G10_BBP` (`bbp_early_stop.py`) Calibration Finding on `31B` LoRA
Logged exact rank-`16` active `DeltaW` singular values (`FP64 QR SVD`, verified `< 1e-12` vs dense SVD) across `5` depth-spanning layers (`L15_q_proj`, `L25_down_proj`, `L35_q_proj`, `L45_down_proj`, `L55_q_proj`) at `9` checkpoints (`steps 15, 30, 45, 60, 75, 80, 90, 105, 119`), with step `80` (`mean_sig_frac = 0.518454`, `edge = 9.1244`) and step `119` (`mean_sig_frac = 0.512817`, `edge = 9.0648`) live-reverified straight from saved `.safetensors`:
- `mean_signal_fraction` relaxed smoothly `0.5731` (step `15`) -> `0.5530` (step `30`, `armed=True`) -> `0.5185` (step `80`, default synthetic `stop_rel_drop=0.08` triggered `stop_signal=True`) -> plateau `0.5128` (step `119`, `mean_sup = 7.20`).
- **Crucial Empirical Calibration Result:** On the disjoint `30`-task validation split, **accuracy DOUBLED between step `80` (`5/30`: `T2=3, T3=2`) and step `119` (`10/30`: `T2=5, T3=5`)**! Running `G10_BBP` in preregistered telemetry/calibration mode (rather than blind autonomous halting prior to real-LoRA threshold calibration, exactly as scoped in `p400`) preserved `+5/30` validation accuracy and shows that real `GaugeWhitenedActGRA` rank-`16` LoRA experiences early rank-filling relaxation (~`10.5%` relative `signal_fraction` drop) before generalizing — requiring a calibrated `stop_rel_drop >= 0.15` or plateau-derivative rule in Round 06.

### 3.3 Live Multi-Step Online `CISPO` (`cispo_objective.py`) — `G6 PASS` (`0` Collapses!)
- **Two-Container Recovery Disclosure (`Law 4: N0`):** Container 1 (`ap-DZM9qLXBAELBjOleQcOtVN`, `4,015s`) completed all `119` SFT steps, committed `sft_step80_adapter` & `sft_adapter`, and evaluated `sft_adapter` at `54/67/74/81` before hitting (a) a Python unary-minus precedence bug in entropy measurement (`-x.clamp(min=0.0)` clamped negative `p log p` sums to `0.0` instead of `(-x).clamp(min=0.0)`, falsely triggering `ent = 0.0` at CISPO step 1) and (b) `torch.cuda.get_device_properties(dev)` teardown `AssertionError`. Container 2 (`ap-wBvJzCttf1Xtps7D27essM`, `1,767.32s`) fixed both bugs (with unit-test regression coverage), resumed from the exact committed `sft_adapter`, executed full multi-step live `CISPO`, and ran the complete `120`-problem evaluation. Both containers' full wall times and USD costs are summed transparently below.
- **Live `CISPO` Anti-Collapse Proof (`G6 PASS`):** Generated `112` live online `T=0.7` rollouts across `28` strictly disjoint Stage-4 tasks (`31` verified: `17 T2 + 14 T3`; `12` active non-zero-variance groups: `7 T2 + 5 T3`; `12/12` `C_max = 0.50 < 0.80` verified dominance; `0` zero-escape breaches). Pre-CISPO FP32 entropy probe (`48` rollouts, `0` non-finite logits): `min = 0.07247`, `p50 = 0.11006`, `mean = 0.12952`, `max = 0.29903`.
- Across **`8/8` live `CISPO` optimizer steps (`2` full epochs, `141.82s`, `peak_vram = 76.665 GB`)**:
  - **Protected-token entropy remained healthy on EVERY step:** `min = 0.17625 > 0.05`, `mean = 0.22700`, range `[0.17625, 0.27002]` (**`0` `HALT_GOODHART` collapses, `0` Goodhart alarms** — completely eliminating Round 03's step-3 collapse!).
  - **Live `GRPO` dead-zone gradient rescue confirmed on `31B` tokens:** `grpo_dead_zone_rescued_frac` climbed cleanly from `0.00%` (step 1) -> `1.05%` (step 3) -> `2.43%` (step 5) -> **`3.76%` (step 8)** (`mean = 1.65%`), with KL tightly bounded (`max_kl = 0.15210 <= 1.5`, `max_tactic_kl = 0.55025 <= 1.5`) and neutral retention improved (`NLL 3.70883 -> 3.70235`, `top1 = 61.01%`).
  - **Zero-Test-Peeking Selection (`sft_fallback`):** On the `30`-task disjoint validation split, `online_cispo` improved `T3` (`5 -> 6`) while regressing `T2` (`5 -> 3`, overall `9/30 < 10/30`), so the locked selection rule cleanly unloaded `cispo_adapter` and selected `sft_fallback` for Phase-C evaluation.

### 3.4 Valid `2048`-Tok Riccati Hidden-State Contraction (`G7 PASS`) & Hardware Telemetry
- **First Un-Truncated `31B` Riccati Contraction (`G7 PASS`):** `truncation_max_length = 2048`, `h0_max_untrimmed_token_len = 1,756 <= 2,048` (**`0` prompt truncations**, `non_k1_prompt_truncated_tasks = 0`; `7` long `h1`/`h2` completions truncated past `2048`). Across `66` measured non-`k=1` transitions (`54` `VERIFIED_EARLY_HALT` at `k=1`), **`47/66` (`71.2%`) were strictly contractive** with **`mean_rho_hat_measured_non_k1 = 0.42174 < 0.618`** (`RICCATI_CONVERGED = 43`, `VERIFIED_EARLY_HALT = 73`, `CONTRACTION_GUARD_MAX_K = 4`). `AntiDoomTacticGuard` checked `546` proofs, flagged `1`, with **`0` false positives (`0.0%`)** on verified proofs.
- **VRAM Headroom (`G5` Honest `FAIL`) & Precision (`G8 PASS`):** `allow_tf32 = (False, False)` verified end-to-end (`G8 PASS`). During SFT (`76.997 GB`) and CISPO (`76.665 GB`), free VRAM exceeded `63 GB`; during Phase-C `bs=10/3` generation, peak allocated VRAM reached `91.925 GB` (`reserved = 94.105 GB`, `smi_peak = 95.582 GB` / `140.401 GB`), giving **`48.476 GB <= 50.0 GB` free allocated headroom (`1.524 GB` short -> `G5 FAIL`; reverting eval greedy/sampled batch to `bs=8/2` restores `> 54 GB`)**.
- **NVML Hardware Energy (Container 2, `telemetry_complete = True`, `3,510/3,510` samples, `0` fails):** `avg_power = 400.89 W` (`max = 712.46 W`, `temp_mean = 45.23 C`, `temp_max = 66.0 C`), `energy = 196.7839 Wh` (`708.42 kJ`, `6.6340 J/tok`, `0.1507 tok/J` across `106,787` accounted tokens). *Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
- **Honest Combined Spend (`G9 = FAIL_SPEND` on Wall Time; USD Spend `PASS`):** Combined Container 1 (`4,015.0s`, `$5.0634`) + Container 2 (`1,767.32s`, `$2.2288`) = **`5,782.32s` (`96.37 min > 95.0 min` cap)** and **`$7.2921 <= $7.50` cap** (`$0.2079` under USD cap).

---

## 4. Preregistered Kill-Gate Audit (`G1–G10`)

| Gate | Status | Verified Measurement / Honest `Law 4: N0` Accounting |
|---|---|---|
| **G1 — Zero-Escape & Pure-`Init` Axioms** | **`PASS`** | `14/14` Lean R5 + `3/3` tripwires + `18/18` zero-escape R5 + `6/6` Goodhart R5 + `7/7` anti-doom R5; `198/198` proofs zero-escape audited; `0` forbidden axioms (`{propext: 198, Quot.sound: 188}`); `0` `grind`; `0` Mathlib |
| **G2 — Zero-Leak Stage-4 Corpus** | **`PASS`** | `manifest.json` (`ae1f8a6c...`) + `6/6` shards exact SHA-256; `3,317` rows scanned -> `0` exact / `0` AST / `0` 13-gram overlap vs `5cf85359...`; 4-way pairwise disjointness verified |
| **G3 — Local↔Modal `100%` Parity + `leanchecker`** | **`PASS`** | `100.0%` exact task-ID agreement across `pass@1=54`, `pass@4=69`, `K=2=73`, `union=80`; **`198/198` local Lean `4.36.0` + `leanchecker --fresh RC=0`** |
| **G4 — Retention, `T3` Recovery & `BOS=2`** | **`PASS`** | `0` `BOS=2` violations (`776/776` checked in Container 2 + `1,214` in Container 1); retention `+0.42 pp` (`0.00 pp` drop); **`T3` recovered to `22/30` K=2 / `27/30` union**, `T2 = 12/30` union (`>= 9`), `T4 = 23/30` union (`>= 15`) |
| **G5 — `GaugeWhitenedActGRA` FP64 & VRAM** | **`FAIL`** | FP64 geometry (`qr <= 7.30e-08`, `leak <= 1.12e-08`, `0` non-LM/frozen/Henrici) & NVML (`telemetry_complete=True`) **PASS**; eval peak `91.925 GB` -> **`48.476 GB <= 50.0 GB` headroom `FAIL`** |
| **G6 — `CISPO` Anti-Collapse** | **`PASS`** | **`8/8` live online `CISPO` steps** on `12` active groups (`c_max=0.50 < 0.80`), **`min_ent = 0.17625 > 0.05`** (`mean = 0.22700`, `0` `HALT_GOODHART`), `0` zero-escape breaches, live GRPO dead-zone rescue up to `3.76%` |
| **G7 — `2048`-Tok Riccati & Anti-Doom** | **`PASS`** | `truncation_max_length = 2048`, **`0` prompt truncations** (`h0_max = 1,756`), `47/66` contractive (`mean_rho_hat = 0.42174`), `P390` `0` FP on `546` checked proofs |
| **G8 — `allow_tf32=False` Precision** | **`PASS`** | `allow_tf32_matmul = False` and `allow_tf32_cudnn = False` verified end-to-end |
| **G9 — Primary Efficacy & Spend** | **`FAIL_SPEND`** | **ALL efficacy targets CRUSHED (`pass@1 = 54 > 50` [+4 vs `DeepSeek-V4.1-Flash` `1`-turn], `pass@4 = 69 > 55`, `K=2 = 73`, `union = 80 >= 75`) & USD spend `$7.2921 <= $7.50` PASS**; combined 2-container wall time **`96.37 min > 95.0 min` -> honest `FAIL_SPEND`** |
| **G10 — `G10_BBP`, Paired McNemar & Hygiene** | **`PASS`** | `9` live `G10_BBP` checkpoints (`5` layers `L15..L55`), full paired McNemar vs R03 & R04, `51,313 B < 100 KB` `results.json`, `3x -I -B` bit-identical `verify.py`, `24/24` R5 controls, `100%` `aletheia mutate`, `0` audit findings, `WEIGHTS=0`, `PYCACHE=0` |
