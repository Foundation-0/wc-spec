# Round 03 Report: `google/gemma-4-31B-it` Stage-3 Hardened `GaugeWhitenedActGRA` SFT + Server-Free `OfflineGRPO` + `Riccati K=2` REPL

> **Experiment ID:** `EXP-HALO-STAGE3-31B` (`Foundation-0/wc-spec`, `ft-gemma` track — **PRIMARY EFFICACY `G9` PASSED: `44/120` (`36.7%`) `pass@4` (`+24.2 pp`) & `53/120` (`44.2%`) `2`-turn `K=2 REPL` (`+27.5 pp`) vs R02b zero-shot [`1` training run `seed=42` over `3` eval seeds]; unmatched-budget vs `DeepSeek-V4.1-Flash` `1`-turn direct `pass@1` [`50/120`] — apples-to-apples `1`-turn `pass@1` is `40/120` [SFT-only diag `42/120`]; `G6` `HALT_GOODHART` TRIGGERED SAFELY AT GRPO STEP 3; ARM-2 UNIFORM LORA DEFERRED**)
> **Base Model Anchor:** `google/gemma-4-31B-it` (`31.27B` dense BF16, loaded strictly offline `HF_HUB_OFFLINE=1` from persistent Modal Volume `wc-spec-scale-cache` at `$0` re-download)
> **Hardware / Runtime Pins:** Remote Modal `1x NVIDIA H200` (`143,771 MiB` HBM3e, Driver `620.70.06`, CUDA `13.0`, `PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`); `0` local GPU usage (`CUDA_VISIBLE_DEVICES=""` locally)
> **Live Kernel & Anti-Cheat Gate:** `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` | `14/14` R5 + `3/3` kernel tripwires + `18/18` zero-escape R5 + `6/6` Goodhart R5 + `7/7` anti-doom R5 (**`0.0%` FN/FP**) | **`153/153` (`100%`) passing proofs audited zero-escape** | **`0` forbidden axioms** (`allowlist <= [propext, Quot.sound]`) | **`100.0%` exact Modal/local Lean `4.36.0` parity**
> **Benchmark Anchor:** Exact `120` unseen Pure-`Init` theorems (`seeds = [42, 1337, 2026]`, `T1–T4` $\times$ `30`, `SHA-256 = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`)
> **Trained Adapters (Persistent Volume Only, `WEIGHTS=0` in Git):** `wc-spec-scale-cache:/stage3_runs/round_03_gemma31b/{sft_adapter, grpo_adapter}` (`/hf` and `/corpus_stage3/` strictly read-only)
> **Modal `1x H200` Spend:** **`$5.3223 <= $8.00` cap** (`4,220.34s` H200 container wall @ `$4.54/hr`; `~$5.47` cumulative including two preflight fail-closed catches)

---

## 1. Headline Live Lean `4.36.0` Results (`n = 120` Unseen Pure-`Init` Theorems)

| Model / Stage (`HALO Track`) | `pass@1` (`CI95`) | `pass@4` (`CI95`) | `Riccati K=2 REPL` (`CI95`) | Combined `p@4 \| K=2` | `R_lex` (`T1 -> K2`) | Forbidden Axioms |
|---|---:|---:|---:|---:|---:|---:|
| `gemma-4-E4B-it` (`4B`, Day-2 GRPO+P4) | `0/120` (`0.0%`) | `4/120` (`3.3%`, `[1.3, 8.3]`) | `4/120` (`p@4`, `+0`) | — | — | `0` |
| `gemma-4-31B-it` (`31B`, Round 02b Zero-Shot) | `7/120` (`5.8%`, `[2.9, 11.6]`) | `15/120` (`12.5%`, `[7.7, 19.6]`) | `20/120` (`16.7%`, `[11.1, 24.3]`, `+13`) | — | `0.1592 -> 0.2731` | `0` |
| `gemma-4-31B-it` (**Stage-3A SFT-Only Diag**) | **`42/120` (`35.0%`, `[27.1, 43.9]`)** | — | — | — | — | **`0`** |
| **`gemma-4-31B-it` (Round 03 Stage-3 Final)** | **`40/120` (`33.3%`, `[25.5, 42.2]`)** | **`44/120` (`36.7%`, `[28.6, 45.6]`)** | **`53/120` (`44.2%`, `[35.6, 53.1]`, `+13`)** | **`55/120` (`45.8%`, `[37.2, 54.7]`)** | **`0.4164 -> 0.5172`** | **`0`** |
| **Delta vs Round 02b Zero-Shot `31B`** | **`+27.5 pp` (`5.71x`, `p < 1e-6`)** | **`+24.2 pp` (`2.93x`, `p = 1.0e-5`)** | **`+27.5 pp` (`2.65x`, `p = 3.0e-6`)** | — | **`+0.2572 / +0.2441`** | **`0`** |
| Frontier Ref: `DeepSeek-V4.1-Flash` (`1`-Turn Direct `p@1`, `0` Feedback) | `50/120` (`41.7%`, `[33.2, 50.6]`) | — | — | — | — | `0` |

- **Honest Budget Qualification vs Frontier Reference:** `53/120` (`44.2%`) `Riccati K=2 REPL` uses **`2`-turn compiler-diagnostic repair** (`graph_init_guard`), and combined `p@4 | K=2 = 55/120` (`45.8%`) uses up to `5` generations, whereas `DeepSeek-V4.1-Flash` (`50/120 = 41.7%`) is **`1`-turn direct greedy `pass@1` with `0` Lean compiler feedback** — turn/feedback budgets are **not matched**. On the apples-to-apples **`1`-turn direct `pass@1`** budget, `31B` Stage-3 Final scores **`40/120` (`33.3%`)** (Stage-3A SFT-only diag **`42/120` [`35.0%`]**) vs `DeepSeek-V4.1-Flash` **`50/120` (`41.7%`)**.
- **Statistical & Experimental Protocol Note:** Round 03 is **`1` SFT+GRPO training run (`seed=42`) evaluated across `3` held-out benchmark-generation seeds `[42, 1337, 2026]`** (independent `3`-seed AWS training rerun deferred to follow-up). Reported p-values use an **unpaired** one-sided Fisher exact test over the `120` paired Round-03 vs Round-02b tasks (`pass@1` exact `p = 3.36e-08`, stored as `0.0` at 6-dp in `results.json` and reported as `p < 1e-6`; `pass@4` `1.02e-05 -> 1.0e-5`; `K=2` `2.75e-06 -> 3.0e-6`).
- **Exact `G3` Modal/Local Parity:** Remote Modal container Lean `4.36.0` and independent local CPU Lean `4.36.0` matched on **`100.0%`** of task IDs across **`pass@1` (`40/40`), `pass@4` (`44/44`), `K=2 REPL` (`53/53`), and SFT-only diagnostic (`42/42`)**.
- **Exact Pure-`Init` Axiom Hygiene:** Observed axioms across all `153` passing proofs (`Turn-1 + Turn-2`) were strictly `{'propext': 153, 'Quot.sound': 128}` (`0` `sorryAx`, `0` `Classical.choice`, `0` `native_decide`; `153/153` passed hardened zero-escape lexer + `#print axioms` audit).

---

## 2. Per-Tier (`T1–T4`, `30` Each) & Per-Seed (`42`, `1337`, `2026`, `40` Each) Breakdown

| Model / Stage | `T1` (`Nat`/Mod, `/30`) | `T2` (`Int`/`QRat`, `/30`) | `T3` (Inductive, `/30`) | `T4` (`Mat2`/Gauge, `/30`) | Seed `42` (`/40`) | Seed `1337` (`/40`) | Seed `2026` (`/40`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `31B` Zero-Shot (R02b) `p@1 / p@4 / K=2` | `1 / 2 / 2` | `1 / 5 / 6` | `5 / 7 / 9` | `0 / 1 / 3` | `4 / 8 / 8` | `1 / 4 / 7` | `2 / 3 / 5` |
| `31B` Stage-3A SFT Diag `p@1` | `12` | `0` | `24` | `6` | `14` | `14` | `14` |
| **`31B` Stage-3 Final `p@1 / p@4 / K=2`** | **`10 / 14 / 16`** | **`0 / 0 / 1`** | **`24 / 24 / 24`** | **`6 / 6 / 12`** | **`13 / 15 / 18`** | **`13 / 14 / 18`** | **`14 / 15 / 17`** |
| **Stage-3 Final `p@4 \| K=2` Union** | **`18/30` (`60.0%`)** | **`1/30` (`3.3%`)** | **`24/30` (`80.0%`)** | **`12/30` (`40.0%`)** | **`18/40`** | **`19/40`** | **`18/40`** |
| **Delta `K=2` vs R02b Zero-Shot** | **`+14` (`8.0x`)** | **`-5` (Regression)** | **`+15` (`2.67x`)** | **`+9` (`4.0x`)** | **`+10`** | **`+11`** | **`+12`** |
| `DeepSeek-V4.1-Flash` (`1`-Turn Direct `p@1`) | `9` | `3` | `26` | `12` | `15` | `19` | `16` |

- **Massive Uplift on `T1`, `T3`, and `T4`:** `T1` surged `8.0x` (`2 -> 16/30` `K=2`, `18/30` `p@4|K=2`; apples-to-apples `1`-turn `pass@1 = 10/30` [SFT diag `12/30`] vs `DeepSeek-V4.1-Flash` `1`-turn `9/30`), `T3` jumped `2.67x` to `24/30` (`80.0%`), and `T4` quadrupled (`3 -> 12/30` `2`-turn `K=2` via `graph_init_guard` repair doubling Turn-1 `6 -> 12/30`, vs `DeepSeek-V4.1-Flash` `1`-turn `12/30` [unmatched budget; matched `1`-turn `pass@1` is `6/30`]).
- **3-Eval-Seed Stability (`1` Training Run):** Across the `3` held-out benchmark-generation seeds (`42`, `1337`, `2026`), the single Stage-3 checkpoint scored `13–14` `pass@1`, `14–15` `pass@4`, and `17–18` `K=2 REPL` (zero eval-seed collapse).

---

## 3. Training, `GaugeWhitenedActGRA`, `AntiGoodhartGate`, & Error Taxonomy Telemetry

### 3.1 Zero-Leak `/corpus_stage3/` & Stage-3A SFT (`149 / 200` Steps, `GaugeWhitenedActGRA` + `rstation_p40`)
- **Pre-Step-0 Integrity (`G2`):** Verified `/corpus_stage3/manifest.json` (`sha256:938ba7a16eb4a838...`) and all **`8/8` manifest shards** fail-closed for SHA-256 integrity; live contamination scan across all **`5/5` training-bearing shards** (`9,026` statements — the remaining `3` manifest files are non-training auxiliary artifacts excluded from SFT/GRPO loaders) confirmed **`0` exact AST matches** and **`0` 13-gram overlaps** vs `5cf85359...`.
- **Curated `rstation_p40` + `graph_init_guard` Curriculum:** `1,957` curated examples (`504` + `227` Gold `T2–T4` teacher proofs, `197` + `133` `K=2` repair traces [`199/200` `graph_init_guard` pass, `1` fallback], `268` live-verified standalone base tasks, `628` stratified base Pure-`Init` tasks -> `T1=298, T2=700, T3=590, T4=369`); `1,835` tokenized within `max_seq_len=2304`, `0` prefix mismatches, `0` BOS violations.
- **Optimization & Geometry (`G5`):** `259` LM modules (`L10..L59`, `L0..9` frozen, `L15+` `k/v` excluded, `0` vision/audio, `89,911,296 / 31,362,997,808 = 0.2867%` trainable, `100` `Weft` writers). Ran **`149` of `200` target steps** (`time_cutoff_hit = True`, cosine LR ended at `1.365e-5`; `144,797` tokens, `1,638.62s`, `88.4 tok/s`; loss **`2.2618 -> 0.0615`**, `0` non-finite steps):
  - Live PEFT training-path geometry (`_post_step_gauge_project` in FP64): `max_qr_orth_err = 7.72e-08 < 1e-6`, `max_nullspace_leak = 1.05e-08 < 1e-6`, `max_radial_cos = 6.26e-09 < 1e-6`, `max_eta_post = 8.00e-04 <= 8.00e-04` (`8,675` `Weft` clamp hits).
  - Live BF16 Newton-Schulz pre-NS leak `3.28e-03` cut **`724,900x`** to **`4.52e-09`** via FP64 Double-GS projection.
  - Standalone `GaugeWhitenedActGRA` activation-memory benchmark (not whole-run PEFT training memory; live SFT used PEFT LoRA + gradient checkpointing at **`66.047 GB`** peak allocated VRAM on `140.401 GB` H200): on real `31B` `L15_q_proj` (`d_in=5376 <= 6000`), live module bench measured **`99.89%`** activation reduction (`84.61%` total state+act reduction, `RoundingRemainder4Bit = 2.5 B/elem`), while its H200 bench `nullspace_leak` (`3.99e-05` SFT / `4.31e-05` GRPO) exceeded `1e-6` due to FP32/TF32 matmul metric evaluation in `actgra_lora.py:138` (tightened to FP64 post-run to match `qr_orth_err` and `_post_step_gauge_project`); on `L15_down_proj` (`d_in=21504 > 6000`), **`99.97%`** is an **analytical formula calculation only** (zero live module/geometry execution).

### 3.2 Stage-3B Server-Free `OfflineGRPO` & Hardened `AntiGoodhartGate` (`G6`)
- Loaded all `298/298` verified groups (`827` rollouts: `349` verified, `475` partial, `3` zero; `797` tokenized within `2304` tok, `ADAPTERS_OFF`, `verified_dominance_ok=True`; ref logps precomputed in `183.37s`).
- `GaugeWhitenedActGRA` Stage-3B geometry stayed exact (`qr=7.39e-08`, `leak=8.97e-09`, `radial_cos=2.29e-09`, `max_kl=0.00069`, `max_tactic_kl=0.27262`).
- **Fail-Closed `HALT_GOODHART` Triggered at Step 3:** Measured completion entropy hit `0.0000 < 0.05` across Steps `1–3` on the already-memorized teacher rollouts (`SFT loss_end = 0.0615`). *(Scope note: the live Round-03 script passed unmasked full-mean completion entropy `cur_ent_safe.mean()` to `AntiGoodhartGate`, tightened post-run in `modal_stage3_gemma31b.py` to mask by `keep_mask_bool`; because non-negative full-mean entropy was identically `0.0000` on Steps `1–3`, protected-token entropy was also `0.0000`, leaving `HALT_GOODHART` unaffected.)* `AntiGoodhartGate` escalated `beta_kl` `0.04 -> 0.08 -> 0.16 -> 0.32` and cleanly halted training (`HALT_GOODHART: PROTECTED_ENTROPY_COLLAPSE`) after `3` steps (`4,226` tokens, `58.07s`, `72.8 tok/s`), preserving Stage-3A capability.

### 3.3 Turn-1 / Turn-2 Behavioral Shift, `AntiDoomTacticGuard`, `Riccati` Contraction & Retention
- **Behavioral Transformation (`480` Turn-1 samples vs R02b zero-shot `31B`):**
  - `sorry` cheats: `11 -> 3` (`-72.7%`); `set_option`: `4 -> 0`; `R2` extra decls: `0 -> 0`; `R5` injections: `0 -> 0`
  - Mathlib tactic hallucinations: `10 -> 1` (`-90.0%`); inline prose comments: `142 -> 3` (`-97.9%`)
  - Constructive Pure-`Init` tactic adoption: `omega` **`220 -> 413` (`+87.7%`)**, `simp only` **`142 -> 281` (`+97.9%`)**, `have` `137`, `induction` `144`, `unfold` `36`.
- **`graph_init_guard` `K=2` Repair (`80` failed Turn-1 greedy tasks; `T1–T4` `max_new_tokens = 512/768/1536/1536`; reserved `T4 riccati_max_length = 3072` unused in Round 03):** `80/80` (`100%`) passed `graph_init_guard`; diagnostic breakdown: `unsolved_goals=38`, `unknown_identifier=24`, `syntax_or_other=18`; rescued **`+13` proofs** (`T1=+6, T2=+1, T4=+6`).
- **Non-Destructive `AntiDoomTacticGuard` (`G7`):** Checked `560` live eval proofs (`480` Turn-1 + `80` Turn-2); caught **`36` degenerate repetition loops** with **`0` false positives (`0.0%`)** on Lean-verified proofs (`7/7` R5 doom caught, `0/5` valid-control FP). *(Scope note: the preregistered `>= 3.0 pp` held-out capability-drop kill test vs an unguarded control was deferred alongside Arm 2 and remains untested in Round 03.)*
- **Live `Riccati` Hidden-State Contraction:** Across all `120` theorems on real final-layer `31B` pooled states `[h_0, h_1, h_2]` (`max_length=768`), aggregate **`108/120` (`90.0%`)** satisfied contraction (`mean_rho_hat = 0.1435 < 0.618`; `53` `VERIFIED_EARLY_HALT`, `61` `RICCATI_CONVERGED`, `6` `CONTRACTION_GUARD_MAX_K`). *(Sentinel disclosure: those aggregates include `40` Turn-1 `pass@1`-verified tasks that exited at `k=1` by verification precedence with structural defaults `rho_hat = 0.0, contraction_ok = True`; restricting to the `80` non-`k=1` tasks with measured `[h_0, h_1, h_2]` transitions gives `68/80` [`85.0%`] contractive [`61` `RICCATI_CONVERGED` + `7/13` contractive Turn-2 rescues; `6` non-contractive Turn-2 rescues + `6` `CONTRACTION_GUARD_MAX_K`] and implied measured `mean_rho_hat ≈ 0.2153 < 0.618`.)*
- **General-Capability Retention (`12` Neutral Keep Prompts, `477` Target Tokens):**
  - Base zero-shot: `NLL = 4.03159`, `PPL = 56.3506`, `top1 = 60.59%`
  - Post-Stage-3A SFT: `NLL = 3.60330`, `PPL = 36.7191`, `top1 = 60.80%` (`+0.21 pp`)
  - Post-Stage-3B Final: **`NLL = 3.60156` (`-0.4300`), `PPL = 36.6555`, `top1 = 60.59%` (`+0.00 pp` drop `<< 2.0 pp` limit)**!

---

## 4. Hardware, VRAM Headroom & NVML Energy Telemetry (`1x NVIDIA H200 141GB`)

- **VRAM Headroom (`G5`):** `vram_after_load = 58.251 GB`, `peak_vram_allocated = 86.362 GB` (`peak_reserved = 88.072 GB`, `smi_peak = 90.094 GB` / `140.401 GB` total) -> **`54.039 GB` free allocated VRAM headroom (`> 50 GB` gate PASS)**.
- **NVML Hardware Energy Telemetry (`telemetry_complete = True`, `8,374/8,374` samples, `0` fails):**
  - `nvml_avg_power_w = 406.43 W` (`max = 707.0 W`, `temp_mean = 51.31 C`, `temp_max = 71.0 C`)
  - `energy_wh_run = 476.435 Wh` (`1,715.17 kJ` across `4,220.12s`)
  - `energy_j_per_tok = 5.9242 J/tok` | `energy_tok_per_j = 0.1688 tok/J` (**`289,519` train+generation tokens accounted** — sums SFT train, SFT diag gen, GRPO train, and Turn-1/Turn-2 eval gen while omitting retention `477x3`, GRPO ref-precompute `797` rollouts / `183.37s`, Riccati pooling `360` prompts, and init probes against full-run `1,715.17 kJ`, so `5.9242 J/tok` is conservative)
  - *Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
- **Spend Accounting:** Single Modal `1x H200` run `4,220.34s` (`4,239.26s` client wall) @ `$4.54/hr` = **`$5.3223 <= $8.00` cap** (plus `~$0.15` across two short fail-closed preflight catches -> `~$5.47` cumulative, `<= $8.00`).

---

## 5. Preregistered Kill-Gate Audit (`G1–G10`) & Honest Negative Findings

| Gate | Status | Verified Measurement / Honest Accounting |
|---|---|---|
| **G1 — Zero Anti-Cheat & Zero-Escape** | **`PASS`** | `14/14` R5 + `3/3` tripwires + `18/18` zero-escape R5 (`0` FN/FP); `153/153` passing proofs zero-escape audited; `0` forbidden axioms |
| **G2 — Zero Contamination** | **`PASS`** | `manifest.json` (`938ba7a1...`, `8/8` integrity shards verified); `0` AST / `0` 13-gram overlap across `5/5` training-bearing shards (`9,026` statements) vs `5cf85359...` |
| **G3 — Modal/Local Lean Parity** | **`PASS`** | `100.0%` exact task-ID agreement: `pass@1=40`, `pass@4=44`, `K=2 REPL=53` (and SFT diag `42/42`) |
| **G4 — `GEMMA4_BOS_CONTRACT`** | **`PASS`** | `3,627/3,627` train/eval/retention prompts checked, `0` violations *(concatenated Riccati `[h1, h2]` suffix BOS re-check added post-run in `modal_stage3_gemma31b.py`)* |
| **G5 — `GaugeWhitenedActGRA` & VRAM** | **`PASS`** | `0` non-LM/frozen/Henrici violations; live training path `qr=7.72e-08`, `leak=1.05e-08`, `radial_cos=6.26e-09`, `54.039 GB` free VRAM; standalone `L15_q_proj` bench `act_red=99.89%` (`leak=3.99e-05` TF32 metric, tightened to FP64); `L15_down_proj` `99.97%` analytical only |
| **G6 — Hardened `AntiGoodhartGate`** | **`FAIL` (`HALT_SAFE`)** | `min_protected_entropy=0.0 < 0.05` (full-mean completion entropy on post-SFT teacher rollouts; masked in post-run fix) triggered `BOOST_KL_BETA -> HALT_GOODHART` at Step 3 (`max_kl=0.00069`) |
| **G7 — Non-Destructive Anti-Doom** | **`PASS` (Scoped)** | `7/7` R5 doom caught, `0/5` valid FP; `36/560` live loops flagged with `0` FP on verified proofs *(unguarded `>= 3.0 pp` drop kill check deferred with Arm 2)* |
| **G8 — Zero-Copy `P3` Parity** | **`PASS` (Bench-Only)** | Standalone H200 synthetic-KV bench (`50` iters, legacy key `*_20iters_ms`; GRPO ran full forwards): `opt` rejected, `data_ptr` equal, `stride(0)==0`, `0` B copied, `Δ=5.72e-06 < 1e-5`, `3.73x` tree cut (`0.74x` raw H200 micro-kernel at `P=328`) |
| **G9 — Primary Efficacy & Retention** | **`PASS_PRIMARY_ARM2_DEFERRED`** | `1` training run (`seed=42`) / `3` eval seeds: `+24.2 pp` `pass@4` (`p=1e-5`), `+27.5 pp` `K=2` (`p=3e-6`, unmatched vs `DeepSeek-V4.1-Flash` `1`-turn `50/120`; matched `1`-turn `pass@1=40/120`), `0.00 pp` retention drop; **Arm 2 deferred (`actgra_superiority_claimed=false`)** |
| **G10 — `weft-loom` Bundle** | **`PASS`** | `<30 KB` `results.json`, `verify.py` live R5 + `REPORT`/`INDEX` parity + `3x -I` bit-identical + `aletheia mutate >=90%`, `WEIGHTS=0` in git (~`171.5 MB` BF16 adapters volume-only), `simulated_submission/` reconciled to `31B`, dynamic G10 in `score_stage3_31b.py`, readiness & `audit-check` `0` findings |

### Honest Negative Findings & Actionable Round-04 Fixes
1. **Stage-3B Off-Policy `OfflineGRPO` Entropy Collapse (`G6` `HALT_GOODHART`):** Training Stage-3A SFT to `loss = 0.0615` (`149/200` steps) on the teacher corpus caused token entropy on the same teacher rollouts to collapse (`0.0 < 0.05`), so `AntiGoodhartGate` halted Stage-3B at Step 3 (`42 -> 40` `pass@1`). Almost all uplift (`+27.5 pp`) came from Stage-3A `GaugeWhitenedActGRA` SFT + `rstation_p40` + `graph_init_guard` `K=2` repair. **Fix:** stop SFT earlier (`~80–100` steps, `loss ~0.25`) and generate fresh **on-policy `31B` rollouts** for Stage-3B GRPO.
2. **`T2` (`Int`/`QRat`) Regression (`6/30 -> 1/30`, `-5`):** SFT over-sharpening collapsed sampling diversity (`pass@1 == pass@4` on `T2/T3/T4`), causing missing sign-case splits (`Int.mul_nonneg (by omega) (by omega)`) and `rw [Int.mul_assoc, ...]` repetition loops on nonlinear `Int`/`QRat` goals. **Fix:** on-policy `31B` `T2` repair rollouts + earlier SFT stopping to restore `pass@4` diversity.
3. **Unmatched Frontier Budget, Deferred Controls, & Standalone-Bench Scope:** Reaching `53/120` required `2`-turn compiler feedback (`K=2 REPL`), whereas `DeepSeek-V4.1-Flash` reached `50/120` in `1`-turn direct `pass@1` (`31B` matched `1`-turn `pass@1` is `40/120`, SFT diag `42/120`). Arm 2 (matched Uniform LoRA), the `G7` unguarded anti-doom drop check, and an independent `3`-seed AWS training rerun were not run inside the `$8.00` cap, so no superiority claim is made for `GaugeWhitenedActGRA` over Uniform LoRA. Similarly, `G8` `P3` `PrefixHoistCache` was verified only in a standalone synthetic-KV micro-benchmark (`0.74x` at short `P=328, C=64, G=8` over `50` iters despite `0` bytes copied and `3.73x` token compression; GRPO training ran full forwards), and `G5` `99.89%`/`99.97%` activation reductions were module-bench / analytical rather than whole-run PEFT memory. Separately, companion interpretability scaling showed `google/gemma-4-31B-it` has `0` KV-shared layers (`60` independent dense layers); Round 04 should ablate unlocking `L15+` `k_proj/v_proj` alongside Arm 2.
