# Round 04 Report: `google/gemma-4-31B-it` `T2` Recovery + Regularized `GaugeWhitenedActGRA` SFT vs Online `T=0.7` Live-Lean GRPO

> **Experiment ID:** `EXP-HALO-R4-T2-RECOVERY` (`Foundation-0/wc-spec`, `ft-gemma` track — **HONEST `Law 4: N0` OUTCOME: `G9` `FAIL_PRIMARY_EFFICACY` [`T2 K=2 = 4/30 < 10`, `pass@1 = 38/120 < 46`, `K=2 = 48/120 < 60`] & `G5` `FAIL` [`vram_headroom = 46.365 GB <= 50.0 GB`; FP64 geometry & live `L15_q_proj` bench `3.645e-09 < 1e-6` PASSED], DESPITE NEW OVERALL RECORDS ON `pass@4 = 51/120` [`42.5%`, `+7` vs R03] & COMBINED `p@4 | K=2 = 60/120` [`50.0%`, `+5` vs R03], `T2 pass@4 = 8/30` [`+8` vs R03, `+3` vs R02b], `T1 K=2 = 17/30`, AND `T4 K=2 = 15/30` [`p@1 = 12/30`, `2x` R03]; `G6` `PASS_SAFE_FALLBACK` TO PHASE-A SFT DUE TO FRUGAL TIME GUARD; `1` TRAINING RUN `seed=42` OVER `3` EVAL SEEDS; ARM-2 UNIFORM LORA DEFERRED**)
> **Base Model Anchor:** `google/gemma-4-31B-it` (`31.27B` dense BF16, loaded strictly offline `HF_HUB_OFFLINE=1` from persistent Modal Volume `wc-spec-scale-cache:/hf` at `$0` re-download)
> **Hardware / Runtime Pins:** Remote Modal `1x NVIDIA H200` (`143,771 MiB` HBM3e, Driver `620.70.06`, CUDA `13.0`, `PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`); `0` local GPU usage (`CUDA_VISIBLE_DEVICES=""` locally)
> **Live Kernel & Anti-Cheat Gate:** `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` | `14/14` R5 + `3/3` kernel tripwires + `18/18` zero-escape R5 + `6/6` Goodhart R5 + `7/7` anti-doom R5 (**`0.0%` FN/FP**) | **`138/138` (`100%`) passing proofs audited zero-escape** | **`0` forbidden axioms** (`allowlist <= [propext, Quot.sound]`) | **`100.0%` exact Modal/local Lean `4.36.0` parity**
> **Benchmark Anchor:** Exact `120` unseen Pure-`Init` theorems (`seeds = [42, 1337, 2026]`, `T1–T4` $\times$ `30`, `SHA-256 = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`)
> **Trained Adapter (Persistent Volume Only, `WEIGHTS=0` in Git):** `wc-spec-scale-cache:/stage3_runs/round_04_t2_recovery/sft_adapter` (`online_grpo_adapter = null` due to frugal cutoff safe fallback; `/hf`, `/corpus_stage3/`, and `/stage3_runs/round_03_gemma31b/` strictly untouched)
> **Modal `1x H200` Spend:** **`$3.7444 <= $4.50` cap** (`2,969.15s` H200 container wall / `2,987.95s` client wall @ `$4.54/hr`; `$0.7556` under cap)

---

## 1. Headline Live Lean `4.36.0` Results (`n = 120` Unseen Pure-`Init` Theorems)

| Model / Stage (`HALO Track`) | `pass@1` (`CI95`) | `pass@4` (`CI95`) | `Riccati K=2 REPL` (`CI95`) | Combined `p@4 \| K=2` (`CI95`) | `R_lex` (`T1 -> K2`) | Forbidden Axioms |
|---|---:|---:|---:|---:|---:|---:|
| `gemma-4-E4B-it` (`4B`, R02 GRPO+P4) | `0/120` (`0.0%`) | `4/120` (`3.3%`, `[1.3, 8.3]`) | `4/120` (`p@4`, `+0`) | — | — | `0` |
| `gemma-4-31B-it` (`31B`, R02b Zero-Shot) | `7/120` (`5.8%`, `[2.9, 11.6]`) | `15/120` (`12.5%`, `[7.7, 19.6]`) | `20/120` (`16.7%`, `[11.1, 24.3]`, `+13`) | — | `0.1592 -> 0.2731` | `0` |
| `gemma-4-31B-it` (R03 Stage-3 Final) | `40/120` (`33.3%`, `[25.5, 42.2]`) | `44/120` (`36.7%`, `[28.6, 45.6]`) | `53/120` (`44.2%`, `[35.6, 53.1]`, `+13`) | `55/120` (`45.8%`, `[37.2, 54.7]`) | `0.4164 -> 0.5172` | `0` |
| **`gemma-4-31B-it` (Round 04 `sft_fallback`)** | **`38/120` (`31.7%`, `[24.0, 40.5]`)** | **`51/120` (`42.5%`, `[34.0, 51.4]`)** | **`48/120` (`40.0%`, `[31.7, 48.9]`, `+10`)** | **`60/120` (`50.0%`, `[41.2, 58.8]`)** | **`0.4062 -> 0.4855`** | **`0`** |
| **Delta vs R02b Zero-Shot `31B`** | **`+25.83 pp` (`p < 1e-6`)** | **`+30.00 pp` (`p < 1e-6`)** | **`+23.33 pp` (`p = 4.7e-5`)** | — | **`+0.2470 / +0.2124`** | **`0`** |
| **Delta vs Round 03 Final `31B`** | **`-1.67 pp` (`p = 0.6603`)** | **`+5.83 pp` (`+7` tasks)** | **`-4.17 pp` (`p = 0.7836`)** | **`+4.17 pp` (`+5` tasks)** | **`-0.0102 / -0.0317`** | **`0`** |
| Frontier Ref: `DeepSeek-V4.1-Flash` (`1`-Turn Direct `p@1`, `0` Feedback) | `50/120` (`41.7%`, `[33.2, 50.6]`) | — | — | — | — | `0` |

- **Honest Apples-to-Apples Budget Qualification vs Frontier Reference:** Turn and sampling budgets are **not matched** between `DeepSeek-V4.1-Flash` (`1`-turn direct greedy `pass@1 = 50/120 = 41.7%`, `0` compiler feedback) and Round-04 `pass@4` (`51/120 = 42.5%`, `4` Turn-1 samples @ `T=0.7`), `2`-turn `Riccati K=2 REPL` (`48/120 = 40.0%`), or combined `p@4 | K=2` (`60/120 = 50.0%`, up to `5` generations). On the matched **`1`-turn direct `pass@1`** budget, Round 04 scores **`38/120` (`31.7%`)** vs Round 03 **`40/120` (`33.3%`)** and `DeepSeek-V4.1-Flash` **`50/120` (`41.7%`)**.
- **Exact `G3` Modal/Local Parity:** Remote Modal container Lean `4.36.0` and independent local CPU Lean `4.36.0` matched on **`100.0%`** of task IDs across **`pass@1` (`38/38`), `pass@4` (`51/51`), and `K=2 REPL` (`48/48`)**.
- **Exact Pure-`Init` Axiom Hygiene:** Observed axioms across all `138` passing proofs (`Turn-1 + Turn-2`) were strictly `{'propext': 138, 'Quot.sound': 130}` (`0` `sorryAx`, `0` `Classical.choice`, `0` `native_decide`; `138/138` passed hardened zero-escape audit).
- **Protocol Scope (`Law 4: N0`):** Round 04 is **`1` training run (`seed=42`) evaluated across `3` held-out benchmark-generation seeds (`[42, 1337, 2026]`)**; reported p-values use an unpaired one-sided Fisher exact test (`pass@1` and `pass@4` vs R02b exact `p < 1e-6`, stored as `0.0` at 6-dp in `results.json`).

---

## 2. Per-Tier (`T1–T4`, `30` Each), Per-Seed (`40` Each) & Per-Subfamily (`20` Subfamilies) Breakdown

| Model / Stage | `T1` (`Nat`/Mod, `/30`) | `T2` (`Int`/`QRat`, `/30`) | `T3` (Inductive, `/30`) | `T4` (`Mat2`/Gauge, `/30`) | Seed `42` (`/40`) | Seed `1337` (`/40`) | Seed `2026` (`/40`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `31B` Zero-Shot (R02b) `p@1 / p@4 / K=2` | `1 / 2 / 2` | `1 / 5 / 6` | `5 / 7 / 9` | `0 / 1 / 3` | `4 / 8 / 8` | `1 / 4 / 7` | `2 / 3 / 5` |
| `31B` Round 03 Final `p@1 / p@4 / K=2` | `10 / 14 / 16` | `0 / 0 / 1` | `24 / 24 / 24` | `6 / 6 / 12` | `13 / 15 / 18` | `13 / 14 / 18` | `14 / 15 / 17` |
| **`31B` Round 04 `p@1 / p@4 / K=2`** | **`12 / 13 / 17`** | **`3 / 8 / 4`** | **`11 / 16 / 12`** | **`12 / 14 / 15`** | **`13 / 16 / 18`** | **`12 / 18 / 15`** | **`13 / 17 / 15`** |
| **Round 04 `p@4 \| K=2` Union** | **`17/30` (`56.7%`)** | **`9/30` (`30.0%`)** | **`17/30` (`56.7%`)** | **`17/30` (`56.7%`)** | **`21/40`** | **`20/40`** | **`19/40`** |
| **Delta `K=2` vs Round 03** | **`+1`** | **`+3` (`4.0x`, `p=0.177`)** | **`-12` (Undertrained)** | **`+3` (`50.0%`!)** | **`+0`** | **`-3`** | **`-2`** |
| **Delta `p@4` vs Round 03** | **`-1`** | **`+8` (`0 -> 8`, `+3` vs R02b!)** | **`-8`** | **`+8` (`6 -> 14`!)** | **`+1`** | **`+4`** | **`+2`** |

### Per-Subfamily Shift (`Round 03 -> Round 04`, out of `6` Each)
- **`T1`:** `t1_div_linear` (`p1 4->6, k2 5->6`), `t1_euclid_quot` (`k2 5->5`), `t1_mod_affine` (`6->6`); `t1_quad_binomial` (`0->0`) & `t1_shifted_product` (`0->0`) remain unsolved.
- **`T2` (Partial Recovery + Diversity Restored):** `t2_int_quad_nonneg` unlocked **`0/0/0 -> 1/3/2`** (`uses_le_total=47`, `uses_mul_nonneg_nonpos=43`); `t2_qrat_add_comm` unlocked **`0/0/0 -> 2/5/2`**; `t2_int_weighted_amgm` (`0->0`), `t2_qrat_scale_mono` (`k2 1->0`), and `t2_qrat_wavg_lower` (`0->0`, planned `Int.natCast_*` lemmas correctly but omitted `at h ⊢`).
- **`T3` (Sharp Undertraining Regression `-12`):** `t3_acc_monotone_lb` unlocked **`0/0/0 -> 1/2/2`** (`generalizing acc` cue worked!), `t3_list_map_affine` held **`6/6/6`**, while cutting SFT `T3` exposure (`~390 -> 144` examples across `80` steps) dropped `t3_btree_map_sum` (`6 -> p4=1, k2=0`), `t3_fsm_mod_invariant` (`6 -> p4=3, k2=2`), and `t3_list_wsum_append` (`6 -> p4=4, k2=2`).
- **`T4` (New Record `15/30` `K=2`, `12/30` `p@1`):** `t4_upper_tri_subspace` held **`6/6/6`**, `t4_shear_trace_conjugacy` surged Turn-1 greedy **`0 -> 6/6`**, and `t4_sym_bilinear_curl_zero` unlocked **`0/0/0 -> 0/2/3`**; `t4_cayley_hamilton_scaled` and `t4_shear_det_invariant` remain `0/6`.

---

## 3. Training, `GaugeWhitenedActGRA` FP64 Fix, Phase-B Safe Fallback & Telemetry

### 3.1 Zero-Leak 6-Shard Audit (`G2`) & Phase-A Regularized `GaugeWhitenedActGRA` SFT (`80/80` Steps)
- **Pre-Step-0 Integrity (`G2`):** Verified `/corpus_stage3/manifest.json` (`938ba7a1...`, `8/8` shards); scanned **all `6` training/task shards** (`9,326` statements, including `train_only_t2_t4_tasks.jsonl`) -> **`0` exact AST matches**, **`0` 13-gram overlaps** vs `5cf85359...`; excluded `val_seeds = [119, 120]` (`30` tasks, `43` teacher SFT/K2 rows removed) strictly from both SFT and Online GRPO.
- **Clean Fragment-Free `rstation_p40_v2` Curriculum:** Rejected **`5,140` truncated mid-proof fragment contexts** from `base_sft_chat.jsonl` and recovered **`78` compact `QRat` proofs** (up from `0` in R03), `89` polynomial-expansion proofs, and `21` `Int` inequality proofs (`960` selected -> `756` tokenized `<= 2304` tok, `204` skipped long). Across `80/80` steps (`eff_batch=8`, `lr = 2.5e-5 -> 2.51e-6`, `93,052` tokens, `993.31s`, `93.7 tok/s`), the model saw `640` unique examples (`T1=118, T2=255, T3=144, T4=123`) with loss **`2.90267 -> 0.13890`** (`0` non-finite steps, `1,931` `Weft` clamps vs `8,675` in R03), restoring sampling diversity (`mean_unique_turn1_proofs_per_task = 3.192/4`, `+13` `pass@1 -> pass@4` lift vs R03's `+4`).
- **`GaugeWhitenedActGRA` FP64 Geometry & Live Bench (`G5` Geometry PASS, VRAM Headroom FAIL):**
  - Live training path (`259` LM modules `L10..59`, `89,911,296 / 31,362,997,808 = 0.2867%`, `100` `Weft` writers, `0` non-LM/frozen/Henrici): `max_qr_orth_err = 7.232e-08 < 1e-6`, `max_nullspace_leak = 1.127e-08 < 1e-6`, `max_radial_cos = 6.623e-09 < 1e-6`, `max_eta_post = 8.00e-04 <= 8.00e-04`; BF16 NS leak `3.28e-03` cut to `4.449e-09`.
  - **Post-R03 `actgra_lora.py` FP64 Fix Verified Live on H200:** Standalone `L15_q_proj` live module bench achieved **`nullspace_leak = 3.645e-09 < 1e-6`** (`10,947x` tighter than R03's TF32 `3.99e-05`!), `qr_orth_err = 1.31e-08`, `radial_cos = 0.0`, `activation_reduction_pct = 99.89%`, `total_reduction_pct = 84.61%`, `RoundingRemainder4Bit = 2.5 B/elem` (`L15_down_proj` `99.97%` remains analytical formula only).
- **Disjoint Validation & Retention:** Phase-A SFT scored **`6/30` (`20.0%`, `T2=2, T3=2, T4=2`)** on unseen `val_seeds = [119, 120]` and **improved** neutral `12`-prompt retention (`NLL 4.03159 -> 3.76244`, `PPL 56.3506 -> 43.0535`, `top1 60.59% -> 60.80%` [`+0.21 pp`, `0.00 pp` drop]).

### 3.2 Phase-B Online `T=0.7` Rollout Probe & Frugal-Cutoff Safe Fallback (`G6 = PASS_SAFE_FALLBACK`)
- Generated **`192` live online `T=0.7` rollouts** (`48` disjoint train-only tasks $\times$ `G=4`, `41,664` tokens, `548.20s` gen + `18.73s` live Lean `4.36.0` verify) yielding **`40` live Lean-verified on-policy proofs (`T1=3, T2=17, T3=20`)**, `135` clean partials, `0` zero-escape breaches, and **`7` active non-zero-variance groups (`T1=1, T2=3, T3=3`)**.
- Because rollout generation (`548.20s`) pushed container elapsed wall time to `~1,680s` (past the frugal `grpo_time_cutoff_sec - 120.0 = 1,660s` spend guard), Phase-B skipped optimizer updates (`steps_completed = 0`) and the locked zero-test-peeking selection rule fell back cleanly to Phase-A SFT (`selected_stage = "sft_fallback"`, `reason = "insufficient_grpo_steps(0<2)"`), protecting the `$4.50` cap (`$3.7444` final spend).

### 3.3 Behavioral Shift, `AntiDoomTacticGuard`, & Honest Riccati Truncation Disclosure
- **Turn-1 Behavioral Shift (`480` Samples):** `0` Mathlib tactic hallucinations (down from `10` in R02b and `1` in R03!), `2` `sorry` mentions, `2` inline prose comments; constructive Pure-`Init` adoption: `omega = 423`, `simp only = 328`, `induction = 144`, `have = 129`, **`Int.le_total = 47`**, **`Int.mul_nonneg_of_nonpos_of_nonpos = 43`**.
- **Turn-2 `graph_init_guard` `K=2` Repair (`82` failed Turn-1 greedy tasks):** `82/82` (`100%`) passed `graph_init_guard`; rescued **`+10` proofs** (`T1=+5, T2=+1, T3=+1, T4=+3`); diagnostic histogram: `syntax_or_other=57`, `unsolved_goals=12`, `unknown_identifier=9`, `type_mismatch=3`, `rewrite_failed=1`.
- **Non-Destructive `AntiDoomTacticGuard` (`G7` Scoped PASS):** Checked `562` live eval proofs (`480` Turn-1 + `82` Turn-2); flagged `18` degenerate loops with **`0` false positives (`0.0%`)** on Lean-verified proofs (`7/7` R5 doom caught, `0/5` valid FP; unguarded drop control deferred with Arm 2).
- **Honest Disclosure — Riccati Hidden-State Contraction Measurement Invalid (`INVALID_TRUNCATION_ARTIFACT_PROMPT_EXCEEDS_768_TOKENS`):** Because `rstation_p40_v2` prompts span `2,746–4,266` chars (`~915–1,422` tokens), the live `_extract_pooled_h(..., max_length=768)` call truncated `h_0`, `h_1`, and `h_2` to the identical `768`-token prompt prefix, producing degenerate `h_0 == h_1 == h_2` (`mean_rho_hat = 0.0`, `120/120` contractive, `82/82` measured non-`k=1` = `0.0`). **No hidden-state contraction claim is made for Round 04**; `max_length` was patched to `2048` post-run in `infra/modal_round4_t2_recovery.py` for Round 05.

---

## 4. Hardware, VRAM Headroom (`G5` Breach) & NVML Energy Telemetry (`1x NVIDIA H200`)

- **VRAM Headroom (`G5` FAIL):** `vram_after_load = 58.251 GB`, `peak_vram_allocated = 94.036 GB` (`peak_reserved = 95.807 GB`, `smi_peak = 97.465 GB` / `140.401 GB` total) -> **`46.365 GB` free allocated VRAM headroom (`<= 50.0 GB` preregistered gate -> `G5 FAIL`)**. Raising generation batch sizes from Round 03 (`bs=10/3`, `86.362 GB` peak) to Round 04 (`bs=12/4`, `12` active KV sequences) added `+7.674 GB` peak VRAM; reverting to `bs=10/3` restores `> 54 GB` headroom.
- **NVML Hardware Energy Telemetry (`telemetry_complete = True`, `5,879/5,879` samples, `0` fails):**
  - `nvml_avg_power_w = 432.54 W` (`max = 706.92 W`, `temp_mean = 48.70 C`, `temp_max = 65.0 C`)
  - `energy_wh_run = 356.7119 Wh` (`1,284.16 kJ` across `2,968.88s`)
  - `energy_j_per_tok = 5.9020 J/tok` | `energy_tok_per_j = 0.1694 tok/J` (`217,582` train+val+rollout+eval generation tokens accounted against full-run `1,284.16 kJ`; conservative denominator excluding retention, init probes, and Riccati pooling)
  - *Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).
- **Spend Accounting:** Single Modal `1x H200` run `2,969.15s` (`2,987.95s` client wall) @ `$4.54/hr` = **`$3.7444 <= $4.50` cap** (`$0.7556` under cap).

---

## 5. Preregistered Kill-Gate Audit (`G1–G10`) & Actionable Round-05 Path to `65+/120`

| Gate | Status | Verified Measurement / Honest `Law 4: N0` Accounting |
|---|---|---|
| **G1 — Zero Anti-Cheat & Zero-Escape** | **`PASS`** | `14/14` R5 + `3/3` tripwires + `18/18` zero-escape R5 (`0%` FN/FP); `138/138` passing proofs zero-escape audited; `0` forbidden axioms |
| **G2 — Zero Contamination** | **`PASS`** | `manifest.json` (`938ba7a1...`, `8/8` shards); `6/6` training/task shards (`9,326` statements) `0` AST / `0` 13-gram overlap vs `5cf85359...`; `val_seeds=[119,120]` strictly disjoint |
| **G3 — Modal/Local Lean Parity** | **`PASS`** | `100.0%` exact task-ID agreement: `pass@1=38`, `pass@4=51`, `K=2 REPL=48` |
| **G4 — `GEMMA4_BOS_CONTRACT`** | **`PASS`** | `1,700/1,700` train/val/online-GRPO/eval/retention/Riccati sequences checked, `0` violations |
| **G5 — `GaugeWhitenedActGRA` & VRAM** | **`FAIL`** | Geometry & FP64 bench **`PASS`** (`0` non-LM/frozen/Henrici, live `qr=7.232e-08`, `leak=1.127e-08`, `radial_cos=6.623e-09`, live `L15_q_proj` FP64 bench `leak=3.645e-09 < 1e-6`, `act_red=99.89%`, `telemetry_complete=True`), **VRAM headroom `FAIL` (`46.365 GB <= 50.0 GB`)** |
| **G6 — Hardened `AntiGoodhartGate`** | **`PASS_SAFE_FALLBACK`** | `6/6` Goodhart R5 PASS, `0` escape breaches; `192` online `T=0.7` rollouts yielded `40` verified (`17` `T2`) & `7` active groups; frugal cutoff safely selected `sft_fallback` (`steps=0`) |
| **G7 — Non-Destructive Anti-Doom** | **`PASS` (Scoped)** | `7/7` R5 doom caught, `0/5` valid FP; `18/562` live loops flagged, `0` FP on verified proofs *(unguarded drop check deferred with Arm 2)* |
| **G8 — Zero-Copy `P3` Parity** | **`PASS` (Bench-Only)** | Standalone synthetic-KV bench (`50` iters): `opt` rejected, `data_ptr` equal, `stride(0)==0`, `0` B copied, `Δ=5.722e-06 < 1e-5`, `3.73x` tree cut (`0.75x` raw H200 micro-kernel at `P=328`) |
| **G9 — Round-04 Efficacy & Spend** | **`FAIL_PRIMARY_EFFICACY`** | Spend **`$3.7444 <= $4.50` PASS**, retention **`+0.21 pp` (`0.00 pp` drop) PASS**, new records **`pass@4=51/120` & `p@4\|K=2=60/120` (`50.0%`)**, **`T1=17, T4=15` (`p@1=12`), `T2 p@4=8/30` (`p@4\|K=2=9/30`)** — **missed `T2 K=2 >= 10` (`4/30`), `pass@1 >= 46` (`38/120`), and `K=2 >= 60` (`48/120`)** (`1` run / `3` eval seeds, Arm-2 deferred -> `actgra_superiority_claimed=false`) |
| **G10 — `weft-loom` Bundle** | **`PASS`** | `34,024 B < 100 KB` `results.json`, `WEIGHTS=0` in git (`171.49 MB` adapter volume-only), `check_submission_readiness.py` PASS, `verify.py` live R5 + `3x -I` bit-identical + `audit-check` `0` findings + high `aletheia mutate` |

### Actionable Round-05 Blueprint (Unlocking `65+/120` on `1x H200` `<= $4.50`)
1. **Restore `T3` Exposure Without Over-Sharpening (`110–120` Steps @ `lr=3.0e-5`, `T2=34%, T3=30%, T4=20%, T1=16%`):** Round 04 proved `80` steps @ `lr=2.5e-5` cured entropy collapse (`pass@4 44 -> 51`, `p@4|K=2 55 -> 60`, `T1=17, T2 p@4=8, T4=15`) while undertraining `T3` (`24 -> 12`). Raising SFT to `115` steps (`~280` `T3` + `~310` `T2` examples) preserves diversity while recovering the `+12` `T3` proofs (`48 + 12 = 60` `K=2`, `60 + 8 = 68+` `p@4 | K=2`).
2. **Execute Saved Online GRPO Updates (`bs=10/3` -> `> 54 GB` VRAM):** Start Phase-B from the already-verified Round-04 `sft_adapter` (or run `32` focused `T2`/`T4` online tasks $\times$ `G=4` = `128` rollouts in `~300s`), leaving `~400s` inside budget for actual `ADAPTERS_OFF` online GRPO updates on the verified `T2`/`T3` groups (`17` verified `T2` rollouts already confirmed achievable!).
3. **Fix Riccati Pooling Context Length (`max_length=2048`):** Already patched post-run in `infra/modal_round4_t2_recovery.py` so `[h_0, h_1, h_2]` capture genuine Turn-1/Turn-2 proof state deltas.
