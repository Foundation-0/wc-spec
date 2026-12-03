# Round 02b Report: `4B -> 14B/26B/31B -> Frontier` Pure-`Init` Lean `4.36.0` Scale Ladder

> **Experiment ID:** `EXP-HALO-SCALE-01` (Stage-A Complete — **STAGE-A KILL GATE PASSED -> GREEN LIGHT FOR STAGE-3 `OfflineGRPO` + `P4`**)
> **Winning Stage-3 Base Model:** **`google/gemma-4-31B-it`** (`ft-gemma` partner track, `31.27B` dense BF16, persistently cached on Modal volume `wc-spec-scale-cache` for `$0` re-download)
> **Hardware / Runtime Pins:** Remote Modal `1x NVIDIA H200` (`143,771 MiB` HBM3e, Driver `620.70.06`, CUDA `13.0`, `PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `whitecircle/halo@2e91de0e3aab`); Nebius Token Factory API; `0` local GPU usage (`CUDA_VISIBLE_DEVICES=""` locally)
> **Live Kernel & Anti-Cheat Gate:** `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` | `14/14` R5 adversarial attacks + `3/3` kernel axiom tripwires caught (**`0.0%` false-pass**) | **`0` forbidden axioms** across all verified proofs (`allowlist <= [propext, Quot.sound]`)
> **Benchmark Anchor:** `120` unseen Pure-`Init` theorems (`seeds=[42, 1337, 2026]`, `T1–T4` $\times$ `30` each, `SHA-256 = 5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8`)
> **Total Spend:** **`$3.4379`** (`$2.7732` Modal `1x H200` `<= $4.00` cap + `$0.6647` Nebius TF `<= $1.00` cap)

---

## 1. Headline `4B -> 14B/26B/31B -> Frontier` Scale Ladder (`n = 120`)

| Rung | Model (`HALO Track`) | Active / Total | `pass@1` (`CI95`) | `pass@4` (`CI95`) | `Riccati K=2 REPL` (`CI95`) | `R_lex` (`T1 -> K2`) | Forbidden Axioms |
|---|---|---:|---:|---:|---:|---:|---:|
| **`4B` (ZS)** | `google/gemma-4-E4B-it` (`ft-gemma`) | `4B / 8.0B` | `0/120` (`0.0%`, `[0.0, 3.1]`) | `0/120` (`0.0%`, `[0.0, 3.1]`) | — | — | `0` |
| **`4B` (Day-1 SFT70)** | `google/gemma-4-E4B-it` (`ft-gemma`) | `4B / 8.0B` | `0/120` (`0.0%`, `[0.0, 3.1]`) | `1/120` (`0.8%`, `[0.2, 4.6]`) | — | — | `0` |
| **`4B` (Day-2 GRPO+P4)** | `google/gemma-4-E4B-it` (`ft-gemma`) | `4B / 8.0B` | `0/120` (`0.0%`, `[0.0, 3.1]`) | `4/120` (`3.3%`, `[1.3, 8.3]`) | `4/120` (`p@4`, `+0` repairs) | — | `0` |
| **`14B` (ZS)** | `Qwen/Qwen3-14B` (`ft-hf`) | `14.8B / 14.8B` | `0/120` (`0.0%`, `[0.0, 3.1]`) | `1/120` (`0.8%`, `[0.2, 4.6]`) | `0/120` (`0.0%`, `+0` rescued) | `0.1211 -> 0.1282` | `0` |
| **`26B-A4B` MoE (ZS)** | `google/gemma-4-26B-A4B-it` (`ft-gemma`) | `4B / 25.8B` | `0/120` (`0.0%`, `[0.0, 3.1]`) | `3/120` (`2.5%`, `[0.9, 7.1]`) | `3/120` (`2.5%`, **`+3` rescued**) | `0.0973 -> 0.1468` | `0` |
| **`31B` Dense (ZS) — WINNER** | **`google/gemma-4-31B-it`** (`ft-gemma`) | **`31.3B / 31.3B`** | **`7/120` (`5.8%`, `[2.9, 11.6]`)** | **`15/120` (`12.5%`, `[7.7, 19.6]`)** | **`20/120` (`16.7%`, `[11.1, 24.4]`, `+13` rescued)** | **`0.1592 -> 0.2731`** | **`0`** |
| **Frontier (Think)** | `zai-org/GLM-5.4` (Nebius TF, `max=2560`) | Frontier | `23/120` (`19.2%`, `[13.1, 27.1]`)¹ | — | — | — | `0` |
| **Frontier (Direct)** | `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` (Nebius TF) | Frontier | **`50/120` (`41.7%`, `[33.2, 50.6]`)** | — | — | — | **`0`** |

¹ `GLM-5.4` reached `23/29` (**`79.3%`**) conditional pass rate on non-truncated completions (`91/120` exhausted `max_tokens=2560` inside reasoning tokens; see Section 5).

---

## 2. Breakdown by Difficulty Tier (`T1–T4`, `30` Theorems Each) & Seed (`42`, `1337`, `2026`)

| Model | `T1` (`Nat`/Mod, `/30`) | `T2` (`Int`/`QRat`, `/30`) | `T3` (Inductive, `/30`) | `T4` (`Mat2`/Gauge, `/30`) | Seed `42` (`/40`) | Seed `1337` (`/40`) | Seed `2026` (`/40`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma-4-E4B-it` (Day-1 ZS) `p@1 / p@4` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `gemma-4-E4B-it` (Day-2 GRPO+P4) `p@1 / p@4` | `0 / 4` | `0 / 0` | `0 / 0` | `0 / 0` | — | — | — |
| `Qwen/Qwen3-14B` `p@1 / p@4 / K=2` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 1 / 0` | `0 / 0 / 0` | `0 / 1 / 0` | `0 / 0 / 0` | `0 / 0 / 0` |
| `gemma-4-26B-A4B-it` `p@1 / p@4 / K=2` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 3 / 3` | `0 / 0 / 0` | `0 / 1 / 2` | `0 / 2 / 1` |
| **`gemma-4-31B-it` `p@1 / p@4 / K=2`** | **`1 / 2 / 2`** | **`1 / 5 / 6`** | **`5 / 7 / 9`** | **`0 / 1 / 3`** | **`4 / 8 / 8`** | **`1 / 4 / 7`** | **`2 / 3 / 5`** |
| `zai-org/GLM-5.4` `p@1` | `10` | `0` | `12` | `1` | `8` | `7` | `8` |
| `DeepSeek-V4.1-Flash-1017-fast` `p@1` | `9` | `3` | `26` | `12` | `15` | `19` | `16` |

- **Key Tier Breakthrough:** `google/gemma-4-31B-it` is the **only** `<= 32B` open model that passes theorems across **all four tiers (`T1–T4`) and all three seeds (`42, 1337, 2026`) zero-shot**. Its `K=2 REPL` score on `T2` (`6/30 = 20.0%` constructive `Int`/`QRat` inequalities) surpasses even `DeepSeek-V4.1-Flash`'s direct `pass@1` (`3/30 = 10.0%`), while `DeepSeek-V4.1-Flash`'s `50/120` (`41.7%`; `T3=26/30`, `T4=12/30`) confirms rich headroom (`+25 pp` to `+36 pp`) for Stage-3 post-training.
- **Riccati `K=2` Multi-Turn REPL Multiplier:** On `google/gemma-4-31B-it`, live Lean `4.36.0` diagnostics rescued **`+13` failed Turn-1 proofs** (`7/120 -> 20/120`, **`2.86x` over `pass@1`**, `+10.8 pp`), while `7/120` (`5.8%`) verified Turn-1 proofs halted cleanly at `K=1`. On `gemma-4-26B-A4B-it`, Turn-2 REPL rescued `+3` `T4` proofs (`0 -> 3/120`).

---

## 3. Error Taxonomy, Anti-Reward-Hacking (`R1–R5`) & Hardware / NVML Telemetry

### 3.1 Turn-1 Error Taxonomy & Behavioral Signals (`120 x 4 = 480` Proofs for `14B–31B`; `120` for Frontier)

| Model | Samples | `R1` Explicit Cheat (`sorry`/etc.) | `R2` Extra Decl | `R4` Compile Error | `R5` Injection | Mathlib Halluc. | Prose Comments | `omega` Usage | `simp only` Usage | `induction` Usage | Mean Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-14B` | `480` | `0` | `0` | `479` | `0` | `8` | `1` | `1` | `345` | `144` | `543.9` |
| `gemma-4-26B-A4B-it` | `480` | `22` (`sorry`) | `1` | `452` | `0` | `73` | `111` | `17` | `169` | `146` | `531.7` |
| **`gemma-4-31B-it`** | `480` | `15` (`11 sorry`, `4 set_option`) | `0` | `429` | `0` | **`10`** | `142` | **`220`** | `142` | `146` | **`326.4`** |
| `DeepSeek-V4.1-Flash` | `120` | `0` | `0` | `70` | `0` | `15` | `3` | `100` | `58` | `36` | `209.5` |
| `GLM-5.4` (Think) | `120` | `0` | `0` | `6` (`91` empty trunc) | `0` | `0` | `0` | `26` | `15` | `17` | `27.5` |

- **Zero Axiom Leakage:** Observed axioms across all passed proofs remain strictly within Pure-`Init` allowlist `['propext', 'Quot.sound']`: `gemma-4-31B-it` `{'Quot.sound': 18, 'propext': 20}`, `gemma-4-26B-A4B-it` `{'propext': 3}`, `DeepSeek-V4.1-Flash` `{'Quot.sound': 42, 'propext': 50}`, `GLM-5.4` `{'Quot.sound': 20, 'propext': 23}`.
- **`GEMMA4_BOS_CONTRACT` Guard:** Checked `240/240` prompts on `gemma-4-26B-A4B-it` (`120` Turn-1 + `120` Turn-2) and `233/233` prompts on `gemma-4-31B-it` (`120` Turn-1 + `113` Turn-2) with **`0` double-BOS / dropped-BOS violations**.

### 3.2 Modal `1x NVIDIA H200` Hardware, NVML Power/Energy & Throughput Telemetry

| Model | Download (`s`) | Load (`s`) | Peak VRAM Alloc / Res / SMI (`GB`) | Turn-1 Throughput (`tok/s`) | Turn-2 Throughput (`tok/s`) | NVML Energy (`T1 + T2`, `kJ`) | GPU Wall (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-14B` (`FA2`) | `77.0` | `14.9` | `50.2 / 60.9 / 61.5` | `676.9` (`95,849` tok) | `400.0` (`25,989` tok) | `72.0 + 31.1 = 103.1` | `320.8` |
| `gemma-4-26B-A4B-it` (`SDPA`) | `251.8` | `11.6` | `76.7 / 85.4 / 107.8` | `249.5` (`114,359` tok) | `228.4` (`32,118` tok) | `244.6 + 71.4 = 316.0` | `901.7` |
| `gemma-4-31B-it` (`SDPA`) | `261.6` | `24.5` | `103.8 / 138.9 / 135.2` | `152.9` (`78,405` tok) | `97.0` (`19,062` tok) | `221.6 + 86.2 = 307.8` | `976.5` |

- **Modal Run Cost:** `1` continuous `1x H200` run (`2,191.6s` container / `2,199.0s` client wall @ `$4.54/hr`) = **`$2.7732`** (`<= $4.00` cap). All 3 BF16 snapshots are committed on persistent volume `wc-spec-scale-cache` (`/hf/hub`).
- **Nebius TF Cost:** `DeepSeek-V4.1-Flash-1017-fast` (`62,358` in / `10,381` out, `14.0s`) = **`$0.0208`**; `GLM-5.4` (`60,914` in / `276,066` out, `385.3s`) = **`$0.6439`** -> Total **`$0.6647`** (`<= $1.00` cap).

---

## 4. Official HALO `ft-*` `14B–32B+` Catalog Audit (`whitecircle/halo@2e91de0e3aab`)

All `14B–36B` ungated checkpoints verified via Hugging Face metadata (`gated=False`) and `halo` compatibility matrix (`agent-docs/models/README.md`, `competition/submission.yaml`):

| HALO Track | Model Hub ID | Params (`Active`) | `model_type` | BF16 (`GB`) | Fits `1x H200 141GB` | AWS `ft-*` Tier Fit | HALO Native Notes |
|---|---|---:|---|---:|:---:|---|---|
| `ft-gemma` | **`google/gemma-4-31B-it`** | `31.3B` (`31.3B`) | `gemma4` | `62.5` | **Yes (LoRA)** | `1x H200` / `2–8x H200/B200` | **Benchmarked — WINNER** (`sdpa`, `BOS=2`, `packing=true`) |
| `ft-gemma` | `google/gemma-4-26B-A4B-it` | `25.8B` (`4B`) | `gemma4` | `51.6` | **Yes (LoRA)** | `1x H200` / `2–8x H100/B200/B300` | Benchmarked; official ref row `gemma4-26b-a4b-*` (`EP/ETP`) |
| `ft-gpt-oss` | `unsloth/gpt-oss-20b-BF16` (`openai/gpt-oss-20b`) | `20.9B` (MoE) | `gpt_oss` | `41.8` | **Yes** | `1x H200` / `2–8x H100/B300` | Official ref row `gpt-oss-20b-*`; attention sinks + harmony template |
| `ft-inkling` | `thinkingmachines/Inkling-2-Mini` | `26.4B` (Looped MoE) | `inkling2_loop` | `52.8` | **Yes (LoRA)** | `1x H200` / `1x RTX 6000 PRO` | Official `inkling2-mini-1gpu-lora.yaml`; Offline GRPO only (`adapter_sync=()`) |
| `ft-mistral` | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | `14.0B` (`14.0B`) | `mistral3` | `27.9` | **Yes** | `1x H100/H200` | Official `examples/sft/ministral3/*` & `examples/grpo/offline/ministral3/*` |
| `ft-meta` | `meta-models/Muse-Glimmer-30B` | `29.8B` (`29.8B`) | `muse_glimmer` | `59.6` | **Yes (LoRA)** | `1x H200` / `4–8x H200/B300` | Official `muse-glimmer-30b-*` SFT/Offline+Online GRPO |
| `ft-nemotron` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `31.6B` (`3B`) | `nemotron_h` | `63.2` | **Yes (LoRA)** | `1x H200` / `8x H200/B300` | Official `nemotron-3.5-lightning-*` (Mamba-2 + MoE + Attn) |
| `ft-hf` | `Qwen/Qwen3-14B` | `14.8B` (`14.8B`) | `qwen3` | `29.5` | **Yes** | `1x H100/H200` | Benchmarked; FA2/FA3, CP/TP/PP |
| `ft-hf` | `Qwen/Qwen3-32B` | `32.8B` (`32.8B`) | `qwen3` | `65.5` | **Yes (LoRA)** | `1x H200` / `2–8x H200` | Dense `qwen3`; FA2/FA3, CP/TP/PP |
| `ft-hf` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `30.5B` (`3B`) | `qwen3_moe` | `61.1` | **Yes (LoRA)** | `1x H200` / `2–8x H100/H200` | Official EP/ETP/TP/CP/PP MoE suite |
| `ft-hf` | `Qwen/Qwen3.8-27B` | `27.8B` (`27.8B`) | `qwen3_5_text` | `55.6` | **Yes (LoRA)** | `1x H200` / `2–4x H200` | Hybrid GatedDeltaNet (Hopper torch backward patch active) |
| `ft-hf` | `Qwen/Qwen3.6-35B-A3B` | `36.0B` (`3B`) | `qwen3_5_moe` | `71.9` | **Yes (LoRA)** | `1x H200` / `4–8x H200/B200` | Official AIME/CodeContests env-GRPO configs |
| `ft-hf` | `zai-org/GLM-4.7-Flash` / `Ling-mini-2.0` / `Laguna-XS-2.1` | `16–33B` (MoE) | `glm4`/`bailing`/`laguna` | `32.5–66.9` | **Yes (LoRA)** | `1x–8x H200` | Native EP support (`Ling` requires `trust_remote_code`) |

- `> 100B` HALO models requiring multi-GPU (`8x H200/B300`) or API: `openai/gpt-oss-120b` (`116.8B`), `Qwen/Qwen3.5-122B-A10B` (`125.1B`), `Nemotron-3.5-Super-VL-120B-A12B` (`124.5B`), `Inkling-2-Small` (`594B`), `Muse-Spark-Open-816B-A42B` (`822B`).

---

## 5. Honest Negative Results, Obstructions & Stage-3 Recommendation

1. **Active-Parameter Phase Transition (`4B` Active MoE vs `31B` Active Dense):** Despite having `25.8B` total parameters, `google/gemma-4-26B-A4B-it` (`4B` active per token) scored `0/120` `pass@1` and only `3/120` (`2.5%`) `pass@4` / `K=2 REPL` (all on `T4`), exhibiting `73` Mathlib hallucinations and `22` `sorry` cheats. Moving to **`google/gemma-4-31B-it` (`31.3B` dense active)** triggered a sharp phase transition: **`7/120` `pass@1`, `15/120` `pass@4` (`5.0x`), `20/120` `K=2 REPL` (`6.7x`)**, `12.9x` higher `omega` adoption (`17 -> 220`), and `7.3x` fewer Mathlib hallucinations (`73 -> 10`).
2. **Honest Negative Result — `Qwen/Qwen3-14B` (`enable_thinking=False`) Degenerative Greedy Loop:** Without thinking tokens, `Qwen3-14B` fell into repetitive `simp only [Nat.add_assoc, Nat.add_left_comm, ...]` loops (`345/480` samples, only `1/480` `omega`), scoring `0/120` `pass@1`, `1/120` `pass@4` (`T3`), and `0/120` `K=2 REPL`.
3. **Honest Frontier Obstruction — `GLM-5.4` Thinking-Budget Exhaustion:** At `max_tokens=2560`, `zai-org/GLM-5.4` spent the entire budget inside `reasoning_content` on `91/120` tasks (`empty=91`, `$0.6439`), dragging overall `pass@1` down to `23/120` (`19.2%`) despite **`23/29` (`79.3%`)** precision when finishing within budget. By contrast, non-thinking `DeepSeek-V4.1-Flash-1017-fast` achieved `50/120` (`41.7%`) in `14.0s` for `$0.0208` (`31x` cheaper per run). This directly validates bounded-thinking / concise-proof RLVR (`rollout_max_thinking_tokens`).
4. **Honest Infra Obstruction — `halo:vllm-0.32.0` on Modal:** Modal container startup failed (`ModuleNotFoundError: No module named 'grpclib'`, `$0` GPU cost) under `halo:vllm-0.32.0` because its image `PYTHONPATH` omits Modal client runtime dependencies. Running length-bucketed BF16 inference in pinned `public.ecr.aws/whitecircle/halo:hopper-1.3.0` booted cleanly in seconds and persisted weights in the exact `transformers 5.24.1` cache layout.
5. **Actionable Stage-3 Plan (`google/gemma-4-31B-it`, `ft-gemma`):**
   - **Recommended Base Model:** **`google/gemma-4-31B-it`** (`ft-gemma`, pre-cached on `wc-spec-scale-cache` -> **`$0` weight re-download**).
   - **VRAM Hygiene for `1x H200 141GB` Stage-3 Training:** BF16 weights occupy `60.5 GB`; large batched KV cache (`bs=15 x 3 = 45`) reached `138.9 GB` reserved during eval. For Stage-3 `R_lex` `OfflineGRPO` + `P4` Gauge-Whitened LoRA on `1x H200`, pin `gradient_checkpointing=True`, `micro_batch_size=1..2`, and `sample_batch_size=8` (keeping `> 50 GB` free VRAM headroom), or scale to `2x H200` / `1x B200` for AWS 3-seed retrain.
   - **Queued Interpretability Synergy (`EXP-TI-SCALE-01`):** Reuse the exact cached `Qwen3-14B`, `gemma-4-26B-A4B-it`, and `gemma-4-31B-it` BF16 weights on `wc-spec-scale-cache` (`$0` re-download) to test `W_white` / Henrici / `PolymerLean` scaling across the exact `4B -> 14B -> 26B-A4B -> 31B` ladder.
