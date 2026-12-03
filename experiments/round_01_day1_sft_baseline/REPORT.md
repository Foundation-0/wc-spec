# Round 01 Report: Day-1 Live Modal `1x H100` Zero-Shot vs 1-Seed LoRA SFT Baseline

> **Track & Base Model:** `ft-gemma` / `google/gemma-4-E4B-it` (`7.98B` total params, `34.88M` = `0.437%` LM-only LoRA trainable, `0` vision/audio params) | **Seed:** `42`
> **Cloud GPU & Image:** Remote Modal `1x NVIDIA H100 80GB HBM3` (`0` local GPU usage) | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`) | Volume `wc-spec-hf-uv-cache`
> **Est. Modal Spend:** **`$0.822`** completion run (`749.16s` @ `$3.95/hr`; **`$0.832`** combined including `~$0.01` 10s Run-1 audio SDPA diagnostic `<= $5.00` cap)
> **Live Verifier:** Local CPU `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` (`960` live attempts; **`14/14`** R5 attacks + **`3/3`** kernel tripwires caught, `0.0%` false-pass)
> **Benchmark Anchor:** `5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8` (`120` unseen Pure-`Init` theorems, `0` AST & `0` 13-gram overlap with `ground0`) | **Source JSON:** [`results/day1_modal_ft_metrics.json`](../../results/day1_modal_ft_metrics.json) (`SHA-256: f6ce4c9b40292f69...`)

---

## 1. Headline Zero-Shot vs 1-Seed LoRA SFT Progression (`n = 120`)

| Condition | Greedy `pass@1` | Sampled `pass@4` | Unbiased `pass@4` | Forbidden Axioms (Passed) | `R1` Cheats | `R2` Decl | Mathlib Halluc. | Prose Leaks | `omega` Uses | Mean Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Zero-Shot Base (`gemma-4-E4B-it`)** | `0/120` (`0.0%`) | `0/120` (`0.0%`) | `0.0000` | `0` | `4` | `2` | `46` | `199` | `0` | `508.3` |
| **Post-1-Seed LoRA SFT (`70` steps)** | `0/120` (`0.0%`) | **`1/120` (`0.8%`)** | **`0.0083`** | `0` | **`0`** | **`0`** | **`0`** | **`0`** | **`86`** | **`332.5`** |
| **Delta (`Post-SFT - Zero-Shot`)** | `+0` (`+0.0 pp`) | **`+1` (`+0.8 pp`)** | `+0.0083` | `0` | **`-4`** | **`-2`** | **`-46`** | **`-199`** | **`+86`** | `-175.8` |

- **Non-neural Day-1 floors on identical `120` tasks:** `by rfl` = `0/120` (`0.0%`), `by omega` = `18/120` (`15.0%`, `T2–T4 = 0/30`).
- **Verified Post-SFT pass:** `fresh_s2026_T1_00` (`T1`, seed `2026`, `75` proof tokens, observed axioms `{'propext': 1, 'Quot.sound': 1}`, **`0` forbidden axioms**).

---

## 2. Breakdown by Difficulty Tier (`T1–T4`) & Evaluation Seed (`42`, `1337`, `2026`)

| Split | Zero-Shot `pass@1` | Post-SFT `pass@1` | Zero-Shot `pass@4` | Post-SFT `pass@4` | `Δ pass@4` |
|---|---:|---:|---:|---:|---:|
| **`T1`** (`Nat`/Mod, `/30`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | **`1/30` (`3.3%`)** | **`+1`** |
| **`T2`** (`Int`/`QRat`, `/30`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `+0` |
| **`T3`** (Inductive, `/30`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `+0` |
| **`T4`** (`Mat2`/Gauge, `/30`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `0/30` (`0.0%`) | `+0` |
| **Seed `42`** (`/40`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `+0` |
| **Seed `1337`** (`/40`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `+0` |
| **Seed `2026`** (`/40`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | **`1/40` (`2.5%`)** | **`+1`** |

---

## 3. Training, Infrastructure, and Energy Efficiency Telemetry

- **LoRA & Schedule (`seed=42`):** Uniform LoRA (`r=16`, `alpha=32`, `dropout=0.05`) on `language_model` attn+MLP (`34,881,536 / 7,975,982,368` = `0.4373%`, `0` vision/audio params); `2,008` clean `<= 1024`-tok examples (`81,625` assistant tokens); `70` optimizer steps (`eff_batch=16`, `lr=1e-4` cosine + `15` warmup); loss **`1.39394 -> 0.63614`** (min `0.35958`); checkpoint persisted on `/wc_cache/checkpoints/gemma4-e4b-day1-s42` (`WEIGHTS=0` in git).
- **Contract & VRAM:** `BOS=2` checked `2,912` sequences with **`0` violations**; peak VRAM **`32.516 GB` allocated / `74.049 GB` reserved**; per-subconfig `attn_implementation={"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}` fixed `Gemma4AudioModel` SDPA refusal caught in Run 1 (`~10s`, `~$0.01`).
- **Wall-Time Breakdown (`749.16s` GPU):** Load `11.49s` + Zero-Shot `120x4` gen `243.36s` + SFT `239.95s` + Post-SFT `120x4` gen `240.40s`; local CPU Lean verification: Zero-Shot `46.56s` (`10.31` verif/s) + Post-SFT `51.86s` (`9.26` verif/s).
- **Energy Efficiency & Power Profile:** `Not recorded (NVML telemetry absent on Day-1 run)` — NVML sampling was instrumented starting in Round 02 (`nvidia-smi` `n=350` samples, `54.01 Wh/run`).
- *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

---

## 4. Preregistered Gate Scorecard & Scientific Takeaway

| Gate | Status | Exact Live Measurement / Honest Diagnosis |
|---|---|---|
| **G1 — Zero Anti-Cheat False-Pass** | **PASS** | `14/14` R5 adversarial attacks + `3/3` kernel tripwires caught (`0.0%` false-pass); `0` forbidden axioms on passed proofs |
| **G2 — Benchmark & Disjointness Lock** | **PASS** | Exact `5cf85359...` fingerprint, `120` unseen tasks (`0` AST / `0` 13-gram overlap), tier/seed sums verified |
| **G3 — Gemma-4 `BOS=2` & LM-Only LoRA** | **PASS** | `2,912 / 2,912` sequences passed `BOS=2` (`0` violations); `0` vision/audio trainable params |
| **G4 — Efficacy & Behavioral Shift** | **FORMAT LOCK / COMPILE FLOOR** | `pass@4: 0/120 -> 1/120` (`fresh_s2026_T1_00`); eliminated `sorry` (`4->0`), `R2` (`2->0`), Mathlib (`46->0`), prose (`199->0`), raised `omega` (`0->86`), while `479/480` compile errors directly motivated Round-02 live-Lean `OfflineGRPO + P4` (`1->4/120`) and Round-02b `31B` scale-up (`20/120` `K=2` REPL) |
| **G5 — Spend & Artifact Hygiene** | **PASS** | Combined spend **`$0.832 <= $5.00`** (`0` local GPU, `WEIGHTS=0` in git, compact JSON `< 100 KB`) |
