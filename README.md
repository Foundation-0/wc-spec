# `Foundation-0/wc-spec` — HALO Specialization & Post-Training Hub

Team collaboration workspace for the **White Circle HALO Competition** (`ft-*` Post-Training Tracks + Partner Best-Use Tracks), running **Dec 1–10, 2026** (hard submission cutoff: **Dec 10, 2026 at 22:59 UTC / 11:59 PM CET**).

> [!IMPORTANT]
> **Private Team Workspace Rules**
> 1. Never commit API keys, credit redemption codes, `.env` files, personal home paths, or private third-party notes.
> 2. Never commit files larger than `10 MB` (checkpoints and large corpora live on Hugging Face, kept private until final submission).
> 3. Consumer/laptop GPUs (e.g., Ampere/Ada) are **not** valid HALO competition hardware; HALO supports only `H100`, `H200`, `B200`, `B300`, and `RTX 6000 PRO` on `x86_64` Linux (`R580+`, `PyTorch 2.11.0+cu130`, `whitehalo==1.3.0`).

---

## Flagship Specialization Thesis

**Contamination-Proof Lean 4.36.0 Formal Prover & Verification Auditor (`ft-gemma` / `ft-inkling` / open vote)**

Instead of chasing noisy LLM-as-judge benchmarks or saturating static public math sets, we specialize a compact open model (`Gemma 4` or `Inkling-2-Mini`, tracked in Issue `#1`) on **constructive Pure-`Init` Lean 4.36.0 theorem proving and formal claim auditing** — uniting our verified `6,043`-declaration [`Foundation-0/ground0`](https://github.com/Foundation-0/ground0) theorem ledger and [`Moissanite-Labs/transverse-interp`](https://github.com/Moissanite-Labs/transverse-interp) geometric diagnostics with **our collaborators' Lean harnesses, proof trees, and tactic pipelines**.

Why this targets every axis of the HALO `ft-*` rubric:
1. **100% Contamination-Proof Deterministic Oracle:** Fresh, parametrically generated Lean 4.36.0 obligations checked live by the Lean kernel + `collectAxioms` cannot leak into pretraining weights and eliminate LLM-judge variance.
2. **Real-World Usefulness (`20%`):** A fast, compact formal specialist capable of emitting kernel-checked constructive proofs (and rejecting vacuous/smuggled specs) with minimal search/tool overhead.
3. **3-Seed AWS Retrain Readiness (`35%` + Top-5 AWS Retrain):** Lightweight LoRA / looped post-training recipes designed to retrain cleanly from scratch across 3 seeds inside HALO's pinned environment without external runtime dependencies.
4. **Natural Partner Track Synergy:** Dual-gate anti-reward-hacking (`White Circle`), parallel Lean verification sandboxes (`Modal`, `Baseten`), synthetic proof-state/spec synthesis (`Nebius`, `Firecrawl`), blind retention/utility judging (`OpenRouter`), and an interactive live Lean-verification playground (`Lovable` / HF Space).

---

## HALO Post-Training Scoring Rubric (`100 pts`)

Per [`whitecircle/halo`](https://github.com/whitecircle/halo) (`competition` branch, `v1.3.0`) and the [HALO Competition Portal](https://whitecircle.com/halo/competition):

| Criterion | Weight | What Judges Measure (Top 5 per `ft-*` track retrained from scratch on AWS) |
|---|---:|---|
| **Objective Eval & Unseen Items** | **35%** | **3-seed** evaluation on fresh unseen tasks, strict contamination audit, and general-capability retention |
| **Practical Usefulness** | **20%** | Real problem-solving utility with bounded latency and fewer, cleaner tool/verifier calls |
| **Data & Eval Rigor** | **20%** | Dataset provenance, license attribution, ablations, negative controls, and clean base-vs-tuned parity |
| **Technical Writeup** | **25%** | Reproducible from-scratch recipe, honest limitations, ablations, public HF artifacts, Space/Lovable app, and X post (`finetune.post`) |

**Partner Best-Use Multipliers (`partner_tracks` in `competition/submission.yaml`):**
`white-circle`, `modal`, `nebius`, `baseten`, `firecrawl`, `openrouter`, `lovable` — plus eligibility for `AWS Best Overall` (evaluated from `Platforms used` inside our primary submission).

---

## Repository Layout

| Path | Purpose |
|---|---|
| [`docs/BRAINSTORM_SPEC.md`](docs/BRAINSTORM_SPEC.md) | Specialization tracks, Lean 4.36.0 SFT -> RLVR thesis, geometry-guided LoRA ablations, HALO `v1.3.0` footguns, and Partner Stack architecture |
| [`docs/HALO_FT_AUDIT.md`](docs/HALO_FT_AUDIT.md) | Read-only audit of `whitecircle/halo@competition` (`v1.3.0`), `#340` loop-depth sampling fix, `BOS=2` contract, `#327/#322` `WhiteCircleScorer` pacing + offline fallback, and AWS 3-seed retrain contract |
| [`docs/PRIOR_WORK_AND_REFERENCES.md`](docs/PRIOR_WORK_AND_REFERENCES.md) | Verified public prior work (`ground0`, `continuum`, `math0`, `transverse-interp`, `silistack`, `silitok`, `holoemit`, `whitecircle/halo` ecosystem) |
| [`docs/EVAL_AND_CONTAMINATION_PROTOCOL.md`](docs/EVAL_AND_CONTAMINATION_PROTOCOL.md) | 3-seed AWS-retrainable eval contract, zero-leak theorem generator spec, `R1–R5` anti-reward-hacking gate, and pluggable Lean harness adapter interface |
| [`docs/DAY1_TO_DAY8_ROADMAP.md`](docs/DAY1_TO_DAY8_ROADMAP.md) | Day-by-day execution plan through `Dec 10 22:59 UTC` with Go/Kill gates and partner credit constraints |
| [`docs/SYNTHESIS_ROADMAP.md`](docs/SYNTHESIS_ROADMAP.md) | Day-2 `HALO ⊗ SiliStack ⊗ WSP` synthesis (`P3/P4/P5`), `NO_FORCED_BRIDGE` walls, and collaborator harness onboarding checklist |
| [`docs/CONVERGENCE_PR6_HADAMARD_GS.md`](docs/CONVERGENCE_PR6_HADAMARD_GS.md) | Unnormalized Gram-Schmidt, dyadic $H_4/H_{16}$ BF16 error diagnosis (`P4` `6.28e-05` floor), and `T2–T4` Pure-`Init` RLVR proof patterns |
| [`experiments/INDEX.md`](experiments/INDEX.md) | Self-verifying experiment ledger across unbroken chain `Round 01 (Day-1 SFT)` -> `Round 02 (4B GRPO+P4)` -> `Round 02b (Scale Ladder 4B..31B..Frontier)` -> `Round 03 (31B Stage-3: 1-turn pass@1 40/120 [SFT diag 42/120], pass@4 44/120, 2-turn K=2 REPL 53/120 vs DeepSeek-V4.1-Flash 1-turn direct 50/120 [unmatched budget])` -> `Round 04 (31B T2 Recovery: 1-turn pass@1 38/120, new pass@4 51/120 & p@4\|K=2 60/120 [50.0%, unmatched budget], 2-turn K=2 REPL 48/120, T2 p@4 0->8 & K=2 1->4; honest G9/G5 FAIL)` -> `Round 05 (31B Stage-4 + Zero-Choice + Live CISPO + G10_BBP [PRE-AUDIT / TEAM-OPEN]: matched 1-turn pass@1 54/120 [45.0%, +4 over DeepSeek-V4.1-Flash 50/120], pass@4 69/120, 2-turn K=2 REPL 73/120, p@4\|K=2 80/120 [66.7%, unmatched budget]; G6 CISPO 8/8 steps min_ent=0.1763; 198/198 leanchecker --fresh RC=0; honest G5 eval headroom & G9 wall-time FAIL)` |
| [`simulated_submission/`](simulated_submission/) | Exact `whitecircle/halo@competition` (`schema: 1`, `base_commit=2e91de0e3aab`) simulated submission manifest, recipe, and AWS 3-seed template |
| [`scripts/check_submission_readiness.py`](scripts/check_submission_readiness.py) | Readiness gate (`<10 MB`/file, `<100 MB` diff, `0` new `pip` installs, exact `schema: 1` keys, `0` forbidden patterns) |
| [`src/wc_spec/`](src/wc_spec/) | Converged modular synthesis operators: `actgra_lora.py` (`GaugeWhitenedActGRA` + 4-bit `RoundingRemainder`), `anti_goodhart_gate.py` (KL/proxy-hull + zero-escape `moduleData` audit), `lean_prompts.py` (`rstation_p40` + `graph_init_guard` structured `K=2` repair + `T3–T4` `1536`-tok budget), `grpo_tree_adapter.py` + `prefix_hoist_cache.py` (zero-copy `P3`), `gauge_whitened_lora.py` (`P4`), `r_lex_oracle.py` (`P5a`), `offline_grpo.py` + `riccati_halt.py` (`P5b` + non-destructive anti-doom tactic guard) |
| [`src/wc_spec/eval/`](src/wc_spec/eval/) | Fresh 3-seed Pure-`Init` Lean `4.36.0` generator (`fresh_lean_gen.py`), live `R1–R5` anti-reward-hacking oracle (`lean_oracle.py`), and Day-1 eval runner (`run_day1_eval.py`) |
| [`src/wc_spec/harnesses/`](src/wc_spec/harnesses/) | Typed collaborator `LeanHarnessAdapter` protocol (`protocol.py`), live `AletheiaPureInitAdapter`, and `<45 LoC` `ExternalSubprocessAdapter` (`aletheia_pure_init.py`) |
| [`src/wc_spec/data/build_ground0_corpus.py`](src/wc_spec/data/build_ground0_corpus.py) | Zero-leak public `ground0`/`continuum`/`math0`/`transverse-interp`/`holoemit` corpus extractor with strict AST + 13-gram eval disjointness audit |
| [`src/wc_spec/train/halo_guards.py`](src/wc_spec/train/halo_guards.py) | Day-1 HALO `v1.3.0` guards (`BOSGuard`, `WeightedLoopDepthSampler`, `PacedWhiteCircleGate`, `SpectralLoRAPlan`, `validate_submission_yaml`) |
| [`infra/modal_ft_train.py`](infra/modal_ft_train.py) | Frugal Modal (`H100`/`H200`/`B200`, persistent cache volume, `timeout=900`, 1-seed smoke + 3-seed AWS-retrainable) launcher with CPU `--dry-run` |
| [`results/DAY1_LEAN_BENCH_AND_ORACLE.md`](results/DAY1_LEAN_BENCH_AND_ORACLE.md) | Live Day-1 Lean `4.36.0` benchmark (`120/120` ref PASS, tactic baseline floor, `14/14` R5 anti-cheat caught) |
| [`results/DAY1_CORPUS_STATS.md`](results/DAY1_CORPUS_STATS.md) | Live Day-1 zero-leak `ground0` corpus extraction stats (`4,266` pure verified pairs, `0` AST / `0` 13-gram overlap) |
| [`tests/test_spec_v1.py`](tests/test_spec_v1.py) | Deterministic `3x -I -B` / `-I -O -B` / `-I -B -W error` v1 verification suite |
| [`tests/test_spec_synth_v2.py`](tests/test_spec_synth_v2.py) | Deterministic Day-2 `P3/P4/P5` CPU + live Lean `4.36.0` `R_lex` & submission-readiness parity suite |
| [`tests/test_spec_converge_v3.py`](tests/test_spec_converge_v3.py) | Deterministic v3 convergence suite (`GaugeWhitenedActGRA`, `AntiGoodhartGate`, `rstation_p40` + `T4` budget, zero-copy `P3` `>1.2x` CPU speedup, Round-01 `verify.py`) |
| [`tests/test_spec_portal_harden.py`](tests/test_spec_portal_harden.py) | Deterministic Pre-Stage-3 hardening suite (`moduleData` zero-escape R5 + live Lean 4.36.0, `graph_init_guard` `K=2` repair, non-destructive anti-doom tactic R5 guard, Round-03 preregistration) |
| [`tests/test_round4_t2_recovery.py`](tests/test_round4_t2_recovery.py) | Deterministic Round-04 unit suite (`rstation_p40_v2` Pure-`Init` prompts, proof-derived `<analysis>` target, clean-context fragment filter) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Branching, PR verification, secret/size hygiene, and peer collaboration workflow |
| [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) | Structured templates for training proposals and collaborator Lean harness integrations |

---

## Quickstart (CPU-Only Verification)

```bash
# 1. Run deterministic v1, v2, and v3 convergence test suites + self-verifying experiment rounds
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_spec_v1.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_spec_synth_v2.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_spec_converge_v3.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_spec_portal_harden.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_round4_t2_recovery.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_01_day1_sft_baseline/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_02_day2_offline_grpo_p4_repl/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_02_scale_ladder/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_03_gemma31b_stage3/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_04_t2_recovery/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_05_stage4_cispo_bbp/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_05_stage4_cispo_bbp/test_round5.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B scripts/score_round5_stage4.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B scripts/check_submission_readiness.py --repo . --yaml simulated_submission/submission_ft_lean.yaml

# 2. Run live 3-seed Lean 4.36.0 benchmark + 14-attack R5 anti-cheat oracle
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B src/wc_spec/eval/run_day1_eval.py --seeds 42 1337 2026 --per-tier 10 --workers 8

# 3. Validate frugal Modal 1-seed smoke & 3-seed HALO launch plans locally (CPU-only dry-run)
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B infra/modal_ft_train.py --track ft-gemma --mode smoke --dry-run
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B infra/modal_ft_train.py --track ft-inkling --mode full-3seed --dry-run
```

---

## Active Discussion Issues

Jump straight into the three kickoff threads to claim work, share your Lean harness, and vote on base models:

1. **Issue #1:** [Track & Scope: Base Model Selection (`ft-gemma` / `ft-inkling` / others), AWS 3-Seed Retrain Constraints & Partner Track Strategy](https://github.com/Foundation-0/wc-spec/issues/1)
2. **Issue #2:** [Lean Harnesses & Corpus: Fusing `ground0` (`6,043` Pure-`Init` Decls) + Collaborator Lean Harnesses for SFT/RLVR Post-Training](https://github.com/Foundation-0/wc-spec/issues/2)
3. **Issue #3:** [Eval & Anti-Hacking: 100% Contamination-Proof Fresh Lean 4.36.0 Benchmark + `R1–R5` / `WhiteCircleScorer` Verification Gate](https://github.com/Foundation-0/wc-spec/issues/3)
