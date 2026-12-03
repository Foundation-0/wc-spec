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
| [`docs/PRIOR_WORK_AND_REFERENCES.md`](docs/PRIOR_WORK_AND_REFERENCES.md) | Verified public prior work (`ground0`, `continuum`, `math0`, `transverse-interp`, `silistack`, `silitok`, `holoemit`, `whitecircle/halo` ecosystem) |
| [`docs/EVAL_AND_CONTAMINATION_PROTOCOL.md`](docs/EVAL_AND_CONTAMINATION_PROTOCOL.md) | 3-seed AWS-retrainable eval contract, zero-leak theorem generator spec, `R1–R5` anti-reward-hacking gate, and pluggable Lean harness adapter interface |
| [`docs/DAY1_TO_DAY8_ROADMAP.md`](docs/DAY1_TO_DAY8_ROADMAP.md) | Day-by-day execution plan through `Dec 10 22:59 UTC` with Go/Kill gates and partner credit constraints |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Branching, PR verification, secret/size hygiene, and peer collaboration workflow |
| [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) | Structured templates for training proposals and collaborator Lean harness integrations |

---

## Active Discussion Issues

Jump straight into the three kickoff threads to claim work, share your Lean harness, and vote on base models:

1. **Issue #1:** [Track & Scope: Base Model Selection (`ft-gemma` / `ft-inkling` / others), AWS 3-Seed Retrain Constraints & Partner Track Strategy](https://github.com/Foundation-0/wc-spec/issues/1)
2. **Issue #2:** [Lean Harnesses & Corpus: Fusing `ground0` (`6,043` Pure-`Init` Decls) + Collaborator Lean Harnesses for SFT/RLVR Post-Training](https://github.com/Foundation-0/wc-spec/issues/2)
3. **Issue #3:** [Eval & Anti-Hacking: 100% Contamination-Proof Fresh Lean 4.36.0 Benchmark + `R1–R5` / `WhiteCircleScorer` Verification Gate](https://github.com/Foundation-0/wc-spec/issues/3)
