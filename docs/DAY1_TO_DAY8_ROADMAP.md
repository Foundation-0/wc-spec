# Day 1 to Day 8 Execution Roadmap (`Dec 2 – Dec 10, 2026`)

> **Hard Competition Cutoff:** **Dec 10, 2026 at 22:59 UTC (11:59 PM CET / 5:59 PM EST / 2:59 PM PST)**
> **Judging Window:** Dec 11–17, 2026 (AWS Top-5 from-scratch retrain + 3-seed eval)
> **Winner Announcement:** Dec 18, 2026
> **Critical Credit Deadline:** **Meta `$100` Model API grant expires Dec 9, 2026 at 3:00 PM PST** (1 day before competition cutoff — claim early! Keep all codes/claim URLs strictly outside this repo).

---

## Team Ownership Slices (Parallel Execution)

| Issue | Workstream | Primary Deliverables |
|---|---|---|
| [**Issue #1**](https://github.com/Foundation-0/wc-spec/issues/1) | **Track, Model & Partner Infra** | Lock `ft-gemma` vs `ft-inkling`, verify Luma/GitHub `setup.sh` fork, pool Modal credits, pace `WhiteCircleScorer`, guard `BOS=2` |
| [**Issue #2**](https://github.com/Foundation-0/wc-spec/issues/2) | **Lean Harnesses & Corpus Fusion** | Fuse `ground0` (`6,043` Pure-`Init` decls) + collaborator Lean harnesses, SFT/RLVR dataset formatting, `Firecrawl`/`Nebius` fresh tasks |
| [**Issue #3**](https://github.com/Foundation-0/wc-spec/issues/3) | **Contamination-Proof Eval & `R1–R5`** | Parametric Lean `4.36.0` unseen benchmark generator, `R1–R5` negative controls, AST deduplication, general-capability retention check |

---

## Day-by-Day Sprint Plan & Go/Kill Gates

### Day 1 (`Dec 2–3`) — Team Alignment, Repo Setup & Footgun Guards
- **Actions:**
  - Verify team lead GitHub handle & Luma registration; initialize private HALO fork via `competition/setup.sh` so the competition GitHub App records Day-1 priority timestamps.
  - Activate and team-pool partner credits (`Modal` workspace pooling up to 4 members, `White Circle`, `Nebius`, `Baseten`, `Firecrawl`, `HuggingFace`, `OpenRouter`, `Lovable`, `OpenAI`, `Mistral`, `Meta`, plus verify `Brev` / `Tavily` availability).
  - Resolve Issue `#1` model vote (`ft-gemma` vs `ft-inkling`) based on single-node 3-seed AWS retrain feasibility.
  - Land Day-1 HALO guards: `BOS=2` tokenizer contract check (`silitok`), paced `WhiteCircleScorer` (`<= 5 Events/sec`, `role="assistant"` on tool events, `#327/#322`), and loop-depth sampling support if `ft-inkling` is chosen (`#340`).
- **Go / Kill Gate:** `setup.sh` clean; base model smoke run completes on Modal (`H100`/`B200`) or HF Jobs (`RTX 6000 PRO`, `--attn_implementation=sdpa`) with zero `BOS=2` or rate-limit silent failures.

### Day 2 (`Dec 4`) — Pluggable Lean Harness Adapter & `R1–R5` Oracle MVP
- **Actions:**
  - Merge `wc_spec.lean_task.v1` / `wc_spec.kernel_verdict.v1` adapters for every collaborator's Lean `4.36.0` harness in Issue `#2`.
  - Stand up containerized parallel Lean `4.36.0` verifier workers on `Modal` (CPU pools) / `Baseten`.
  - Validate the 5 mandatory `R1–R5` negative controls (`sorry`, `Classical.choice`, `native_decide`, goal modification, vacuous premise) under `python3 -I -B` and `-W error`.
- **Go / Kill Gate:** `5/5` negative controls fail closed (`PASS = False`), and verifier throughput meets RLVR rollout latency targets (`>= 20` proof checks/sec across parallel CPU workers).

### Day 3 (`Dec 5`) — Contamination-Proof Corpus Freeze & Fresh Unseen Benchmark
- **Actions:**
  - Build Stage-1 SFT + Stage-2 RLVR training corpus combining `Foundation-0/ground0` (`6,043` Pure-`Init` decls), collaborator proof trees/tactic trajectories, `Nebius` synthetic proof-repair/spec-audit items, and `Firecrawl` fresh post-cutoff specs.
  - Generate held-out unseen parametric Lean `4.36.0` evaluation benchmark (`eval_data`) + `formal-claims-audit` vacuity traps.
  - Run full AST + 13-gram deduplication audit confirming `0` overlap between training data, `eval_data`, and public benchmarks (`MiniF2F`, `ProofNet`, `PutnamBench`, `whitecircle/math-reasoning-sft`).
- **Go / Kill Gate:** `0` contamination hits across all splits; `eval_command` produces stable base-model baseline scores (`result.baseline`) cleanly in `< 10` minutes.

### Day 4 (`Dec 6`) — Stage-1 SFT Baseline & Geometry Ablation (`transverse-interp`)
- **Actions:**
  - Train Stage-1 SFT baseline on Modal (`H100`/`B200`) to teach Lean `4.36.0` constructive proof syntax, tactic conciseness, and formal audit format.
  - Run controlled geometry ablation (`transverse-interp` `W_white` / boundary-weighted LoRA vs uniform LoRA at matched parameter count and seed).
  - Run general-capability retention check (`OpenRouter` blinded eval + standard reasoning slice) to confirm zero catastrophic collapse.
- **Go / Kill Gate:** SFT improves constructive pass rate over base model with `<= 2.0%` general-capability drift; keep geometry ablation **only** if it outperforms uniform LoRA cleanly.

### Day 5 (`Dec 7`) — Stage-2 RLVR (Dual-Gate Lean Kernel + `WhiteCircleScorer`)
- **Actions:**
  - Launch GRPO / RLVR training using dual-gate reward: hard Lean `4.36.0` kernel + `R1–R5` purity + paced `WhiteCircleScorer` (`view: full`) + bounded conciseness/tool-parsimony bonus.
  - Deploy live multi-turn Lean REPL evaluation & sandbox rollouts on `Baseten`.
  - Monitor gradient norms, `WhiteCircle` API error rates (`< 1%`), and reward-hacking probes (`KillBench`-style structured refusal tests).
- **Kill Gate (Hard Pivot by End of Day 5):** If RLVR does not strictly exceed Stage-1 SFT on unseen tasks or exhibits reward-hacking / safety degradation, freeze the best clean SFT+DPO/SMPO recipe immediately rather than chasing unstable RL past Day 5.

### Day 6 (`Dec 8`) — 3-Seed Verification Sweep & Partner Telemetry Freeze
- **Actions:**
  - Run full **3-seed** training + evaluation verification (`seeds = [42, 1337, 2026]`) using the exact `finetune.command` and `finetune.eval_command` that judges will execute on AWS.
  - Record exact mean, min/max, seed variance, tool-call reduction, and general-capability retention across all 3 seeds.
  - Build the interactive public showcase on `Lovable` (`100` credits) / HF Space displaying live Lean kernel verification traces, `R1–R5` audit outcomes, ablations, and `Platforms used`.
- **Go / Kill Gate:** All 3 seeds beat the base model with tight variance; `eval_command` completes deterministically with zero external package installs.

### Day 7 (`Dec 9`) — Clean-Room AWS Rehearsal & HF Public Staging
- **Actions:**
  - **Before 3:00 PM PST:** Ensure Meta `$100` credit usage/claim is finalized prior to expiration.
  - Execute clean-room container rehearsal simulating AWS from-scratch retraining (`--report_to=none`, clean HF cache, exact `submission.yaml` commands).
  - Stage final public HF repositories: checkpoint/adapter (`finetune.checkpoint`), full training dataset (`finetune.dataset`), unseen eval dataset (`finetune.eval_data`), and scrubbed agent trajectories if applicable (`trufflehog` clean, `< 10 MB` if in git or hosted on HF).
- **Go / Kill Gate:** Clean container run reproduces reported `result.baseline` / `result.value` cleanly; `submission.yaml` schema validator passes (`0` quoted numbers, `0` missing fields).

### Day 8 (`Dec 10`, strictly before `22:59 UTC`) — Final Audit, X Post & Lock
- **Actions:**
  - Publish X announcement linking our `Lovable` / HF Space writeup and set `finetune.post`, `writeup`, `builds_on`, `partner`, and `final_review: true` in `competition/submission.yaml` + `competition/SUBMISSION.md`.
  - Run final hygiene scan: `trufflehog` zero secrets, zero host paths, zero `> 10 MB` files, `< 100 MB` history diff, zero edits to `scripts/benchmarks/reference/`.
  - Push final commit to `work` / declared submission branch **several hours ahead of `Dec 10, 22:59 UTC`** so the competition GitHub App ingests the final state well before cutoff.
- **Final Rule:** **Push nothing after `Dec 10, 22:59 UTC`** to GitHub or Hugging Face until judging concludes (`Dec 18`).
