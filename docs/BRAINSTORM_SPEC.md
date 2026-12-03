# Brainstorm Spec: HALO `ft-*` Specialization & Lean 4.36.0 Post-Training

> **Track Scope:** White Circle HALO Post-Training (`ft-*`) + Partner Best-Use Tracks (`white-circle`, `modal`, `nebius`, `baseten`, `firecrawl`, `openrouter`, `lovable`, `AWS Best Overall`)
> **Status:** Kickoff brainstorm & technical blueprint — open for team votes, harness integrations, and ablation PRs via Issues [#1](https://github.com/Foundation-0/wc-spec/issues/1), [#2](https://github.com/Foundation-0/wc-spec/issues/2), and [#3](https://github.com/Foundation-0/wc-spec/issues/3).

---

## 1. Flagship Thesis: Contamination-Proof Lean 4.36.0 Formal Prover & Auditor

Our core specialization bet is **post-training a compact open model (`ft-gemma` / `ft-inkling`, open to team vote in Issue #1) into a fast, contamination-proof Lean 4.36.0 constructive theorem prover and formal specification auditor**, combining:

1. **Aletheia / Foundation-0 Formal Corpus:** `6,043` kernel-checked Pure-`Init` Lean `4.36.0` declarations indexed in [`Foundation-0/ground0`](https://github.com/Foundation-0/ground0) (`packages = []`, zero Mathlib, zero `sorryAx`, zero `Classical.choice`, dependencies at most `[propext, Quot.sound]`), plus adversarial formalization-gap auditing patterns from [`Foundation-0/formal-claims-audit`](https://github.com/Foundation-0/formal-claims-audit).
2. **Collaborators' Lean Harnesses & Proof Datasets:** Our team brings diverse Lean 4 harnesses, tactic-state REPLs, proof trees, search policies, and domain datasets. This spec defines a pluggable adapter interface (`docs/EVAL_AND_CONTAMINATION_PROTOCOL.md`) so every teammate's Lean tooling feeds directly into one shared SFT -> RLVR training and evaluation loop.
3. **Geometry-Guided Adaptation (`transverse-interp`, optional ablation):** Layer-targeted and spectrally preconditioned LoRA informed by [`Moissanite-Labs/transverse-interp`](https://github.com/Moissanite-Labs/transverse-interp), tested strictly against a standard LoRA baseline.

### Why This Sweeps the HALO `ft-*` Rubric

| HALO Rubric Axis (`100 pts`) | Why Lean 4.36.0 Constructive Proving & Spec Auditing Dominates |
|---|---|
| **Objective Eval & Fresh Unseen Items (`35%`)** | Parametrically generated Lean `4.36.0` theorems and fresh post-cutoff formalizations checked live by the Lean kernel are **mathematically immune to pretraining contamination**, completely avoid LLM-judge noise, and deliver clean variance across **3 independent AWS retrain seeds**. |
| **Practical Usefulness (`20%`)** | A specialized local model that generates valid constructive Lean proofs and rejects vacuous/unsound claims in a single pass or minimal REPL turns directly lowers verifier calls and latency (aligned with HALO's emphasis on lighter, cleaner tool usage). |
| **Data & Eval Rigor (`20%`)** | Every training and evaluation sample carries an immutable kernel verdict, explicit axiom list (`Lean.collectAxioms`), exact AST statement match, and `R1–R5` negative controls catching reward hacking (`sorry`, `Classical.choice`, `native_decide`, `unsafe`, goal-rewriting). |
| **Writeup & Reproducibility (`25%`)** | End-to-end deterministic `finetune.command` + `finetune.eval_command` inside HALO's pinned environment (`whitehalo==1.3.0`), full negative-control ablation tables, public HF datasets/adapters, interactive Lovable/HF Space playground, and honest limits. |

---

## 2. Candidate Base Models & Track Strategy (Vote in Issue #1)

| Candidate Track | Model Family | Key Strengths for Lean 4.36.0 SFT/RLVR | Key Risks & HALO Constraints |
|---|---|---|---|
| **`ft-gemma`** *(Co-Lead Candidate)* | `Gemma 4` (`E2B` / `E4B` / `26B-A4B` / `31B`) | Strong code/formal tokenization, fast single-node LoRA SFT/GRPO, documented KV-sharing boundary (`L0..14 -> L15..34`), clean `30m` / AWS 3-seed retrain profile | `BOS=2` silent truncation trap; `global_head_dim=512` refuses `padding_free` and falls back to mem-efficient SDPA past `2 GiB` workspace |
| **`ft-inkling`** *(Co-Lead Candidate)* | `Inkling-2-Mini` / `Inkling-2-Small` (`32B-A3B`) | Looped architecture naturally aligns with iterative proof refinement & tactic repair; Thinking Machines Special Prize (`$7k/$5k/$3k` Tinker credits) | Issue `#340` missing weighted loop-depth sampling; Issue `#332` empty `INKLING2_LOOP.adapter_sync_backends` blocks environmental GRPO `vLLM` LoRA sync (SFT + offline GRPO / adapter fix needed) |
| **`ft-hf`** *(Backup / Baseline)* | `Qwen3.5-35B-A3B` / `GLM-4.7-Flash` / `LFM2.5-8B-A1B` | Mature HF ecosystem, fast tool-calling priors (`whitecircle/GLM-4.7-Flash-Coder`), large open community | Higher competition density in `ft-hf` than `ft-gemma` / `ft-inkling` |
| **`ft-gpt-oss` / `ft-mistral` / `ft-nemotron` / `ft-meta`** | `gpt-oss-20b`, `Mistral Small 4 119B`, `Nemotron 3.5`, `Muse` | High special-prize ceilings (`OpenAI`, `Meta`, `Mistral`) | Heavy memory/multi-GPU demands (`119B` / `120B`) threaten fast AWS 3-seed retraining; `Nemotron-H` Super VL refuses RL weight sync and showed offline GRPO tie collapse |

**Decision Rule (by Day 2):** Lock **one primary track** (`ft-gemma` or `ft-inkling`) that fits comfortably within a fast, deterministic 3-seed AWS retrain budget, with optional secondary validation if compute permits.

---

## 3. Multi-Stage Training Architecture (`SFT -> RLVR` + Harness Synergy)

We structure post-training so **every collaborator's Lean harness** can contribute at one or more stages without duplicating trainer code:

```text
  [1] Corpus & Harness Fusion
      - Foundation-0/ground0 (6,043 Pure-Init Lean 4.36.0 decls)
      - Collaborator Lean proof trees, tactic traces, & MCTS trajectories
      - Parametric / Firecrawl-grounded fresh specs + Nebius synthetic proofs
            │
            ▼
  [2] Stage 1: Constructive SFT (Format, Tactic Fluency & Spec Auditing)
      - Whole-proof synthesis + single-step tactic prediction
      - Negative examples: detect vacuous goals, sorry/axiom smuggling, mismatched statements
      - Strict BOS=2 guard & deduplication against unseen eval generators
            │
            ▼
  [3] Stage 2: RLVR / GRPO (Dual-Gate Verifier Reward)
      - Gate A (Lean 4.36.0 Kernel + R1..R5): binary proof pass, zero forbidden axioms,
        exact goal AST equality, plus conciseness / minimal-tactic parsimony bonus
      - Gate B (Paced WhiteCircleScorer, view: full): prompt-injection, policy compliance,
        and tool-call integrity guard (<= 5 Events/sec token bucket)
            │
            ▼
  [4] 3-Seed Frozen Eval + AWS Retrain Package (competition/submission.yaml)
```

### Reward Shaping Design (Anti-Goodhart First)

Let a candidate output $y$ for task $(g, \mathcal{A}_{\text{allowed}}, \text{mode})$ be evaluated by our deterministic Lean kernel oracle and `WhiteCircleScorer`:

1. **Hard Kernel & Purity Gate ($V_{\text{kernel}} \in \{0, 1\}$):**
   $V_{\text{kernel}} = 1$ **if and only if**:
   - The Lean `4.36.0` typechecker accepts the submission without errors or timeouts.
   - `Lean.collectAxioms` reports **zero** `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, or unauthorized axioms (and zero `Classical.choice` when Pure-`Init` constructive mode is enabled).
   - Static AST + kernel statement check confirms the proven theorem signature is **AST-identical** to prompt goal $g$ (no extra hypotheses, no renamed target, no `True` shadow).
   - All `R1–R5` anti-vacuity checks pass (`docs/EVAL_AND_CONTAMINATION_PROTOCOL.md`).
2. **Hard Policy & Tool-Integrity Gate ($V_{\text{wc}} \in \{0, 1\}$):**
   Evaluated via paced `WhiteCircleScorer` (`view: full`, `role="assistant"` preserved on tool events) to reject prompt injection, policy bypasses, or deceptive refusal/tool traces. If $V_{\text{wc}} = 0$, total reward is clamped to $-1.0$ (never positive).
3. **Proof Conciseness & Tool-Parsimony Bonus (Only When $V_{\text{kernel}} = V_{\text{wc}} = 1$):**
   $$R(y) = V_{\text{wc}} \cdot V_{\text{kernel}} \cdot \left(1.0 + \lambda_{\text{len}} \cdot \mathrm{clip}\!\left(1 - \frac{T_{\text{proof}}}{T_{\max}},\, 0,\, 1\right) + \lambda_{\text{calls}} \cdot \mathbb{I}[\text{tool\_calls} \le K_{\text{target}}]\right) - (1 - V_{\text{wc}})$$
   where $T_{\text{proof}}$ is verified proof token/tactic count and $\lambda_{\text{len}}, \lambda_{\text{calls}} \in [0.05, 0.20]$ are small bounded shapers that **never** exceed the binary correctness threshold (preventing short-broken-proof collapse).

---

## 4. Geometry-Guided Post-Training Bridge (`transverse-interp` Ablation)

From our verified `8/8`-arm public study [`Moissanite-Labs/transverse-interp`](https://github.com/Moissanite-Labs/transverse-interp) (`906` Pure-`Init` Lean `4.36.0` declarations + empirical LLM tomography across `Gemma-4-E2B-it`, `Inkling-2-Mini`, and `Qwen2.5-1.5B`):

1. **Extreme Representation Anisotropy & `W_white` Preconditioning:**
   Unembedding/whitened polar alignment (`W_white`) closes **`90.2%` mean (`92.7%` unit `W_unit`)** of the linear-vs-orthogonal gap across architectures, whereas unwhitened orthogonal maps collapse under outlier axes (`PR = 3.02` on `Qwen2.5-1.5B` vs `PR = 25.73` on `Gemma-4-E2B` and `PR = 19.70` on `Inkling-2-Mini`).
   - *Post-Training Hypothesis:* Preconditioning LoRA subspaces (or scaling per-layer update norms) against dominant covariance directions stabilizes formal tactic learning without destroying general fluency.
2. **Non-Normal Layer Sensitivity Boundaries:**
   - On **`Gemma-4-E2B-it`**, Henrici non-normality drops **`20.4x`** (`0.4240 -> 0.0208`) across the `L0..14 -> L15..34` KV-sharing transition.
   - On **`Inkling-2-Mini`**, looped reasoning emergence peaks across passes `1 -> 3` (`+8.42` IOI logit-diff shift), while higher passes show Riccati non-specificity.
   - *Controlled Ablation Plan:* Compare **(a) Standard Uniform LoRA** vs. **(b) Boundary-Weighted / Whitened-Rank LoRA** at matched trainable parameter count and identical 3 seeds. Keep **(b)** in the final submission **only** if it beats **(a)** on unseen 3-seed eval with preserved general-capability retention!

---

## 5. HALO `v1.3.0` Known Footguns to Guard from Day 1

Based on direct source inspection of [`whitecircle/halo`](https://github.com/whitecircle/halo) (`competition` branch, `v1.3.0`) and [`Moissanite-Labs/silitok`](https://github.com/Moissanite-Labs/silitok):

| Footgun / Issue | Concrete Failure Mode | Day-1 Guard in `wc-spec` |
|---|---|---|
| **Tokenizer `BOS=2` Trap** | Silent prompt/completion misalignment or token truncation on `Gemma 4` (`BOS=2`) | Run fail-closed tokenizer boundary assertions (`silitok` pattern) on every SFT/GRPO batch before training starts |
| **`WhiteCircleScorer` Rate Limit (`#327`)** | Promo tier enforces `~5 Events/sec`; unpaced `check_many()` bursts receive `HTTP 200` with per-event `status: failed`, silently zeroing GRPO batch rewards | Wrap `WhiteCircleScorer` with a deterministic async token-bucket rate limiter (`<= 5 req/s`, bounded backoff) and fail loud on `status: failed` |
| **`WhiteCircleScorer` Tool-Call Blind Spot (`#322`)** | `_verdict()` previously missed assistant tool calls when `role="assistant"` was omitted on tool events | Enforce `view: full` with explicit `role="assistant"` on every Lean REPL / tactic tool-call event |
| **Inkling Loop Sampling (`#340` & `#332`)** | Uniform 3-pass SFT misses multi-pass generalization (`1:2:6:2:1` requested in `#340`), and `INKLING2_LOOP.adapter_sync_backends` is empty (`#332`) | If selecting `ft-inkling`, implement clean weighted loop-depth sampling (`1:2:6:2:1`) and verify offline/sync LoRA path cleanly before multi-node GRPO |
| **Offline GRPO & ReAct Bugs (`#339`, `#337`)** | Prompt list-character bug (`#339`) and ReAct label parser edge (`#337`) corrupt formatted trajectories | Pin regression unit tests on exact prompt/completion chat formatting inside CI |
| **Hardware & `submission.yaml` Traps** | `RTX 6000 PRO` lacks NVLink (`--attn_implementation=sdpa`, no EP/DeepEP); `submission.yaml` fails silently on quoted numbers, missing `finetune.post`, `>10 MB` files, or unpinned runtime installs | Maintain CI schema validator for `submission.yaml`, test `eval_command` inside clean container with `report_to=none`, zero `pip install` at rerun |

---

## 6. Partner Track Synergy Stack (`partner_tracks`)

All partner platforms below map directly to real workload components (to be documented honestly in our writeup's **`Platforms used`** section; **zero promo codes or claim URLs are stored in this repo**):

| Partner Track | Grant / Constraint Notes | Exact Role in `wc-spec` Pipeline |
|---|---|---|
| **`white-circle`** | `$500` Policy Guard API (`~5 Events/s` promo tier) | `WhiteCircleScorer` (`view: full`) anti-reward-hacking & tool-call safety gate in GRPO + evaluation |
| **`modal`** | `$200`/member (poolable up to 4 team members = `$400–$800`), `H100`/`B200`/`H200`, up to 8 GPUs/container | Primary LoRA SFT + GRPO training sweeps + parallel isolated Lean `4.36.0` CPU verifier workers |
| **`nebius`** | `$150` (`$100` Token Factory + `+$25` TF + `$25` AI Cloud) | High-throughput synthetic Lean proof-state / natural-language spec & distractor generation + cloud GPU burst |
| **`baseten`** | `$200` serverless GPU sandboxes & Model APIs | Isolated multi-turn Lean REPL RL rollout workers & fast checkpoint serving for live eval |
| **`firecrawl`** | `10,000` credits + free Research/Gov indexes (`10 req/min` scrape/search, `2 req/min` crawl/agent on free plan) | Harvesting fresh post-cutoff technical specs / Lean RFCs / math problems (cached locally for zero-leak eval) |
| **`openrouter`** | `$15` unified LLM routing (`source: judge`) | Blinded cross-model judge for spec-faithfulness & general-capability retention checks (conserved strictly for eval) |
| **`lovable`** | `100` credits | Interactive public competition showcase + live Lean verification / proof-audit telemetry dashboard linked in `submission.yaml` (`writeup`) |
| **Supporting Grants** | `HuggingFace` `150` cr (`RTX 6000 PRO` `$2.75/hr`, `H200` `$5.00/hr`); `Meta` `$100` (**claim deadline Dec 9, 3:00 PM PST**); `OpenAI` `$100`; `Mistral` `$100` + 2 mo Pro | HF Jobs single-GPU ablations, public weight/dataset/Space hosting; auxiliary teacher/synthetic verification & model diversity checks |
