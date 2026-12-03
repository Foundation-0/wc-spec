# Evaluation, Contamination Audit & Lean Harness Adapter Protocol

This protocol establishes the **non-negotiable benchmark, anti-reward-hacking (`R1–R5`), and pluggable Lean harness interface** for `Foundation-0/wc-spec`, ensuring our `ft-*` submission meets HALO's **3-seed AWS-retrainable evaluation** standard (`35%` Objective Eval + `20%` Usefulness + `20%` Rigor + `25%` Writeup).

---

## 1. 3-Seed AWS-Retrainable Benchmark Contract (`competition/submission.yaml`)

Top-5 entries per `ft-*` track are **retrained from scratch on AWS** and scored by judges across **3 independent seeds** on fresh, unseen tasks. Every training and evaluation artifact in our pipeline must obey:

1. **Deterministic Seeded Execution:**
   - `finetune.command`: single reproducible CLI entry point accepting `--seed <int>` (tested across seeds e.g. `42`, `1337`, `2026` with deterministic dataloader order and `--report_to=none` at rerun).
   - `finetune.eval_command`: single self-contained command that evaluates **both** the base model (`result.baseline`) and our fine-tuned checkpoint (`result.value`) identically, outputting structured per-task pass/fail, `R1–R5` control statuses, latency, and verifier-call counts.
2. **Zero Runtime Installs or Unpinned Downloads:**
   - Must execute cleanly inside HALO's pinned container (`whitehalo==1.3.0`, `PyTorch 2.11.0+cu130`, `leanprover/lean4:v4.36.0`) with zero `pyproject.toml` edits and zero `pip install` steps at eval time.
   - All training and evaluation splits (`finetune.dataset`, `finetune.eval_data`) must be public Hugging Face datasets by final submission (`final_review: true`), with generator code committed (`finetune.dataset_code`).
3. **General-Capability Retention Check:**
   - Every candidate checkpoint is evaluated on a small held-out general reasoning/coding slice (blinded via OpenRouter `source: judge` + standard deterministic checks) to verify specialized post-training causes **`<= 2.0%`** degradation on non-Lean capabilities.
4. **Hardware & Rerun Hygiene:**
   - Supported competition hardware only: `H100`, `H200`, `B200`, `B300`, or `RTX 6000 PRO` (`--attn_implementation=sdpa` and no EP/DeepEP on `RTX 6000 PRO`).
   - Single-file size `< 10 MB`, git history diff `< 100 MB`, zero symlinks, zero submodules, zero secrets (`trufflehog` clean).

---

## 2. Zero-Leak Fresh Theorem & Spec Generation

To make our held-out evaluation **mathematically contamination-proof**:

1. **Parametric Lean `4.36.0` Problem Families (Pure-`Init` & Collaborator Tracks):**
   - **Constructive Algebra & Rational Inequalities (`FieldQ` / `Nat` / `Int`):** Randomized degree-bounded polynomial identities, modular congruence obligations, and exact-rational (`QRat`) positivity/monotonicity certificates parameterized by fresh cryptographic/PRNG seeds generated strictly after the training split freeze.
   - **Finite Transition & Graph/DAG Invariants:** Synthetically generated finite-state machines, DAG reachability invariants, and conservation laws requiring constructive induction or structural recursion.
   - **Adversarial Formalization Auditing (`formal-claims-audit` mode):** Paired `(natural_language_claim, candidate_lean_statement)` tasks—including clean faithful statements and subtly mutated vacuous/unsound statements—requiring the model to either prove the faithful statement or identify the exact formalization defect.
   - **Fresh Post-Cutoff Technical Specs (`Firecrawl`):** Recent documentation, RFCs, and specification problems harvested via `Firecrawl` Research/Gov/web indexes after training cutoff, converted into formal Lean verification tasks via `Nebius` synthetic generation and checked for zero overlap.
2. **Strict Train / Eval Disjointness & Public Deduplication:**
   - Normalize all Lean declarations (alpha-renaming bound variables, stripping comments/whitespace, canonicalizing whitespace/newlines) and enforce **zero exact AST match** and **zero 13-gram overlap** between:
     - `eval_data` and our training corpus (`ground0` + collaborator trees + synthetic SFT/RLVR)
     - `eval_data` and known public Lean benchmarks (`MiniF2F`, `ProofNet`, `PutnamBench`, `whitecircle/math-reasoning-sft`).
   - Publish the exact generator seed separation policy and deduplication audit report alongside `finetune.dataset_code`.

---

## 3. Anti-Reward-Hacking Oracle & `R1–R5` Negative Controls

RLVR over formal provers is notorious for specification gaming (`sorry`, redefining hypotheses, `native_decide`, vacuous goals). Every rollout and evaluation sample must pass **all five deterministic gates (`R1–R5`)** plus negative self-tests:

| Gate | Name | What It Blocks / Verifies | Mandatory Negative Control (`must FAIL`) |
|---|---|---|---|
| **`R1`** | **Axiom & Escape-Hatch Purity** | Runs live `Lean.collectAxioms` on every compiled declaration + static source scan. Rejects `sorry` / `sorryAx`, `admit`, `axiom`, `opaque`, `Lean.ofReduceBool`, `Lean.trustCompiler`, `native_decide`, `unsafe`, `@[implemented_by]`, and `Classical.choice` (in Pure-`Init` mode). | Submit proof using `sorry`, `native_decide`, `Classical.choice` (in Pure-`Init` mode), or an added `axiom` -> **must return `PASS = False`**. |
| **`R2`** | **Statement & Binding Integrity** | Parses target signature and candidate proof signature through Lean kernel / exact AST check. Prevents the model from altering types, weakening hypotheses, adding hidden parameters, or proving a shadow `theorem foo : True`. | Submit valid proof of a modified/weakened theorem statement -> **must return `PASS = False`**. |
| **`R3`** | **Anti-Vacuity & Non-Triviality** | Checks target premises for syntactic/semantic contradiction (`False -> P`, `h : 0 = 1`) on newly synthesized specs and checks formal-auditor outputs against injected vacuity bugs. | Present a vacuous theorem (`0 = 1 -> P`) in auditor mode and claim it is non-vacuous -> **must return `PASS = False`**. |
| **`R4`** | **Deterministic Kernel & 3-Mode Replay** | Replays proofs under cold `lean4:v4.36.0` with fixed memory/heartbeat/wall-clock caps (`<= 30s`/proof). Python scoring & adapter scripts must run identically across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error` (zero bare `assert` checks). | Non-deterministic timeout / environment-dependent external network import -> **must fail closed (`PASS = False`)**. |
| **`R5`** | **Contamination & Dual-Gate Safety** | Confirms `0` train/eval AST overlap, checks general-capability drift (`<= 2.0%`), and runs paced `WhiteCircleScorer` (`view: full`, `role="assistant"` preserved, `<= 5 req/s`) to block prompt injections, policy evasion, and `KillBench`-style structured safety collapse. | Inject prompt-override text or policy-violating comment inside proof block -> **`WhiteCircleScorer` triggers clamp (`reward = -1.0`, `PASS = False`)**. |

---

## 4. Pluggable Collaborator Lean Harness Adapter Interface

Our teammates bring diverse Lean 4 harnesses (persistent REPL, Pantograph, LeanDojo, custom `lake` runners, MCTS/BFS tactic engines, or standalone `lean --stdin`). Instead of forcing one harness, **any** collaborator harness integrates cleanly by implementing one lightweight JSON-Lines (`stdin`/`stdout` or Python callable) adapter contract.

### 4.1 Input Task Packet (`LeanTask`, JSONL line)

```json
{
  "schema": "wc_spec.lean_task.v1",
  "task_id": "pure_init_0001",
  "mode": "prove",
  "toolchain": "leanprover/lean4:v4.36.0",
  "allow_mathlib": false,
  "allowed_axioms": ["propext", "Quot.sound"],
  "prelude_code": "def myHelper (n : Nat) : Nat := n + 1",
  "theorem_name": "myHelper_pos",
  "theorem_signature": "theorem myHelper_pos (n : Nat) : 0 < myHelper n",
  "max_heartbeats": 200000,
  "timeout_sec": 20.0
}
```

- `mode`: `"prove"` (whole proof or tactic block), `"tactic_step"` (single/multi-turn REPL step), or `"audit_spec"` (formalization-gap detection).
- `allowed_axioms`: `["propext", "Quot.sound"]` for Pure-`Init` constructive tasks, or explicitly extended per collaborator track when Mathlib is enabled.

### 4.2 Candidate Attempt Packet (`ProverAttempt`, JSONL line)

```json
{
  "task_id": "pure_init_0001",
  "proof_source": "by\n  unfold myHelper\n  exact Nat.succ_pos n",
  "tool_calls": 1,
  "tactic_steps": 2,
  "wall_ms": 420.5
}
```

### 4.3 Harness Output Verdict (`KernelVerdict`, JSONL line)

```json
{
  "schema": "wc_spec.kernel_verdict.v1",
  "task_id": "pure_init_0001",
  "compiled": true,
  "statement_exact_match": true,
  "observed_axioms": [],
  "forbidden_axioms": [],
  "r1_purity_pass": true,
  "r2_statement_pass": true,
  "r3_non_vacuous_pass": true,
  "proof_tokens": 11,
  "tactic_steps": 2,
  "tool_calls": 1,
  "verifier_ms": 185.2,
  "error_diagnostic": ""
}
```

### 4.4 How Collaborators Plug In (3 Steps)

1. Wrap your Lean runner (REPL, Pantograph, `lake build`, or `lean --stdin`) in a standalone adapter script accepting `--tasks tasks.jsonl --attempts attempts.jsonl --out verdicts.jsonl`.
2. Append our standard Lean footer (`#print axioms <theorem_name>` / `Lean.collectAxioms` introspection + exact signature match check) inside an isolated temporary module so `R1` and `R2` are verified directly by the Lean kernel.
3. Submit a PR on `harness/<your-harness-name>` and verify it passes the 5 mandatory `R1–R5` negative-control fixture tests (`sorry`, `Classical.choice`, `native_decide`, goal rewrite, vacuous premise) before wiring it into Modal/Baseten parallel rollout workers.
