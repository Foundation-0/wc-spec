# Verified Prior Work & Public References

Every external repository and artifact listed below has been verified **live and public (`isPrivate == false` on GitHub / HTTP `200`)**. This ensures clean upstream attribution in `competition/submission.yaml` (`builds_on`) and guarantees collaborators never hit broken or private links.

---

## 1. Constructive Lean 4.36.0 & Formal Verification Foundations

| Repository / Resource | Scope & Key Verified Facts | Direct Role in `wc-spec` |
|---|---|---|
| [`Foundation-0/ground0`](https://github.com/Foundation-0/ground0) | Cryptographically anchored ledger (`92` verified entries, `52` originating public repos, `6` orgs, Apache-2.0 index). Contains **`6,043` Pure-`Init` Lean `4.36.0` declarations** across `19` theorem packages (`packages = []`, no Mathlib, axioms at most `[propext, Quot.sound]`, `0` `sorryAx`, `0` `Classical.choice`). | Canonical **Pure-`Init` Lean 4.36.0 SFT seed corpus** + strict deduplication exclusion list for unseen eval tasks. |
| [`Foundation-0/continuum`](https://github.com/Foundation-0/continuum) | Houses Pure-`Init` Lean `4.36.0` packages indexed in `ground0` (`kahler-schur-ptkrein`, `schur-steklov-galois`, `pi-packing-covering-dichotomy`, `continuum-core-constructive-limits`, `nimbus-sheaf-lean`, `isp-pure-init`, `gl-gauge-theory`, `polymer-lean`, `transverse-dag-smooth-theory`, etc.) plus exact-`Fraction` stdlib verifiers (`periodic-table-invariants/`). | Diverse constructive analysis, algebra, sheaf, and non-normal operator proof patterns for curriculum variety. |
| [`Foundation-0/math0`](https://github.com/Foundation-0/math0) | Machine-checkable mathematics (`strassen-spectrum-dsi` `292` Lean decls, `series-parallel-resistance-lean` `31` decls, OEIS & formal-conjectures verifications, zero-float exact rational scripts). | Parametric math theorem templates and exact-rational verification patterns. |
| [`Foundation-0/formal-claims-audit`](https://github.com/Foundation-0/formal-claims-audit) | Audits whether formal Lean statements actually faithfully express their claimed mathematical results (`boltzmann-lumpability-metashield`, `212` Pure-`Init` decls). | Blueprint for our **anti-vacuity / spec-faithfulness auditor (`R2`, `R3`)** and formalization-audit training tasks. |
| [`Foundation-0/aletheia`](https://github.com/Foundation-0/aletheia) | First-principles verification methodology (`spec/LAWS_AND_GATES.md`, anti-Goodhart, deterministic 3-mode replay, negative-control design). | Basis for our `R1–R5` anti-reward-hacking gate and 3-seed experimental discipline. |
| [`Foundation-0/proven-commons`](https://github.com/Foundation-0/proven-commons) | Anthology of Lean builds from `@proven-commons`. | Additional curated Lean build references and project structure patterns. |

---

## 2. Model Geometry, Tokenization & Verified Systems (`Moissanite-Labs`)

| Repository / Resource | Scope & Key Verified Facts | Direct Role in `wc-spec` |
|---|---|---|
| [`Moissanite-Labs/transverse-interp`](https://github.com/Moissanite-Labs/transverse-interp) | **`8/8` core research arms** live (`906` Pure-`Init` Lean `4.36.0` declarations across `191 + 315 + 400`). Key empirical measurements: `Gemma-4-E2B-it` shows a **`20.4x` Henrici non-normality drop** (`0.4240 -> 0.0208`) across `L0..14 -> L15..34` (`PR = 25.73`); `Inkling-2-Mini FormA` shows `PR = 19.70` and `+8.42` IOI logit-diff emergence across passes `1 -> 3`; polar/ZCA whitening `W_white` closes **`90.2%` mean (`92.7%` unit)** NMSE gap across `6/6` ordered pairs (while honestly documenting `G1` & `G3` gate failures). | Motivates our controlled **spectral / boundary-weighted LoRA ablation** vs standard LoRA on `ft-gemma` / `ft-inkling`. |
| [`Moissanite-Labs/silistack`](https://github.com/Moissanite-Labs/silistack) | Top-level Moissanite Labs LLM stack blueprint, pinned manifest, topological DAG planner, and host readiness verifier. | Systems integration reference connecting tokenizer guards, verification, and training loops. |
| [`Moissanite-Labs/silitok`](https://github.com/Moissanite-Labs/silitok) | Tokenizer contract verifier, fail-closed **`BOS=2` guard**, and token-weighted NLL contract. | Guards `ft-gemma` / HALO preprocessing against silent `BOS=2` truncation and loss-weighting bugs. |
| [`Moissanite-Labs/holoemit`](https://github.com/Moissanite-Labs/holoemit) | Formally verified Pure-`Init` Lean `4.36.0` compiler (`24` constructive theorems, `0 Classical.choice`, `0 bv_decide`). | Concrete example of verified compiler/kernel invariants in Pure-`Init` Lean `4.36.0`. |
| [`Moissanite-Labs/silitrain`](https://github.com/Moissanite-Labs/silitrain) | Prefix hoisting, LoopCD/Riccati calibration, and deterministic eval contracts. | Reference for deterministic multi-seed eval packaging and looped-depth calibration insights. |
| [`Moissanite-Labs/silisense`](https://github.com/Moissanite-Labs/silisense) | Pure-stdlib telemetry, delay-bandwidth metrology, and anti-Goodhart autotuning patterns. | Template for honest hardware/throughput logging during training runs. |
| [`Moissanite-Labs/weft`](https://github.com/Moissanite-Labs/weft) | Open research on bounded, checkable self-adapting models. | Conceptual framing for verifiable post-training constraints. |

---

## 3. HALO Competition Platform & White Circle Ecosystem

| Resource | Scope & License | Direct Role in `wc-spec` |
|---|---|---|
| [`whitecircle/halo`](https://github.com/whitecircle/halo) | Official competition framework (`competition` branch, `v1.3.0`, PyPI `whitehalo==1.3.0`; Halo License + Apache-2.0 split for separable recipes/datasets/eval harnesses). | Mandatory training & `submission.yaml` runtime target (`H100`/`H200`/`B200`/`B300`/`RTX 6000 PRO`, `PyTorch 2.11.0+cu130`). |
| [HALO Competition Portal](https://whitecircle.com/halo/competition) | Official rules, `22` tracks, `$400k` prize pool, and **Dec 10, 2026 22:59 UTC (11:59 PM CET)** deadline. | Source of truth for rubric weights (`35/20/20/25`), hardware support, and AWS top-5 retraining rules. |
| [`whitecircle/whitecircle-python`](https://github.com/whitecircle/whitecircle-python) | Official White Circle Policy API Python SDK (`Apache-2.0`). | Paced policy checking (`WhiteCircleScorer`, `<= 5 Events/sec` token bucket) for tool calls and completions. |
| [`whitecircle/agent-peer-trust`](https://github.com/whitecircle/agent-peer-trust) | Multi-agent peer trust & asymmetric privilege benchmark (`Apache-2.0`). | Inspiration for multi-agent / adversarial prompt-injection and peer-trust policy test cases. |
| [`whitecircle/killbench`](https://github.com/whitecircle/killbench) | Decision bias & structured-output safety refusal degradation benchmark (`Apache-2.0`). | Guards against structured Lean/JSON output formatting degrading model safety refusals. |
| [`whitecircle/circle-guard-bench`](https://github.com/whitecircle/circle-guard-bench) | Guardrail evaluation benchmark (`Apache-2.0`). | Secondary safety/policy regression validation. |
| [`whitecircle/rise`](https://github.com/whitecircle/rise) | Iterative red-teaming strategy evolution (`Apache-2.0`). | Reference for adversarial red-teaming prompts against reward/policy evasion. |
| [`whitecircle/GLM-4.7-Flash-Coder`](https://huggingface.co/whitecircle/GLM-4.7-Flash-Coder) | Public HF model trained with RL for parallel tool calling efficiency. | Reference baseline for tool-call parsimony (`20%` usefulness rubric). |
| [`datasets/whitecircle/math-reasoning-sft`](https://huggingface.co/datasets/whitecircle/math-reasoning-sft) | Public HF math reasoning SFT dataset. | Useful formatting comparison and mandatory deduplication reference for contamination audits. |
