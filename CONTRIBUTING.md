# Contributing to `Foundation-0/wc-spec`

This repository coordinates our team's **HALO Post-Training (`ft-*`)** specification, collaborator Lean harness integrations, dataset recipes, and evaluation contracts. Keep all collaboration open, modular, and reproducible on GitHub.

---

## 1. Collaboration Workflow

1. **Discuss First in Issues:**
   - Vote on model choice and partner tracks in [Issue #1](https://github.com/Foundation-0/wc-spec/issues/1).
   - Register your Lean 4 harness / proof corpus using the [`lean_harness_integration.md`](.github/ISSUE_TEMPLATE/lean_harness_integration.md) template in [Issue #2](https://github.com/Foundation-0/wc-spec/issues/2).
   - Propose SFT/RLVR training ablations or data pipelines using the [`training_proposal.md`](.github/ISSUE_TEMPLATE/training_proposal.md) template.
2. **Branch Naming:**
   - `feat/<short-topic>` — new specs, scripts, or harness adapters
   - `eval/<short-topic>` — benchmark generators, `R1–R5` negative controls, and scoring runners
   - `harness/<name>` — pluggable Lean harness adapters
   - `docs/<short-topic>` — documentation and writeup drafts
3. **Small, Focused Pull Requests:**
   - Target one adapter, generator, or ablation per PR so teammates can review and merge quickly.
   - Link the relevant issue (`#1`, `#2`, `#3`, etc.) in the PR description.

---

## 2. Hard Safety & HALO Compliance Rules

Every commit and PR in this repository (and in our HALO submission fork) **must** pass these checks:

1. **Zero Secrets or Credits:** Never commit API keys, credit redemption codes, partner claim URLs, invite links, `.env` files, or raw agent session trajectories without running a secret scanner (`trufflehog`) first.
2. **Zero Host Path Leaks:** Do not hardcode machine-specific paths (such as user home-directory prefixes or local workstation paths) in scripts, configs, or documentation; use relative paths or environment variables.
3. **Strict File & History Limits (`whitecircle/halo` rules):**
   - Never commit single files `> 10 MB` (store checkpoints and large datasets on Hugging Face).
   - Keep git history lightweight (`< 100 MB` total diff in the submission fork), with zero symlinks and zero git submodules.
4. **Never Modify Reference Benchmarks:** Any PR touching HALO evaluation code must leave `scripts/benchmarks/reference/` untouched.
5. **No Runtime Package Installs at Eval Rerun:** Code intended for HALO `eval_command` or `run.command` must work inside HALO's pinned environment (`whitehalo==1.3.0`, `PyTorch 2.11.0+cu130`) without modifying `pyproject.toml` or running `pip install` at eval time.
6. **Hardware Honesty:** Clearly label all measurements with exact GPU SKU, driver, seed, and sample size. Do **not** submit or report consumer/laptop GPU measurements (`A100`, `RTX 3080/3090`, `RTX 4090`, Apple Silicon) as HALO eval results — only `H100`, `H200`, `B200`, `B300`, and `RTX 6000 PRO` are supported.

---

## 3. Pre-Push Checklists

Before pushing a branch or opening a PR:

- [ ] No API keys, tokens, redemption codes, or private paths appear in `git diff`.
- [ ] No `__pycache__/`, `.pyc`, `.lake/`, or `> 10 MB` binary artifacts are staged.
- [ ] New Python verifier/adapter scripts run cleanly under `python3 -I -B` and `python3 -I -B -W error` without warnings or bare `assert` statements for validation logic.
- [ ] Every external dataset or codebase reference lists its exact license (`Apache-2.0`, `MIT`, etc.) and public URL.
- [ ] All claims include exact scopes, negative controls, and known failure modes.
