# HALO `v1.3.0` `ft-*` Harness Audit & Day-1 Guard Specification

> **Audited Upstream:** [`whitecircle/halo`](https://github.com/whitecircle/halo) (`competition` branch, `whitehalo==1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`)
> **Pinned Runtime:** Python `3.12`, `PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `trl 1.14.2`, `peft 0.22.0`, `liger-kernel 0.8.4`
> **Supported Competition GPUs:** `H100`, `H200`, `B200`, `B300`, `RTX 6000 PRO` (`x86_64` Linux, driver `R580+`)

This audit summarizes the exact `ft-*` CLI/config surface, known upstream footguns, and the concrete guards implemented in `src/wc_spec/train/halo_guards.py` and `infra/modal_ft_train.py`.

---

## 1. Exact `ft-*` CLI & Training Config Surface (`v1.3.0`)

HALO exposes two primary CLI entry points (`halo/cli.py`):

- **`halo launch METHOD CONFIG [launcher flags] [--field=value ...]`** — single-node launcher for `scripts/training/<METHOD>.py` (`sft`, `grpo/offline`, `grpo/online`, `grpo/environmental`, `preference/smpo`). Automatically wraps with `python`, `torchrun --nproc_per_node=<N>`, or `accelerate launch --config_file ...`.
- **`halo run TOOL [flags]`** — runs helper tools under `scripts/` (e.g., `export-engine-adapter`).

### 1.1 `ft-gemma` (`google/gemma-4-26B-A4B-it` / `Gemma4ForConditionalGeneration`)

Verified from `agent-docs/models/gemma4.md` and `examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml`:

- **Attention Backend:** Global layers use `global_head_dim=512`, which FlashAttention-2/3/4 and cuDNN SDPA reject. Always set `attn_implementation: sdpa` (auto-routes sliding layers to compiled `sdpa_flex_sliding` and global layers to mem-efficient SDPA).
- **Packing vs `padding_free`:** `padding_free` is **refused** for Gemma 4 (requires varlen flash kernels). Use `packing: true` with per-document `position_ids` isolation.
- **MoE Precision & Balancing:**
  - Set `moe_balancing: none` explicitly (Gemma 4's sibling `Gemma4TextRouter` has no aux-loss term or bias-update path).
  - Never set `fp32_non_ep_params: true` under EP (refused at load because Gemma 4 norms re-emit fp32 activations into 2-byte DeepEP transport).
  - `fp32_experts: true` is supported for EP SFT / full-weight RL.
- **LoRA Target Safety:** Vision projections reuse `q_proj`..`o_proj` names inside `Gemma4ClippableLinear` wrappers. Target language-model layers explicitly rather than unconstrained `all-linear` when training text-only Lean provers.
- **Chat Template & Tokens:** `assistant_message_template: "<|turn>model\n"`, `pad_token: "<pad>"`, and `bos_token_id = 2` (`"<bos>"`). For async GRPO, pin `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true` and `use_chunked_grpo_logprobs: true` (for the 262k vocab + `final_logit_softcapping`).
- **Parallelism Limits:** EP and ETP supported; TP, CP, and PP are refused due to KV-sharing layers (`num_kv_shared_layers`) and `attention_k_eq_v`.

### 1.2 `ft-inkling` (`thinkingmachines/Inkling-2-Mini` / `Inkling2LoopForConditionalGeneration`)

Verified from `agent-docs/models/inkling2.md`, `halo/models/moe/family_specs.py`, and `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`:

- **Architecture:** 24 layers, hidden `2304`, 128 routed experts (top-8), with **layers `6..17` looped `loop_num_passes = 3` times** (`48` layer calls per forward). Ships NVFP4 (layers `0..19`) + MXFP8 (`20..23`) experts that dequantize to ~`52.8 GB` bf16 on single-GPU EP=1 (`from_pretrained`), fitting on one `96 GB` (`RTX 6000 PRO`) or `141 GB` (`H200`) / `180 GB` (`B200`) card with LoRA r16 + reentrant gradient checkpointing.
- **Tokenizer & Chat Template:** Release tokenizer defines no default pad/eos token — configs **must** set `pad_token: "<|endoftext|>"` and `assistant_message_template: "<|message_model|>"`.
- **LoRA Targets (transformers 5.24 layout):** Linear weights live inside `.linear` children — target `.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear` (and for expert LoRA beside attention, `[o_proj.linear, gate_up_proj, down_proj]`).
- **Critical RL Constraint (`#332`):** In `halo/models/moe/family_specs.py`, `INKLING2_LOOP` sets `adapter_sync_backends=()` (unlike `INKLING2` Small which supports `("vllm",)`). Consequently, **environmental GRPO with live vLLM adapter sync is refused for Inkling-2-Mini**. Use **Stage-1 SFT** + **Stage-2 Offline GRPO (`scripts/training/grpo/offline.py`)** with our parallel Modal CPU Lean `4.36.0` verifier pool!

---

## 2. Issue `#340` Loop-Depth Sampling Gap & Clean Fix

### Observed Upstream Behavior
In `halo/models/introspection/loops.py`, `layer_passes(config)` reads a single static integer `text.loop_num_passes` (default `3` on `Inkling-2-Mini`), and neither `scripts/training/sft.py` nor `halo/trainers/sft.py` exposes per-step or per-batch loop-depth sampling. Training strictly at `loop_num_passes = 3` causes depth overfitting (poor transfer to 1–2 fast passes or 4–5 deeper reasoning passes during proof repair).

### Clean Fix in `wc-spec` (`src/wc_spec/train/halo_guards.py`)
`WeightedLoopDepthSampler` implements deterministic, seed-reproducible weighted pass sampling:
- Default competition schedule (`#340` recommendation): depths **`(1, 2, 3, 4, 5)`** with integer weights **`(1, 2, 6, 2, 1)`** (50% weight on nominal 3-pass core, 16.7% each on 2 and 4 passes, 8.3% each on 1 and 5 passes).
- Deterministic step-indexed sampling (`sample_for_step(step)`) using SHA-256-seeded integer CDF inversion (zero floating-point drift across Python/PyTorch versions, identical across distributed ranks for identical `(seed, step)`!).
- Context helper `apply_loop_depth(config, depth)` validates `min_passes <= depth <= max_passes` and restores nominal `loop_num_passes=3` at evaluation/checkpoint export time so exported checkpoints stay 100% compatible with standard HALO loaders.

---

## 3. Tokenizer `BOS=2` Contract Guard (`silitok` Pattern)

### Hazard Analysis
From `halo/data/chat_render.py`, `halo/data/collators/vlm.py`, and `Moissanite-Labs/silitok`:
1. `Gemma 4` uses `bos_token_id = 2` (`"<bos>"`). Its Jinja chat template opens with `{{ bos_token }}`, while tokenizer post-processors can ALSO prepend `BOS=2`.
2. Misconfigured preprocessing silently creates **double-BOS `[2, 2, ...]`** or **dropped-BOS** after sequence truncation/packing, corrupting attention sinks and early KV-shared layers (`L0..14`).
3. Conversely, `Inkling-2-Mini` ships without a default `pad_token`, causing collator crashes unless `pad_token="<|endoftext|>"` is pinned explicitly.

### Fail-Closed Guard (`BOSGuard` in `src/wc_spec/train/halo_guards.py`)
Runs pre-flight validation on every tokenized SFT/GRPO batch before step 0:
- Enforces `tokens[0] == 2` when `require_bos=True` (`ft-gemma`).
- Rejects double-BOS (`tokens[:2] == [2, 2]`).
- On packed rows with document boundary indices `doc_starts`, enforces `BOS=2` at every document start and **zero** stray `BOS=2` tokens inside document bodies.
- Rejects out-of-range token IDs, empty sequences, or missing `pad_token` / `assistant_message_template` declarations.

---

## 4. `WhiteCircleScorer` Audit (`#327`, `#322`) & Offline Lean-Oracle Fallback

Verified directly from `halo/rewards/scorers/whitecircle.py` and `halo/rewards/terms.py`:

1. **Rate Limit Hazard (`#327`):** `WhiteCircleTerm` defaults to `max_concurrency = 8` and sends up to `MAX_EVENTS_PER_REQUEST = 50` events per `POST /api/events` via `client.events.check_many(...)` with **no client-side token bucket**. Under the competition promo tier (`~5 req/s`), concurrent GRPO scoring bursts can receive `HTTP 200` with per-event `status="failed"` (which `_verdict()` converts into `ValueError` -> `ScoreResult(None, error=...)`, dropping reward signal).
2. **Tool-Call Integrity (`#322`):** `conversation_events()` inspects assistant messages AND their `tool_calls` only when `role == "assistant"` and `index >= len(sample.prompt)`. Always configure `view: full` and preserve `role="assistant"` on every Lean REPL / tactic-call event so tool arguments are policy-checked in full context.
3. **Clean Offline Lean-Oracle Fallback (WhiteCircle Credits at Capacity):**
   - `PacedWhiteCircleGate` wraps White Circle API calls with a deterministic **token-bucket pacer (`<= 5.0 req/s`, configurable burst `<= 2`)**, explicit `status == "completed"` validation, and `role="assistant"` + `view="full"` message verification.
   - When `WHITECIRCLE_API_KEY` is unset or the API returns quota/capacity errors (`402`/`429`/capacity exhaustion) and `allow_offline_fallback=True`, the gate **explicitly** switches to `mode="offline_lean_oracle"` — executing our deterministic local `R5` prompt-injection/policy-evasion filter + live Lean `4.36.0` `R1–R4` kernel oracle and tagging every verdict with `whitecircle_mode="offline_fallback"` (never fabricating a live API verdict).

---

## 5. AWS Top-5 3-Seed Retrain Contract (`competition/submission.yaml`)

Top-5 submissions per `ft-*` track are **retrained from scratch on AWS** and evaluated across **3 independent seeds** on unseen items:

| Field / Requirement | Mandatory Contract | Checked by `validate_submission_yaml` |
|---|---|---|
| `schema` | Integer `1` (unquoted) | Yes |
| `track` | `ft-gemma` or `ft-inkling` | Yes |
| `base_commit` | 40 lowercase hex chars from `whitecircle/halo@competition` | Yes |
| `run.hardware` | One of `H100`, `H200`, `B200`, `B300`, `RTX 6000 PRO` (never consumer GPUs) | Yes |
| `run.command` | Single reproducible command (`--report_to=none`, no tokens, no `pip install`) | Yes |
| `result.repeats` | Integer `>= 3` (unquoted), numeric `baseline` & `value` | Yes |
| `finetune.command` | Deterministic training entrypoint accepting `--seed <int>` (`42`, `1337`, `2026`) | Yes |
| `finetune.eval_command` | Single self-contained command scoring BOTH base & tuned checkpoints identically | Yes |
| `finetune.dataset` / `eval_data` / `checkpoint` | Public HF repos by final review (`final_review: true`), `finetune.dataset_code` in repo | Yes |
| `finetune.post` / `writeup` | Public X post + public HF Space / Lovable writeup with `Platforms used` & `Team lead:` | Yes (strict mode) |
| Repo Hygiene | Every file `< 10 MB`, git diff `< 100 MB`, `0` symlinks, `0` submodules, `0` secrets, `0` edits to `scripts/benchmarks/reference/` | Yes |
