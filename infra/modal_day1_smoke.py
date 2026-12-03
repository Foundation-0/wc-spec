"""Frugal Day-1 Live Modal Cloud GPU Zero-Shot + 1-Seed LoRA SFT Smoke Runner (`ft-gemma`).

Executes strictly on remote Modal cloud GPU (`1x H100`, `timeout=900`, persistent `modal.Volume`
mounted at `/wc_cache`, ZERO local GPU usage):
  1. Loads cached `google/gemma-4-E4B-it` inside pinned `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
     (`PyTorch 2.11.0+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `attn_implementation="sdpa"`).
  2. Runs Zero-Shot generation on all 120 fresh Pure-Init Lean 4.36.0 eval prompts
     (1 greedy candidate for `pass@1` + 3 sampled candidates for `pass@4`).
  3. Runs 1-seed (`seed=42`) LoRA SFT (`r=16, alpha=32`, language_model attn+MLP only,
     assistant-only completion loss, fail-closed `BOS=2` contract guard on every example)
     on the 0-leak `ground0` Pure-Init Lean 4.36.0 tactic corpus.
  4. Saves the LoRA adapter to persistent `/wc_cache/checkpoints/...`, merges LoRA for parity
     inference speed, and runs identical Post-SFT generation on the exact same 120 eval prompts.
  5. Returns plain JSON string (zero local torch deserialization) for live CPU Lean 4.36.0
     kernel + `R1-R5` `collectAxioms` oracle verification.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import modal

MODAL_VOLUME_NAME = "wc-spec-hf-uv-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FRUGAL_TIMEOUT_SEC = 900
H100_HOURLY_USD = 3.95

app = modal.App("wc-spec-day1-ft-smoke")
cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

# Keep volume mount path untouched during container bootstrap (set HF/Triton env inside function).
image = (
    modal.Image.from_registry(HALO_IMAGE_URI)
    .entrypoint([])
    .env({"PYTHONDONTWRITEBYTECODE": "1"})
)


def _check_gemma4_bos_strict(ids: list[int], vocab_size: int = 262_144) -> str | None:
    """Fail-closed GEMMA4_BOS_CONTRACT check (BOS=2 at pos 0, no double BOS, no stray BOS)."""
    if not ids:
        return "empty token sequence"
    if ids[0] != 2:
        return f"missing leading BOS=2 (got {ids[0]})"
    if len(ids) >= 2 and ids[1] == 2:
        return "duplicate leading BOS=[2, 2]"
    for pos, tid in enumerate(ids):
        if tid < 0 or tid >= vocab_size:
            return f"token id {tid} out of [0, {vocab_size}) at pos {pos}"
        if pos > 0 and tid == 2:
            return f"stray mid-sequence BOS=2 at pos {pos}"
    return None


@app.function(
    image=image,
    gpu="H100",
    timeout=FRUGAL_TIMEOUT_SEC,
    volumes={MODAL_CACHE_MOUNT: cache_vol},
)
def run_day1_gpu_smoke(
    sft_jsonl_gz_b64: str,
    eval_prompts_json: str,
    config_json: str,
) -> str:
    import torch
    import transformers
    import peft
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    t_container_start = time.monotonic()
    cfg: dict[str, Any] = json.loads(config_json)
    eval_bundle: dict[str, Any] = json.loads(eval_prompts_json)
    eval_tasks: list[dict[str, Any]] = eval_bundle["tasks"]

    # Configure persistent volume caches strictly at runtime.
    for sub in ("hf", "hf/hub", "uv", "triton", "checkpoints"):
        (Path(MODAL_CACHE_MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    hf_hub_cache = f"{MODAL_CACHE_MOUNT}/hf/hub"
    os.environ["HF_HOME"] = f"{MODAL_CACHE_MOUNT}/hf"
    os.environ["HF_HUB_CACHE"] = hf_hub_cache
    os.environ["UV_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/uv"
    os.environ["TRITON_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/triton"

    model_id = str(cfg["model_id"])
    seed = int(cfg["seed"])
    lora_r = int(cfg["lora_r"])
    lora_alpha = int(cfg["lora_alpha"])
    lora_dropout = float(cfg["lora_dropout"])
    max_steps = int(cfg["max_steps"])
    micro_batch_size = int(cfg["micro_batch_size"])
    grad_accum_steps = int(cfg["grad_accum_steps"])
    learning_rate = float(cfg["learning_rate"])
    min_lr = float(cfg["min_lr"])
    warmup_steps = int(cfg["warmup_steps"])
    weight_decay = float(cfg["weight_decay"])
    max_grad_norm = float(cfg["max_grad_norm"])
    max_seq_len = int(cfg["max_seq_len"])
    max_new_tokens = int(cfg["max_new_tokens"])
    num_extra_samples = int(cfg["num_extra_samples"])
    sample_temp = float(cfg["sample_temp"])
    sample_top_p = float(cfg["sample_top_p"])
    sample_top_k = int(cfg["sample_top_k"])
    greedy_batch_size = int(cfg["greedy_batch_size"])
    sample_batch_size = int(cfg["sample_batch_size"])

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    # 1. Load cached tokenizer & Gemma 4 model from persistent Volume.
    t_load0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=hf_hub_cache)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<pad>"
    eos_ids = [1, 106]  # <eos>, <turn|> for Gemma 4 chat template

    attn_impl = {
        "text_config": "sdpa",
        "vision_config": "sdpa",
        "audio_config": "eager",
    }
    try:
        model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id,
            cache_dir=hf_hub_cache,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda",
            local_files_only=True,
        )
    except Exception:
        model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id,
            cache_dir=hf_hub_cache,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda",
        )
        cache_vol.commit()

    load_sec = round(time.monotonic() - t_load0, 2)

    def _set_use_cache(m: Any, flag: bool) -> None:
        if hasattr(m, "config"):
            m.config.use_cache = flag
            if hasattr(m.config, "text_config"):
                m.config.text_config.use_cache = flag

    # Render and BOS-check all 120 eval prompts once.
    bos_checked = 0
    bos_violations: list[str] = []
    eval_prompt_texts: list[str] = []
    for t in eval_tasks:
        rendered = tokenizer.apply_chat_template(
            t["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        err = _check_gemma4_bos_strict(ids)
        bos_checked += 1
        if err is not None:
            bos_violations.append(f"eval[{t['task_id']}]: {err}")
        eval_prompt_texts.append(rendered)
    if bos_violations:
        raise RuntimeError(f"BOSGuard failed on eval prompts: {bos_violations[:5]}")

    def _generate_all_eval(active_model: Any, tag: str) -> tuple[dict[str, list[str]], float]:
        t_gen0 = time.monotonic()
        active_model.eval()
        _set_use_cache(active_model, True)
        tokenizer.padding_side = "left"

        completions: dict[str, list[str]] = {t["task_id"]: [] for t in eval_tasks}

        # Deterministic greedy pass@1 across all 120 tasks.
        with torch.inference_mode():
            for start in range(0, len(eval_tasks), greedy_batch_size):
                batch_tasks = eval_tasks[start : start + greedy_batch_size]
                batch_texts = eval_prompt_texts[start : start + greedy_batch_size]
                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                in_len = enc["input_ids"].shape[1]
                out = active_model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                    use_cache=True,
                )
                gen_tokens = out[:, in_len:]
                decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=False)
                for bt, text in zip(batch_tasks, decoded):
                    completions[bt["task_id"]].append(text)

            # Deterministic sampled extra candidates for pass@4 (seed pinned identically for ZS & SFT).
            if num_extra_samples > 0:
                torch.manual_seed(seed + 1000)
                torch.cuda.manual_seed_all(seed + 1000)
                for start in range(0, len(eval_tasks), sample_batch_size):
                    batch_tasks = eval_tasks[start : start + sample_batch_size]
                    batch_texts = eval_prompt_texts[start : start + sample_batch_size]
                    enc = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    ).to("cuda")
                    in_len = enc["input_ids"].shape[1]
                    out = active_model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=sample_temp,
                        top_p=sample_top_p,
                        top_k=sample_top_k,
                        num_return_sequences=num_extra_samples,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                        use_cache=True,
                    )
                    gen_tokens = out[:, in_len:]
                    decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=False)
                    for i, bt in enumerate(batch_tasks):
                        chunk = decoded[i * num_extra_samples : (i + 1) * num_extra_samples]
                        completions[bt["task_id"]].extend(chunk)

        gen_sec = round(time.monotonic() - t_gen0, 2)
        print(f"[{tag}] generated {len(eval_tasks)} x {1 + num_extra_samples} proofs in {gen_sec}s", flush=True)
        return completions, gen_sec

    # 2. Zero-Shot Baseline Eval Generation.
    zero_shot_completions, zero_shot_gen_sec = _generate_all_eval(model, "zero_shot")

    # 3. Tokenize & BOS-validate 0-leak ground0 SFT dataset (assistant-only loss masking).
    t_tok0 = time.monotonic()
    raw_sft_lines = gzip.decompress(base64.b64decode(sft_jsonl_gz_b64)).decode("utf-8").splitlines()
    sft_items: list[tuple[list[int], list[int]]] = []
    skipped_too_long = 0
    prefix_mismatch_skipped = 0

    for idx, line in enumerate(raw_sft_lines):
        if not line.strip():
            continue
        rec = json.loads(line)
        msgs = rec["messages"]
        prompt_str = tokenizer.apply_chat_template(
            msgs[:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_str = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]

        err = _check_gemma4_bos_strict(f_ids)
        bos_checked += 1
        if err is not None:
            bos_violations.append(f"train[{idx}]: {err}")
            continue
        if len(f_ids) > max_seq_len or len(p_ids) >= len(f_ids) - 2:
            skipped_too_long += 1
            continue
        if f_ids[: len(p_ids)] != p_ids:
            prefix_mismatch_skipped += 1
            continue

        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        sft_items.append((f_ids, labels))

    if bos_violations:
        raise RuntimeError(f"BOSGuard failed on SFT corpus: {bos_violations[:5]}")

    rng = random.Random(seed)
    rng.shuffle(sft_items)
    tok_sec = round(time.monotonic() - t_tok0, 2)
    print(
        f"[sft_data] ready={len(sft_items)} skipped_long={skipped_too_long} "
        f"bos_checked={bos_checked} bos_violations=0 ({tok_sec}s)",
        flush=True,
    )

    # 4. Attach LoRA strictly to language_model layers (excluding vision_tower & audio_tower).
    target_regex = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_regex,
    )
    peft_model = get_peft_model(model, lora_cfg)

    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    non_lm_trainable = [n for n in trainable_names if "vision_tower" in n or "audio_tower" in n]
    if non_lm_trainable:
        raise RuntimeError(f"Unexpected non-language_model trainable LoRA params: {non_lm_trainable[:5]}")
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    if trainable_params <= 0:
        raise RuntimeError("No LoRA parameters matched target_regex!")

    _set_use_cache(peft_model, False)
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        peft_model.enable_input_require_grads()
    except Exception:
        emb = peft_model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _mod, _inp, out: out.requires_grad_(True))
    peft_model.train()

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return learning_rate * float(step_idx + 1) / float(max(1, warmup_steps))
        progress = float(step_idx - warmup_steps) / float(max(1, max_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr + (learning_rate - min_lr) * cosine

    def _collate_microbatch(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        raw_max = max(len(x[0]) for x in batch)
        pad_len = ((raw_max + 7) // 8) * 8
        pad_id = int(tokenizer.pad_token_id)
        input_ids_rows = []
        attn_rows = []
        label_rows = []
        for ids, labs in batch:
            pad_n = pad_len - len(ids)
            input_ids_rows.append(ids + [pad_id] * pad_n)
            attn_rows.append([1] * len(ids) + [0] * pad_n)
            label_rows.append(labs + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids_rows, dtype=torch.long, device="cuda"),
            "attention_mask": torch.tensor(attn_rows, dtype=torch.long, device="cuda"),
            "labels": torch.tensor(label_rows, dtype=torch.long, device="cuda"),
        }

    # 5. Run 1-Seed LoRA SFT loop with frugal time ceiling guard.
    t_train0 = time.monotonic()
    loss_history: list[dict[str, float]] = []
    cursor = 0
    steps_completed = 0
    tokens_trained = 0
    time_budget_stop = False
    reserve_for_eval_sec = max(210.0, zero_shot_gen_sec * 1.45 + 45.0)

    for step in range(max_steps):
        elapsed_total = time.monotonic() - t_container_start
        if elapsed_total > (FRUGAL_TIMEOUT_SEC - reserve_for_eval_sec):
            time_budget_stop = True
            print(f"[sft] frugal time guard stopping cleanly at step {step} (elapsed={elapsed_total:.1f}s)", flush=True)
            break

        lr_now = _lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum_steps):
            mb: list[tuple[list[int], list[int]]] = []
            for _ in range(micro_batch_size):
                if cursor >= len(sft_items):
                    rng.shuffle(sft_items)
                    cursor = 0
                mb.append(sft_items[cursor])
                cursor += 1
            batch_t = _collate_microbatch(mb)
            tokens_trained += int((batch_t["labels"] != -100).sum().item())
            out = peft_model(**batch_t)
            loss = out.loss / float(grad_accum_steps)
            loss.backward()
            step_loss += float(loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(peft_model.parameters(), max_grad_norm).item())
        optimizer.step()
        steps_completed += 1

        if step == 0 or (step + 1) % 25 == 0 or step == max_steps - 1:
            print(
                f"[sft] step {step + 1}/{max_steps} loss={step_loss:.4f} lr={lr_now:.2e} grad_norm={grad_norm:.3f}",
                flush=True,
            )
        loss_history.append({"step": step + 1, "loss": round(step_loss, 5), "lr": round(lr_now, 8)})

    train_wall_sec = round(time.monotonic() - t_train0, 2)

    # Save trained LoRA adapter cleanly onto persistent Modal Volume.
    ckpt_dir = Path(MODAL_CACHE_MOUNT) / "checkpoints" / f"gemma4-e4b-day1-s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    cache_vol.commit()

    # Merge LoRA adapter into base weights for identical, full-speed KV-cached Post-SFT inference.
    peft_model.gradient_checkpointing_disable()
    merged_model = peft_model.merge_and_unload()
    del peft_model, optimizer
    torch.cuda.empty_cache()

    # 6. Post-SFT Eval Generation (exact same 120 tasks, seeds, batching, decoding params).
    post_sft_completions, post_sft_gen_sec = _generate_all_eval(merged_model, "post_sft")

    peak_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    gpu_wall_sec = round(time.monotonic() - t_container_start, 2)
    est_cost_usd = round((gpu_wall_sec / 3600.0) * H100_HOURLY_USD, 4)

    losses_only = [x["loss"] for x in loss_history]
    result = {
        "schema": "wc_spec.modal_day1_gpu_payload.v1",
        "modal_run": {
            "track": cfg["track"],
            "model_id": model_id,
            "gpu": "H100",
            "gpu_name": gpu_name,
            "gpu_hourly_rate_usd": H100_HOURLY_USD,
            "image_uri": HALO_IMAGE_URI,
            "modal_volume": MODAL_VOLUME_NAME,
            "volume_mount": MODAL_CACHE_MOUNT,
            "timeout_sec": FRUGAL_TIMEOUT_SEC,
            "seed": seed,
            "runtime_versions": {
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "peft": str(peft.__version__),
            },
            "load_sec": load_sec,
            "zero_shot_gen_sec": zero_shot_gen_sec,
            "post_sft_gen_sec": post_sft_gen_sec,
            "gpu_wall_sec": gpu_wall_sec,
            "estimated_gpu_cost_usd": est_cost_usd,
            "peak_vram_allocated_gb": peak_alloc_gb,
            "peak_vram_reserved_gb": peak_res_gb,
            "checkpoint_volume_path": str(ckpt_dir),
            "decoding": {
                "max_new_tokens": max_new_tokens,
                "greedy_pass1": True,
                "extra_samples": num_extra_samples,
                "temperature": sample_temp,
                "top_p": sample_top_p,
                "top_k": sample_top_k,
                "enable_thinking": False,
            },
            "training": {
                "lora_mode": "uniform",
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
                "lora_target_regex": target_regex,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
                "non_lm_trainable_params": 0,
                "corpus_total_pairs": int(cfg["corpus_total_pairs"]),
                "train_examples": len(sft_items),
                "skipped_too_long": skipped_too_long,
                "prefix_mismatch_skipped": prefix_mismatch_skipped,
                "max_seq_len": max_seq_len,
                "micro_batch_size": micro_batch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": micro_batch_size * grad_accum_steps,
                "optimizer_steps": steps_completed,
                "target_steps": max_steps,
                "time_budget_stop": time_budget_stop,
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "assistant_tokens_trained": tokens_trained,
                "train_wall_sec": train_wall_sec,
                "tokenize_sec": tok_sec,
                "initial_loss": losses_only[0] if losses_only else 0.0,
                "final_loss": losses_only[-1] if losses_only else 0.0,
                "min_loss": min(losses_only) if losses_only else 0.0,
                "loss_checkpoints": [
                    loss_history[i]
                    for i in range(len(loss_history))
                    if i == 0 or (i + 1) % 25 == 0 or i == len(loss_history) - 1
                ],
                "bos_guard_sequences_checked": bos_checked,
                "bos_guard_violations": len(bos_violations),
            },
        },
        "zero_shot_completions": zero_shot_completions,
        "post_sft_completions": post_sft_completions,
    }
    return json.dumps(result)


@app.local_entrypoint()
def main(
    sft_jsonl: str,
    eval_prompts: str,
    out_raw_json: str,
    model_id: str = "google/gemma-4-E4B-it",
    seed: int = 42,
    max_steps: int = 175,
    learning_rate: float = 1e-4,
    lora_r: int = 16,
    max_new_tokens: int = 320,
    num_extra_samples: int = 3,
    corpus_total_pairs: int = 4266,
) -> None:
    sft_bytes = Path(sft_jsonl).read_bytes()
    sft_gz_b64 = base64.b64encode(gzip.compress(sft_bytes, compresslevel=6)).decode("ascii")
    eval_text = Path(eval_prompts).read_text(encoding="utf-8")

    cfg = {
        "track": "ft-gemma",
        "model_id": model_id,
        "seed": seed,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lora_dropout": 0.05,
        "max_steps": max_steps,
        "micro_batch_size": 4,
        "grad_accum_steps": 4,
        "learning_rate": learning_rate,
        "min_lr": learning_rate * 0.1,
        "warmup_steps": max(5, min(15, max_steps // 10)),
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "max_seq_len": 1024,
        "max_new_tokens": max_new_tokens,
        "num_extra_samples": num_extra_samples,
        "sample_temp": 0.6,
        "sample_top_p": 0.95,
        "sample_top_k": 64,
        "greedy_batch_size": 30,
        "sample_batch_size": 20,
        "corpus_total_pairs": corpus_total_pairs,
    }
    raw_json = run_day1_gpu_smoke.remote(sft_gz_b64, eval_text, json.dumps(cfg))
    out_path = Path(out_raw_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw_json + "\n", encoding="utf-8")
    parsed = json.loads(raw_json)
    mr = parsed["modal_run"]
    tr = mr["training"]
    print(
        json.dumps(
            {
                "status": "GPU_SMOKE_COMPLETE",
                "model_id": mr["model_id"],
                "gpu": mr["gpu_name"],
                "gpu_wall_sec": mr["gpu_wall_sec"],
                "estimated_gpu_cost_usd": mr["estimated_gpu_cost_usd"],
                "peak_vram_allocated_gb": mr["peak_vram_allocated_gb"],
                "steps_completed": tr["optimizer_steps"],
                "loss_initial_to_final": [tr["initial_loss"], tr["final_loss"]],
                "bos_guard_checked_violations": [tr["bos_guard_sequences_checked"], tr["bos_guard_violations"]],
                "out_raw_json": str(out_path),
            },
            indent=2,
        )
    )
