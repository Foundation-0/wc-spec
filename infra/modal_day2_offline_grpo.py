"""Frugal Day-2 Live Modal H100 `R_lex` + Server-Free `OfflineGRPO` + `P4` LoRA + `Riccati K=2` REPL Runner.

Executes end-to-end inside a SINGLE remote Modal `1x H100` container (`timeout=1800`,
persistent `wc-spec-hf-uv-cache` Volume mounted at `/wc_cache`, pinned official HALO
image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + live Lean 4.36.0 binary, ZERO
local GPU usage):
  1. Reuses warm `google/gemma-4-E4B-it` + Day-1 SFT LoRA adapter (`/wc_cache/checkpoints/gemma4-e4b-day1-s42`)
     with Gemma-4 per-subconfig SDPA (`text=sdpa, vision=sdpa, audio=eager`) and `BOS=2` contract guard.
  2. Benchmarks live H100 `P3` `PrefixHoistCache` (`L0..9` frozen) activation/gradient parity & speedup.
  3. Samples `G=8` Turn-1 rollouts + `G_rep=4` Turn-2 diagnostic-repair rollouts on a stratified `0`-leak
     `ground0` train batch, scores EVERY rollout live with Lean 4.36.0 `RLexOracle` (`R1-R5` + `#print axioms`),
     and saves the server-free `OfflineGRPO` group-advantage pack onto `/wc_cache`.
  4. Runs Stage-2 server-free `OfflineGRPO` (`ReferenceMode.ADAPTERS_OFF` + `ProtectedTokenEntropy`) with
     `P4` Gauge-Whitened Tangent-Nullspace LoRA (`L0..9` frozen, `L15+` Henrici excluding `k/v`, ZCA `W_white`
     complement init, `B_0=0`, POST-NS Double-GS QR in FP64/FP32, and `Weft` RMSNorm radial clamp).
  5. Evaluates the post-`OfflineGRPO` checkpoint on the exact `120`-task held-out Pure-Init Lean 4.36.0
     benchmark (`seeds [42, 1337, 2026]`, `T1-T4`): single-turn `pass@1`/`pass@4` AND live multi-turn
     `K=2` Lean 4.36.0 REPL with real compiler diagnostics + `Riccati < phi^-1` adaptive halting.
"""

from __future__ import annotations

import base64
import copy
import gc
import gzip
import inspect
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_VOLUME_NAME = "wc-spec-hf-uv-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LEAN_RELEASE_URL = (
    "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
)
FRUGAL_TIMEOUT_SEC = 1800
H100_HOURLY_USD = 3.95
DAY1_CKPT_SUBDIR = "checkpoints/gemma4-e4b-day1-s42"
DAY2_CKPT_SUBDIR = "checkpoints/gemma4-e4b-day2-offline-grpo-p4-s42"
DAY2_PACK_SUBDIR = "packs/day2_ground0_offline_grpo_s42.jsonl"

NEUTRAL_KEEP_PROMPTS: tuple[str, ...] = (
    "Summarize the water cycle in two concise sentences.",
    "Write a Python function that returns the median of a non-empty list of floats.",
    "Explain the difference between TCP and UDP in computer networking.",
    "What is the derivative of f(x) = 3x^4 - 2x^2 + 7 with respect to x?",
    "List three primary causes of soil erosion in agriculture.",
    "Convert the binary number 110101 to decimal and explain each bit's contribution.",
    "Describe how a hash table resolves collisions using separate chaining.",
    "Briefly explain why photosynthesis requires chlorophyll and sunlight.",
    "Give an example of a greedy algorithm and state its time complexity.",
    "What distinguishes an exothermic chemical reaction from an endothermic one?",
    "Explain how binary search achieves O(log n) worst-case lookup time.",
    "Summarize the role of mitochondria in eukaryotic cells.",
)

app = modal.App("wc-spec-day2-offline-grpo")
cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(HALO_IMAGE_URI)
    .entrypoint([])
    .run_commands(
        "apt-get update -qq && apt-get install -y -qq zstd curl ca-certificates && "
        "mkdir -p /opt/lean4 && "
        f"curl -fsSL {LEAN_RELEASE_URL} | tar --zstd -xf - --strip-components=1 -C /opt/lean4 && "
        "ln -sf /opt/lean4/bin/lean /usr/local/bin/lean && "
        "lean --version && "
        "rm -rf /var/lib/apt/lists/*"
    )
    .env({"PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(
        str(REPO_ROOT / "src" / "wc_spec"),
        remote_path="/opt/wc_spec_pkg/wc_spec",
        ignore=["__pycache__", "*.pyc"],
    )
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
    cpu=8.0,
    timeout=FRUGAL_TIMEOUT_SEC,
    volumes={MODAL_CACHE_MOUNT: cache_vol},
)
def run_day2_gpu_pipeline(
    train_tasks_gz_b64: str,
    eval_bundle_gz_b64: str,
    config_json: str,
) -> str:
    if "/opt/wc_spec_pkg" not in sys.path:
        sys.path.insert(0, "/opt/wc_spec_pkg")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    import peft
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoTokenizer, DynamicCache, Gemma4ForConditionalGeneration

    from wc_spec.harnesses.protocol import LeanTask, ProverAttempt
    from wc_spec.eval.lean_oracle import Lean4Oracle, detect_lean_version
    from wc_spec.eval.model_eval import SYSTEM_PROMPT, extract_lean_proof, format_lean_user_prompt
    from wc_spec.gauge_whitened_lora import (
        compute_zca_whitener,
        double_gs_qr,
        henrici_target_modules,
        init_gauge_whitened_lora,
        newton_schulz_quintic_bf16,
        project_post_ns_double_gs,
        weft_rmsnorm_radial_clamp,
    )
    from wc_spec.offline_grpo import (
        OfflineRollout,
        build_offline_grpo_groups,
        build_repair_prompt,
        load_offline_pack,
        rollout_from_r_lex,
        sanitize_lean_diagnostic,
        save_offline_pack,
    )
    from wc_spec.prefix_hoist_cache import (
        HoistedPrefixEntry,
        PrefixHoistCache,
        build_grpo_tree_spec,
    )
    from wc_spec.r_lex_oracle import (
        PROTECTED_LEAN_TOKENS,
        R_LEX_VERIFIED,
        protected_token_entropy_mask,
        protected_token_entropy_penalty,
        score_verdict_r_lex,
    )
    from wc_spec.riccati_halt import PHI_INV, RiccatiHaltController

    t_container_start = time.monotonic()
    cfg: dict[str, Any] = json.loads(config_json)
    train_bundle: dict[str, Any] = json.loads(
        gzip.decompress(base64.b64decode(train_tasks_gz_b64)).decode("utf-8")
    )
    eval_bundle: dict[str, Any] = json.loads(
        gzip.decompress(base64.b64decode(eval_bundle_gz_b64)).decode("utf-8")
    )
    train_tasks_raw: list[dict[str, Any]] = train_bundle["tasks"]
    eval_tasks_raw: list[dict[str, Any]] = eval_bundle["tasks"]

    for sub in ("hf", "hf/hub", "uv", "triton", "checkpoints", "packs"):
        (Path(MODAL_CACHE_MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    hf_hub_cache = f"{MODAL_CACHE_MOUNT}/hf/hub"
    os.environ["HF_HOME"] = f"{MODAL_CACHE_MOUNT}/hf"
    os.environ["HF_HUB_CACHE"] = hf_hub_cache
    os.environ["UV_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/uv"
    os.environ["TRITON_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/triton"

    seed = int(cfg["seed"])
    model_id = str(cfg["model_id"])
    frozen_layers = int(cfg["frozen_prefix_layers"])
    lora_r = int(cfg["lora_r"])
    lora_alpha = int(cfg["lora_alpha"])
    weft_eta_max = float(cfg["weft_eta_max"])
    rollout_g = int(cfg["rollout_group_size"])
    repair_train_max = int(cfg["repair_train_max_tasks"])
    repair_g = int(cfg["repair_group_size"])
    grpo_epochs = int(cfg["grpo_epochs"])
    grpo_lr = float(cfg["grpo_lr"])
    grpo_beta_kl = float(cfg["grpo_beta_kl"])
    grpo_clip_eps = float(cfg["grpo_clip_eps"])
    grpo_eff_batch = int(cfg["grpo_eff_batch"])
    max_seq_len = int(cfg["max_seq_len"])
    rollout_max_new = int(cfg["rollout_max_new_tokens"])
    eval_max_new = int(cfg["eval_max_new_tokens"])
    repl_max_new = int(cfg["repl_max_new_tokens"])
    lean_workers = int(cfg["lean_workers"])

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    import subprocess
    import threading
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    cuda_version = str(torch.version.cuda or "")
    driver_version = "unknown"
    try:
        drv = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if drv.returncode == 0 and drv.stdout.strip():
            driver_version = drv.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass

    power_samples_w: list[float] = []
    power_stop = threading.Event()
    power_lock = threading.Lock()

    def _poll_gpu_power() -> None:
        while not power_stop.is_set():
            try:
                out_p = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3, check=False,
                )
                if out_p.returncode == 0 and out_p.stdout.strip():
                    val = float(out_p.stdout.strip().splitlines()[0].strip())
                    if math.isfinite(val) and val > 0.0:
                        with power_lock:
                            power_samples_w.append(val)
            except Exception:
                pass
            power_stop.wait(2.0)

    power_thread = threading.Thread(target=_poll_gpu_power, daemon=True)
    power_thread.start()
    torch.cuda.reset_peak_memory_stats()

    lean_oracle = Lean4Oracle(default_timeout_sec=12.0)
    lean_version = detect_lean_version(lean_oracle.lean_bin)
    print(f"[init] GPU={gpu_name} ({gpu_total_vram_gb}GB, drv={driver_version}, cuda={cuda_version}) | Lean={lean_version}", flush=True)

    # ------------------------------------------------------------------
    # 1. Load cached Gemma-4-E4B-it + reuse Day-1 SFT LoRA adapter.
    # ------------------------------------------------------------------
    t_load0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=hf_hub_cache)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<pad>"
    eos_ids = [1, 106]
    attn_impl = {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}

    try:
        base_model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id,
            cache_dir=hf_hub_cache,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda",
            local_files_only=True,
        )
    except Exception:
        base_model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id,
            cache_dir=hf_hub_cache,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="cuda",
        )
        cache_vol.commit()

    day1_ckpt_path = Path(MODAL_CACHE_MOUNT) / DAY1_CKPT_SUBDIR
    day1_adapter_reused = False
    if (day1_ckpt_path / "adapter_model.safetensors").is_file():
        print(f"[stage1] Reusing persisted Day-1 SFT LoRA adapter: {day1_ckpt_path}", flush=True)
        day1_peft = PeftModel.from_pretrained(base_model, str(day1_ckpt_path))
        base_model = day1_peft.merge_and_unload()
        del day1_peft
        gc.collect()
        torch.cuda.empty_cache()
        day1_adapter_reused = True
    else:
        raise RuntimeError(f"Expected warm Day-1 SFT checkpoint missing at {day1_ckpt_path}")

    load_sec = round(time.monotonic() - t_load0, 2)

    def _set_use_cache(m: Any, flag: bool) -> None:
        if hasattr(m, "config"):
            m.config.use_cache = flag
            if hasattr(m.config, "text_config"):
                m.config.text_config.use_cache = flag

    def _find_language_model(m: Any) -> nn.Module:
        if hasattr(m, "model") and hasattr(m.model, "language_model"):
            return m.model.language_model
        if hasattr(m, "language_model"):
            return m.language_model
        for _name, mod in m.named_modules():
            if hasattr(mod, "layers") and hasattr(mod, "embed_tokens") and isinstance(mod.layers, nn.ModuleList):
                return mod
        raise RuntimeError("Could not locate Gemma-4 language_model submodule")

    lm_mod = _find_language_model(base_model)
    num_layers = len(lm_mod.layers)
    print(f"[stage1] Loaded + merged Day-1 SFT in {load_sec}s | num_layers={num_layers}", flush=True)

    bos_checked = 0
    bos_violations: list[str] = []

    def _render_and_bos_check(messages: list[dict[str, str]], tag: str) -> tuple[str, list[int]]:
        nonlocal bos_checked
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        err = _check_gemma4_bos_strict(ids)
        bos_checked += 1
        if err is not None:
            bos_violations.append(f"{tag}: {err}")
        return rendered, ids

    # ------------------------------------------------------------------
    # 2. Live H100 P3 PrefixHoistCache parity & speedup benchmark (L0..9).
    # ------------------------------------------------------------------
    t_p3_0 = time.monotonic()
    p3_opt_rejected = False
    try:
        PrefixHoistCache(track_mode="opt", frozen_layers=frozen_layers)
    except ValueError:
        p3_opt_rejected = True
    if not p3_opt_rejected:
        raise RuntimeError("P3 PrefixHoistCache failed to reject track_mode='opt'")

    hoist_cache = PrefixHoistCache(track_mode="ft", frozen_layers=frozen_layers, max_entries=64)
    p3_prompts_ids: list[torch.Tensor] = []
    for rec in train_tasks_raw[:4]:
        _txt, pids = _render_and_bos_check(rec["messages"], f"p3_{rec['task_id']}")
        p3_prompts_ids.append(torch.tensor([pids[:384]], dtype=torch.long, device="cuda"))

    # Synthetic 64-token completion IDs (real Lean token IDs from reference proofs, G=8).
    p3_comp_groups: list[list[torch.Tensor]] = []
    for rec in train_tasks_raw[:4]:
        ref_ids = tokenizer(rec["reference_proof"], add_special_tokens=False)["input_ids"]
        if len(ref_ids) < 32:
            ref_ids = (ref_ids * ((64 // max(1, len(ref_ids))) + 1))[:64]
        grp = []
        for g in range(rollout_g):
            rot = ref_ids[(g * 3) % len(ref_ids) :] + ref_ids[: (g * 3) % len(ref_ids)]
            chunk = rot[:64]
            grp.append(torch.tensor([chunk], dtype=torch.long, device="cuda"))
        p3_comp_groups.append(grp)

    def _extract_kv_tuple(pkv: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        if hasattr(pkv, "layers"):
            pairs = []
            for lyr in pkv.layers:
                k = getattr(lyr, "keys", None)
                v = getattr(lyr, "values", None)
                if k is not None and v is not None and k.numel() > 0 and v.numel() > 0:
                    pairs.append((k.detach(), v.detach()))
            return tuple(pairs)
        if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
            return tuple(
                (k.detach(), v.detach())
                for k, v in zip(pkv.key_cache, pkv.value_cache)
                if k is not None and v is not None and k.numel() > 0 and v.numel() > 0
            )
        raise RuntimeError(f"Unsupported cache object for P3 KV extraction: {type(pkv)}")

    def _build_dynamic_cache_from_tuple(
        kv_tuple: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        lm_config: Any,
    ) -> Any:
        sig = inspect.signature(DynamicCache.__init__)
        if "config" in sig.parameters:
            dc = DynamicCache(config=lm_config)
        else:
            dc = DynamicCache()
        for li, (k, v) in enumerate(kv_tuple):
            dc.update(k.clone(), v.clone(), li)
        return dc

    orig_layers = lm_mod.layers
    orig_norm = lm_mod.norm
    p3_metrics: dict[str, Any] = {}
    p3_live_pkv: dict[str, Any] = {}
    base_model.eval()
    _set_use_cache(base_model, True)
    try:
        lm_mod.layers = nn.ModuleList(list(orig_layers[:frozen_layers]))
        lm_mod.norm = nn.Identity()

        def _p3_prefix_fn(p_ids: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
            am = torch.ones_like(p_ids)
            out = lm_mod(input_ids=p_ids, attention_mask=am, use_cache=True)
            key = hoist_cache.prompt_key(p_ids)
            p3_live_pkv[key] = copy.deepcopy(out.past_key_values)
            return out.last_hidden_state.detach(), _extract_kv_tuple(out.past_key_values)

        def _p3_suffix_fn(entry: HoistedPrefixEntry, comp_ids: torch.Tensor) -> torch.Tensor:
            if entry.key in p3_live_pkv:
                dc = copy.deepcopy(p3_live_pkv[entry.key])
            else:
                dc = _build_dynamic_cache_from_tuple(entry.layer_kv_cache, lm_mod.config)
            c_len = comp_ids.shape[1]
            cpos = torch.arange(entry.prompt_len, entry.prompt_len + c_len, device=comp_ids.device, dtype=torch.long)
            am = torch.ones((comp_ids.shape[0], entry.prompt_len + c_len), dtype=torch.long, device=comp_ids.device)
            out = lm_mod(
                input_ids=comp_ids,
                attention_mask=am,
                past_key_values=dc,
                position_ids=cpos.unsqueeze(0),
                cache_position=cpos,
                use_cache=True,
            )
            return out.last_hidden_state

        # Parity check on prompt 0 across G=8 completions + L10 upper-layer gradient parity.
        p0, c0s = p3_prompts_ids[0], p3_comp_groups[0]
        hoisted_0, tree_spec_0 = hoist_cache.hoist_grpo_group(p0, c0s, _p3_prefix_fn, _p3_suffix_fn)
        hoisted_0_hit, _ = hoist_cache.hoist_grpo_group(p0, c0s, _p3_prefix_fn, _p3_suffix_fn)
        uncached_0 = []
        with torch.no_grad():
            for c_ids in c0s:
                full_ids = torch.cat([p0, c_ids], dim=1)
                uncached_0.append(lm_mod(input_ids=full_ids, use_cache=False).last_hidden_state)

        p_len0 = p0.shape[1]
        prefix_exact_diff = max(
            float((h_c[:, :p_len0].float() - h_u[:, :p_len0].float()).abs().max().item())
            for h_c, h_u in zip(hoisted_0, uncached_0)
        )
        prefix_hit_diff = max(
            float((h_c.float() - h_c2.float()).abs().max().item())
            for h_c, h_c2 in zip(hoisted_0, hoisted_0_hit)
        )
        suffix_bf16_diff = max(
            float((h_c[:, p_len0:].float() - h_u[:, p_len0:].float()).abs().max().item())
            for h_c, h_u in zip(hoisted_0, uncached_0)
        )
        suffix_rel_err = max(
            float(
                (h_c[:, p_len0:].float() - h_u[:, p_len0:].float()).norm().item()
                / max(1e-9, h_u[:, p_len0:].float().norm().item())
            )
            for h_c, h_u in zip(hoisted_0, uncached_0)
        )

        # Upper-layer gradient parity test on a fresh FP32 linear probe matching L10 d_model.
        d_model_p3 = int(hoisted_0[0].shape[-1])
        w_probe_1 = nn.Parameter(torch.randn((d_model_p3, 64), device="cuda", dtype=torch.float32) * 0.02)
        w_probe_2 = nn.Parameter(w_probe_1.detach().clone())
        loss_h = sum((h.float() @ w_probe_1).pow(2).mean() for h in hoisted_0)
        loss_u = sum((h.float() @ w_probe_2).pow(2).mean() for h in uncached_0)
        loss_h.backward()
        loss_u.backward()
        grad_rel_diff = float(
            (w_probe_1.grad - w_probe_2.grad).norm().item() / max(1e-12, w_probe_2.grad.norm().item())
        )
        del w_probe_1, w_probe_2, hoisted_0, hoisted_0_hit, uncached_0

        # Live H100 batched wall-clock speedup over 4 prompts x G=8 rollouts (warmup + 4 timed passes).
        def _expand_cache_batch(pkv_one: Any, g_size: int) -> Any:
            dc_b = copy.deepcopy(pkv_one)
            if hasattr(dc_b, "batch_repeat_interleave"):
                dc_b.batch_repeat_interleave(g_size)
                return dc_b
            if hasattr(dc_b, "layers"):
                for lyr in dc_b.layers:
                    if getattr(lyr, "keys", None) is not None and lyr.keys.numel() > 0:
                        lyr.keys = lyr.keys.expand(g_size, -1, -1, -1).contiguous()
                    if getattr(lyr, "values", None) is not None and lyr.values.numel() > 0:
                        lyr.values = lyr.values.expand(g_size, -1, -1, -1).contiguous()
            return dc_b

        batched_full_inputs = [
            torch.cat([p_ids.expand(rollout_g, -1), torch.cat(c_grp, dim=0)], dim=1)
            for p_ids, c_grp in zip(p3_prompts_ids, p3_comp_groups)
        ]
        batched_comp_inputs = [torch.cat(c_grp, dim=0) for c_grp in p3_comp_groups]

        torch.cuda.synchronize()
        with torch.no_grad():
            _ = lm_mod(input_ids=batched_full_inputs[0], use_cache=False)
            p_out0 = lm_mod(input_ids=p3_prompts_ids[0], attention_mask=torch.ones_like(p3_prompts_ids[0]), use_cache=True)
            dc_w = _expand_cache_batch(p_out0.past_key_values, rollout_g)
            plen_w = p3_prompts_ids[0].shape[1]
            clen_w = batched_comp_inputs[0].shape[1]
            cpos_w = torch.arange(plen_w, plen_w + clen_w, device="cuda", dtype=torch.long)
            _ = lm_mod(
                input_ids=batched_comp_inputs[0],
                attention_mask=torch.ones((rollout_g, plen_w + clen_w), dtype=torch.long, device="cuda"),
                past_key_values=dc_w,
                position_ids=cpos_w.unsqueeze(0).expand(rollout_g, -1),
                cache_position=cpos_w,
                use_cache=True,
            )
        torch.cuda.synchronize()

        t_unc0 = time.perf_counter()
        with torch.no_grad():
            for _rep in range(4):
                for full_b in batched_full_inputs:
                    _ = lm_mod(input_ids=full_b, attention_mask=torch.ones_like(full_b), use_cache=False)
        torch.cuda.synchronize()
        uncached_ms = (time.perf_counter() - t_unc0) * 1000.0

        fresh_cache = PrefixHoistCache(track_mode="ft", frozen_layers=frozen_layers, max_entries=64)
        cached_batched_pkv: dict[str, Any] = {}
        t_hst0 = time.perf_counter()
        with torch.no_grad():
            for _rep in range(4):
                for p_ids, comp_b in zip(p3_prompts_ids, batched_comp_inputs):
                    def _pref_once(x_p: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
                        po = lm_mod(input_ids=x_p, attention_mask=torch.ones_like(x_p), use_cache=True)
                        cached_batched_pkv[fresh_cache.prompt_key(x_p)] = po.past_key_values
                        return po.last_hidden_state.detach(), _extract_kv_tuple(po.past_key_values)

                    ent = fresh_cache.get_or_compute(p_ids, _pref_once)
                    dc_b = _expand_cache_batch(cached_batched_pkv[ent.key], rollout_g)
                    clen = comp_b.shape[1]
                    cpos = torch.arange(ent.prompt_len, ent.prompt_len + clen, device="cuda", dtype=torch.long)
                    _ = lm_mod(
                        input_ids=comp_b,
                        attention_mask=torch.ones((rollout_g, ent.prompt_len + clen), dtype=torch.long, device="cuda"),
                        past_key_values=dc_b,
                        position_ids=cpos.unsqueeze(0).expand(rollout_g, -1),
                        cache_position=cpos,
                        use_cache=True,
                    )
        torch.cuda.synchronize()
        hoisted_ms = (time.perf_counter() - t_hst0) * 1000.0
        cached_batched_pkv.clear()

        p3_metrics = {
            "opt_track_rejected": p3_opt_rejected,
            "frozen_layers": frozen_layers,
            "rollout_group_size": rollout_g,
            "prompt_prefix_max_diff": round(prefix_exact_diff, 9),
            "cache_hit_repeat_max_diff": round(prefix_hit_diff, 9),
            "suffix_bf16_max_diff": round(suffix_bf16_diff, 6),
            "suffix_rel_l2_diff": round(suffix_rel_err, 6),
            "upper_grad_rel_diff": round(grad_rel_diff, 6),
            "uncached_ms": round(uncached_ms, 2),
            "hoisted_ms": round(hoisted_ms, 2),
            "speedup_x": round(uncached_ms / max(1e-6, hoisted_ms), 3),
            "tree_prompt_len": tree_spec_0.prompt_len,
            "tree_total_tokens": tree_spec_0.total_tree_tokens,
            "tree_naive_tokens": tree_spec_0.naive_tokens,
            "tree_token_reduction_ratio": tree_spec_0.token_reduction_ratio,
            "cache_stats": fresh_cache.stats(),
            "bench_wall_sec": round(time.monotonic() - t_p3_0, 2),
        }
        p3_metrics["kv_layers_cached"] = len(hoist_cache._cache[hoist_cache.prompt_key(p0)].layer_kv_cache)
    finally:
        p3_live_pkv.clear()
        lm_mod.layers = orig_layers
        lm_mod.norm = orig_norm
        torch.cuda.empty_cache()

    print(
        f"[P3] speedup={p3_metrics['speedup_x']:.2f}x | prefix_diff={p3_metrics['prompt_prefix_max_diff']} "
        f"| suffix_rel={p3_metrics['suffix_rel_l2_diff']:.5f} | grad_rel={p3_metrics['upper_grad_rel_diff']:.5f} "
        f"| tree_cut={p3_metrics['tree_token_reduction_ratio']}x",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Helper: fast batched generation & live Lean 4.36.0 R_lex scoring.
    # ------------------------------------------------------------------
    def _generate_batch_completions(
        active_model: Any,
        prompt_texts: list[str],
        *,
        max_new_tokens: int,
        greedy: bool,
        num_return_sequences: int = 1,
        batch_size: int = 16,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 64,
        gen_seed: int = 42,
    ) -> list[list[str]]:
        active_model.eval()
        _set_use_cache(active_model, True)
        tokenizer.padding_side = "left"
        out_groups: list[list[str]] = []
        if not greedy:
            torch.manual_seed(gen_seed)
            torch.cuda.manual_seed_all(gen_seed)
        with torch.inference_mode():
            for start in range(0, len(prompt_texts), batch_size):
                chunk_texts = prompt_texts[start : start + batch_size]
                enc = tokenizer(
                    chunk_texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to("cuda")
                in_len = enc["input_ids"].shape[1]
                if greedy:
                    gen = active_model.generate(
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
                    decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=False)
                    for txt in decoded:
                        out_groups.append([txt])
                else:
                    gen = active_model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        num_return_sequences=num_return_sequences,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                        use_cache=True,
                    )
                    decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=False)
                    for i in range(len(chunk_texts)):
                        out_groups.append(decoded[i * num_return_sequences : (i + 1) * num_return_sequences])
        return out_groups

    def _score_live_r_lex(
        task_dicts: list[dict[str, Any]],
        completions_per_task: list[list[str]],
    ) -> tuple[list[list[Any]], list[list[str]], float]:
        t0 = time.monotonic()
        flat_tasks: list[LeanTask] = []
        flat_attempts: list[ProverAttempt] = []
        flat_meta: list[tuple[int, int, str]] = []
        for t_idx, (td, comps) in enumerate(zip(task_dicts, completions_per_task)):
            lt = LeanTask(
                task_id=str(td["task_id"]),
                tier=str(td.get("tier", "")),
                theorem_name=str(td["theorem_name"]),
                theorem_signature=str(td["theorem_signature"]),
                prelude_code=str(td.get("prelude_code", "")),
                max_heartbeats=int(td.get("max_heartbeats", 200_000)),
                timeout_sec=12.0,
            )
            for s_idx, raw in enumerate(comps):
                extracted, full_decl = extract_lean_proof(raw, lt.theorem_name)
                tactic_steps = max(1, len([ln for ln in extracted.splitlines() if ln.strip()])) if extracted else 0
                att = ProverAttempt(
                    task_id=lt.task_id,
                    proof_source=extracted,
                    full_declaration=full_decl,
                    tool_calls=1,
                    tactic_steps=tactic_steps,
                )
                flat_tasks.append(lt)
                flat_attempts.append(att)
                flat_meta.append((t_idx, s_idx, extracted))

        verdicts = lean_oracle.verify_batch(list(zip(flat_tasks, flat_attempts)), max_workers=lean_workers)
        scores_per_task: list[list[Any]] = [[] for _ in task_dicts]
        extracted_per_task: list[list[str]] = [[] for _ in task_dicts]
        for (t_idx, _s_idx, extracted), lt, att, v in zip(flat_meta, flat_tasks, flat_attempts, verdicts):
            sc = score_verdict_r_lex(lt, att, v, whitecircle_pass=True)
            scores_per_task[t_idx].append(sc)
            extracted_per_task[t_idx].append(extracted)
        return scores_per_task, extracted_per_task, round(time.monotonic() - t0, 2)

    # ------------------------------------------------------------------
    # 4. Stage-2 Live Rollout Sampling (G=8 Turn-1 + G_rep=4 Turn-2 Repair)
    #    on 0-leak ground0 train batch + Live Lean 4.36.0 R_lex Scoring.
    # ------------------------------------------------------------------
    t_roll0 = time.monotonic()
    train_prompt_texts: list[str] = []
    train_user_prompts: list[str] = []
    for td in train_tasks_raw:
        rendered, _ids = _render_and_bos_check(td["messages"], f"train_t1_{td['task_id']}")
        train_prompt_texts.append(rendered)
        train_user_prompts.append(td["messages"][1]["content"])
    if bos_violations:
        raise RuntimeError(f"BOSGuard failed on train prompts: {bos_violations[:5]}")

    pack_path = Path(MODAL_CACHE_MOUNT) / DAY2_PACK_SUBDIR
    reuse_cached_pack = bool(cfg.get("reuse_cached_pack", True))
    reused_persisted_pack = False
    t1_gen_sec = 0.0
    t1_lean_sec = 0.0
    t2_gen_sec = 0.0
    t2_lean_sec = 0.0
    repair_train_tasks: list[dict[str, Any]] = []

    if reuse_cached_pack and pack_path.is_file():
        import hashlib as _hashlib
        raw_pack_bytes = pack_path.read_bytes()
        pack_sha256 = _hashlib.sha256(raw_pack_bytes).hexdigest()
        loaded_recs = load_offline_pack(pack_path)
        reloaded_rollouts: list[OfflineRollout] = []
        t1_ver_cnt = t1_part_cnt = t1_rej_cnt = 0
        t2_ver_cnt = t2_part_cnt = t2_rej_cnt = 0
        t1_tasks_ver_set: set[str] = set()
        t2_tasks_set: set[str] = set()
        t1_total_cnt = 0
        t2_total_cnt = 0
        for rec in loaded_recs:
            for r in rec["rollouts"]:
                oroll = OfflineRollout(
                    task_id=str(r["task_id"]),
                    prompt=str(r["prompt"]),
                    completion=str(r["completion"]),
                    reward=float(r["reward"]),
                    tier=str(r["tier"]),
                    observed_axioms=tuple(r.get("observed_axioms", ())),
                    turn_index=int(r.get("turn_index", 1)),
                    diagnostic=str(r.get("diagnostic", "")),
                    entropy_penalty=float(r.get("entropy_penalty", 0.0)),
                )
                reloaded_rollouts.append(oroll)
                if oroll.turn_index == 1:
                    t1_total_cnt += 1
                    if oroll.tier == "VERIFIED_PROOF":
                        t1_ver_cnt += 1
                        t1_tasks_ver_set.add(oroll.task_id)
                    elif oroll.tier == "PARTIAL_COMPILE":
                        t1_part_cnt += 1
                    else:
                        t1_rej_cnt += 1
                else:
                    t2_total_cnt += 1
                    t2_tasks_set.add(oroll.task_id)
                    if oroll.tier == "VERIFIED_PROOF":
                        t2_ver_cnt += 1
                    elif oroll.tier == "PARTIAL_COMPILE":
                        t2_part_cnt += 1
                    else:
                        t2_rej_cnt += 1
        grpo_groups, pack_stats = build_offline_grpo_groups(
            reloaded_rollouts,
            min_group_size=2,
            drop_degenerate_groups=True,
            apply_entropy_penalty=False,
        )
        if not pack_stats["verified_dominance_ok"]:
            raise RuntimeError(f"Loaded OfflineGRPO pack violated verified dominance: {pack_stats}")
        t1_flat = [r for r in reloaded_rollouts if r.turn_index == 1]
        t2_flat = [r for r in reloaded_rollouts if r.turn_index == 2]
        t1_tasks_with_ver = len(t1_tasks_ver_set)
        repair_train_tasks = [{"task_id": tid} for tid in sorted(t2_tasks_set)]
        reused_persisted_pack = True
        print(
            f"[offline_grpo_pack] REUSED persisted server-free pack {pack_path} sha={pack_sha256[:16]} "
            f"| kept={pack_stats['groups_kept']} mixed_ver={pack_stats['mixed_verified_groups']} "
            f"t1_kept_rollouts={t1_total_cnt} (ver={t1_ver_cnt}) t2_kept_rollouts={t2_total_cnt} (ver={t2_ver_cnt})",
            flush=True,
        )
    else:
        # Turn-1 G=8 rollouts: 1 greedy + 7 diverse sampled rollouts per task.
        t1_greedy = _generate_batch_completions(
            base_model,
            train_prompt_texts,
            max_new_tokens=rollout_max_new,
            greedy=True,
            batch_size=32,
        )
        t1_sampled = _generate_batch_completions(
            base_model,
            train_prompt_texts,
            max_new_tokens=rollout_max_new,
            greedy=False,
            num_return_sequences=rollout_g - 1,
            batch_size=8,
            temperature=0.85,
            top_p=0.95,
            top_k=64,
            gen_seed=seed + 200,
        )
        t1_completions = [g + s for g, s in zip(t1_greedy, t1_sampled)]
        t1_gen_sec = round(time.monotonic() - t_roll0, 2)

        t1_scores, t1_extracted, t1_lean_sec = _score_live_r_lex(train_tasks_raw, t1_completions)
        t1_flat = [sc for grp in t1_scores for sc in grp]
        t1_ver_cnt = sum(1 for sc in t1_flat if sc.tier == "VERIFIED_PROOF")
        t1_part_cnt = sum(1 for sc in t1_flat if sc.tier == "PARTIAL_COMPILE")
        t1_rej_cnt = sum(1 for sc in t1_flat if sc.tier == "REJECT_ANTICHEAT")
        t1_tasks_with_ver = sum(1 for grp in t1_scores if any(sc.tier == "VERIFIED_PROOF" for sc in grp))
        print(
            f"[rollout_t1] {len(t1_flat)} rollouts ({len(train_tasks_raw)}x{rollout_g}) gen={t1_gen_sec}s "
            f"lean={t1_lean_sec}s | verified={t1_ver_cnt} ({t1_tasks_with_ver}/{len(train_tasks_raw)} tasks) "
            f"partial={t1_part_cnt} reject={t1_rej_cnt}",
            flush=True,
        )

        # Turn-2 Diagnostic Repair Rollouts on failed Turn-1 ground0 attempts (real Lean 4.36.0 diagnostics!).
        t_rep0 = time.monotonic()
        repair_prompt_texts: list[str] = []
        for td, uprompt, sc_grp, ex_grp in zip(train_tasks_raw, train_user_prompts, t1_scores, t1_extracted):
            if len(repair_train_tasks) >= repair_train_max:
                break
            best_fail_idx = None
            best_fail_r = -1.0
            for s_idx, sc in enumerate(sc_grp):
                if sc.tier == "PARTIAL_COMPILE" and sc.reward > best_fail_r:
                    best_fail_r = sc.reward
                    best_fail_idx = s_idx
            if best_fail_idx is None:
                continue
            fail_sc = sc_grp[best_fail_idx]
            fail_ex = ex_grp[best_fail_idx]
            rep_user = build_repair_prompt(uprompt, fail_ex, fail_sc.verdict.error_diagnostic)
            rep_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": rep_user},
            ]
            rep_rendered, _ids = _render_and_bos_check(rep_msgs, f"train_t2_{td['task_id']}")
            td_rep = dict(td)
            td_rep["task_id"] = f"{td['task_id']}__repair"
            repair_train_tasks.append(td_rep)
            repair_prompt_texts.append(rep_rendered)
        if bos_violations:
            raise RuntimeError(f"BOSGuard failed on Turn-2 repair prompts: {bos_violations[:5]}")

        t2_completions: list[list[str]] = []
        t2_scores: list[list[Any]] = []
        t2_extracted: list[list[str]] = []
        if repair_train_tasks:
            t2_g = _generate_batch_completions(
                base_model,
                repair_prompt_texts,
                max_new_tokens=rollout_max_new,
                greedy=True,
                batch_size=32,
            )
            t2_s = _generate_batch_completions(
                base_model,
                repair_prompt_texts,
                max_new_tokens=rollout_max_new,
                greedy=False,
                num_return_sequences=repair_g - 1,
                batch_size=12,
                temperature=0.80,
                top_p=0.95,
                top_k=64,
                gen_seed=seed + 400,
            )
            t2_completions = [g + s for g, s in zip(t2_g, t2_s)]
            t2_gen_sec = round(time.monotonic() - t_rep0, 2)
            t2_scores, t2_extracted, t2_lean_sec = _score_live_r_lex(repair_train_tasks, t2_completions)

        t2_flat = [sc for grp in t2_scores for sc in grp]
        t2_ver_cnt = sum(1 for sc in t2_flat if sc.tier == "VERIFIED_PROOF")
        t2_part_cnt = sum(1 for sc in t2_flat if sc.tier == "PARTIAL_COMPILE")
        t2_rej_cnt = sum(1 for sc in t2_flat if sc.tier == "REJECT_ANTICHEAT")
        print(
            f"[rollout_t2_repair] {len(t2_flat)} rollouts ({len(repair_train_tasks)}x{repair_g}) gen={t2_gen_sec}s "
            f"lean={t2_lean_sec}s | verified={t2_ver_cnt} partial={t2_part_cnt} reject={t2_rej_cnt}",
            flush=True,
        )

        all_offline_rollouts: list[OfflineRollout] = []
        for td, p_txt, sc_grp, ex_grp in zip(train_tasks_raw, train_prompt_texts, t1_scores, t1_extracted):
            for sc, ex in zip(sc_grp, ex_grp):
                if not ex.strip():
                    continue
                all_offline_rollouts.append(rollout_from_r_lex(p_txt, ex, sc, turn_index=1))
        for td, p_txt, sc_grp, ex_grp in zip(repair_train_tasks, repair_prompt_texts, t2_scores, t2_extracted):
            for sc, ex in zip(sc_grp, ex_grp):
                if not ex.strip():
                    continue
                all_offline_rollouts.append(rollout_from_r_lex(p_txt, ex, sc, turn_index=2))

        grpo_groups, pack_stats = build_offline_grpo_groups(
            all_offline_rollouts,
            min_group_size=2,
            drop_degenerate_groups=True,
            apply_entropy_penalty=False,
        )
        if not pack_stats["verified_dominance_ok"]:
            raise RuntimeError(f"OfflineGRPO verified dominance invariant violated: {pack_stats}")
        pack_sha256 = save_offline_pack(grpo_groups, pack_path)
        cache_vol.commit()
        print(
            f"[offline_grpo_pack] kept={pack_stats['groups_kept']} dropped_deg={pack_stats['dropped_degenerate_groups']} "
            f"mixed_ver={pack_stats['mixed_verified_groups']} dom_ok={pack_stats['verified_dominance_ok']} "
            f"sha={pack_sha256[:16]}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. P4 Gauge-Whitened Tangent-Nullspace LoRA Setup + Activation Capture.
    # ------------------------------------------------------------------
    t_p4_init0 = time.monotonic()
    henrici_map = henrici_target_modules("ft-gemma", num_layers)
    adapted_layer_indices = [li for li in range(frozen_layers, num_layers) if henrici_map.get(li)]
    target_module_names: list[str] = []
    target_meta: dict[str, tuple[int, str]] = {}

    for full_name, mod in base_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "vision_tower" in full_name or "audio_tower" in full_name:
            continue
        m_ly = re.search(
            r"language_model\.layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
            full_name,
        )
        if not m_ly:
            continue
        li = int(m_ly.group(1))
        proj = m_ly.group(2)
        if li < frozen_layers:
            continue
        if proj in henrici_map.get(li, ()):
            target_module_names.append(full_name)
            target_meta[full_name] = (li, proj)

    if not target_module_names:
        raise RuntimeError("P4 Henrici target_module_names is empty!")

    # Capture real H100 probe activations (X_keep neutral vs X_task Lean) & h0_anchor per adapted layer.
    keep_texts = [
        _render_and_bos_check([{"role": "user", "content": p}], f"keep_{i}")[0]
        for i, p in enumerate(NEUTRAL_KEEP_PROMPTS)
    ]
    task_probe_texts = train_prompt_texts[: max(32, lora_r * 2)]

    def _collect_layer_probes(texts: list[str]) -> tuple[dict[tuple[int, str], torch.Tensor], dict[tuple[int, str], torch.Tensor]]:
        in_bufs: dict[tuple[int, str], list[torch.Tensor]] = {}
        out_bufs: dict[tuple[int, str], list[torch.Tensor]] = {}
        handles = []

        # Hook one representative input module per distinct input space: q_proj, o_proj, gate_proj, down_proj.
        probe_projs = {"q_proj", "o_proj", "gate_proj", "down_proj"}
        name_to_mod = dict(base_model.named_modules())
        for full_name in target_module_names:
            li, proj = target_meta[full_name]
            if proj not in probe_projs:
                continue
            mod = name_to_mod[full_name]
            key = (li, proj)

            def _make_hook(k: tuple[int, str], record_out: bool):
                def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
                    x_in = inp[0].detach().float().mean(dim=1).cpu()
                    in_bufs.setdefault(k, []).append(x_in)
                    if record_out:
                        y_out = (out[0] if isinstance(out, tuple) else out).detach().float().mean(dim=1).cpu()
                        out_bufs.setdefault(k, []).append(y_out)
                return _hook

            handles.append(mod.register_forward_hook(_make_hook(key, proj in {"o_proj", "down_proj"})))

        base_model.eval()
        _set_use_cache(base_model, False)
        tokenizer.padding_side = "left"
        with torch.inference_mode():
            for start in range(0, len(texts), 4):
                enc = tokenizer(
                    texts[start : start + 4],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=384,
                    add_special_tokens=False,
                ).to("cuda")
                _ = base_model(**enc, use_cache=False)
        for h in handles:
            h.remove()
        in_cat = {k: torch.cat(v, dim=0) for k, v in in_bufs.items()}
        out_cat = {k: torch.cat(v, dim=0).mean(dim=0) for k, v in out_bufs.items()}
        return in_cat, out_cat

    keep_in, keep_out_anchor = _collect_layer_probes(keep_texts)
    task_in, _task_out = _collect_layer_probes(task_probe_texts)
    torch.cuda.empty_cache()

    # Attach PEFT LoRA with exact L0..9 frozen + L15+ Henrici regex (proven peft 0.22.0 string-regex path).
    pre_layers = "|".join(str(li) for li in range(frozen_layers, min(15, num_layers)))
    post_layers = "|".join(str(li) for li in range(max(15, frozen_layers), num_layers))
    regex_parts: list[str] = []
    if pre_layers:
        regex_parts.append(
            rf".*language_model\.layers\.(?:{pre_layers})\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
        )
    if post_layers:
        regex_parts.append(
            rf".*language_model\.layers\.(?:{post_layers})\.(?:self_attn\.(?:q_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
        )
    target_regex = "|".join(regex_parts)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=target_regex,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    # Keep LoRA adapter matrices in FP32 so POST-NS Double-GS QR nullspace leak stays < 1e-6
    # (preventing BF16 truncation drift ~6e-5 and BF16 AdamW gradient overflow).
    for _m_name, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
            mod.lora_A["default"].to(dtype=torch.float32)
            mod.lora_B["default"].to(dtype=torch.float32)

    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    bad_non_lm = [n for n in trainable_names if "vision_tower" in n or "audio_tower" in n]
    bad_frozen = [
        n
        for n in trainable_names
        if any(f".layers.{li}." in n for li in range(frozen_layers))
    ]
    bad_henrici = [
        n
        for n in trainable_names
        if any(f".layers.{li}.self_attn.{kv}" in n for li in range(15, num_layers) for kv in ("k_proj", "v_proj"))
    ]
    if bad_non_lm or bad_frozen or bad_henrici:
        raise RuntimeError(
            f"P4 layer mask violation: non_lm={len(bad_non_lm)} frozen={len(bad_frozen)} henrici={len(bad_henrici)}"
        )

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    # Initialize EVERY LoRA module with P4 Gauge-Whitened Complement Init (W_white + Double-GS QR, B_0=0).
    p4_layer_state: dict[str, dict[str, Any]] = {}
    layer_space_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
    max_qr_orth_err = 0.0
    max_init_nullspace_leak = 0.0
    max_step0_b_abs = 0.0
    zca_spaces_computed = 0
    weft_writers_count = 0
    lora_scale = float(lora_alpha) / float(lora_r)

    def _space_key(proj: str) -> str:
        if proj in {"q_proj", "k_proj", "v_proj"}:
            return "q_proj"
        if proj in {"gate_proj", "up_proj"}:
            return "gate_proj"
        return proj

    for full_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A):
            continue
        m_ly = re.search(
            r"language_model\.layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
            full_name,
        )
        if not m_ly:
            continue
        li = int(m_ly.group(1))
        proj = m_ly.group(2)
        skey = (li, _space_key(proj))
        xk = keep_in[skey].to(device="cuda", dtype=torch.float32)
        xt = task_in[skey].to(device="cuda", dtype=torch.float32)
        lora_a_param = mod.lora_A["default"].weight
        lora_b_param = mod.lora_B["default"].weight
        d_out, r_dim = int(lora_b_param.shape[0]), int(lora_b_param.shape[1])
        d_in = int(lora_a_param.shape[1])

        if skey not in layer_space_cache:
            if d_in <= 4096:
                a0_base, _b0_dummy, q_keep, _w_white = init_gauge_whitened_lora(
                    xk, xt, rank=r_dim, out_dim=d_out, eps=1e-4
                )
                zca_spaces_computed += 1
            else:
                # High-dim MLP down_proj: thin Double-GS QR + low-rank orthogonalized SVD (exact nullspace, O(d*k^2)).
                q_keep = double_gs_qr(xk.T)
                xt_orth = xt - (xt @ q_keep) @ q_keep.T
                _u, _s, vh = torch.linalg.svd(xt_orth, full_matrices=False)
                a0_base = project_post_ns_double_gs(vh[:r_dim, :].contiguous(), q_keep)
            orth_err = float(
                torch.linalg.matrix_norm(
                    q_keep.double().T @ q_keep.double()
                    - torch.eye(q_keep.shape[1], dtype=torch.float64, device=q_keep.device)
                ).item()
            )
            layer_space_cache[skey] = (a0_base.detach().cpu(), q_keep.detach().cpu(), orth_err)
            max_qr_orth_err = max(max_qr_orth_err, orth_err)

        a0_cpu, q_keep_cpu, _orth = layer_space_cache[skey]
        with torch.no_grad():
            lora_a_param.copy_(a0_cpu.to(device=lora_a_param.device, dtype=lora_a_param.dtype))
            lora_b_param.zero_()
            a_norm = float(torch.linalg.matrix_norm(lora_a_param.float()).item())
            qk_dev = q_keep_cpu.to(device=lora_a_param.device, dtype=torch.float32)
            leak = float(torch.linalg.matrix_norm(lora_a_param.float() @ qk_dev).item()) / max(a_norm, 1e-12)
            max_init_nullspace_leak = max(max_init_nullspace_leak, leak)
            max_step0_b_abs = max(max_step0_b_abs, float(lora_b_param.abs().max().item()))

        entry_state: dict[str, Any] = {
            "lora_a": lora_a_param,
            "lora_b": lora_b_param,
            "q_keep_cpu": q_keep_cpu,
            "is_writer": proj in {"o_proj", "down_proj"},
        }
        if entry_state["is_writer"]:
            entry_state["x_probe_cpu"] = (task_in[skey][:8] * lora_scale).detach().cpu()
            entry_state["h0_anchor_cpu"] = keep_out_anchor[skey].detach().cpu()
            weft_writers_count += 1
        p4_layer_state[full_name] = entry_state

    if len(p4_layer_state) != len(target_module_names):
        raise RuntimeError(
            f"P4 init count mismatch: initialized {len(p4_layer_state)} vs {len(target_module_names)} targets"
        )
    del keep_in, task_in, keep_out_anchor, _task_out, layer_space_cache
    gc.collect()
    torch.cuda.empty_cache()
    p4_init_sec = round(time.monotonic() - t_p4_init0, 2)
    print(
        f"[P4_init] modules={len(p4_layer_state)} writers={weft_writers_count} zca_spaces={zca_spaces_computed} "
        f"trainable={trainable_params:,}/{total_params:,} ({100.0 * trainable_params / total_params:.3f}%) "
        f"qr_orth_err={max_qr_orth_err:.2e} init_leak={max_init_nullspace_leak:.2e} step0_b={max_step0_b_abs} ({p4_init_sec}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6. Server-Free OfflineGRPO + P4 Training Loop (ADAPTERS_OFF ref logps).
    # ------------------------------------------------------------------
    t_grpo0 = time.monotonic()

    # Build tokenized OfflineGRPO rollout samples with strict BOS=2 check & protected token masks.
    grpo_samples: list[dict[str, Any]] = []
    skipped_grpo_long = 0
    for grp in grpo_groups:
        p_ids = tokenizer(grp.prompt, add_special_tokens=False)["input_ids"]
        err_p = _check_gemma4_bos_strict(p_ids)
        bos_checked += 1
        if err_p is not None:
            bos_violations.append(f"grpo_prompt[{grp.task_id}]: {err_p}")
            continue
        # Weight partial-only groups smoothly so verified R_lex=1.0 groups always dominate gradient signal.
        std_scale = min(1.0, float(grp.std_reward) / 0.20) if grp.std_reward > 0.0 else 0.0
        for rollout, raw_adv in zip(grp.rollouts, grp.advantages):
            comp_str = rollout.completion.strip() + "<turn|>\n"
            c_ids = [tid for tid in tokenizer(comp_str, add_special_tokens=False)["input_ids"] if tid != 2]
            if not c_ids:
                continue
            full_ids = p_ids + c_ids
            if len(full_ids) > max_seq_len:
                skipped_grpo_long += 1
                continue
            err_f = _check_gemma4_bos_strict(full_ids)
            bos_checked += 1
            if err_f is not None:
                bos_violations.append(f"grpo_full[{grp.task_id}]: {err_f}")
                continue
            tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in c_ids]
            adv_eff = max(-3.0, min(3.0, float(raw_adv) * std_scale))
            grpo_samples.append(
                {
                    "task_id": grp.task_id,
                    "full_ids": full_ids,
                    "prompt_len": len(p_ids),
                    "comp_len": len(c_ids),
                    "tok_strs": tok_strs,
                    "reward": float(rollout.reward),
                    "raw_adv": float(raw_adv),
                    "adv_eff": adv_eff,
                    "has_verified": bool(grp.has_verified),
                }
            )
    if bos_violations:
        raise RuntimeError(f"BOSGuard failed on OfflineGRPO dataset: {bos_violations[:5]}")

    def _compute_completion_logps_and_entropy(
        model_ref: Any,
        ids_list: list[list[int]],
        prompt_lens: list[int],
        *,
        need_entropy: bool,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        pad_id = int(tokenizer.pad_token_id)
        max_len = ((max(len(x) for x in ids_list) + 7) // 8) * 8
        in_rows = [x + [pad_id] * (max_len - len(x)) for x in ids_list]
        am_rows = [[1] * len(x) + [0] * (max_len - len(x)) for x in ids_list]
        input_ids = torch.tensor(in_rows, dtype=torch.long, device="cuda")
        attn_mask = torch.tensor(am_rows, dtype=torch.long, device="cuda")
        out = model_ref(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits
        logps_out: list[torch.Tensor] = []
        ents_out: list[torch.Tensor] = []
        for b, (seq, p_len) in enumerate(zip(ids_list, prompt_lens)):
            c_len = len(seq) - p_len
            # Position t predicts token seq[t + 1]; completion starts at seq[p_len] -> logits[p_len - 1 : len(seq) - 1]
            sl_logits = logits[b, p_len - 1 : len(seq) - 1, :].float()
            targets = input_ids[b, p_len : len(seq)]
            log_probs = F.log_softmax(sl_logits, dim=-1)
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            logps_out.append(tok_lp)
            if need_entropy:
                probs = log_probs.exp()
                tok_ent = -(probs * log_probs.clamp(min=-100.0)).sum(dim=-1).clamp(min=0.0)
                ents_out.append(tok_ent)
            else:
                ents_out.append(torch.empty(0, device="cuda"))
        return logps_out, ents_out

    # Precompute ReferenceMode.ADAPTERS_OFF ref_logps once (zero second model copy!).
    peft_model.eval()
    _set_use_cache(peft_model, False)
    t_ref0 = time.monotonic()
    with peft_model.disable_adapter(), torch.inference_mode():
        for start in range(0, len(grpo_samples), 4):
            chunk = grpo_samples[start : start + 4]
            ref_lps, _ = _compute_completion_logps_and_entropy(
                peft_model,
                [x["full_ids"] for x in chunk],
                [x["prompt_len"] for x in chunk],
                need_entropy=False,
            )
            for rec, lp in zip(chunk, ref_lps):
                rec["ref_logp"] = lp.detach().cpu()
    ref_precompute_sec = round(time.monotonic() - t_ref0, 2)
    torch.cuda.empty_cache()

    # Enable gradient checkpointing for H100 OfflineGRPO training.
    _set_use_cache(peft_model, False)
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        peft_model.enable_input_require_grads()
    except Exception:
        emb = peft_model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
    peft_model.train()

    trainable_param_list = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_param_list, lr=grpo_lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.01)

    total_est_steps = max(1, (len(grpo_samples) * grpo_epochs) // max(1, grpo_eff_batch))
    warmup_steps = max(2, min(8, total_est_steps // 8))

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return grpo_lr * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_est_steps - warmup_steps))
        return (grpo_lr * 0.1) + (grpo_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    grpo_rng = random.Random(seed + 777)
    grpo_steps = 0
    skipped_nonfinite_steps = 0
    grpo_tokens_trained = 0
    grpo_history: list[dict[str, float]] = []
    max_post_step_nullspace_leak = 0.0
    max_radial_cos = 0.0
    max_eta_post = 0.0
    max_s_eta = 0.0
    weft_clamp_hits = 0
    pre_ns_bf16_leak_live = 0.0
    post_ns_dgs_leak_live = 0.0
    eta_cap_per_layer = weft_eta_max / float(max(1, len(adapted_layer_indices)))
    protected_entropy_penalties: list[float] = []
    grpo_time_budget_stop = False
    reserve_for_eval_sec = 560.0

    t_train_loop0 = time.monotonic()
    micro_batch_size = 2
    grad_accum = max(1, grpo_eff_batch // micro_batch_size)

    for epoch in range(grpo_epochs):
        if not grpo_samples:
            break
        indices = list(range(len(grpo_samples)))
        grpo_rng.shuffle(indices)
        cursor = 0
        while cursor < len(indices):
            if (time.monotonic() - t_container_start) > (FRUGAL_TIMEOUT_SEC - reserve_for_eval_sec):
                grpo_time_budget_stop = True
                print(f"[grpo] frugal time guard halting cleanly at step {grpo_steps}", flush=True)
                break

            step_batch_idxs = indices[cursor : cursor + grpo_eff_batch]
            cursor += grpo_eff_batch
            if len(step_batch_idxs) < 2:
                continue

            lr_now = _lr_for_step(grpo_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)

            step_loss_val = 0.0
            step_kl_val = 0.0
            step_ent_val = 0.0
            step_clip_val = 0.0
            step_adv_pos = 0
            mb_count = max(1, math.ceil(len(step_batch_idxs) / float(micro_batch_size)))

            for mb_start in range(0, len(step_batch_idxs), micro_batch_size):
                mb_recs = [grpo_samples[idx] for idx in step_batch_idxs[mb_start : mb_start + micro_batch_size]]
                lps, ents = _compute_completion_logps_and_entropy(
                    peft_model,
                    [r["full_ids"] for r in mb_recs],
                    [r["prompt_len"] for r in mb_recs],
                    need_entropy=True,
                )
                mb_losses: list[torch.Tensor] = []
                for rec, cur_lp, cur_ent in zip(mb_recs, lps, ents):
                    ref_lp = rec["ref_logp"].to(device="cuda", dtype=torch.float32)
                    adv = float(rec["adv_eff"])
                    if adv > 0.0:
                        step_adv_pos += 1
                    grpo_tokens_trained += int(cur_lp.numel())

                    # Shield Lean pivot tokens via ProtectedTokenEntropy mask (fail-safe finite guard).
                    if not bool(torch.isfinite(cur_ent).all().item()):
                        cur_ent_safe = torch.nan_to_num(cur_ent.detach(), nan=0.0, posinf=10.0, neginf=0.0).clamp(min=0.0)
                    else:
                        cur_ent_safe = cur_ent.detach().clamp(min=0.0)
                    ent_list = cur_ent_safe.cpu().tolist()
                    keep_mask_bool = protected_token_entropy_mask(rec["tok_strs"], ent_list, top_entropy_quantile=0.50)
                    keep_mask = torch.tensor(keep_mask_bool, dtype=torch.float32, device="cuda")
                    if grpo_steps == 0 or grpo_steps % 5 == 0:
                        protected_entropy_penalties.append(
                            protected_token_entropy_penalty(rec["tok_strs"], ent_list)
                        )

                    log_ratio = (cur_lp - ref_lp).clamp(-4.0, 4.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - grpo_clip_eps, 1.0 + grpo_clip_eps)
                    surr = -torch.minimum(ratio * adv, clipped * adv)

                    # Unbiased k3 KL(pi_theta || pi_ref) = exp(ref - cur) - (ref - cur) - 1 >= 0 (clamped for BF16 grad safety).
                    delta_kl = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                    kl_tok = torch.exp(delta_kl) - delta_kl - 1.0

                    # Weight protected + high-entropy tokens with full weight and non-pivot tail tokens with 0.5 weight.
                    tok_w = 0.5 + 0.5 * keep_mask
                    seq_loss = ((surr + grpo_beta_kl * kl_tok) * tok_w).sum() / tok_w.sum().clamp(min=1.0)
                    if not bool(torch.isfinite(seq_loss).item()):
                        continue
                    mb_losses.append(seq_loss)

                    step_kl_val += float(kl_tok.detach().mean().item()) / float(len(step_batch_idxs))
                    step_ent_val += float(cur_ent_safe.mean().item()) / float(len(step_batch_idxs))
                    clip_hits = ((ratio - 1.0).abs() > grpo_clip_eps).float().mean().item()
                    step_clip_val += float(clip_hits) / float(len(step_batch_idxs))

                if not mb_losses:
                    continue
                loss_mb = torch.stack(mb_losses).mean() / float(mb_count)
                loss_mb.backward()
                step_loss_val += float(loss_mb.detach().item())

            # Fail-safe non-finite gradient guard (never let 0.0 * Inf = NaN poison LoRA weights!).
            bad_grads = [
                n for n, p in peft_model.named_parameters()
                if p.requires_grad and p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
            ]
            if bad_grads:
                skipped_nonfinite_steps += 1
                print(f"[OfflineGRPO+P4] skipping step {grpo_steps + 1} due to {len(bad_grads)} non-finite grads (e.g. {bad_grads[0]})", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            # Measure live BF16 Newton-Schulz pre-NS vs post-NS Double-GS QR leak on a real H100 grad!
            if pre_ns_bf16_leak_live == 0.0:
                for _mname, st in p4_layer_state.items():
                    ga = st["lora_a"].grad
                    if ga is not None and ga.ndim == 2 and ga.shape[1] <= 4096 and float(ga.abs().max().item()) > 1e-12:
                        qk_d = st["q_keep_cpu"].to(device=ga.device, dtype=torch.float32)
                        g_pre = project_post_ns_double_gs(ga.float(), qk_d)
                        ns_g = newton_schulz_quintic_bf16(g_pre, steps=5)
                        pre_ns_bf16_leak_live = float(
                            torch.linalg.matrix_norm(ns_g @ qk_d).item()
                            / max(1e-12, float(torch.linalg.matrix_norm(ns_g).item()))
                        )
                        cured_g = project_post_ns_double_gs(ns_g, qk_d)
                        post_ns_dgs_leak_live = float(
                            torch.linalg.matrix_norm(cured_g @ qk_d).item()
                            / max(1e-12, float(torch.linalg.matrix_norm(cured_g).item()))
                        )
                        break

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_param_list, 1.0).item())
            if not math.isfinite(grad_norm):
                skipped_nonfinite_steps += 1
                print(f"[OfflineGRPO+P4] skipping step {grpo_steps + 1} due to non-finite grad_norm={grad_norm}", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()

            # P4 Post-Step Projection: POST-NS Double-GS QR on EVERY lora_A + Weft RMSNorm clamp on residual writers!
            with torch.no_grad():
                for _mname, st in p4_layer_state.items():
                    la = st["lora_a"]
                    lb = st["lora_b"]
                    qk_d = st["q_keep_cpu"].to(device=la.device, dtype=torch.float32)
                    la_proj = project_post_ns_double_gs(la.data, qk_d)
                    la.data.copy_(la_proj)
                    a_nrm = float(torch.linalg.matrix_norm(la.data.float()).item())
                    step_leak = float(torch.linalg.matrix_norm(la.data.float() @ qk_d).item()) / max(a_nrm, 1e-12)
                    if math.isfinite(step_leak):
                        max_post_step_nullspace_leak = max(max_post_step_nullspace_leak, step_leak)

                    if st["is_writer"]:
                        xp = st["x_probe_cpu"].to(device=lb.device, dtype=torch.float32)
                        h0 = st["h0_anchor_cpu"].to(device=lb.device, dtype=torch.float32)
                        b_clamped, eta_post, s_eta = weft_rmsnorm_radial_clamp(
                            lb.data,
                            la.data,
                            xp,
                            h0,
                            eta_max=weft_eta_max,
                            num_layers=max(1, len(adapted_layer_indices)),
                        )
                        if eta_post >= eta_cap_per_layer - 1e-9:
                            weft_clamp_hits += 1
                        lb.data.copy_(b_clamped)
                        if math.isfinite(eta_post):
                            max_eta_post = max(max_eta_post, eta_post)
                        if math.isfinite(s_eta):
                            max_s_eta = max(max_s_eta, s_eta)
                        dh = (xp @ la.data.float().T) @ lb.data.float().T
                        u0 = h0 / torch.linalg.vector_norm(h0)
                        dh_max_nrm = float(torch.linalg.vector_norm(dh, dim=-1).max().item())
                        if dh_max_nrm > 1e-12:
                            rcos = float((dh @ u0).abs().max().item()) / dh_max_nrm
                            if math.isfinite(rcos):
                                max_radial_cos = max(max_radial_cos, rcos)

            grpo_steps += 1
            rec_step = {
                "step": grpo_steps,
                "epoch": epoch + 1,
                "loss": round(step_loss_val, 5),
                "kl": round(step_kl_val, 5),
                "entropy": round(step_ent_val, 5),
                "clip_frac": round(step_clip_val, 4),
                "pos_adv_frac": round(step_adv_pos / float(len(step_batch_idxs)), 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(lr_now, 8),
            }
            grpo_history.append(rec_step)
            if grpo_steps <= 3 or grpo_steps % 10 == 0:
                print(
                    f"[OfflineGRPO+P4] step={grpo_steps} ep={epoch + 1} loss={rec_step['loss']:.4f} "
                    f"kl={rec_step['kl']:.5f} ent={rec_step['entropy']:.5f} gn={rec_step['grad_norm']:.3f} "
                    f"clip={rec_step['clip_frac']:.3f} leak={max_post_step_nullspace_leak:.2e} eta={max_eta_post:.6f}",
                    flush=True,
                )
        if grpo_time_budget_stop:
            break

    grpo_train_wall_sec = round(time.monotonic() - t_train_loop0, 2)
    grpo_tok_per_sec = round(grpo_tokens_trained / max(1e-6, grpo_train_wall_sec), 1)
    print(
        f"[OfflineGRPO+P4_done] steps={grpo_steps} tok={grpo_tokens_trained} ({grpo_tok_per_sec} tok/s) "
        f"wall={grpo_train_wall_sec}s | post_step_leak={max_post_step_nullspace_leak:.2e} "
        f"radial_cos={max_radial_cos:.2e} eta={max_eta_post:.5f}/{eta_cap_per_layer:.5f}",
        flush=True,
    )

    # Save Day-2 LoRA checkpoint onto persistent Modal Volume (NEVER commit weights to git!).
    day2_ckpt_dir = Path(MODAL_CACHE_MOUNT) / DAY2_CKPT_SUBDIR
    day2_ckpt_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(day2_ckpt_dir))
    tokenizer.save_pretrained(str(day2_ckpt_dir))
    cache_vol.commit()

    # Merge Day-2 P4 LoRA into weights for full-speed KV-cached inference.
    peft_model.gradient_checkpointing_disable()
    merged_model = peft_model.merge_and_unload()
    del peft_model, optimizer, p4_layer_state, trainable_param_list
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 7. Live Held-Out 120-Task Eval (Single-Turn pass@1 & pass@4)
    #    + Multi-Turn Lean 4.36.0 REPL (K=2 + Riccati < phi^-1 adaptive halt).
    # ------------------------------------------------------------------
    t_eval_t1_0 = time.monotonic()
    eval_prompt_texts: list[str] = []
    eval_user_prompts: list[str] = []
    for td in eval_tasks_raw:
        rendered, _ids = _render_and_bos_check(td["messages"], f"eval_t1_{td['task_id']}")
        eval_prompt_texts.append(rendered)
        eval_user_prompts.append(td["messages"][1]["content"])
    if bos_violations:
        raise RuntimeError(f"BOSGuard failed on eval Turn-1 prompts: {bos_violations[:5]}")

    eval_t1_greedy = _generate_batch_completions(
        merged_model,
        eval_prompt_texts,
        max_new_tokens=eval_max_new,
        greedy=True,
        batch_size=30,
    )
    eval_t1_sampled = _generate_batch_completions(
        merged_model,
        eval_prompt_texts,
        max_new_tokens=eval_max_new,
        greedy=False,
        num_return_sequences=3,
        batch_size=20,
        temperature=0.6,
        top_p=0.95,
        top_k=64,
        gen_seed=seed + 1000,
    )
    eval_t1_completions_list = [g + s for g, s in zip(eval_t1_greedy, eval_t1_sampled)]
    eval_t1_gen_sec = round(time.monotonic() - t_eval_t1_0, 2)

    eval_t1_scores, eval_t1_extracted, eval_t1_lean_sec = _score_live_r_lex(eval_tasks_raw, eval_t1_completions_list)
    eval_t1_p1 = sum(1 for sc_g in eval_t1_scores if sc_g[0].verdict.passed)
    eval_t1_p4 = sum(1 for sc_g in eval_t1_scores if any(sc.verdict.passed for sc in sc_g))
    print(
        f"[eval_t1] 120x4 gen={eval_t1_gen_sec}s lean={eval_t1_lean_sec}s | "
        f"pass@1={eval_t1_p1}/120 ({100.0 * eval_t1_p1 / 120.0:.1f}%) "
        f"pass@4={eval_t1_p4}/120 ({100.0 * eval_t1_p4 / 120.0:.1f}%)",
        flush=True,
    )

    # Turn-2 Lean 4.36.0 REPL repair pass (feeding REAL Lean compiler diagnostics back!).
    t_eval_t2_0 = time.monotonic()
    # Greedy Turn-2 repair for every task whose Turn-1 greedy failed.
    t2_greedy_indices: list[int] = []
    t2_greedy_prompts: list[str] = []
    t2_greedy_diag_by_idx: dict[int, str] = {}
    for idx, (td, uprompt, sc_g, ex_g) in enumerate(zip(eval_tasks_raw, eval_user_prompts, eval_t1_scores, eval_t1_extracted)):
        if sc_g[0].verdict.passed:
            continue
        diag = sanitize_lean_diagnostic(sc_g[0].verdict.error_diagnostic)
        rep_user = build_repair_prompt(uprompt, ex_g[0], diag)
        rep_msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": rep_user}]
        rep_rendered, _ids = _render_and_bos_check(rep_msgs, f"eval_t2g_{td['task_id']}")
        t2_greedy_indices.append(idx)
        t2_greedy_prompts.append(rep_rendered)
        t2_greedy_diag_by_idx[idx] = diag

    # Sampled Turn-2 repairs (3 samples) for every task whose ALL 4 Turn-1 attempts failed.
    t2_samp_indices: list[int] = []
    t2_samp_prompts: list[str] = []
    for idx, (td, uprompt, sc_g, ex_g) in enumerate(zip(eval_tasks_raw, eval_user_prompts, eval_t1_scores, eval_t1_extracted)):
        if any(sc.verdict.passed for sc in sc_g):
            continue
        # Select highest-R_lex Turn-1 attempt as diagnostic anchor for Turn-2 repair.
        best_i = max(range(len(sc_g)), key=lambda i: sc_g[i].reward)
        diag = sanitize_lean_diagnostic(sc_g[best_i].verdict.error_diagnostic)
        rep_user = build_repair_prompt(uprompt, ex_g[best_i], diag)
        rep_msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": rep_user}]
        rep_rendered, _ids = _render_and_bos_check(rep_msgs, f"eval_t2s_{td['task_id']}")
        t2_samp_indices.append(idx)
        t2_samp_prompts.append(rep_rendered)
    if bos_violations:
        raise RuntimeError(f"BOSGuard failed on eval Turn-2 REPL prompts: {bos_violations[:5]}")

    eval_t2_greedy_map: dict[int, str] = {}
    if t2_greedy_prompts:
        g2_out = _generate_batch_completions(
            merged_model,
            t2_greedy_prompts,
            max_new_tokens=repl_max_new,
            greedy=True,
            batch_size=30,
        )
        for idx, comps in zip(t2_greedy_indices, g2_out):
            eval_t2_greedy_map[idx] = comps[0]

    eval_t2_samp_map: dict[int, list[str]] = {}
    if t2_samp_prompts and (time.monotonic() - t_container_start) < (FRUGAL_TIMEOUT_SEC - 140.0):
        s2_out = _generate_batch_completions(
            merged_model,
            t2_samp_prompts,
            max_new_tokens=repl_max_new,
            greedy=False,
            num_return_sequences=3,
            batch_size=20,
            temperature=0.6,
            top_p=0.95,
            top_k=64,
            gen_seed=seed + 2000,
        )
        for idx, comps in zip(t2_samp_indices, s2_out):
            eval_t2_samp_map[idx] = comps

    eval_t2_gen_sec = round(time.monotonic() - t_eval_t2_0, 2)

    # Assemble per-task Turn-2 repair lists & score live with Lean 4.36.0.
    eval_t2_task_dicts: list[dict[str, Any]] = []
    eval_t2_comp_lists: list[list[str]] = []
    eval_t2_task_indices: list[int] = []
    for idx, td in enumerate(eval_tasks_raw):
        cands: list[str] = []
        if idx in eval_t2_greedy_map:
            cands.append(eval_t2_greedy_map[idx])
        if idx in eval_t2_samp_map:
            cands.extend(eval_t2_samp_map[idx])
        if cands:
            eval_t2_task_dicts.append(td)
            eval_t2_comp_lists.append(cands)
            eval_t2_task_indices.append(idx)

    t2_scores_by_idx: dict[int, list[Any]] = {}
    t2_extracted_by_idx: dict[int, list[str]] = {}
    eval_t2_lean_sec = 0.0
    if eval_t2_task_dicts:
        t2_sc_list, t2_ex_list, eval_t2_lean_sec = _score_live_r_lex(eval_t2_task_dicts, eval_t2_comp_lists)
        for idx, sc_g, ex_g in zip(eval_t2_task_indices, t2_sc_list, t2_ex_list):
            t2_scores_by_idx[idx] = sc_g
            t2_extracted_by_idx[idx] = ex_g

    # Live Riccati (< phi^-1) K=2 adaptive halting evaluation on REAL Gemma-4 final-layer hidden states [h_0, h_1, h_2]!
    t_ric0 = time.monotonic()
    merged_lm = _find_language_model(merged_model)

    def _extract_pooled_hidden_states(texts: list[str], batch_size: int = 24) -> list[torch.Tensor]:
        pooled: list[torch.Tensor] = []
        captured: list[torch.Tensor] = []
        active_mask: list[torch.Tensor] = []

        def _norm_hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: Any) -> None:
            h = (out[0] if isinstance(out, tuple) else out).detach().float()
            mask = active_mask[-1].unsqueeze(-1).float()
            vec = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            captured.append(vec.cpu())

        hook_target = getattr(merged_lm, "norm", None) or merged_lm.layers[-1]
        handle = hook_target.register_forward_hook(_norm_hook)
        merged_model.eval()
        _set_use_cache(merged_model, False)
        tokenizer.padding_side = "left"
        try:
            with torch.inference_mode():
                for start in range(0, len(texts), batch_size):
                    enc = tokenizer(
                        texts[start : start + batch_size],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=768,
                        add_special_tokens=False,
                    ).to("cuda")
                    active_mask.append(enc["attention_mask"])
                    _ = merged_model(**enc, use_cache=False)
        finally:
            handle.remove()
        all_vecs = torch.cat(captured, dim=0)
        for i in range(all_vecs.shape[0]):
            pooled.append(all_vecs[i])
        return pooled

    h0_texts = eval_prompt_texts
    h1_texts: list[str] = []
    h2_texts: list[str] = []
    for idx, (p_txt, sc_g, ex_g) in enumerate(zip(eval_prompt_texts, eval_t1_scores, eval_t1_extracted)):
        t1_str = ex_g[0]
        d1 = sanitize_lean_diagnostic(sc_g[0].verdict.error_diagnostic, max_chars=240) if not sc_g[0].verdict.passed else "VERIFIED"
        h1_texts.append(f"{p_txt}{t1_str}\n-- {d1}")
        if idx in t2_extracted_by_idx and t2_extracted_by_idx[idx]:
            t2_str = t2_extracted_by_idx[idx][0]
            d2 = (
                sanitize_lean_diagnostic(t2_scores_by_idx[idx][0].verdict.error_diagnostic, max_chars=240)
                if not t2_scores_by_idx[idx][0].verdict.passed
                else "VERIFIED"
            )
            h2_texts.append(f"{p_txt}{t2_str}\n-- {d2}")
        else:
            h2_texts.append(h1_texts[-1])

    h0_vecs = _extract_pooled_hidden_states(h0_texts)
    h1_vecs = _extract_pooled_hidden_states(h1_texts)
    h2_vecs = _extract_pooled_hidden_states(h2_texts)

    riccati_ctrl = RiccatiHaltController(min_k=2, max_k=5, tau_res=0.08, tau_cos=0.985, rho_limit=0.618)
    riccati_per_task: list[dict[str, Any]] = []
    for idx, td in enumerate(eval_tasks_raw):
        r1 = float(eval_t1_scores[idx][0].reward)
        r2 = float(t2_scores_by_idx[idx][0].reward) if idx in t2_scores_by_idx else r1
        dec = riccati_ctrl.evaluate_repl_turns([r1, r2], [h0_vecs[idx], h1_vecs[idx], h2_vecs[idx]])
        riccati_per_task.append(
            {
                "task_id": td["task_id"],
                "tier": td["tier"],
                "r_turn1": r1,
                "r_turn2": r2,
                "halted_at_k": dec.halted_at_k,
                "reason": dec.reason,
                "rho_hat": dec.rho_hat,
                "g3_bound": dec.g3_bound,
                "rel_residual": dec.rel_residual,
                "cos_align": dec.cos_align,
                "contraction_ok": dec.contraction_ok,
                "compute_saved_frac": dec.compute_saved_frac,
            }
        )
    riccati_sec = round(time.monotonic() - t_ric0, 2)

    repl_p1 = sum(
        1
        for idx in range(len(eval_tasks_raw))
        if eval_t1_scores[idx][0].verdict.passed
        or (idx in t2_scores_by_idx and t2_scores_by_idx[idx][0].verdict.passed)
    )
    repl_p4 = sum(
        1
        for idx in range(len(eval_tasks_raw))
        if any(sc.verdict.passed for sc in eval_t1_scores[idx])
        or (idx in t2_scores_by_idx and any(sc.verdict.passed for sc in t2_scores_by_idx[idx]))
    )
    print(
        f"[eval_t2_REPL] gen={eval_t2_gen_sec}s lean={eval_t2_lean_sec}s riccati={riccati_sec}s | "
        f"pass@1_REPL={repl_p1}/120 ({100.0 * repl_p1 / 120.0:.1f}%) "
        f"pass@4_REPL={repl_p4}/120 ({100.0 * repl_p4 / 120.0:.1f}%)",
        flush=True,
    )

    power_stop.set()
    power_thread.join(timeout=5.0)
    with power_lock:
        p_vals = list(power_samples_w)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    gpu_wall_sec = round(time.monotonic() - t_container_start, 2)
    est_cost_usd = round((gpu_wall_sec / 3600.0) * H100_HOURLY_USD, 4)
    mean_power_w = round(sum(p_vals) / len(p_vals), 2) if p_vals else 0.0
    peak_power_w = round(max(p_vals), 2) if p_vals else 0.0
    energy_wh = round((mean_power_w * gpu_wall_sec) / 3600.0, 3) if p_vals else 0.0
    energy_j_total = round(mean_power_w * gpu_wall_sec, 1) if p_vals else 0.0

    turn1_completions_dict = {
        td["task_id"]: comps for td, comps in zip(eval_tasks_raw, eval_t1_completions_list)
    }
    turn2_completions_dict: dict[str, list[str]] = {}
    for idx, td in enumerate(eval_tasks_raw):
        cands = []
        if idx in eval_t2_greedy_map:
            cands.append(eval_t2_greedy_map[idx])
        if idx in eval_t2_samp_map:
            cands.extend(eval_t2_samp_map[idx])
        turn2_completions_dict[td["task_id"]] = cands

    losses_only = [x["loss"] for x in grpo_history]
    kls_only = [x["kl"] for x in grpo_history]
    ents_only = [x["entropy"] for x in grpo_history]

    payload = {
        "schema": "wc_spec.modal_day2_gpu_payload.v1",
        "modal_run": {
            "track": "ft-gemma",
            "model_id": model_id,
            "gpu": "H100",
            "gpu_name": gpu_name,
            "gpu_total_vram_gb": gpu_total_vram_gb,
            "nvidia_driver_version": driver_version,
            "cuda_version": cuda_version,
            "nvml_power_telemetry": {
                "samples": len(p_vals),
                "mean_power_w": mean_power_w,
                "peak_power_w": peak_power_w,
                "energy_wh": energy_wh,
                "energy_j_total": energy_j_total,
                "j_per_grpo_token": round(energy_j_total / max(1, grpo_tokens_trained), 4) if p_vals else 0.0,
            },
            "gpu_hourly_rate_usd": H100_HOURLY_USD,
            "image_uri": HALO_IMAGE_URI,
            "modal_volume": MODAL_VOLUME_NAME,
            "volume_mount": MODAL_CACHE_MOUNT,
            "timeout_sec": FRUGAL_TIMEOUT_SEC,
            "seed": seed,
            "lean_version_modal": lean_version,
            "runtime_versions": {
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "peft": str(peft.__version__),
            },
            "day1_adapter_reused": day1_adapter_reused,
            "day1_checkpoint_volume_path": f"{MODAL_CACHE_MOUNT}/{DAY1_CKPT_SUBDIR}",
            "day2_checkpoint_volume_path": str(day2_ckpt_dir),
            "offline_grpo_pack_volume_path": str(pack_path),
            "offline_grpo_pack_sha256": pack_sha256,
            "load_sec": load_sec,
            "p3_bench_sec": p3_metrics["bench_wall_sec"],
            "p4_init_sec": p4_init_sec,
            "rollout_t1_gen_sec": t1_gen_sec,
            "rollout_t1_lean_sec": t1_lean_sec,
            "rollout_t2_gen_sec": t2_gen_sec,
            "rollout_t2_lean_sec": t2_lean_sec,
            "ref_precompute_sec": ref_precompute_sec,
            "grpo_train_wall_sec": grpo_train_wall_sec,
            "eval_t1_gen_sec": eval_t1_gen_sec,
            "eval_t1_lean_sec": eval_t1_lean_sec,
            "eval_t2_gen_sec": eval_t2_gen_sec,
            "eval_t2_lean_sec": eval_t2_lean_sec,
            "riccati_sec": riccati_sec,
            "gpu_wall_sec": gpu_wall_sec,
            "estimated_gpu_cost_usd": est_cost_usd,
            "peak_vram_allocated_gb": peak_alloc_gb,
            "peak_vram_reserved_gb": peak_res_gb,
            "bos_guard_sequences_checked": bos_checked,
            "bos_guard_violations": len(bos_violations),
        },
        "p3_prefix_hoist_live": p3_metrics,
        "p4_gauge_whitened_lora_live": {
            "num_layers": num_layers,
            "frozen_prefix_layers": frozen_layers,
            "henrici_exclude_kv_from_layer": 15,
            "adapted_layers": len(adapted_layer_indices),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
            "non_lm_trainable_params": 0,
            "frozen_layer_trainable_params": 0,
            "henrici_kv_l15plus_trainable_params": 0,
            "zca_spaces_computed": zca_spaces_computed,
            "weft_residual_writers": weft_writers_count,
            "max_qr_orth_err": round(max_qr_orth_err, 9),
            "max_init_nullspace_leak": round(max_init_nullspace_leak, 9),
            "step0_base_drift_max_b": max_step0_b_abs,
            "pre_ns_bf16_leak_live": round(pre_ns_bf16_leak_live, 6),
            "post_ns_dgs_leak_live": round(post_ns_dgs_leak_live, 9),
            "max_post_step_nullspace_leak": round(max_post_step_nullspace_leak, 9),
            "max_radial_cos": round(max_radial_cos, 9),
            "weft_eta_max": weft_eta_max,
            "weft_eta_cap_per_layer": round(eta_cap_per_layer, 6),
            "max_eta_post": round(max_eta_post, 6),
            "max_s_eta": round(max_s_eta, 6),
            "weft_clamp_hits": weft_clamp_hits,
        },
        "p5_offline_grpo_live": {
            "train_pack_summary": train_bundle.get("summary", {}),
            "rollout_group_size": rollout_g,
            "repair_group_size": repair_g,
            "turn1_rollouts_total": len(t1_flat),
            "turn1_verified": t1_ver_cnt,
            "turn1_partial": t1_part_cnt,
            "turn1_reject": t1_rej_cnt,
            "turn1_tasks_with_verified": t1_tasks_with_ver,
            "turn2_repair_tasks": len(repair_train_tasks),
            "turn2_rollouts_total": len(t2_flat),
            "turn2_verified": t2_ver_cnt,
            "turn2_partial": t2_part_cnt,
            "turn2_reject": t2_rej_cnt,
            "pack_stats": pack_stats,
            "pack_sha256": pack_sha256,
            "reused_persisted_pack": reused_persisted_pack,
            "grpo_samples_used": len(grpo_samples),
            "grpo_samples_skipped_long": skipped_grpo_long,
            "grpo_epochs": grpo_epochs,
            "grpo_steps": grpo_steps,
            "grpo_skipped_nonfinite_steps": skipped_nonfinite_steps,
            "grpo_eff_batch": grpo_eff_batch,
            "grpo_lr": grpo_lr,
            "grpo_beta_kl": grpo_beta_kl,
            "grpo_clip_eps": grpo_clip_eps,
            "grpo_tokens_trained": grpo_tokens_trained,
            "grpo_tokens_per_sec": grpo_tok_per_sec,
            "grpo_time_budget_stop": grpo_time_budget_stop,
            "initial_loss": losses_only[0] if losses_only else 0.0,
            "final_loss": losses_only[-1] if losses_only else 0.0,
            "mean_kl": round(sum(kls_only) / max(1, len(kls_only)), 5),
            "final_kl": kls_only[-1] if kls_only else 0.0,
            "mean_entropy": round(sum(ents_only) / max(1, len(ents_only)), 5),
            "mean_protected_entropy_penalty": round(
                sum(protected_entropy_penalties) / max(1, len(protected_entropy_penalties)), 6
            )
            if protected_entropy_penalties
            else 0.0,
            "history_checkpoints": [
                grpo_history[i]
                for i in range(len(grpo_history))
                if i == 0 or (i + 1) % 10 == 0 or i == len(grpo_history) - 1
            ],
        },
        "riccati_k2_repl_live": {
            "phi_inv": round(PHI_INV, 6),
            "rho_limit": 0.618,
            "min_k": 2,
            "max_k": 5,
            "per_task": riccati_per_task,
        },
        "modal_live_eval_preview": {
            "turn1_pass1": eval_t1_p1,
            "turn1_pass4": eval_t1_p4,
            "repl_k2_pass1": repl_p1,
            "repl_k2_pass4": repl_p4,
            "total": len(eval_tasks_raw),
        },
        "turn1_completions": turn1_completions_dict,
        "turn2_repl_completions": turn2_completions_dict,
    }
    return json.dumps(payload)


@app.local_entrypoint()
def main(
    train_tasks_json: str,
    eval_tasks_json: str,
    out_raw_json: str,
    model_id: str = "google/gemma-4-E4B-it",
    seed: int = 42,
    rollout_group_size: int = 8,
    repair_train_max_tasks: int = 32,
    repair_group_size: int = 4,
    grpo_epochs: int = 3,
    grpo_lr: float = 4e-5,
    grpo_beta_kl: float = 0.02,
    grpo_eff_batch: int = 16,
    lora_r: int = 16,
) -> None:
    tr_gz_b64 = base64.b64encode(
        gzip.compress(Path(train_tasks_json).read_bytes(), compresslevel=6)
    ).decode("ascii")
    ev_gz_b64 = base64.b64encode(
        gzip.compress(Path(eval_tasks_json).read_bytes(), compresslevel=6)
    ).decode("ascii")

    cfg = {
        "model_id": model_id,
        "seed": seed,
        "frozen_prefix_layers": 10,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "weft_eta_max": 0.04,
        "rollout_group_size": rollout_group_size,
        "repair_train_max_tasks": repair_train_max_tasks,
        "repair_group_size": repair_group_size,
        "grpo_epochs": grpo_epochs,
        "grpo_lr": grpo_lr,
        "grpo_beta_kl": grpo_beta_kl,
        "grpo_clip_eps": 0.2,
        "grpo_eff_batch": grpo_eff_batch,
        "max_seq_len": 1024,
        "rollout_max_new_tokens": 224,
        "eval_max_new_tokens": 288,
        "repl_max_new_tokens": 256,
        "lean_workers": 8,
        "reuse_cached_pack": True,
    }

    raw_json = run_day2_gpu_pipeline.remote(tr_gz_b64, ev_gz_b64, json.dumps(cfg))
    out_path = Path(out_raw_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw_json + "\n", encoding="utf-8")

    parsed = json.loads(raw_json)
    mr = parsed["modal_run"]
    prev = parsed["modal_live_eval_preview"]
    print(
        json.dumps(
            {
                "status": "DAY2_MODAL_RUN_COMPLETE",
                "gpu": mr["gpu_name"],
                "gpu_wall_sec": mr["gpu_wall_sec"],
                "estimated_gpu_cost_usd": mr["estimated_gpu_cost_usd"],
                "peak_vram_allocated_gb": mr["peak_vram_allocated_gb"],
                "bos_checked_violations": [mr["bos_guard_sequences_checked"], mr["bos_guard_violations"]],
                "p3_speedup_x": parsed["p3_prefix_hoist_live"]["speedup_x"],
                "p4_post_step_leak": parsed["p4_gauge_whitened_lora_live"]["max_post_step_nullspace_leak"],
                "p5_grpo_steps": parsed["p5_offline_grpo_live"]["grpo_steps"],
                "preview_eval": prev,
                "out_raw_json": str(out_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
