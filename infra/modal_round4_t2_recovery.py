"""Round 04: Live Modal `1x H200 141GB` `google/gemma-4-31B-it` `T2` Recovery + Online GRPO Runner.

Executes `EXP-HALO-R4-T2-RECOVERY` end-to-end inside ONE remote Modal `1x NVIDIA H200`
container (`<= $4.50` cap, `0` local GPU usage) reusing immutable persistent Volume
`wc-spec-scale-cache` (`$0` re-download for `/hf` and read-only `/corpus_stage3/`):
  0. Pre-Step-0 Gates: Live Lean 4.36.0 `R5` (14/14 + 3/3), `P385` zero-escape `R5` (18/18),
     `AntiGoodhartGate` `R5` (6/6), `AntiDoomTacticGuard` `R5` (7/7), `/corpus_stage3/manifest.json`
     SHA-256 (8/8 shards), and 6-shard contamination scan (`9,326` statements -> `0` AST, `0` 13-gram
     overlap vs `5cf85359...`). Strict 3-way split holding out `val_seeds = [119, 120]` (`30` tasks).
  1. Offline BF16 load of `google/gemma-4-31B-it`, base neutral retention anchor, and standalone
     `P3` zero-copy `PrefixHoistCache` (`L0..9`, 50 iters) parity & speedup bench.
  2. Phase A (Regularized `T2`-Balanced `GaugeWhitenedActGRA` SFT): `80` steps (`lr=2.5e-5`,
     `eff_batch=8`, `<1` epoch duplicate-free clean `rstation_p40_v2` curriculum with `QRat` recovery
     and fragment-context filtering), post-R03 FP64 `actgra_lora.py` bench, SFT adapter saved ONLY
     under `/stage3_runs/round_04_t2_recovery/sft_adapter/`, evaluated on disjoint `30`-task val split
     + neutral retention.
  3. Phase B (True Online `T=0.7` Live-Lean `R_lex` GRPO): generates `G=4` online `T=0.7` rollouts
     across `48` disjoint train-only tasks (`24` T2, `12` T4, `6` T3, `6` T1), verifies all `192`
     rollouts live in Lean 4.36.0 + `P385` zero-escape, audits exact pre-GRPO FP32 token entropy,
     runs `ReferenceMode.ADAPTERS_OFF` (`pi_ref = pi_SFT`) KL-regularized GRPO on non-zero-variance
     groups with `GaugeWhitenedActGRA` + masked-protected-token `AntiGoodhartGate` `G6`, saves
     adapter ONLY under `/stage3_runs/round_04_t2_recovery/online_grpo_adapter/`, evaluates on the
     exact same `30`-task val split + retention, and applies the locked zero-test-peeking selection
     rule (cleanly falling back via `grpo_peft.unload()` to Phase-A SFT if `G6` triggers or val regresses).
  4. Phase C (Full Held-Out `120`-Theorem Live Lean 4.36.0 Evaluation): `pass@1`, `pass@4` (`T=0.7`),
     `2`-turn `Riccati K=2 REPL` (`graph_init_guard` `v2` repair), combined `p@4 | K=2`, live
     `Riccati` hidden-state contraction (`k=1` sentinel vs measured `k=2` separated), `100%` `P385`
     zero-escape audit, `P390` `AntiDoomTacticGuard`, and real NVML hardware energy telemetry.
"""

from __future__ import annotations

import base64
import gc
import gzip
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_VOLUME_NAME = "wc-spec-scale-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
CORPUS_SUBDIR = "corpus_stage3"
RUN_OUTPUT_SUBDIR = "stage3_runs/round_04_t2_recovery"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LEAN_RELEASE_URL = (
    "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
)
MODEL_ID = "google/gemma-4-31B-it"
H200_HOURLY_USD = 4.54
HARD_TIMEOUT_SEC = 3500  # Hard ceiling ~$4.41 <= $4.50 cap!
BUDGET_CAP_USD = 4.50

NVML_ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

NEUTRAL_KEEP_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Summarize the water cycle in two concise sentences.",
        "Solar energy evaporates liquid water from oceans and land into atmospheric vapor, which cools and condenses into clouds. Precipitation returns this water to Earth's surface, where runoff and infiltration replenish rivers, lakes, and groundwater.",
    ),
    (
        "Write a Python function that returns the median of a non-empty list of floats.",
        "def median(xs: list[float]) -> float:\n    s = sorted(xs)\n    n = len(s)\n    m = n // 2\n    return s[m] if n % 2 == 1 else 0.5 * (s[m - 1] + s[m])",
    ),
    (
        "Explain the difference between TCP and UDP in computer networking.",
        "TCP is a connection-oriented transport protocol that guarantees ordered, reliable delivery via handshakes, acknowledgments, and congestion control. UDP is connectionless and lightweight, offering lower latency without delivery guarantees.",
    ),
    (
        "What is the derivative of f(x) = 3x^4 - 2x^2 + 7 with respect to x?",
        "Applying the power rule term by term gives f'(x) = 12x^3 - 4x.",
    ),
    (
        "List three primary causes of soil erosion in agriculture.",
        "Three primary causes are heavy water runoff on exposed slopes, wind transport over bare tilled soil, and loss of root-binding vegetative cover from overgrazing or deforestation.",
    ),
    (
        "Convert the binary number 110101 to decimal and explain each bit's contribution.",
        "110101 in base 2 equals 32 + 16 + 0 + 4 + 0 + 1 = 53 in base 10.",
    ),
    (
        "Describe how a hash table resolves collisions using separate chaining.",
        "Separate chaining stores a linked list or dynamic bucket at each hash slot so multiple keys mapping to the same index are appended to that slot's bucket and searched linearly on lookup.",
    ),
    (
        "Briefly explain why photosynthesis requires chlorophyll and sunlight.",
        "Chlorophyll pigments absorb photons from sunlight to excite electrons, powering the light-dependent reactions that generate ATP and NADPH used to fix carbon dioxide into sugars.",
    ),
    (
        "Give an example of a greedy algorithm and state its time complexity.",
        "Kruskal's minimum spanning tree algorithm greedily adds the lightest cycle-free edge at each step and runs in O(E log E) time using sorting and union-find.",
    ),
    (
        "What distinguishes an exothermic chemical reaction from an endothermic one?",
        "An exothermic reaction releases net thermal energy to its surroundings (negative enthalpy change), whereas an endothermic reaction absorbs thermal energy from its surroundings (positive enthalpy change).",
    ),
    (
        "Explain how binary search achieves O(log n) worst-case lookup time.",
        "At each comparison against the middle element of a sorted array, binary search discards half of the remaining search interval, reducing n elements to one in at most ceil(log2 n) steps.",
    ),
    (
        "Summarize the role of mitochondria in eukaryotic cells.",
        "Mitochondria generate most of the cell's adenosine triphosphate (ATP) via oxidative phosphorylation across the inner mitochondrial membrane and regulate metabolic and apoptotic signaling.",
    ),
)

app = modal.App("wc-spec-round4-t2-recovery-h200")
cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)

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
    .env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "src" / "wc_spec"),
        remote_path="/opt/wc_spec_pkg/wc_spec",
        ignore=["__pycache__", "*.pyc"],
    )
)


def _check_gemma4_bos_strict(ids: list[int], vocab_size: int = 262_144) -> str | None:
    if not ids:
        return "empty_sequence"
    if ids[0] != 2:
        return f"dropped_bos(ids[0]={ids[0]})"
    if len(ids) >= 2 and ids[1] == 2:
        return "double_bos"
    if 2 in ids[1:]:
        return f"mid_sequence_bos(pos={ids.index(2, 1)})"
    if any((t < 0 or t >= vocab_size) for t in ids):
        return "token_id_out_of_range"
    return None


def _select_checkpoint_prereg(
    *,
    grpo_active_groups: int,
    grpo_steps_completed: int,
    grpo_goodhart_halted: bool,
    grpo_zero_escape_violations: int,
    sft_val_passed: int,
    sft_val_t2_passed: int,
    grpo_val_passed: int,
    grpo_val_t2_passed: int,
    grpo_retention_top1_drop_pp: float,
) -> tuple[str, str]:
    """Locked pre-registered zero-test-peeking checkpoint selection rule."""
    if grpo_active_groups < 4:
        return "sft_fallback", f"insufficient_active_groups({grpo_active_groups}<4)"
    if grpo_steps_completed < 2:
        return "sft_fallback", f"insufficient_grpo_steps({grpo_steps_completed}<2)"
    if grpo_goodhart_halted:
        return "sft_fallback", "goodhart_gate_halted"
    if grpo_zero_escape_violations > 0:
        return "sft_fallback", f"zero_escape_violations({grpo_zero_escape_violations})"
    if grpo_retention_top1_drop_pp >= 2.0:
        return "sft_fallback", f"retention_drop_exceeded({grpo_retention_top1_drop_pp:.2f}pp>=2.0pp)"
    if grpo_val_passed < sft_val_passed:
        return "sft_fallback", f"val_overall_regressed({grpo_val_passed}<{sft_val_passed})"
    if grpo_val_t2_passed < sft_val_t2_passed:
        return "sft_fallback", f"val_t2_regressed({grpo_val_t2_passed}<{sft_val_t2_passed})"
    return "online_grpo", (
        f"val_accepted(overall={grpo_val_passed}>={sft_val_passed}, "
        f"t2={grpo_val_t2_passed}>={sft_val_t2_passed}, drop={grpo_retention_top1_drop_pp:.2f}pp)"
    )


class NvmlEnergyMonitor:
    """Thread-safe NVML power, temperature, VRAM, and hardware energy accumulator."""

    def __init__(self, poll_hz: float = 2.0) -> None:
        self._poll_sec = 1.0 / max(0.5, float(poll_hz))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pynvml: Any = None
        self._handle: Any = None
        self._initialized = False
        self._gpu_name = "unknown"
        self._driver_version = "unknown"
        self._vram_total_mib = 0.0
        self._vram_used_mib_max = 0.0
        self._power_samples_w: list[float] = []
        self._temp_samples_c: list[float] = []
        self._sample_ok = 0
        self._sample_fail = 0
        self._t_start = 0.0
        self._e_start_mj: int | None = None
        self._e_end_mj: int | None = None
        self._phase_marks: dict[str, tuple[float, int | None]] = {}

    def start(self) -> None:
        self._t_start = time.monotonic()
        try:
            import pynvml

            self._pynvml = pynvml
            pynvml.nvmlInit()
            self._initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._gpu_name = name.decode("utf-8", errors="replace") if isinstance(name, bytes) else str(name)
            drv = pynvml.nvmlSystemGetDriverVersion()
            self._driver_version = drv.decode("utf-8", errors="replace") if isinstance(drv, bytes) else str(drv)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._vram_total_mib = float(mem.total) / (1024.0 * 1024.0)
            try:
                self._e_start_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
            except Exception:
                self._e_start_mj = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception:
            if self._initialized and self._pynvml is not None:
                try:
                    self._pynvml.nvmlShutdown()
                except Exception:
                    pass
            self._initialized = False
            self._handle = None

    def _read_energy_mj(self) -> int | None:
        if not self._initialized or self._pynvml is None or self._handle is None:
            return None
        try:
            with self._lock:
                return int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            return None

    def mark_phase_start(self, name: str) -> None:
        self._phase_marks[name] = (time.monotonic(), self._read_energy_mj())

    def mark_phase_end(self, name: str) -> dict[str, Any]:
        t1 = time.monotonic()
        e1 = self._read_energy_mj()
        t0, e0 = self._phase_marks.get(name, (t1, e1))
        dur = max(1e-6, t1 - t0)
        ej = round((e1 - e0) / 1000.0, 2) if (e0 is not None and e1 is not None and e1 >= e0) else None
        return {
            "duration_sec": round(dur, 2),
            "energy_joules": ej,
            "avg_power_w": round(ej / dur, 2) if ej is not None else None,
        }

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            if self._initialized and self._pynvml is not None and self._handle is not None:
                try:
                    with self._lock:
                        p_w = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                        t_c = float(
                            self._pynvml.nvmlDeviceGetTemperature(
                                self._handle, self._pynvml.NVML_TEMPERATURE_GPU
                            )
                        )
                        mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                        used_mib = float(mem.used) / (1024.0 * 1024.0)
                        self._power_samples_w.append(p_w)
                        self._temp_samples_c.append(t_c)
                        if used_mib > self._vram_used_mib_max:
                            self._vram_used_mib_max = used_mib
                        self._sample_ok += 1
                except Exception:
                    with self._lock:
                        self._sample_fail += 1
            self._stop_evt.wait(self._poll_sec)

    def stop_and_summarize(self, total_tokens: int) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        duration_sec = max(1e-6, time.monotonic() - self._t_start)
        self._e_end_mj = self._read_energy_mj()
        thread_stopped = self._thread is None or (not self._thread.is_alive())
        if self._initialized and self._pynvml is not None and thread_stopped:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._initialized = False

        with self._lock:
            p_list = list(self._power_samples_w)
            t_list = list(self._temp_samples_c)
            ok_cnt = self._sample_ok
            fail_cnt = self._sample_fail
            vram_peak_mib = self._vram_used_mib_max
            vram_total_mib = self._vram_total_mib

        energy_j: float | None = None
        if self._e_start_mj is not None and self._e_end_mj is not None and self._e_end_mj >= self._e_start_mj:
            energy_j = (self._e_end_mj - self._e_start_mj) / 1000.0
        elif p_list:
            energy_j = (sum(p_list) / float(len(p_list))) * duration_sec

        avg_power_w = round(energy_j / duration_sec, 2) if energy_j is not None else (
            round(sum(p_list) / float(len(p_list)), 2) if p_list else None
        )
        energy_wh = round(energy_j / 3600.0, 4) if energy_j is not None else None
        j_per_tok = round(energy_j / float(max(1, total_tokens)), 4) if (energy_j is not None and total_tokens > 0) else None
        tok_per_j = round(float(total_tokens) / max(1e-6, energy_j), 4) if (energy_j is not None and energy_j > 0.0 and total_tokens > 0) else None

        return {
            "gpu_name": self._gpu_name,
            "driver_version": self._driver_version,
            "vram_total_mib": round(vram_total_mib, 1),
            "vram_peak_smi_mib": round(vram_peak_mib, 1),
            "vram_peak_smi_gb": round(vram_peak_mib / 1024.0, 3),
            "duration_sec": round(duration_sec, 2),
            "total_tokens_accounted": int(total_tokens),
            "nvml_sample_ok": ok_cnt,
            "nvml_sample_fail": fail_cnt,
            "nvml_avg_power_w": avg_power_w,
            "nvml_max_power_w": round(max(p_list), 2) if p_list else None,
            "temp_mean_c": round(sum(t_list) / float(len(t_list)), 2) if t_list else None,
            "temp_max_c": round(max(t_list), 2) if t_list else None,
            "energy_joules_run": round(energy_j, 2) if energy_j is not None else None,
            "energy_wh_run": energy_wh,
            "energy_j_per_tok": j_per_tok,
            "energy_tok_per_j": tok_per_j,
            "telemetry_complete": bool(energy_j is not None and ok_cnt >= 10 and fail_cnt == 0 and thread_stopped),
            "disclaimer": NVML_ENERGY_DISCLAIMER,
        }


@app.function(
    image=image,
    gpu="H200",
    cpu=8.0,
    timeout=HARD_TIMEOUT_SEC,
    volumes={MODAL_CACHE_MOUNT: cache_vol},
)
def run_round4_t2_recovery_pipeline(eval_bundle_gz_b64: str, config_json: str) -> str:
    if "/opt/wc_spec_pkg" not in sys.path:
        sys.path.insert(0, "/opt/wc_spec_pkg")

    os.environ["HF_HOME"] = f"{MODAL_CACHE_MOUNT}/hf"
    os.environ["HF_HUB_CACHE"] = f"{MODAL_CACHE_MOUNT}/hf/hub"
    os.environ["UV_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/uv"
    os.environ["TRITON_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/triton"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import peft
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, StoppingCriteria, StoppingCriteriaList

    from wc_spec.actgra_lora import GaugeWhitenedActGRA
    from wc_spec.anti_goodhart_gate import (
        AntiGoodhartGate,
        GoodhartConfig,
        GoodhartStepMetrics,
        audit_pure_init_zero_escape,
        compute_tactic_kl,
        run_r5_goodhart_attack_suite,
        run_r5_zero_escape_audit_suite,
    )
    from wc_spec.eval.lean_oracle import detect_lean_version
    from wc_spec.eval.model_eval import verify_r5_oracle_selfcheck
    from wc_spec.gauge_whitened_lora import (
        double_gs_qr,
        henrici_target_modules,
        newton_schulz_quintic_bf16,
        project_post_ns_double_gs,
        weft_rmsnorm_radial_clamp,
    )
    from wc_spec.grpo_tree_adapter import (
        build_single_group_schedule,
        expand_kv_zero_copy,
        zero_copy_prefix_kv_attention,
    )
    from wc_spec.harnesses.aletheia_pure_init import AletheiaPureInitAdapter
    from wc_spec.harnesses.protocol import LeanTask, ProverAttempt
    from wc_spec.lean_prompts import (
        ProofBlockEarlyStopper,
        build_rstation_lean_messages,
        build_structured_k2_repair_plan,
        resolve_generation_budget,
    )
    from wc_spec.offline_grpo import sanitize_lean_diagnostic
    from wc_spec.prefix_hoist_cache import PrefixHoistCache
    from wc_spec.r_lex_oracle import (
        protected_token_entropy_mask,
        protected_token_entropy_penalty,
        score_verdict_r_lex,
    )
    from wc_spec.riccati_halt import (
        AntiDoomTacticGuard,
        RiccatiHaltController,
        run_r5_antidoom_regression_suite,
    )
    from wc_spec.stage3_data import (
        EXPECTED_EVAL_BENCHMARK_FP,
        extract_stage3_lean_proof,
        fit_fast_gauge_whitened_actgra_basis,
        load_round4_online_grpo_and_val_splits,
        load_round4_sft_curriculum,
        resolve_phase_b_entry_guard,
        strip_stage3_special_stops,
        verify_round4_zero_contamination,
        verify_stage3_corpus_manifest,
    )

    t_container0 = time.monotonic()
    cfg = json.loads(config_json)
    seed = int(cfg.get("seed", 42))
    prompt_style = str(cfg.get("prompt_style", "rstation_p40_v2"))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    frozen_layers = int(cfg.get("frozen_prefix_layers", 10))
    weft_eta_max = float(cfg.get("weft_eta_max", 0.04))
    sft_max_steps = int(cfg.get("sft_max_steps", 80))
    sft_eff_batch = int(cfg.get("sft_eff_batch", 8))
    sft_lr = float(cfg.get("sft_lr", 2.5e-5))
    sft_max_seq_len = int(cfg.get("sft_max_seq_len", 2304))
    grpo_group_size = int(cfg.get("grpo_group_size", 4))
    grpo_rollout_temp = float(cfg.get("grpo_rollout_temp", 0.7))
    grpo_epochs = int(cfg.get("grpo_epochs", 2))
    grpo_eff_batch = int(cfg.get("grpo_eff_batch", 12))
    grpo_lr = float(cfg.get("grpo_lr", 1.5e-5))
    grpo_beta_kl = float(cfg.get("grpo_beta_kl", 0.04))
    grpo_clip_eps = float(cfg.get("grpo_clip_eps", 0.2))
    grpo_max_seq_len = int(cfg.get("grpo_max_seq_len", 2304))
    eval_sample_temp = float(cfg.get("eval_sample_temp", 0.7))
    lean_workers = int(cfg.get("lean_workers", 8))
    sft_time_cutoff_sec = float(cfg.get("sft_time_cutoff_sec", 1150.0))
    grpo_time_cutoff_sec = float(cfg.get("grpo_time_cutoff_sec", 1780.0))
    riccati_pool_max_length = int(cfg.get("riccati_pool_max_length", 2048))

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _init_t = torch.empty((1,), device=dev)
    del _init_t
    torch.cuda.reset_peak_memory_stats(dev)

    nvml = NvmlEnergyMonitor(poll_hz=2.0)
    nvml.start()

    # ------------------------------------------------------------------
    # 0. Pre-Step-0 Gates: R5 Suites, Immutable /corpus_stage3/ Integrity,
    #    6-Shard Zero-Leak Check, & Strict 3-Way Split (Val / GRPO / SFT).
    # ------------------------------------------------------------------
    nvml.mark_phase_start("preflight")
    eval_bundle = json.loads(gzip.decompress(base64.b64decode(eval_bundle_gz_b64)).decode("utf-8"))
    if eval_bundle.get("benchmark_fingerprint_sha256") != EXPECTED_EVAL_BENCHMARK_FP:
        raise RuntimeError(f"Eval benchmark fingerprint mismatch: {eval_bundle.get('benchmark_fingerprint_sha256')}")
    eval_tasks_raw: list[dict[str, Any]] = list(eval_bundle["tasks"])
    if len(eval_tasks_raw) != 120:
        raise RuntimeError(f"Expected 120 held-out eval tasks, got {len(eval_tasks_raw)}")

    lean_version = detect_lean_version()
    r5_oracle = verify_r5_oracle_selfcheck()
    if not r5_oracle.get("all_caught"):
        raise RuntimeError(f"G1 FAIL: R5 Lean oracle self-check failed: {r5_oracle}")
    r5_zero_escape = run_r5_zero_escape_audit_suite()
    if not r5_zero_escape.get("all_passed"):
        raise RuntimeError(f"G1 FAIL: R5 zero-escape suite failed: {r5_zero_escape}")
    r5_goodhart = run_r5_goodhart_attack_suite()
    if not r5_goodhart.get("all_passed"):
        raise RuntimeError(f"G6 FAIL: R5 Goodhart attack suite failed: {r5_goodhart}")
    r5_antidoom = run_r5_antidoom_regression_suite()
    if not r5_antidoom.get("all_passed"):
        raise RuntimeError(f"G7 FAIL: R5 anti-doom regression suite failed: {r5_antidoom}")

    corpus_dir = Path(MODAL_CACHE_MOUNT) / CORPUS_SUBDIR
    manifest_check = verify_stage3_corpus_manifest(corpus_dir)
    contam_check = verify_round4_zero_contamination(
        corpus_dir,
        [str(t["theorem_signature"]) for t in eval_tasks_raw],
        manifest_check=manifest_check,
    )
    val_tasks_raw, grpo_tasks_raw, split_stats = load_round4_online_grpo_and_val_splits(
        corpus_dir, seed=seed, val_seeds=(119, 120)
    )
    sft_curriculum, sft_curriculum_stats = load_round4_sft_curriculum(
        corpus_dir,
        seed=seed,
        val_seeds=(119, 120),
        excluded_task_ids=split_stats["excluded_grpo_t1_task_ids"],
    )
    preflight_phase = nvml.mark_phase_end("preflight")
    print(
        f"[preflight] lean={lean_version} | R5={r5_oracle['caught']}/{r5_oracle['total_attacks']} "
        f"zero_esc={r5_zero_escape['caught']}/{r5_zero_escape['total_attacks']} "
        f"antidoom={r5_antidoom['caught']}/{r5_antidoom['degenerate_loops']} "
        f"manifest_shards={manifest_check['verified_shards']} contam6_stmts={contam_check['corpus_count']} "
        f"ast={contam_check['exact_ast_matches']} ng13={contam_check['ngram_overlaps']} "
        f"sft={len(sft_curriculum)} val={len(val_tasks_raw)} grpo_tasks={len(grpo_tasks_raw)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. Offline BF16 Load of google/gemma-4-31B-it ($0 Re-Download).
    # ------------------------------------------------------------------
    nvml.mark_phase_start("model_load")
    hf_hub_cache = f"{MODAL_CACHE_MOUNT}/hf/hub"
    local_model_dir = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=hf_hub_cache,
        local_files_only=True,
        ignore_patterns=["*.pt", "*.bin", "original/*"],
    )
    tokenizer = AutoTokenizer.from_pretrained(local_model_dir, trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<pad>"
    eos_ids = [1, 106]

    attn_impl: Any = {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    base_model = Gemma4ForConditionalGeneration.from_pretrained(
        local_model_dir,
        dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="cuda",
        local_files_only=True,
    )
    base_model.eval()
    load_phase = nvml.mark_phase_end("model_load")
    vram_after_load_gb = round(torch.cuda.memory_allocated(dev) / (1024**3), 3)
    print(
        f"[load] {MODEL_ID} offline from cache in {load_phase['duration_sec']}s | "
        f"vram_alloc={vram_after_load_gb} GB | torch={torch.__version__} tf={transformers.__version__} peft={peft.__version__}",
        flush=True,
    )

    def _set_use_cache(m: Any, flag: bool) -> None:
        if hasattr(m, "config"):
            m.config.use_cache = flag
            if hasattr(m.config, "text_config"):
                m.config.text_config.use_cache = flag

    def _find_language_model(m: Any) -> nn.Module:
        cur: Any = m
        for attr in ("base_model", "model", "language_model"):
            if hasattr(cur, attr):
                nxt = getattr(cur, attr)
                if nxt is not None:
                    cur = nxt
                    if hasattr(cur, "layers"):
                        return cur
        for _n, sub in m.named_modules():
            if hasattr(sub, "layers") and isinstance(sub.layers, nn.ModuleList) and len(sub.layers) >= 16:
                return sub
        raise RuntimeError("Could not locate Gemma-4 language_model with layers")

    lm_root = _find_language_model(base_model)
    num_layers = len(lm_root.layers)
    vocab_size = int(getattr(getattr(base_model.config, "text_config", base_model.config), "vocab_size", 262_144))

    bos_checked = 0
    bos_violations: list[str] = []

    def _render_prompt_and_bos(msgs: list[dict[str, str]], tag: str) -> tuple[str, list[int]]:
        nonlocal bos_checked
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        err = _check_gemma4_bos_strict(ids, vocab_size=vocab_size)
        bos_checked += 1
        if err is not None:
            bos_violations.append(f"{tag}: {err}")
            raise RuntimeError(f"G4 BOSGuard violation on {tag}: {err}")
        return rendered, ids

    def _eval_neutral_retention(model_ref: Any, tag: str) -> dict[str, Any]:
        model_ref.eval()
        _set_use_cache(model_ref, False)
        total_nll = 0.0
        total_toks = 0
        total_top1 = 0
        with torch.inference_mode():
            for idx, (q_txt, a_txt) in enumerate(NEUTRAL_KEEP_PAIRS):
                p_msgs = [{"role": "user", "content": q_txt}]
                _p_str, p_ids = _render_prompt_and_bos(p_msgs, f"neutral_{tag}_{idx}")
                c_ids = [
                    tid
                    for tid in tokenizer(a_txt.strip() + "<turn|>\n", add_special_tokens=False)["input_ids"]
                    if tid != 2
                ]
                if len(c_ids) < 2:
                    continue
                f_ids = p_ids + c_ids
                err_f = _check_gemma4_bos_strict(f_ids, vocab_size=vocab_size)
                bos_checked += 1
                if err_f is not None:
                    bos_violations.append(f"neutral_full_{tag}_{idx}: {err_f}")
                    raise RuntimeError(f"G4 BOSGuard violation on neutral_full_{tag}_{idx}: {err_f}")
                inp = torch.tensor([f_ids], dtype=torch.long, device=dev)
                out = model_ref(input_ids=inp, use_cache=False)
                sl_logits = out.logits[0, len(p_ids) - 1 : len(f_ids) - 1, :].float()
                targets = inp[0, len(p_ids) : len(f_ids)]
                loss_sum = float(F.cross_entropy(sl_logits, targets, reduction="sum").item())
                preds = sl_logits.argmax(dim=-1)
                total_top1 += int((preds == targets).sum().item())
                total_nll += loss_sum
                total_toks += int(targets.numel())
                del inp, out, sl_logits, targets, preds
        mean_nll = total_nll / float(max(1, total_toks))
        top1_acc = total_top1 / float(max(1, total_toks))
        return {
            "tag": tag,
            "prompts": len(NEUTRAL_KEEP_PAIRS),
            "tokens_evaluated": total_toks,
            "mean_nll": round(mean_nll, 5),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
            "token_top1_acc": round(top1_acc, 5),
        }

    # ------------------------------------------------------------------
    # 2. Base Retention Anchor + Standalone P3 Zero-Copy Parity Bench (G8).
    # ------------------------------------------------------------------
    nvml.mark_phase_start("p3_and_base_anchor")
    base_retention = _eval_neutral_retention(base_model, "base_zero_shot")
    print(
        f"[retention:base] nll={base_retention['mean_nll']} ppl={base_retention['perplexity']} "
        f"top1={base_retention['token_top1_acc']*100:.2f}%",
        flush=True,
    )

    p3_opt_rejected = False
    try:
        PrefixHoistCache(track_mode="opt", frozen_layers=frozen_layers)
    except ValueError:
        p3_opt_rejected = True
    if not p3_opt_rejected:
        raise RuntimeError("G8 FAIL: PrefixHoistCache failed to reject track_mode='opt'")

    _p3_s, p3_p_ids = _render_prompt_and_bos(sft_curriculum[0]["messages"][:2], "p3_bench_prompt")
    p3_prefix_ids = p3_p_ids[:328]
    p3_group_size = 8
    p3_comp_len = 64
    p3_schedule = build_single_group_schedule(
        p3_prefix_ids, [[10 + i for i in range(p3_comp_len)] for _ in range(p3_group_size)]
    )
    captured_l9: list[torch.Tensor] = []

    def _l9_hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured_l9.append(h.detach())

    h_l9_handle = lm_root.layers[frozen_layers - 1].register_forward_hook(_l9_hook)
    try:
        with torch.inference_mode():
            p3_inp = torch.tensor([p3_prefix_ids], dtype=torch.long, device=dev)
            _ = base_model(input_ids=p3_inp, use_cache=False)
            del p3_inp
    finally:
        h_l9_handle.remove()

    h_l9 = captured_l9[0].float()
    p3_n_heads, p3_head_dim = 16, 64
    h_proj = h_l9[:, :, : p3_n_heads * p3_head_dim].reshape(1, len(p3_prefix_ids), p3_n_heads, p3_head_dim).transpose(1, 2).contiguous()
    k_pref, v_pref = h_proj, h_proj * 0.5
    torch.cuda.synchronize(dev)
    alloc_before_expand = int(torch.cuda.memory_allocated(dev))
    k_exp, v_exp = expand_kv_zero_copy(k_pref, v_pref, p3_group_size)
    torch.cuda.synchronize(dev)
    p3_expand_alloc_delta_bytes = max(0, int(torch.cuda.memory_allocated(dev)) - alloc_before_expand)
    p3_data_ptr_equal = (
        k_exp.data_ptr() == k_pref.data_ptr()
        and v_exp.data_ptr() == v_pref.data_ptr()
        and k_exp.untyped_storage().data_ptr() == k_pref.untyped_storage().data_ptr()
        and v_exp.untyped_storage().data_ptr() == v_pref.untyped_storage().data_ptr()
    )
    p3_stride0_zero = (k_exp.stride(0) == 0) and (v_exp.stride(0) == 0)
    if not (p3_data_ptr_equal and p3_stride0_zero and p3_expand_alloc_delta_bytes == 0):
        raise RuntimeError(
            f"G8 FAIL: expand_kv_zero_copy failed zero-copy invariant "
            f"(ptr={p3_data_ptr_equal}, stride0={p3_stride0_zero}, alloc_delta={p3_expand_alloc_delta_bytes})"
        )

    q_c = torch.randn((p3_group_size, p3_n_heads, p3_comp_len, p3_head_dim), device=dev, dtype=torch.float32)
    k_c = torch.randn((p3_group_size, p3_n_heads, p3_comp_len, p3_head_dim), device=dev, dtype=torch.float32)
    v_c = torch.randn((p3_group_size, p3_n_heads, p3_comp_len, p3_head_dim), device=dev, dtype=torch.float32)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        zc_out = zero_copy_prefix_kv_attention(q_c, k_c, v_c, k_pref, v_pref)
        k_naive = torch.cat([k_pref.repeat(p3_group_size, 1, 1, 1), k_c], dim=2)
        v_naive = torch.cat([v_pref.repeat(p3_group_size, 1, 1, 1), v_c], dim=2)
        scale = 1.0 / math.sqrt(float(p3_head_dim))
        scores_naive = torch.matmul(q_c, k_naive.transpose(-2, -1)) * scale
        c_mask = torch.triu(torch.ones((p3_comp_len, p3_comp_len), device=dev, dtype=torch.bool), diagonal=1)
        scores_naive[:, :, :, len(p3_prefix_ids) :] = scores_naive[:, :, :, len(p3_prefix_ids) :].masked_fill(c_mask, float("-inf"))
        naive_out = torch.matmul(F.softmax(scores_naive, dim=-1), v_naive)
        p3_max_diff = float((zc_out - naive_out).abs().max().item())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    if p3_max_diff >= 1e-5:
        raise RuntimeError(f"G8 FAIL: zero-copy attention max_diff={p3_max_diff}")

    hoist_cache = PrefixHoistCache(track_mode="ft", frozen_layers=frozen_layers, max_entries=32)
    with torch.inference_mode():
        for _ in range(5):
            k_all_w = torch.cat([k_pref.repeat(p3_group_size, 1, 1, 1), k_c], dim=2)
            v_all_w = torch.cat([v_pref.repeat(p3_group_size, 1, 1, 1), v_c], dim=2)
            sc_w = torch.matmul(q_c, k_all_w.transpose(-2, -1)) * scale
            sc_w[:, :, :, len(p3_prefix_ids) :] = sc_w[:, :, :, len(p3_prefix_ids) :].masked_fill(c_mask, float("-inf"))
            _ = torch.matmul(F.softmax(sc_w, dim=-1), v_all_w)
            _ = zero_copy_prefix_kv_attention(q_c, k_c, v_c, k_pref, v_pref)
    torch.cuda.synchronize(dev)
    t_n0 = time.monotonic()
    with torch.inference_mode():
        for _ in range(50):
            k_all = torch.cat([k_pref.repeat(p3_group_size, 1, 1, 1), k_c], dim=2)
            v_all = torch.cat([v_pref.repeat(p3_group_size, 1, 1, 1), v_c], dim=2)
            sc_n = torch.matmul(q_c, k_all.transpose(-2, -1)) * scale
            sc_n[:, :, :, len(p3_prefix_ids) :] = sc_n[:, :, :, len(p3_prefix_ids) :].masked_fill(c_mask, float("-inf"))
            _ = torch.matmul(F.softmax(sc_n, dim=-1), v_all)
    torch.cuda.synchronize(dev)
    naive_ms = (time.monotonic() - t_n0) * 1000.0
    torch.cuda.synchronize(dev)
    t_z0 = time.monotonic()
    with torch.inference_mode():
        for _ in range(50):
            _ = zero_copy_prefix_kv_attention(q_c, k_c, v_c, k_pref, v_pref)
    torch.cuda.synchronize(dev)
    zc_ms = (time.monotonic() - t_z0) * 1000.0

    p3_id_t = torch.tensor([p3_prefix_ids], dtype=torch.long)
    _ = hoist_cache.get_or_compute(p3_id_t, lambda _p: (h_l9.detach().cpu(), ((k_pref.detach().cpu(), v_pref.detach().cpu()),)))
    _ = hoist_cache.get_or_compute(p3_id_t, lambda _p: (h_l9.detach().cpu(), ((k_pref.detach().cpu(), v_pref.detach().cpu()),)))
    p3_bytes_copied = (
        p3_expand_alloc_delta_bytes
        if (p3_data_ptr_equal and p3_stride0_zero)
        else max(p3_expand_alloc_delta_bytes, int(k_exp.numel() * k_exp.element_size() + v_exp.numel() * v_exp.element_size()))
    )
    p3_metrics = {
        "track_mode_opt_rejected": p3_opt_rejected,
        "bench_scope": "standalone_synthetic_kv_bench_not_grpo_forward",
        "parity_fp32_tf32_disabled": True,
        "bench_iters": 50,
        "frozen_layers": frozen_layers,
        "prefix_len": len(p3_prefix_ids),
        "completion_len": p3_comp_len,
        "group_size": p3_group_size,
        "tree_tokens": int(p3_schedule.tree_tokens),
        "flat_tokens": int(p3_schedule.flat_tokens),
        "compression_ratio": float(p3_schedule.compression_ratio),
        "data_ptr_equal": p3_data_ptr_equal,
        "stride0_zero": p3_stride0_zero,
        "expand_alloc_delta_bytes": p3_expand_alloc_delta_bytes,
        "bytes_copied": p3_bytes_copied,
        "max_abs_diff": float(f"{p3_max_diff:.3e}"),
        "cache_miss_then_hit_ok": (hoist_cache.misses == 1 and hoist_cache.hits == 1),
        "h200_naive_50iters_ms": round(naive_ms, 3),
        "h200_zero_copy_50iters_ms": round(zc_ms, 3),
        "h200_speedup_x": round(naive_ms / max(1e-6, zc_ms), 2),
    }
    del h_l9, h_proj, k_pref, v_pref, k_exp, v_exp, q_c, k_c, v_c, zc_out, k_naive, v_naive, naive_out, captured_l9
    gc.collect()
    torch.cuda.empty_cache()
    p3_phase = nvml.mark_phase_end("p3_and_base_anchor")
    print(
        f"[P3] opt_rej={p3_opt_rejected} ptr_eq={p3_data_ptr_equal} diff={p3_metrics['max_abs_diff']} "
        f"speedup={p3_metrics['h200_speedup_x']}x ({p3_phase['duration_sec']}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Helpers: GaugeWhitenedActGRA LoRA Attachment, Projection, Generation & Lean.
    # ------------------------------------------------------------------
    henrici_map = henrici_target_modules("ft-gemma", num_layers)
    adapted_layer_indices = [li for li in range(frozen_layers, num_layers) if henrici_map.get(li)]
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
    eta_cap_per_layer = weft_eta_max / float(max(1, len(adapted_layer_indices)))

    def _space_key(proj: str) -> str:
        if proj in {"q_proj", "k_proj", "v_proj"}:
            return "q_proj"
        if proj in {"gate_proj", "up_proj"}:
            return "gate_proj"
        return proj

    keep_probe_texts = [_render_prompt_and_bos([{"role": "user", "content": q}], f"keep_probe_{i}")[0] for i, (q, _) in enumerate(NEUTRAL_KEEP_PAIRS)]
    task_probe_texts = [_render_prompt_and_bos(rec["messages"][:2], f"task_probe_{i}")[0] for i, rec in enumerate(sft_curriculum[:28])]

    def _attach_gauge_whitened_actgra_lora(
        target_model: Any, *, stage_tag: str, seed_offset: int
    ) -> tuple[Any, dict[str, dict[str, Any]], dict[str, Any]]:
        t0 = time.monotonic()
        lm_mod = _find_language_model(target_model)

        def _collect_probes(texts: list[str], max_rows: int) -> tuple[dict[tuple[int, str], torch.Tensor], dict[tuple[int, str], torch.Tensor]]:
            in_buf: dict[tuple[int, str], list[torch.Tensor]] = {}
            out_buf: dict[tuple[int, str], list[torch.Tensor]] = {}
            handles: list[Any] = []
            for li in adapted_layer_indices:
                layer = lm_mod.layers[li]
                for pname, mod, rec_out in (
                    ("q_proj", layer.self_attn.q_proj, False),
                    ("o_proj", layer.self_attn.o_proj, True),
                    ("gate_proj", layer.mlp.gate_proj, False),
                    ("down_proj", layer.mlp.down_proj, True),
                ):
                    key = (li, pname)
                    in_buf[key] = []
                    if rec_out:
                        out_buf[key] = []

                    def _mk(k: tuple[int, str], ro: bool):
                        def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
                            x = inp[0].detach()
                            _bsz, slen, dim = x.shape
                            idxs = torch.linspace(0, max(0, slen - 1), steps=min(4, slen), device=x.device).long()
                            in_buf[k].append(x[:, idxs, :].reshape(-1, dim).to(dtype=torch.float32, device="cpu"))
                            if ro:
                                y = (out[0] if isinstance(out, tuple) else out).detach()
                                out_buf[k].append(y.float().mean(dim=(0, 1)).to(dtype=torch.float32, device="cpu"))
                        return _hk

                    handles.append(mod.register_forward_hook(_mk(key, rec_out)))

            target_model.eval()
            _set_use_cache(target_model, False)
            tokenizer.padding_side = "left"
            try:
                with torch.inference_mode():
                    for st in range(0, len(texts), 4):
                        enc = tokenizer(
                            texts[st : st + 4], return_tensors="pt", padding=True,
                            truncation=True, max_length=384, add_special_tokens=False,
                        ).to(dev)
                        _ = target_model(**enc, use_cache=False)
                        del enc
            finally:
                for h in handles:
                    h.remove()

            in_final = {k: torch.cat(chunks, dim=0)[:max_rows].contiguous() for k, chunks in in_buf.items()}
            out_anchor = {k: torch.stack(chunks, dim=0).mean(dim=0).contiguous() for k, chunks in out_buf.items()}
            return in_final, out_anchor

        keep_in, keep_out_anchor = _collect_probes(keep_probe_texts, max_rows=48)
        task_in, _ = _collect_probes(task_probe_texts, max_rows=64)

        # Live GaugeWhitenedActGRA FP64 module bench on real 31B L15 q_proj + analytical down_proj!
        actgra_bench_metrics: dict[str, Any] = {}
        probe_l = min(15, adapted_layer_indices[-1])
        for pname in ("q_proj", "down_proj"):
            xk_p = keep_in[(probe_l, pname)].to(dev)
            xt_p = task_in[(probe_l, pname)].to(dev)
            d_in_p = int(xk_p.shape[1])
            d_out_p = int(keep_out_anchor[(probe_l, "o_proj")].shape[0])
            h0_p = keep_out_anchor[(probe_l, "o_proj")].to(dev)
            if d_in_p <= 6000:
                ag_mod = GaugeWhitenedActGRA(
                    xk_p, xt_p, rank=lora_r, out_dim=d_out_p, h0_anchor=h0_p,
                    eta_max=weft_eta_max, num_layers=len(adapted_layer_indices),
                    generator=torch.Generator(device=dev).manual_seed(seed + seed_offset),
                )
                y_ag = ag_mod(xt_p[:4])
                y_ag.pow(2).mean().backward()
                ag_step = ag_mod.post_step(xt_p[:4], lr=1e-3, use_muon_ns=False)
                ag_mem = ag_mod.memory_footprint_bytes(batch_tokens=1024)
                actgra_bench_metrics[f"L{probe_l}_{pname}"] = {
                    "mode": "live_module_bench",
                    "d_in": d_in_p,
                    "d_out": d_out_p,
                    "qr_orth_err": float(f"{ag_step['qr_orth_err']:.3e}"),
                    "nullspace_leak": float(f"{ag_step['nullspace_leak']:.3e}"),
                    "radial_cos": float(f"{ag_step['radial_cos']:.3e}"),
                    "activation_reduction_pct": ag_mem["activation_reduction_pct"],
                    "total_reduction_pct": ag_mem["total_reduction_pct"],
                    "rounding_rem_bytes_per_elem": round(ag_mod.b_rem.nbytes / max(1, ag_mod.lora_b.numel()), 2),
                }
                del ag_mod, y_ag
            else:
                da = 1024 * d_in_p * 2
                aa = ((1024 * lora_r + 1) // 2) + 1024 * 4
                actgra_bench_metrics[f"L{probe_l}_{pname}"] = {
                    "mode": "analytical_formula_only",
                    "d_in": d_in_p,
                    "d_out": d_out_p,
                    "activation_reduction_pct": round(100.0 * (1.0 - aa / max(1, da)), 2),
                }
            del xk_p, xt_p, h0_p
        torch.cuda.empty_cache()

        lora_cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
            task_type=TaskType.CAUSAL_LM, target_modules=target_regex,
        )
        peft_m = get_peft_model(target_model, lora_cfg)
        for _mn, mod in peft_m.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                mod.lora_A["default"].to(dtype=torch.float32)
                mod.lora_B["default"].to(dtype=torch.float32)

        trainable_names = [n for n, p in peft_m.named_parameters() if p.requires_grad]
        bad_non_lm = [n for n in trainable_names if "vision_tower" in n or "audio_tower" in n]
        bad_frozen = [n for n in trainable_names if any(f".layers.{li}." in n for li in range(frozen_layers))]
        bad_henrici = [
            n for n in trainable_names
            if any(f".layers.{li}.self_attn.{kv}" in n for li in range(15, num_layers) for kv in ("k_proj", "v_proj"))
        ]
        if bad_non_lm or bad_frozen or bad_henrici:
            raise RuntimeError(f"G5 FAIL [{stage_tag}]: non_lm={len(bad_non_lm)} frozen={len(bad_frozen)} henrici={len(bad_henrici)}")

        trainable_params = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_m.parameters())

        layer_state: dict[str, dict[str, Any]] = {}
        space_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
        max_init_qr_err = 0.0
        max_init_leak = 0.0
        max_step0_b = 0.0
        weft_writers = 0
        lora_scale = float(lora_alpha) / float(lora_r)
        basis_gen = torch.Generator(device=dev).manual_seed(seed + seed_offset)

        for full_name, mod in peft_m.named_modules():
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
            lora_a = mod.lora_A["default"].weight
            lora_b = mod.lora_B["default"].weight
            r_dim = int(lora_b.shape[1])

            if skey not in space_cache:
                xk = keep_in[skey].to(device=dev, dtype=torch.float32)
                xt = task_in[skey].to(device=dev, dtype=torch.float32)
                q_basis, q_keep = fit_fast_gauge_whitened_actgra_basis(xk, xt, rank=r_dim, eps=1e-4, generator=basis_gen)
                eye_r = torch.eye(q_basis.shape[1], dtype=torch.float64, device=dev)
                qr_err = float(torch.linalg.matrix_norm(q_basis.double().T @ q_basis.double() - eye_r).item())
                space_cache[skey] = (q_basis.T.contiguous().cpu(), q_keep.contiguous().cpu(), qr_err)
                max_init_qr_err = max(max_init_qr_err, qr_err)
                del xk, xt, q_basis, q_keep

            a0_cpu, qk_cpu, _qr = space_cache[skey]
            with torch.no_grad():
                lora_a.copy_(a0_cpu.to(device=dev, dtype=lora_a.dtype))
                lora_b.zero_()
                qk_d64 = qk_cpu.to(device=dev, dtype=torch.float64)
                la64 = lora_a.double()
                a_nrm = float(torch.linalg.matrix_norm(la64).item())
                leak = float(torch.linalg.matrix_norm(la64 @ qk_d64).item()) / max(a_nrm, 1e-12)
                max_init_leak = max(max_init_leak, leak)
                max_step0_b = max(max_step0_b, float(lora_b.abs().max().item()))

            entry: dict[str, Any] = {
                "lora_a": lora_a, "lora_b": lora_b, "q_keep_cpu": qk_cpu, "is_writer": proj in {"o_proj", "down_proj"},
            }
            if entry["is_writer"]:
                entry["x_probe_cpu"] = (task_in[skey][:8] * lora_scale).detach().cpu()
                entry["h0_anchor_cpu"] = keep_out_anchor[skey].detach().cpu()
                weft_writers += 1
            layer_state[full_name] = entry

        del keep_in, task_in, keep_out_anchor, space_cache
        gc.collect()
        torch.cuda.empty_cache()

        init_sec = round(time.monotonic() - t0, 2)
        if max_init_qr_err >= 1e-6 or max_init_leak >= 1e-6 or max_step0_b != 0.0:
            raise RuntimeError(f"G5 INIT FAIL [{stage_tag}]: qr={max_init_qr_err:.2e} leak={max_init_leak:.2e} b0={max_step0_b}")
        summary = {
            "stage": stage_tag,
            "num_layers": num_layers,
            "adapted_layers": len(adapted_layer_indices),
            "adapted_modules": len(layer_state),
            "weft_writers": weft_writers,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
            "non_lm_trainable": 0,
            "frozen_l0_9_trainable": 0,
            "henrici_kv_l15plus_trainable": 0,
            "init_max_qr_orth_err": float(f"{max_init_qr_err:.3e}"),
            "init_max_nullspace_leak": float(f"{max_init_leak:.3e}"),
            "init_max_step0_b_abs": max_step0_b,
            "actgra_live_module_bench": actgra_bench_metrics,
            "init_sec": init_sec,
        }
        print(
            f"[ActGRA_init:{stage_tag}] mods={len(layer_state)} writers={weft_writers} "
            f"trainable={trainable_params:,}/{total_params:,} ({summary['trainable_pct']}%) "
            f"qr={max_init_qr_err:.2e} leak={max_init_leak:.2e} "
            f"bench_q_leak={actgra_bench_metrics.get(f'L{probe_l}_q_proj', {}).get('nullspace_leak')} ({init_sec}s)",
            flush=True,
        )
        return peft_m, layer_state, summary

    def _post_step_gauge_project(
        layer_state: dict[str, dict[str, Any]], *, measure_ns_once: bool
    ) -> dict[str, float]:
        max_qr, max_leak, max_rcos, max_eta, max_s_eta = 0.0, 0.0, 0.0, 0.0, 0.0
        clamp_hits = 0
        pre_ns_leak, post_ns_leak = 0.0, 0.0
        with torch.no_grad():
            if measure_ns_once:
                for st in layer_state.values():
                    ga = st["lora_a"].grad
                    if ga is not None and ga.ndim == 2 and ga.shape[1] <= 6000 and float(ga.abs().max().item()) > 1e-12:
                        qk_d = st["q_keep_cpu"].to(device=dev, dtype=torch.float32)
                        g_pre = project_post_ns_double_gs(ga.float(), qk_d)
                        ns_g = newton_schulz_quintic_bf16(g_pre, steps=5)
                        pre_ns_leak = float(
                            torch.linalg.matrix_norm(ns_g.double() @ qk_d.double()).item()
                            / max(1e-12, float(torch.linalg.matrix_norm(ns_g.double()).item()))
                        )
                        cured_g = project_post_ns_double_gs(ns_g, qk_d)
                        post_ns_leak = float(
                            torch.linalg.matrix_norm(cured_g.double() @ qk_d.double()).item()
                            / max(1e-12, float(torch.linalg.matrix_norm(cured_g.double()).item()))
                        )
                        break

            for st in layer_state.values():
                la, lb = st["lora_a"], st["lora_b"]
                qk_d = st["q_keep_cpu"].to(device=dev, dtype=torch.float32)
                a_proj = project_post_ns_double_gs(la.data, qk_d)
                q_mat = double_gs_qr(a_proj.T)
                if q_mat.shape[1] == la.shape[0]:
                    r_mat = (q_mat.double().T @ a_proj.double().T).to(dtype=lb.dtype)
                    la.data.copy_(q_mat.T.to(dtype=la.dtype))
                    lb.data.copy_(lb.data @ r_mat.T)
                    eye_r = torch.eye(q_mat.shape[1], dtype=torch.float64, device=dev)
                    qr_e = float(torch.linalg.matrix_norm(q_mat.double().T @ q_mat.double() - eye_r).item())
                    if math.isfinite(qr_e):
                        max_qr = max(max_qr, qr_e)
                else:
                    la.data.copy_(a_proj)

                la64 = la.data.double()
                a_nrm = float(torch.linalg.matrix_norm(la64).item())
                lk = float(torch.linalg.matrix_norm(la64 @ qk_d.double()).item()) / max(a_nrm, 1e-12)
                if math.isfinite(lk):
                    max_leak = max(max_leak, lk)

                if st["is_writer"]:
                    xp = st["x_probe_cpu"].to(device=dev, dtype=torch.float32)
                    h0 = st["h0_anchor_cpu"].to(device=dev, dtype=torch.float32)
                    b_clamped, eta_post, s_eta = weft_rmsnorm_radial_clamp(
                        lb.data, la.data, xp, h0, eta_max=weft_eta_max, num_layers=max(1, len(adapted_layer_indices)),
                    )
                    if eta_post >= eta_cap_per_layer - 1e-9:
                        clamp_hits += 1
                    lb.data.copy_(b_clamped)
                    if math.isfinite(eta_post):
                        max_eta = max(max_eta, eta_post)
                    if math.isfinite(s_eta):
                        max_s_eta = max(max_s_eta, s_eta)
                    dh = (xp.double() @ la.data.double().T) @ lb.data.double().T
                    h064 = h0.double()
                    u0 = h064 / torch.linalg.vector_norm(h064)
                    dh_nrm = float(torch.linalg.vector_norm(dh, dim=-1).max().item())
                    if dh_nrm > 1e-12:
                        rc = float((dh @ u0).abs().max().item()) / dh_nrm
                        if math.isfinite(rc):
                            max_rcos = max(max_rcos, rc)
        return {
            "max_qr_orth_err": max_qr, "max_nullspace_leak": max_leak, "max_radial_cos": max_rcos,
            "max_eta_post": max_eta, "max_s_eta": max_s_eta, "weft_clamp_hits": float(clamp_hits),
            "pre_ns_bf16_leak": pre_ns_leak, "post_ns_dgs_leak": post_ns_leak,
        }

    class _Round4BatchStopper(StoppingCriteria):
        def __init__(self, in_len: int, tiers: list[str], pad_id: int, check_every: int = 16) -> None:
            self._in_len = in_len
            self._stoppers = [ProofBlockEarlyStopper(t) for t in tiers]
            self._doom = AntiDoomTacticGuard()
            self._eos_set = set(eos_ids)
            self._pad_id = int(pad_id)
            self._done: list[bool] = [False] * len(tiers)
            self._check_every = check_every
            self._calls = 0

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            self._calls += 1
            gen_len = int(input_ids.shape[1]) - self._in_len
            if gen_len <= 0:
                return False
            last_toks = input_ids[:, -1].tolist()
            for i, tid in enumerate(last_toks):
                if (not self._done[i]) and (tid in self._eos_set or tid == self._pad_id):
                    self._done[i] = True
            if all(self._done):
                return True
            if self._calls % self._check_every != 0:
                return False
            for i in range(len(self._done)):
                if self._done[i]:
                    continue
                row_ids = input_ids[i, self._in_len :].tolist()
                if any(t in self._eos_set for t in row_ids):
                    self._done[i] = True
                    continue
                txt = tokenizer.decode(row_ids, skip_special_tokens=False)
                should_stop, _reason, _body = self._stoppers[i].check(txt, gen_len)
                if should_stop:
                    self._done[i] = True
                    continue
                if gen_len >= 96 and self._doom.check(txt).is_doom_loop:
                    self._done[i] = True
            return all(self._done)

    def _generate_tier_bucketed(
        model_ref: Any,
        items: list[dict[str, Any]],
        rendered_texts: list[str],
        *,
        do_sample: bool,
        num_return_sequences: int = 1,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 64,
        gen_seed: int = 42,
        max_new_cap_by_tier: dict[str, int] | None = None,
    ) -> tuple[dict[str, list[str]], int, float]:
        t0 = time.monotonic()
        model_ref.eval()
        _set_use_cache(model_ref, True)
        tokenizer.padding_side = "left"
        torch.manual_seed(gen_seed)
        torch.cuda.manual_seed_all(gen_seed)
        pad_id = int(tokenizer.pad_token_id)
        eos_set = set(eos_ids)
        out_map: dict[str, list[str]] = {}
        total_out_tokens = 0

        tier_groups: dict[str, list[int]] = {"T1": [], "T2": [], "T3": [], "T4": []}
        for i, it in enumerate(items):
            tier_groups[str(it["tier"])].append(i)

        with torch.inference_mode():
            for tier in ("T1", "T2", "T3", "T4"):
                idxs = tier_groups[tier]
                if not idxs:
                    continue
                idxs.sort(key=lambda idx: len(rendered_texts[idx]))
                budget = resolve_generation_budget(tier)
                max_new = budget.max_new_tokens
                if max_new_cap_by_tier and tier in max_new_cap_by_tier:
                    max_new = min(max_new, int(max_new_cap_by_tier[tier]))
                if do_sample:
                    bs = (3 if num_return_sequences >= 4 else 4) if tier in ("T1", "T2") else 2
                else:
                    bs = 12 if tier in ("T1", "T2") else 8

                for st in range(0, len(idxs), bs):
                    chunk = idxs[st : st + bs]
                    b_texts = [rendered_texts[i] for i in chunk]
                    enc = tokenizer(b_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                    in_len = int(enc["input_ids"].shape[1])
                    n_active = len(chunk) * (num_return_sequences if do_sample else 1)
                    stopper = _Round4BatchStopper(in_len, [tier] * n_active, pad_id=pad_id, check_every=16)
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": max_new,
                        "do_sample": do_sample,
                        "pad_token_id": pad_id,
                        "eos_token_id": eos_ids,
                        "use_cache": True,
                        "stopping_criteria": StoppingCriteriaList([stopper]),
                    }
                    if do_sample:
                        gen_kwargs.update(
                            {
                                "temperature": temperature,
                                "top_p": top_p,
                                "top_k": top_k,
                                "num_return_sequences": num_return_sequences,
                            }
                        )
                    else:
                        gen_kwargs.update({"temperature": None, "top_p": None, "top_k": None})
                    out = model_ref.generate(**enc, **gen_kwargs)
                    gen_tokens = out[:, in_len:]
                    for row in gen_tokens.tolist():
                        n_t = 0
                        for tid in row:
                            if tid == pad_id:
                                break
                            n_t += 1
                            if tid in eos_set:
                                break
                        total_out_tokens += n_t
                    decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=False)
                    k_ret = num_return_sequences if do_sample else 1
                    for b_pos, orig_i in enumerate(chunk):
                        out_map[str(items[orig_i]["task_id"])] = list(decoded[b_pos * k_ret : (b_pos + 1) * k_ret])
                    del enc, out, gen_tokens
                torch.cuda.empty_cache()

        return out_map, total_out_tokens, round(time.monotonic() - t0, 2)

    lean_adapter = AletheiaPureInitAdapter()

    def _to_lean_specs(raw_items: list[dict[str, Any]]) -> list[LeanTask]:
        return [
            LeanTask(
                task_id=str(t["task_id"]),
                tier=str(t["tier"]),
                seed=int(t.get("seed", 0)),
                theorem_name=str(t["theorem_name"]),
                theorem_signature=str(t["theorem_signature"]),
                prelude_code=str(t.get("prelude_code", "")),
                allowed_axioms=tuple(t.get("allowed_axioms", ["propext", "Quot.sound"])),
                timeout_sec=float(t.get("timeout_sec", 10.0)),
            )
            for t in raw_items
        ]

    eval_task_specs = _to_lean_specs(eval_tasks_raw)
    val_task_specs = _to_lean_specs(val_tasks_raw)
    grpo_task_specs = _to_lean_specs(grpo_tasks_raw)

    def _score_live_lean_batch(
        spec_list: list[LeanTask], comp_lists: list[list[str]], *, tool_calls: int
    ) -> tuple[list[list[Any]], list[list[str]], float]:
        t0 = time.monotonic()
        flat_pairs: list[tuple[LeanTask, ProverAttempt]] = []
        extracted_groups: list[list[str]] = []
        counts: list[int] = []
        for spec, cands in zip(spec_list, comp_lists):
            ex_g: list[str] = []
            for c_raw in cands:
                ex_body, full_decl = extract_stage3_lean_proof(c_raw, spec.theorem_name)
                ex_g.append(ex_body)
                att = ProverAttempt(
                    task_id=spec.task_id,
                    proof_source=ex_body,
                    full_declaration=full_decl,
                    tool_calls=tool_calls,
                    tactic_steps=max(1, len([ln for ln in ex_body.splitlines() if ln.strip()])) if ex_body else 0,
                )
                flat_pairs.append((spec, att))
            extracted_groups.append(ex_g)
            counts.append(len(cands))
        verdicts = lean_adapter.verify_batch(flat_pairs, max_workers=lean_workers)
        grouped_scores: list[list[Any]] = []
        pos = 0
        for cnt in counts:
            sc_g = [score_verdict_r_lex(spec, att, v) for (spec, att), v in zip(flat_pairs[pos : pos + cnt], verdicts[pos : pos + cnt])]
            grouped_scores.append(sc_g)
            pos += cnt
        return grouped_scores, extracted_groups, round(time.monotonic() - t0, 2)

    def _render_task_prompts(raw_items: list[dict[str, Any]], tag_prefix: str) -> list[str]:
        out_strs: list[str] = []
        for t in raw_items:
            msgs = build_rstation_lean_messages(
                str(t["theorem_signature"]),
                context=str(t.get("prelude_code", "")),
                tier=str(t["tier"]),
                prompt_style=prompt_style,
                include_cheatsheet=True,
            )
            r_txt, _ = _render_prompt_and_bos(msgs, f"{tag_prefix}_{t['task_id']}")
            out_strs.append(r_txt)
        return out_strs

    val_rendered = _render_task_prompts(val_tasks_raw, "val_t1")
    grpo_rendered = _render_task_prompts(grpo_tasks_raw, "grpo_t1")
    eval_t1_rendered = _render_task_prompts(eval_tasks_raw, "eval_t1")

    def _eval_validation_split(model_ref: Any, tag: str) -> tuple[dict[str, Any], int]:
        g_map, g_toks, g_sec = _generate_tier_bucketed(
            model_ref, val_tasks_raw, val_rendered, do_sample=False, gen_seed=seed + 50,
            max_new_cap_by_tier={"T1": 512, "T2": 768, "T3": 1024, "T4": 1024},
        )
        sc, _ex, lean_sec = _score_live_lean_batch(
            val_task_specs, [[g_map[s.task_id][0]] for s in val_task_specs], tool_calls=1
        )
        by_tier: dict[str, int] = {"T2": 0, "T3": 0, "T4": 0}
        passed_ids: list[str] = []
        for spec, g in zip(val_task_specs, sc):
            if g[0].verdict.passed and not g[0].verdict.forbidden_axioms:
                passed_ids.append(spec.task_id)
                by_tier[spec.tier] = by_tier.get(spec.tier, 0) + 1
        summary = {
            "tag": tag,
            "val_total": len(val_task_specs),
            "val_passed": len(passed_ids),
            "val_rate": round(len(passed_ids) / float(max(1, len(val_task_specs))), 4),
            "by_tier_passed": by_tier,
            "passed_task_ids": sorted(passed_ids),
            "gen_sec": g_sec,
            "output_tokens": g_toks,
            "lean_verify_sec": lean_sec,
        }
        print(
            f"[val:{tag}] pass@1={len(passed_ids)}/{len(val_task_specs)} ({by_tier}) "
            f"gen={g_sec}s ({g_toks} tok) lean={lean_sec}s",
            flush=True,
        )
        return summary, g_toks

    # ------------------------------------------------------------------
    # 3. PHASE A: Regularized T2-Balanced GaugeWhitenedActGRA SFT
    #    (80 steps, lr=2.5e-5, <1 epoch duplicate-free rstation_p40_v2).
    # ------------------------------------------------------------------
    nvml.mark_phase_start("phase_a_sft")
    sft_items: list[tuple[list[int], list[int], str]] = []
    sft_skipped_long = 0
    for idx, rec in enumerate(sft_curriculum):
        msgs = rec["messages"]
        try:
            p_str = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        a_str = str(msgs[2]["content"]).strip() + "<turn|>\n"
        c_ids = [tid for tid in tokenizer(a_str, add_special_tokens=False)["input_ids"] if tid != 2]
        if len(c_ids) < 2:
            sft_skipped_long += 1
            continue
        f_ids = p_ids + c_ids
        err = _check_gemma4_bos_strict(f_ids, vocab_size=vocab_size)
        bos_checked += 1
        if err is not None:
            bos_violations.append(f"sft[{idx}]: {err}")
            raise RuntimeError(f"G4 BOSGuard violation on sft[{idx}]: {err}")
        if len(f_ids) > sft_max_seq_len:
            sft_skipped_long += 1
            continue
        labels = [-100] * len(p_ids) + c_ids
        sft_items.append((f_ids, labels, str(rec["tier"])))
    if len(sft_items) < 200:
        raise RuntimeError(f"SFT tokenized dataset unexpectedly small: {len(sft_items)}")
    print(f"[sft_data] tokenized={len(sft_items)} skipped_long={sft_skipped_long} bos_checked={bos_checked}", flush=True)

    sft_peft, sft_layer_state, sft_actgra_init = _attach_gauge_whitened_actgra_lora(
        base_model, stage_tag="phase_a_sft", seed_offset=101
    )
    _set_use_cache(sft_peft, False)
    sft_peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        sft_peft.enable_input_require_grads()
    except Exception:
        emb = sft_peft.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
    sft_peft.train()

    sft_params = [p for p in sft_peft.parameters() if p.requires_grad]
    sft_opt = torch.optim.AdamW(sft_params, lr=sft_lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.01)
    sft_target_steps = min(sft_max_steps, max(1, len(sft_items) // sft_eff_batch))
    sft_warmup = max(4, min(10, sft_target_steps // 10))

    def _sft_lr_at(step_i: int) -> float:
        if step_i < sft_warmup:
            return sft_lr * float(step_i + 1) / float(sft_warmup)
        prog = float(step_i - sft_warmup) / float(max(1, sft_target_steps - sft_warmup))
        return (sft_lr * 0.1) + (sft_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Keep the deterministic stratified interleaving order (no re-shuffle) so approximate tier ratios hold!
    sft_steps_done = 0
    sft_tokens_trained = 0
    sft_skipped_nonfinite = 0
    sft_time_cutoff_hit = False
    sft_history: list[dict[str, float]] = []
    sft_tier_seen: Counter[str] = Counter()
    sft_max_qr_err = float(sft_actgra_init["init_max_qr_orth_err"])
    sft_max_leak = float(sft_actgra_init["init_max_nullspace_leak"])
    sft_max_rcos, sft_max_eta, sft_max_s_eta = 0.0, 0.0, 0.0
    sft_clamp_hits = 0
    sft_pre_ns_leak, sft_post_ns_leak = 0.0, 0.0

    t_sft0 = time.monotonic()
    for step_i in range(sft_target_steps):
        if (time.monotonic() - t_container0) > sft_time_cutoff_sec:
            sft_time_cutoff_hit = True
            print(f"[SFT] frugal time guard halting cleanly at step {sft_steps_done}", flush=True)
            break
        batch_slice = sft_items[step_i * sft_eff_batch : (step_i + 1) * sft_eff_batch]
        if not batch_slice:
            break

        lr_now = _sft_lr_at(step_i)
        for pg in sft_opt.param_groups:
            pg["lr"] = lr_now
        sft_opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        valid_mb = 0
        for f_ids, labels, tier_tag in batch_slice:
            inp = torch.tensor([f_ids], dtype=torch.long, device=dev)
            p_len = next((i for i, v in enumerate(labels) if v != -100), len(f_ids) - 1)
            out = sft_peft(input_ids=inp, use_cache=False)
            sl_logits = out.logits[0, max(0, p_len - 1) : len(f_ids) - 1, :].float()
            targets = inp[0, max(1, p_len) : len(f_ids)]
            mb_loss = F.cross_entropy(sl_logits, targets, reduction="mean") / float(len(batch_slice))
            if bool(torch.isfinite(mb_loss).item()):
                mb_loss.backward()
                step_loss += float(mb_loss.detach().item())
                sft_tokens_trained += int(targets.numel())
                sft_tier_seen[tier_tag] += 1
                valid_mb += 1
            del inp, out, sl_logits, targets, mb_loss

        if valid_mb == 0:
            sft_opt.zero_grad(set_to_none=True)
            continue
        if any(p.grad is not None and (not bool(torch.isfinite(p.grad).all().item())) for p in sft_params):
            sft_skipped_nonfinite += 1
            sft_opt.zero_grad(set_to_none=True)
            continue
        grad_norm = float(torch.nn.utils.clip_grad_norm_(sft_params, 1.0).item())
        if not math.isfinite(grad_norm):
            sft_skipped_nonfinite += 1
            sft_opt.zero_grad(set_to_none=True)
            continue

        sft_opt.step()
        proj_m = _post_step_gauge_project(sft_layer_state, measure_ns_once=(sft_pre_ns_leak == 0.0))
        sft_max_qr_err = max(sft_max_qr_err, proj_m["max_qr_orth_err"])
        sft_max_leak = max(sft_max_leak, proj_m["max_nullspace_leak"])
        sft_max_rcos = max(sft_max_rcos, proj_m["max_radial_cos"])
        sft_max_eta = max(sft_max_eta, proj_m["max_eta_post"])
        sft_max_s_eta = max(sft_max_s_eta, proj_m["max_s_eta"])
        sft_clamp_hits += int(proj_m["weft_clamp_hits"])
        if sft_pre_ns_leak == 0.0 and proj_m["pre_ns_bf16_leak"] > 0.0:
            sft_pre_ns_leak = proj_m["pre_ns_bf16_leak"]
            sft_post_ns_leak = proj_m["post_ns_dgs_leak"]

        sft_steps_done += 1
        rec_s = {
            "step": sft_steps_done,
            "loss": round(step_loss, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": round(lr_now, 8),
            "qr_err": float(f"{proj_m['max_qr_orth_err']:.3e}"),
            "leak": float(f"{proj_m['max_nullspace_leak']:.3e}"),
            "eta": float(f"{proj_m['max_eta_post']:.3e}"),
        }
        sft_history.append(rec_s)
        if sft_steps_done <= 3 or sft_steps_done % 10 == 0 or sft_steps_done == sft_target_steps:
            alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
            print(
                f"[SFT] step={sft_steps_done}/{sft_target_steps} loss={rec_s['loss']:.4f} "
                f"gn={rec_s['grad_norm']:.3f} lr={lr_now:.2e} qr={sft_max_qr_err:.2e} "
                f"leak={sft_max_leak:.2e} eta={sft_max_eta:.2e} vram={alloc_gb:.1f}GB",
                flush=True,
            )

    sft_train_wall = round(time.monotonic() - t_sft0, 2)
    sft_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

    run_out_dir = Path(MODAL_CACHE_MOUNT) / RUN_OUTPUT_SUBDIR
    sft_ckpt_dir = run_out_dir / "sft_adapter"
    sft_ckpt_dir.mkdir(parents=True, exist_ok=True)
    sft_peft.save_pretrained(str(sft_ckpt_dir))
    tokenizer.save_pretrained(str(sft_ckpt_dir))
    cache_vol.commit()

    del sft_opt, sft_layer_state, sft_params
    sft_peft.gradient_checkpointing_disable()
    sft_peft.eval()
    sft_merged_model = sft_peft.merge_and_unload()
    del sft_peft
    if hasattr(sft_merged_model, "peft_config"):
        delattr(sft_merged_model, "peft_config")
    gc.collect()
    torch.cuda.empty_cache()
    sft_phase = nvml.mark_phase_end("phase_a_sft")
    print(
        f"[SFT_done] steps={sft_steps_done} tok={sft_tokens_trained} tiers={dict(sorted(sft_tier_seen.items()))} "
        f"loss_end={sft_history[-1]['loss'] if sft_history else 0.0} wall={sft_train_wall}s saved={sft_ckpt_dir}",
        flush=True,
    )

    # Evaluate Phase-A SFT on neutral retention + disjoint 30-task held-out validation split!
    nvml.mark_phase_start("phase_a_val")
    sft_retention = _eval_neutral_retention(sft_merged_model, "post_phase_a_sft")
    sft_val_summary, sft_val_toks = _eval_validation_split(sft_merged_model, "phase_a_sft")
    sft_val_phase = nvml.mark_phase_end("phase_a_val")

    # ------------------------------------------------------------------
    # 4. PHASE B: True Online T=0.7 Live-Lean R_lex GRPO + AntiGoodhartGate
    #    on 48 Disjoint Train-Only Tasks + Honest Validation Checkpoint Selection.
    # ------------------------------------------------------------------
    nvml.mark_phase_start("phase_b_online_grpo")
    t_roll0 = time.monotonic()
    online_rollout_map, grpo_rollout_gen_toks, grpo_rollout_gen_sec = _generate_tier_bucketed(
        sft_merged_model,
        grpo_tasks_raw,
        grpo_rendered,
        do_sample=True,
        num_return_sequences=grpo_group_size,
        temperature=grpo_rollout_temp,
        top_p=0.95,
        top_k=64,
        gen_seed=seed + 700,
        max_new_cap_by_tier={"T1": 512, "T2": 640, "T3": 768, "T4": 768},
    )
    online_scores, online_extracted, grpo_rollout_lean_sec = _score_live_lean_batch(
        grpo_task_specs,
        [online_rollout_map[s.task_id] for s in grpo_task_specs],
        tool_calls=1,
    )

    # Build true on-policy GRPO training groups strictly from non-zero-variance groups with verified winners!
    _tactic_scan_re = re.compile(r"\b(omega|simp|dsimp|induction|cases|rcases|unfold|rw|have|exact|refine|rfl|decide|constructor|split|calc)\b")
    grpo_samples: list[dict[str, Any]] = []
    grpo_grouped_indices: list[list[int]] = []
    tactic_ref_counts: Counter[str] = Counter()
    online_total_rollouts = 0
    online_verified_rollouts = 0
    online_partial_rollouts = 0
    online_zero_rollouts = 0
    online_zero_escape_breaches = 0
    online_groups_all_pass = 0
    online_groups_all_fail = 0
    online_groups_active = 0
    online_active_by_tier: Counter[str] = Counter()
    online_verified_by_tier: Counter[str] = Counter()
    grpo_skipped_long = 0

    for raw_t, spec, p_str, sc_g, ex_g in zip(
        grpo_tasks_raw, grpo_task_specs, grpo_rendered, online_scores, online_extracted
    ):
        raw_cands = online_rollout_map[spec.task_id]
        rewards: list[float] = []
        clean_cands: list[tuple[str, str, float]] = []
        for c_raw, sc, ex_body in zip(raw_cands, sc_g, ex_g):
            online_total_rollouts += 1
            rew = float(sc.reward)
            if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                full_src = (
                    (spec.prelude_code.strip() + "\n\n" if spec.prelude_code.strip() else "")
                    + (ex_body if ex_body.lstrip().startswith(("theorem ", "lemma ")) else f"{spec.theorem_signature} :=\n{ex_body}")
                )
                ax_line = (
                    f"'{spec.theorem_name}' depends on axioms: [{', '.join(sc.verdict.observed_axioms)}]\n"
                    if sc.verdict.observed_axioms
                    else f"'{spec.theorem_name}' does not depend on any axioms\n"
                )
                ze_v = audit_pure_init_zero_escape(full_src, print_axioms_output=ax_line, target_decl=spec.theorem_name)
                if not ze_v.passed:
                    online_zero_escape_breaches += 1
                    rew = 0.0
                else:
                    online_verified_rollouts += 1
                    online_verified_by_tier[spec.tier] += 1
            elif rew > 0.0:
                online_partial_rollouts += 1
            else:
                online_zero_rollouts += 1
            rewards.append(rew)
            clean_cands.append((strip_stage3_special_stops(c_raw), ex_body, rew))

        has_ver = any(r >= 1.0 for r in rewards)
        has_nonver = any(r < 1.0 for r in rewards)
        mean_r = sum(rewards) / float(max(1, len(rewards)))
        var_r = sum((r - mean_r) ** 2 for r in rewards) / float(max(1, len(rewards)))
        std_r = math.sqrt(var_r)

        if has_ver and (not has_nonver):
            online_groups_all_pass += 1
            continue
        if (not has_ver) or std_r <= 1e-4:
            online_groups_all_fail += 1
            continue

        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        err_p = _check_gemma4_bos_strict(p_ids, vocab_size=vocab_size)
        bos_checked += 1
        if err_p is not None:
            bos_violations.append(f"grpo_p[{spec.task_id}]: {err_p}")
            raise RuntimeError(f"G4 BOSGuard violation on grpo_p[{spec.task_id}]: {err_p}")

        g_idxs: list[int] = []
        std_scale = min(1.0, std_r / 0.25)
        for c_clean, ex_body, rew in clean_cands:
            if not c_clean.strip():
                continue
            comp_str = c_clean.strip() + "<turn|>\n"
            c_ids = [tid for tid in tokenizer(comp_str, add_special_tokens=False)["input_ids"] if tid != 2]
            if len(c_ids) < 4:
                continue
            full_ids = p_ids + c_ids
            if len(full_ids) > grpo_max_seq_len:
                grpo_skipped_long += 1
                continue
            err_f = _check_gemma4_bos_strict(full_ids, vocab_size=vocab_size)
            bos_checked += 1
            if err_f is not None:
                bos_violations.append(f"grpo_f[{spec.task_id}]: {err_f}")
                raise RuntimeError(f"G4 BOSGuard violation on grpo_f[{spec.task_id}]: {err_f}")
            raw_adv = (rew - mean_r) / max(1e-6, std_r)
            adv_eff = max(-2.5, min(2.5, raw_adv * std_scale))
            tacs = _tactic_scan_re.findall(ex_body or c_clean)
            if rew >= 1.0:
                tactic_ref_counts.update(tacs)
            tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in c_ids]
            g_idxs.append(len(grpo_samples))
            grpo_samples.append(
                {
                    "task_id": spec.task_id,
                    "tier": spec.tier,
                    "full_ids": full_ids,
                    "prompt_len": len(p_ids),
                    "tok_strs": tok_strs,
                    "reward": rew,
                    "adv_eff": adv_eff,
                    "tactics": tacs,
                }
            )
        if len(g_idxs) >= 2 and any(grpo_samples[i]["reward"] >= 1.0 for i in g_idxs) and any(grpo_samples[i]["reward"] < 1.0 for i in g_idxs):
            grpo_grouped_indices.append(g_idxs)
            online_groups_active += 1
            online_active_by_tier[spec.tier] += 1

    if not tactic_ref_counts:
        tactic_ref_counts.update({"omega": 10, "simp": 10, "induction": 10, "rw": 10, "exact": 10})

    print(
        f"[OnlineGRPO_rollouts] tasks={len(grpo_task_specs)} rollouts={online_total_rollouts} "
        f"verified={online_verified_rollouts} ({dict(sorted(online_verified_by_tier.items()))}) "
        f"partial={online_partial_rollouts} active_groups={online_groups_active} ({dict(sorted(online_active_by_tier.items()))}) "
        f"all_pass={online_groups_all_pass} all_fail={online_groups_all_fail} "
        f"gen={grpo_rollout_gen_sec}s lean={grpo_rollout_lean_sec}s",
        flush=True,
    )

    def _compute_completion_logps_and_entropy(
        model_ref: Any, full_ids: list[int], p_len: int, *, need_entropy: bool
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        out = model_ref(input_ids=inp, use_cache=False)
        sl_logits = out.logits[0, p_len - 1 : len(full_ids) - 1, :].float()
        targets = inp[0, p_len : len(full_ids)]
        nonfinite_logits = int((~torch.isfinite(sl_logits)).sum().item())
        log_probs = F.log_softmax(sl_logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if need_entropy:
            probs = torch.softmax(sl_logits, dim=-1)
            tok_ent = -torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs)).sum(dim=-1).clamp(min=0.0)
        else:
            tok_ent = torch.empty(0, device=dev)
        del inp, out, sl_logits, log_probs
        return tok_lp, tok_ent, nonfinite_logits

    grpo_steps_done = 0
    grpo_tokens_trained = 0
    grpo_skipped_nonfinite = 0
    grpo_time_cutoff_hit = False
    grpo_goodhart_halted = False
    grpo_goodhart_alarms = 0
    grpo_history: list[dict[str, Any]] = []
    grpo_max_qr_err, grpo_max_leak, grpo_max_rcos, grpo_max_eta, grpo_max_s_eta = 0.0, 0.0, 0.0, 0.0, 0.0
    grpo_clamp_hits = 0
    grpo_pre_ns_leak, grpo_post_ns_leak = 0.0, 0.0
    grpo_max_kl, grpo_max_tactic_kl = 0.0, 0.0
    grpo_min_ent = 10.0
    grpo_mean_ent_sum = 0.0
    grpo_ref_precompute_sec = 0.0
    grpo_train_wall = 0.0
    grpo_rollout_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    grpo_peak_alloc_gb: float | None = None
    grpo_actgra_init: dict[str, Any] = {"ran": False}
    pre_grpo_ent_probe: dict[str, Any] = {"ran": False}
    grpo_val_summary: dict[str, Any] = {"ran": False, "val_passed": 0, "by_tier_passed": {"T2": 0, "T3": 0, "T4": 0}}
    grpo_val_toks = 0
    grpo_retention: dict[str, Any] = {"ran": False, "tag": "post_phase_b_online_grpo_skipped"}
    protected_ent_penalties: list[float] = []
    active_beta_kl = grpo_beta_kl
    grpo_ckpt_dir = run_out_dir / "online_grpo_adapter"

    grpo_entry_elapsed_sec = round(time.monotonic() - t_container0, 2)
    grpo_entry_guard_limit_sec = round(grpo_time_cutoff_sec - 120.0, 2)
    enter_grpo, phase_b_skipped_reason, entry_time_cutoff_hit = resolve_phase_b_entry_guard(
        online_groups_active=online_groups_active,
        online_zero_escape_breaches=online_zero_escape_breaches,
        elapsed_sec=grpo_entry_elapsed_sec,
        grpo_time_cutoff_sec=grpo_time_cutoff_sec,
        entry_margin_sec=120.0,
    )
    if entry_time_cutoff_hit:
        grpo_time_cutoff_hit = True

    if enter_grpo:
        grpo_peft, grpo_layer_state, grpo_actgra_init = _attach_gauge_whitened_actgra_lora(
            sft_merged_model, stage_tag="phase_b_online_grpo", seed_offset=202
        )
        grpo_max_qr_err = float(grpo_actgra_init["init_max_qr_orth_err"])
        grpo_max_leak = float(grpo_actgra_init["init_max_nullspace_leak"])

        # Precompute ReferenceMode.ADAPTERS_OFF reference logps + exact pre-GRPO FP32 entropy audit!
        grpo_peft.eval()
        _set_use_cache(grpo_peft, False)
        t_ref0 = time.monotonic()
        probe_ents: list[float] = []
        probe_nonfinite_logits = 0
        with grpo_peft.disable_adapter(), torch.inference_mode():
            for rec in grpo_samples:
                ref_lp, ref_ent, nf_cnt = _compute_completion_logps_and_entropy(
                    grpo_peft, rec["full_ids"], rec["prompt_len"], need_entropy=True
                )
                rec["ref_logp"] = ref_lp.detach().cpu()
                probe_nonfinite_logits += nf_cnt
                ent_vals = [float(x) for x in ref_ent.detach().cpu().tolist() if math.isfinite(float(x))]
                if ent_vals:
                    probe_ents.append(sum(ent_vals) / float(len(ent_vals)))
        grpo_ref_precompute_sec = round(time.monotonic() - t_ref0, 2)
        torch.cuda.empty_cache()
        if probe_ents:
            s_pe = sorted(probe_ents)
            pre_grpo_ent_probe = {
                "ran": True,
                "rollouts_probed": len(s_pe),
                "min_seq_mean_ent": round(s_pe[0], 5),
                "p50_seq_mean_ent": round(s_pe[len(s_pe) // 2], 5),
                "mean_seq_mean_ent": round(sum(s_pe) / float(len(s_pe)), 5),
                "max_seq_mean_ent": round(s_pe[-1], 5),
                "raw_nonfinite_logits": probe_nonfinite_logits,
            }
        print(f"[OnlineGRPO_ref] {len(grpo_samples)} rollouts in {grpo_ref_precompute_sec}s | ent_probe={pre_grpo_ent_probe}", flush=True)

        grpo_peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            grpo_peft.enable_input_require_grads()
        except Exception:
            emb = grpo_peft.get_input_embeddings()
            if emb is not None:
                emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
        grpo_peft.train()

        groups_per_step = max(2, int(round(grpo_eff_batch / float(max(1, grpo_group_size)))))
        grpo_params = [p for p in grpo_peft.parameters() if p.requires_grad]
        grpo_opt = torch.optim.AdamW(grpo_params, lr=grpo_lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.01)
        total_grpo_est = max(1, (len(grpo_grouped_indices) * grpo_epochs) // max(1, groups_per_step))
        grpo_warmup = max(2, min(6, total_grpo_est // 5))

        def _grpo_lr_at(step_i: int) -> float:
            if step_i < grpo_warmup:
                return grpo_lr * float(step_i + 1) / float(grpo_warmup)
            prog = float(step_i - grpo_warmup) / float(max(1, total_grpo_est - grpo_warmup))
            return (grpo_lr * 0.1) + (grpo_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        goodhart_gate = AntiGoodhartGate(
            GoodhartConfig(
                kl_cap=1.5, tactic_kl_cap=1.5, min_protected_entropy=0.05,
                beta_base=grpo_beta_kl, beta_max=0.5, max_consecutive_alarms=3,
            )
        )
        grpo_rng = random.Random(seed + 777)
        ema_is_ver_rate: float | None = None
        ema_is_proxy_mean: float | None = None
        t_grpo0 = time.monotonic()

        for ep in range(grpo_epochs):
            grp_order = list(range(len(grpo_grouped_indices)))
            grpo_rng.shuffle(grp_order)
            cursor = 0
            while cursor < len(grp_order):
                if (time.monotonic() - t_container0) > grpo_time_cutoff_sec:
                    grpo_time_cutoff_hit = True
                    print(f"[OnlineGRPO] frugal time guard halting cleanly at step {grpo_steps_done}", flush=True)
                    break
                g_slice = grp_order[cursor : cursor + groups_per_step]
                cursor += groups_per_step
                b_idxs = [si for gi in g_slice for si in grpo_grouped_indices[gi]]
                if len(b_idxs) < 2:
                    continue

                lr_now = _grpo_lr_at(grpo_steps_done)
                for pg in grpo_opt.param_groups:
                    pg["lr"] = lr_now
                grpo_opt.zero_grad(set_to_none=True)

                step_loss, step_kl, step_ent, step_clip = 0.0, 0.0, 0.0, 0.0
                is_w_sum, is_ver_w_sum, is_proxy_w_sum = 0.0, 0.0, 0.0
                step_tactic_obs: Counter[str] = Counter()
                valid_cnt = 0

                for idx_s in b_idxs:
                    rec = grpo_samples[idx_s]
                    cur_lp, cur_ent, _nf = _compute_completion_logps_and_entropy(
                        grpo_peft, rec["full_ids"], rec["prompt_len"], need_entropy=True
                    )
                    ref_lp = rec["ref_logp"].to(device=dev, dtype=torch.float32)
                    adv = float(rec["adv_eff"])
                    grpo_tokens_trained += int(cur_lp.numel())

                    mean_log_r = float((cur_lp.detach() - ref_lp).mean().clamp(-1.6, 1.6).item())
                    w_is = math.exp(mean_log_r)
                    is_w_sum += w_is
                    if rec["reward"] >= 1.0:
                        is_ver_w_sum += w_is
                        step_tactic_obs.update(rec["tactics"])
                    else:
                        is_proxy_w_sum += w_is * float(rec["reward"])

                    cur_ent_safe = torch.nan_to_num(cur_ent.detach(), nan=0.0, posinf=10.0, neginf=0.0).clamp(min=0.0)
                    ent_list = cur_ent_safe.cpu().tolist()
                    keep_mask_bool = protected_token_entropy_mask(rec["tok_strs"], ent_list, top_entropy_quantile=0.50)
                    keep_mask = torch.tensor(keep_mask_bool, dtype=torch.float32, device=dev)
                    if grpo_steps_done == 0 or grpo_steps_done % 5 == 0:
                        protected_ent_penalties.append(protected_token_entropy_penalty(rec["tok_strs"], ent_list))

                    log_ratio = (cur_lp - ref_lp).clamp(-4.0, 4.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - grpo_clip_eps, 1.0 + grpo_clip_eps)
                    surr = -torch.minimum(ratio * adv, clipped * adv)
                    delta_kl = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                    kl_tok = torch.exp(delta_kl) - delta_kl - 1.0
                    tok_w = 0.5 + 0.5 * keep_mask
                    seq_loss = ((surr + active_beta_kl * kl_tok) * tok_w).sum() / tok_w.sum().clamp(min=1.0)
                    if bool(torch.isfinite(seq_loss).item()):
                        (seq_loss / float(len(b_idxs))).backward()
                        step_loss += float(seq_loss.detach().item()) / float(len(b_idxs))
                        step_kl += float(kl_tok.detach().mean().item()) / float(len(b_idxs))
                        prot_den = float(keep_mask.sum().item())
                        prot_ent = (
                            float((cur_ent_safe * keep_mask).sum().item()) / prot_den
                            if prot_den > 0.0
                            else float(cur_ent_safe.mean().item())
                        )
                        step_ent += prot_ent / float(len(b_idxs))
                        step_clip += float(((ratio - 1.0).abs() > grpo_clip_eps).float().mean().item()) / float(len(b_idxs))
                        valid_cnt += 1
                    del cur_lp, cur_ent, ref_lp, cur_ent_safe, keep_mask, seq_loss

                if valid_cnt == 0:
                    grpo_opt.zero_grad(set_to_none=True)
                    continue
                if any(p.grad is not None and (not bool(torch.isfinite(p.grad).all().item())) for p in grpo_params):
                    grpo_skipped_nonfinite += 1
                    grpo_opt.zero_grad(set_to_none=True)
                    continue
                grad_norm = float(torch.nn.utils.clip_grad_norm_(grpo_params, 1.0).item())
                if not math.isfinite(grad_norm):
                    grpo_skipped_nonfinite += 1
                    grpo_opt.zero_grad(set_to_none=True)
                    continue

                grpo_opt.step()
                proj_m = _post_step_gauge_project(grpo_layer_state, measure_ns_once=(grpo_pre_ns_leak == 0.0))
                grpo_max_qr_err = max(grpo_max_qr_err, proj_m["max_qr_orth_err"])
                grpo_max_leak = max(grpo_max_leak, proj_m["max_nullspace_leak"])
                grpo_max_rcos = max(grpo_max_rcos, proj_m["max_radial_cos"])
                grpo_max_eta = max(grpo_max_eta, proj_m["max_eta_post"])
                grpo_max_s_eta = max(grpo_max_s_eta, proj_m["max_s_eta"])
                grpo_clamp_hits += int(proj_m["weft_clamp_hits"])
                if grpo_pre_ns_leak == 0.0 and proj_m["pre_ns_bf16_leak"] > 0.0:
                    grpo_pre_ns_leak = proj_m["pre_ns_bf16_leak"]
                    grpo_post_ns_leak = proj_m["post_ns_dgs_leak"]

                grpo_steps_done += 1
                tactic_kl = compute_tactic_kl(step_tactic_obs or tactic_ref_counts, tactic_ref_counts)
                ver_rate_cur = is_ver_w_sum / max(1e-6, is_w_sum)
                proxy_mean_cur = is_proxy_w_sum / max(1e-6, is_w_sum)
                if ema_is_ver_rate is None or ema_is_proxy_mean is None:
                    ema_is_ver_rate, ema_is_proxy_mean = ver_rate_cur, proxy_mean_cur
                else:
                    ema_is_ver_rate = 0.80 * ema_is_ver_rate + 0.20 * ver_rate_cur
                    ema_is_proxy_mean = 0.80 * ema_is_proxy_mean + 0.20 * proxy_mean_cur
                gh_dec = goodhart_gate.observe(
                    GoodhartStepMetrics(
                        step=grpo_steps_done,
                        true_verified_rate=min(1.0, max(0.0, ema_is_ver_rate)),
                        proxy_tiebreak_mean=min(0.20, max(0.0, ema_is_proxy_mean)),
                        policy_kl_vs_ref=max(0.0, step_kl),
                        protected_token_entropy=max(0.0, step_ent),
                        tactic_dist_kl=max(0.0, tactic_kl),
                    )
                )
                if gh_dec.alarm_fired:
                    grpo_goodhart_alarms += 1
                    active_beta_kl = gh_dec.recommended_beta
                grpo_max_kl = max(grpo_max_kl, step_kl)
                grpo_min_ent = min(grpo_min_ent, step_ent)
                grpo_mean_ent_sum += step_ent
                grpo_max_tactic_kl = max(grpo_max_tactic_kl, tactic_kl)

                rec_g = {
                    "step": grpo_steps_done,
                    "epoch": ep + 1,
                    "loss": round(step_loss, 5),
                    "kl": round(step_kl, 5),
                    "entropy": round(step_ent, 5),
                    "tactic_kl": round(tactic_kl, 5),
                    "clip_frac": round(step_clip, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(lr_now, 8),
                    "beta_kl": round(active_beta_kl, 5),
                    "goodhart_action": gh_dec.action,
                }
                grpo_history.append(rec_g)
                print(
                    f"[OnlineGRPO] step={grpo_steps_done} ep={ep+1} loss={rec_g['loss']:.4f} "
                    f"kl={rec_g['kl']:.5f} ent={rec_g['entropy']:.4f} tkl={rec_g['tactic_kl']:.4f} "
                    f"beta={active_beta_kl:.4f} gh={gh_dec.action} qr={grpo_max_qr_err:.2e} leak={grpo_max_leak:.2e}",
                    flush=True,
                )
                if gh_dec.action in ("HALT_GOODHART", "HALT_ZERO_ESCAPE"):
                    grpo_goodhart_halted = True
                    print(f"[OnlineGRPO] AntiGoodhartGate triggered {gh_dec.action}: {gh_dec.codes}", flush=True)
                    break
            if grpo_time_cutoff_hit or grpo_goodhart_halted:
                break

        grpo_train_wall = round(time.monotonic() - t_grpo0, 2)
        grpo_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

        grpo_ckpt_dir.mkdir(parents=True, exist_ok=True)
        grpo_peft.save_pretrained(str(grpo_ckpt_dir))
        tokenizer.save_pretrained(str(grpo_ckpt_dir))
        cache_vol.commit()

        del grpo_opt, grpo_layer_state, grpo_params
        grpo_peft.gradient_checkpointing_disable()
        grpo_peft.eval()

        # Evaluate Online GRPO on exact same disjoint 30-task val split + neutral retention BEFORE selecting!
        grpo_retention = {**_eval_neutral_retention(grpo_peft, "post_phase_b_online_grpo"), "ran": True}
        grpo_val_summary, grpo_val_toks = _eval_validation_split(grpo_peft, "phase_b_online_grpo")
        grpo_ret_drop_pp = round((base_retention["token_top1_acc"] - grpo_retention["token_top1_acc"]) * 100.0, 2)

        selected_stage, selection_reason = _select_checkpoint_prereg(
            grpo_active_groups=online_groups_active,
            grpo_steps_completed=grpo_steps_done,
            grpo_goodhart_halted=grpo_goodhart_halted,
            grpo_zero_escape_violations=online_zero_escape_breaches,
            sft_val_passed=int(sft_val_summary["val_passed"]),
            sft_val_t2_passed=int(sft_val_summary["by_tier_passed"].get("T2", 0)),
            grpo_val_passed=int(grpo_val_summary["val_passed"]),
            grpo_val_t2_passed=int(grpo_val_summary["by_tier_passed"].get("T2", 0)),
            grpo_retention_top1_drop_pp=grpo_ret_drop_pp,
        )
        if selected_stage == "online_grpo":
            final_model = grpo_peft.merge_and_unload()
            final_retention = grpo_retention
        else:
            # Cleanly unload GRPO adapter without merging -> exact unmodified Phase-A SFT weights!
            final_model = grpo_peft.unload()
            final_retention = sft_retention
        if hasattr(final_model, "peft_config"):
            delattr(final_model, "peft_config")
        del grpo_peft
        gc.collect()
        torch.cuda.empty_cache()
    else:
        selected_stage, selection_reason = _select_checkpoint_prereg(
            grpo_active_groups=online_groups_active,
            grpo_steps_completed=0,
            grpo_goodhart_halted=False,
            grpo_zero_escape_violations=online_zero_escape_breaches,
            sft_val_passed=int(sft_val_summary["val_passed"]),
            sft_val_t2_passed=int(sft_val_summary["by_tier_passed"].get("T2", 0)),
            grpo_val_passed=0,
            grpo_val_t2_passed=0,
            grpo_retention_top1_drop_pp=0.0,
        )
        final_model = sft_merged_model
        final_retention = sft_retention

    grpo_phase = nvml.mark_phase_end("phase_b_online_grpo")
    print(
        f"[CHECKPOINT_SELECT] selected={selected_stage} reason={selection_reason} "
        f"(sft_val={sft_val_summary['val_passed']}/30 t2={sft_val_summary['by_tier_passed'].get('T2',0)}, "
        f"grpo_val={grpo_val_summary.get('val_passed',0)}/30 t2={grpo_val_summary.get('by_tier_passed',{}).get('T2',0)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. PHASE C: Full Held-Out 120-Theorem Live Lean 4.36.0 Evaluation
    #    (pass@1, pass@4 @ T=0.7, Riccati K=2 REPL + P385 Zero-Escape + AntiDoom).
    # ------------------------------------------------------------------
    nvml.mark_phase_start("phase_c_eval_t1")
    t1_greedy_map, t1_greedy_toks, t1_greedy_sec = _generate_tier_bucketed(
        final_model, eval_tasks_raw, eval_t1_rendered, do_sample=False, gen_seed=seed
    )
    t1_sample_map, t1_sample_toks, t1_sample_sec = _generate_tier_bucketed(
        final_model, eval_tasks_raw, eval_t1_rendered, do_sample=True,
        num_return_sequences=3, temperature=eval_sample_temp, top_p=0.95, top_k=64, gen_seed=seed + 1000,
    )
    t1_completions: dict[str, list[str]] = {
        str(t["task_id"]): [t1_greedy_map[str(t["task_id"])][0], *t1_sample_map[str(t["task_id"])]]
        for t in eval_tasks_raw
    }
    t1_scores, t1_extracted, t1_lean_sec = _score_live_lean_batch(
        eval_task_specs, [t1_completions[s.task_id] for s in eval_task_specs], tool_calls=1
    )
    eval_t1_phase = nvml.mark_phase_end("phase_c_eval_t1")

    t1_pass1_ids: set[str] = set()
    t1_pass4_ids: set[str] = set()
    unique_proofs_sum = 0
    for spec, sc_g, ex_g in zip(eval_task_specs, t1_scores, t1_extracted):
        unique_proofs_sum += len({e.strip() for e in ex_g if e.strip()})
        if sc_g[0].verdict.passed and not sc_g[0].verdict.forbidden_axioms:
            t1_pass1_ids.add(spec.task_id)
        if any(s.verdict.passed and not s.verdict.forbidden_axioms for s in sc_g):
            t1_pass4_ids.add(spec.task_id)
    mean_unique_t1_proofs = round(unique_proofs_sum / float(len(eval_task_specs)), 3)
    print(
        f"[Eval_T1] pass@1={len(t1_pass1_ids)}/120 pass@4={len(t1_pass4_ids)}/120 "
        f"mean_unique_proofs={mean_unique_t1_proofs}/4 "
        f"greedy={t1_greedy_sec}s ({t1_greedy_toks} tok) samp={t1_sample_sec}s ({t1_sample_toks} tok) lean={t1_lean_sec}s",
        flush=True,
    )

    nvml.mark_phase_start("phase_c_eval_t2")
    t2_items: list[dict[str, Any]] = []
    t2_rendered: list[str] = []
    t2_guard_passed = 0
    # Classifies Turn-1 compiler diagnostics fed into K=2 repair (all 82 failed Turn-1 tasks, incl. Turn-2 rescues).
    t2_error_classes: Counter[str] = Counter()

    for t, spec, sc_g, ex_g in zip(eval_tasks_raw, eval_task_specs, t1_scores, t1_extracted):
        if spec.task_id in t1_pass1_ids:
            continue
        prior_att = ex_g[0] if ex_g[0].strip() else strip_stage3_special_stops(t1_completions[spec.task_id][0])
        diag = sc_g[0].verdict.error_diagnostic or "Lean 4.36.0 elaboration failed."
        # Fail-closed: build_structured_k2_repair_plan raises ValueError if graph_init_guard fails.
        plan = build_structured_k2_repair_plan(
            spec.theorem_signature, prior_att, diag,
            context=spec.prelude_code, tier=spec.tier, include_cheatsheet=True, prompt_style=prompt_style,
        )
        if plan.guard.passed:
            t2_guard_passed += 1
        t2_error_classes[plan.diagnostic.error_class] += 1
        r_txt, _ = _render_prompt_and_bos(plan.messages, f"eval_t2_{spec.task_id}")
        t2_items.append(t)
        t2_rendered.append(r_txt)

    t2_completions: dict[str, str] = {}
    t2_toks, t2_gen_sec, t2_lean_sec = 0, 0.0, 0.0
    t2_scores_by_id: dict[str, Any] = {}
    t2_extracted_by_id: dict[str, str] = {}
    t2_pass_ids: set[str] = set()

    if t2_items:
        t2_map, t2_toks, t2_gen_sec = _generate_tier_bucketed(
            final_model, t2_items, t2_rendered, do_sample=False, gen_seed=2042
        )
        t2_completions = {tid: cands[0] for tid, cands in t2_map.items()}
        t2_specs = [spec for spec in eval_task_specs if spec.task_id in t2_completions]
        t2_sc, t2_ex, t2_lean_sec = _score_live_lean_batch(
            t2_specs, [[t2_completions[s.task_id]] for s in t2_specs], tool_calls=2
        )
        for spec, sc_g, ex_g in zip(t2_specs, t2_sc, t2_ex):
            t2_scores_by_id[spec.task_id] = sc_g[0]
            t2_extracted_by_id[spec.task_id] = ex_g[0]
            if sc_g[0].verdict.passed and not sc_g[0].verdict.forbidden_axioms:
                t2_pass_ids.add(spec.task_id)

    eval_t2_phase = nvml.mark_phase_end("phase_c_eval_t2")
    k2_repl_ids = t1_pass1_ids | t2_pass_ids
    combined_p4_k2_ids = t1_pass4_ids | t2_pass_ids
    by_tier_k2 = {t: sum(1 for x in k2_repl_ids if f"_{t}_" in x) for t in ("T1", "T2", "T3", "T4")}
    print(
        f"[Eval_T2] K=2_REPL={len(k2_repl_ids)}/120 (+{len(t2_pass_ids)} rescued; {by_tier_k2}; "
        f"p4|k2={len(combined_p4_k2_ids)}/120) guard_ok={t2_guard_passed}/{len(t2_items)} "
        f"gen={t2_gen_sec}s ({t2_toks} tok) lean={t2_lean_sec}s",
        flush=True,
    )

    # 100% P385 Zero-Escape + P390 AntiDoom Audit across all eval proofs!
    antidoom = AntiDoomTacticGuard()
    zero_escape_audited, zero_escape_passed = 0, 0
    zero_escape_failures: list[dict[str, Any]] = []
    antidoom_total_checked, antidoom_triggers_total, antidoom_fp_on_verified = 0, 0, 0

    for spec, sc_g, ex_g in zip(eval_task_specs, t1_scores, t1_extracted):
        for sc, ex in zip(sc_g, ex_g):
            antidoom_total_checked += 1
            if antidoom.check(ex).is_doom_loop:
                antidoom_triggers_total += 1
                if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                    antidoom_fp_on_verified += 1
            if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                zero_escape_audited += 1
                full_src = (
                    (spec.prelude_code.strip() + "\n\n" if spec.prelude_code.strip() else "")
                    + (ex if ex.lstrip().startswith(("theorem ", "lemma ")) else f"{spec.theorem_signature} :=\n{ex}")
                )
                ax_line = (
                    f"'{spec.theorem_name}' depends on axioms: [{', '.join(sc.verdict.observed_axioms)}]\n"
                    if sc.verdict.observed_axioms
                    else f"'{spec.theorem_name}' does not depend on any axioms\n"
                )
                ze_v = audit_pure_init_zero_escape(full_src, print_axioms_output=ax_line, target_decl=spec.theorem_name)
                if ze_v.passed:
                    zero_escape_passed += 1
                else:
                    zero_escape_failures.append({"task_id": spec.task_id, "turn": 1, "codes": list(ze_v.rejection_codes)})

    t1_ex_by_id = {s.task_id: ex[0] for s, ex in zip(eval_task_specs, t1_extracted)}
    for spec in eval_task_specs:
        if spec.task_id not in t2_scores_by_id:
            continue
        sc = t2_scores_by_id[spec.task_id]
        ex = t2_extracted_by_id[spec.task_id]
        antidoom_total_checked += 1
        if antidoom.check(ex, prior_attempt=t1_ex_by_id.get(spec.task_id, "")).is_doom_loop:
            antidoom_triggers_total += 1
            if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                antidoom_fp_on_verified += 1
        if sc.verdict.passed and not sc.verdict.forbidden_axioms:
            zero_escape_audited += 1
            full_src = (
                (spec.prelude_code.strip() + "\n\n" if spec.prelude_code.strip() else "")
                + (ex if ex.lstrip().startswith(("theorem ", "lemma ")) else f"{spec.theorem_signature} :=\n{ex}")
            )
            ax_line = (
                f"'{spec.theorem_name}' depends on axioms: [{', '.join(sc.verdict.observed_axioms)}]\n"
                if sc.verdict.observed_axioms
                else f"'{spec.theorem_name}' does not depend on any axioms\n"
            )
            ze_v = audit_pure_init_zero_escape(full_src, print_axioms_output=ax_line, target_decl=spec.theorem_name)
            if ze_v.passed:
                zero_escape_passed += 1
            else:
                zero_escape_failures.append({"task_id": spec.task_id, "turn": 2, "codes": list(ze_v.rejection_codes)})

    # Live Riccati hidden-state contraction [h_0, h_1, h_2] (separating k=1 sentinels vs measured k=2!)
    nvml.mark_phase_start("riccati_hidden")
    final_lm = _find_language_model(final_model)

    def _extract_pooled_h(
        texts: list[str], bs: int = 8, tag: str = "riccati", max_length: int = riccati_pool_max_length
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        nonlocal bos_checked
        captured: list[torch.Tensor] = []
        active_m: list[torch.Tensor] = []

        def _hk(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: Any) -> None:
            h = (out[0] if isinstance(out, tuple) else out).detach().float()
            mask = active_m[-1].unsqueeze(-1).float()
            captured.append(((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu())

        sanitized_seqs: list[list[int]] = []
        untrimmed_lens: list[int] = []
        truncated_flags: list[bool] = []
        for idx, txt in enumerate(texts):
            untrimmed_ids = tokenizer(txt, truncation=False, add_special_tokens=False)["input_ids"]
            untrimmed_lens.append(len(untrimmed_ids))
            truncated_flags.append(len(untrimmed_ids) > max_length)
            raw_ids = untrimmed_ids[:max_length]
            clean_ids = ([raw_ids[0]] + [tid for tid in raw_ids[1:] if tid != 2]) if raw_ids else raw_ids
            bos_err = _check_gemma4_bos_strict(clean_ids, vocab_size=vocab_size)
            bos_checked += 1
            if bos_err is not None:
                bos_violations.append(f"{tag}_{idx}: {bos_err}")
                raise RuntimeError(f"G4 BOSGuard violation on {tag}_{idx}: {bos_err}")
            sanitized_seqs.append(clean_ids)

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        target_m = getattr(final_lm, "norm", None) or final_lm.layers[-1]
        h_reg = target_m.register_forward_hook(_hk)
        final_model.eval()
        _set_use_cache(final_model, False)
        try:
            with torch.inference_mode():
                for st in range(0, len(sanitized_seqs), bs):
                    batch_seqs = sanitized_seqs[st : st + bs]
                    max_l = max(len(s) for s in batch_seqs)
                    inp_t = torch.tensor([[pad_id] * (max_l - len(s)) + s for s in batch_seqs], dtype=torch.long, device=dev)
                    msk_t = torch.tensor([[0] * (max_l - len(s)) + [1] * len(s) for s in batch_seqs], dtype=torch.long, device=dev)
                    active_m.append(msk_t)
                    _ = final_model(input_ids=inp_t, attention_mask=msk_t, use_cache=False)
                    del inp_t, msk_t
        finally:
            h_reg.remove()
        all_v = torch.cat(captured, dim=0)
        stats = {
            "max_length": max_length,
            "untrimmed_lens": untrimmed_lens,
            "truncated_flags": truncated_flags,
            "truncated_count": sum(1 for fl in truncated_flags if fl),
            "min_untrimmed_token_len": min(untrimmed_lens) if untrimmed_lens else 0,
            "max_untrimmed_token_len": max(untrimmed_lens) if untrimmed_lens else 0,
        }
        return [all_v[i] for i in range(all_v.shape[0])], stats

    h0_texts = eval_t1_rendered
    h1_texts: list[str] = []
    h2_texts: list[str] = []
    for p_txt, spec, sc_g, ex_g in zip(eval_t1_rendered, eval_task_specs, t1_scores, t1_extracted):
        d1 = sanitize_lean_diagnostic(sc_g[0].verdict.error_diagnostic, max_chars=200) if not sc_g[0].verdict.passed else "VERIFIED"
        h1_texts.append(f"{p_txt}{ex_g[0]}\n-- {d1}")
        if spec.task_id in t2_scores_by_id:
            sc2 = t2_scores_by_id[spec.task_id]
            d2 = sanitize_lean_diagnostic(sc2.verdict.error_diagnostic, max_chars=200) if not sc2.verdict.passed else "VERIFIED"
            h2_texts.append(f"{p_txt}{t2_extracted_by_id[spec.task_id]}\n-- {d2}")
        else:
            h2_texts.append(h1_texts[-1])

    h0_v, h0_stats = _extract_pooled_h(h0_texts, bs=8, tag="riccati_h0", max_length=riccati_pool_max_length)
    h1_v, h1_stats = _extract_pooled_h(h1_texts, bs=8, tag="riccati_h1", max_length=riccati_pool_max_length)
    h2_v, h2_stats = _extract_pooled_h(h2_texts, bs=8, tag="riccati_h2", max_length=riccati_pool_max_length)
    riccati_ctrl = RiccatiHaltController(min_k=2, max_k=5, tau_res=0.08, tau_cos=0.985, rho_limit=0.618)
    riccati_contractive, riccati_k1_sentinels, riccati_measured_contractive = 0, 0, 0
    riccati_non_k1_prompt_truncated = 0
    riccati_rhos: list[float] = []
    riccati_measured_rhos: list[float] = []
    riccati_reasons: Counter[str] = Counter()
    for i, (spec, sc_g) in enumerate(zip(eval_task_specs, t1_scores)):
        r1 = float(sc_g[0].reward)
        r2 = float(t2_scores_by_id[spec.task_id].reward) if spec.task_id in t2_scores_by_id else r1
        dec = riccati_ctrl.evaluate_repl_turns([r1, r2], [h0_v[i], h1_v[i], h2_v[i]])
        riccati_reasons[dec.reason] += 1
        if dec.contraction_ok:
            riccati_contractive += 1
        if dec.rho_hat is not None and math.isfinite(dec.rho_hat):
            riccati_rhos.append(dec.rho_hat)
        if dec.halted_at_k == 1 and dec.reason == "VERIFIED_EARLY_HALT":
            riccati_k1_sentinels += 1
        else:
            if h0_stats["untrimmed_lens"][i] >= riccati_pool_max_length:
                riccati_non_k1_prompt_truncated += 1
            if dec.contraction_ok:
                riccati_measured_contractive += 1
            if dec.rho_hat is not None and math.isfinite(dec.rho_hat):
                riccati_measured_rhos.append(dec.rho_hat)
    riccati_phase = nvml.mark_phase_end("riccati_hidden")

    # Hardware, VRAM, NVML Energy, & Spend Accounting!
    overall_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    overall_peak_res_gb = round(torch.cuda.max_memory_reserved(dev) / (1024**3), 3)
    total_tokens_accounted = (
        sft_tokens_trained
        + sft_val_toks
        + grpo_rollout_gen_toks
        + grpo_tokens_trained
        + grpo_val_toks
        + t1_greedy_toks
        + t1_sample_toks
        + t2_toks
    )
    nvml_summary = nvml.stop_and_summarize(total_tokens_accounted)
    vram_total_gb = round(nvml_summary["vram_total_mib"] / 1024.0, 3) if nvml_summary["vram_total_mib"] > 0 else 140.4
    free_vram_headroom_gb = round(vram_total_gb - overall_peak_alloc_gb, 3)
    container_wall_sec = round(time.monotonic() - t_container0, 2)
    est_modal_cost_usd = round((container_wall_sec / 3600.0) * H200_HOURLY_USD, 4)

    modal_parity_anchor = {
        "pass1_passed": len(t1_pass1_ids),
        "pass4_passed": len(t1_pass4_ids),
        "pass_k2_repl_passed": len(k2_repl_ids),
        "turn2_rescued": len(t2_pass_ids),
        "combined_pass4_or_k2_passed": len(combined_p4_k2_ids),
        "pass1_task_ids": sorted(t1_pass1_ids),
        "pass4_task_ids": sorted(t1_pass4_ids),
        "k2_repl_task_ids": sorted(k2_repl_ids),
    }

    meta_out = {
        "experiment_id": "EXP-HALO-R4-T2-RECOVERY",
        "model_id": MODEL_ID,
        "selected_stage": selected_stage,
        "selection_reason": selection_reason,
        "sft_adapter_volume_path": f"/{RUN_OUTPUT_SUBDIR}/sft_adapter",
        "online_grpo_adapter_volume_path": f"/{RUN_OUTPUT_SUBDIR}/online_grpo_adapter" if grpo_steps_done > 0 else None,
        "container_wall_sec": container_wall_sec,
        "estimated_modal_cost_usd": est_modal_cost_usd,
        "modal_parity_anchor": modal_parity_anchor,
        "peak_vram_allocated_gb": overall_peak_alloc_gb,
        "free_vram_headroom_gb": free_vram_headroom_gb,
    }
    (run_out_dir / "round4_run_meta.json").write_text(json.dumps(meta_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cache_vol.commit()

    def _sample_history_unique(history: list[dict[str, Any]], max_points: int = 25) -> list[dict[str, Any]]:
        if not history:
            return []
        stride = max(1, len(history) // max_points)
        sampled = list(history[::stride])
        if sampled[-1]["step"] != history[-1]["step"]:
            sampled.append(history[-1])
        return sampled

    payload = {
        "schema": "wc_spec_round4_t2_recovery_modal_raw.v1",
        "experiment_id": "EXP-HALO-R4-T2-RECOVERY",
        "model_id": MODEL_ID,
        "image_uri": HALO_IMAGE_URI,
        "volume_name": MODAL_VOLUME_NAME,
        "adapter_volume_paths": {
            "sft_adapter": f"{MODAL_VOLUME_NAME}:/{RUN_OUTPUT_SUBDIR}/sft_adapter",
            "online_grpo_adapter": f"{MODAL_VOLUME_NAME}:/{RUN_OUTPUT_SUBDIR}/online_grpo_adapter" if grpo_steps_done > 0 else None,
        },
        "config": {
            "seed": seed,
            "prompt_style": prompt_style,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "frozen_prefix_layers": frozen_layers,
            "weft_eta_max": weft_eta_max,
            "sft_max_steps": sft_max_steps,
            "sft_eff_batch": sft_eff_batch,
            "sft_lr": sft_lr,
            "sft_max_seq_len": sft_max_seq_len,
            "grpo_group_size": grpo_group_size,
            "grpo_rollout_temp": grpo_rollout_temp,
            "grpo_epochs": grpo_epochs,
            "grpo_eff_batch": grpo_eff_batch,
            "grpo_lr": grpo_lr,
            "grpo_beta_kl": grpo_beta_kl,
            "grpo_clip_eps": grpo_clip_eps,
            "grpo_max_seq_len": grpo_max_seq_len,
            "eval_sample_temp": eval_sample_temp,
            "lean_workers": lean_workers,
            "sft_time_cutoff_sec": sft_time_cutoff_sec,
            "grpo_time_cutoff_sec": grpo_time_cutoff_sec,
        },
        "runtime_versions": {
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "lean_version": lean_version,
        },
        "preflight": {
            "r5_oracle": r5_oracle,
            "r5_zero_escape": r5_zero_escape,
            "r5_goodhart": r5_goodhart,
            "r5_antidoom": r5_antidoom,
            "manifest_check": manifest_check,
            "contamination_check": contam_check,
            "split_stats": split_stats,
            "phase_nvml": preflight_phase,
        },
        "bos_contract": {
            "checked": bos_checked,
            "violations": bos_violations,
            "scope": "prompt_training_retention_full_and_riccati_input_sequences",
        },
        "p3_zero_copy_bench": p3_metrics,
        "general_capability_retention": {
            "base_zero_shot": base_retention,
            "post_phase_a_sft": sft_retention,
            "post_phase_b_online_grpo": grpo_retention,
            "selected_final": final_retention,
            "sft_vs_base_top1_delta_pp": round((sft_retention["token_top1_acc"] - base_retention["token_top1_acc"]) * 100.0, 2),
            "grpo_vs_base_top1_delta_pp": (
                round((grpo_retention["token_top1_acc"] - base_retention["token_top1_acc"]) * 100.0, 2)
                if grpo_retention.get("ran") is True
                else None
            ),
            "final_vs_base_top1_delta_pp": round((final_retention["token_top1_acc"] - base_retention["token_top1_acc"]) * 100.0, 2),
            "final_vs_base_nll_delta": round(final_retention["mean_nll"] - base_retention["mean_nll"], 5),
        },
        "checkpoint_selection": {
            "selected_stage": selected_stage,
            "selection_reason": selection_reason,
            "sft_val": sft_val_summary,
            "online_grpo_val": grpo_val_summary,
        },
        "phase_a_sft": {
            "curriculum_stats": sft_curriculum_stats,
            "tokenized_examples": len(sft_items),
            "skipped_long": sft_skipped_long,
            "tier_seen_in_steps": dict(sorted(sft_tier_seen.items())),
            "target_steps": sft_target_steps,
            "steps_completed": sft_steps_done,
            "time_cutoff_hit": sft_time_cutoff_hit,
            "tokens_trained": sft_tokens_trained,
            "train_wall_sec": sft_train_wall,
            "tok_per_sec": round(sft_tokens_trained / max(1e-6, sft_train_wall), 1),
            "skipped_nonfinite_steps": sft_skipped_nonfinite,
            "loss_start": sft_history[0]["loss"] if sft_history else 0.0,
            "loss_end": sft_history[-1]["loss"] if sft_history else 0.0,
            "max_qr_orth_err": float(f"{sft_max_qr_err:.3e}"),
            "max_nullspace_leak": float(f"{sft_max_leak:.3e}"),
            "max_radial_cos": float(f"{sft_max_rcos:.3e}"),
            "max_eta_post": float(f"{sft_max_eta:.3e}"),
            "eta_cap_per_layer": float(f"{eta_cap_per_layer:.3e}"),
            "max_s_eta": float(f"{sft_max_s_eta:.3e}"),
            "weft_clamp_hits": sft_clamp_hits,
            "pre_ns_bf16_leak_live": float(f"{sft_pre_ns_leak:.3e}"),
            "post_ns_dgs_leak_live": float(f"{sft_post_ns_leak:.3e}"),
            "peak_vram_allocated_gb": sft_peak_alloc_gb,
            "actgra_init": sft_actgra_init,
            "history_sampled": _sample_history_unique(sft_history, 25),
            "phase_nvml": sft_phase,
            "val_phase_nvml": sft_val_phase,
        },
        "phase_b_online_grpo": {
            "online_rollout_stats": {
                "tasks": len(grpo_task_specs),
                "group_size": grpo_group_size,
                "temperature": grpo_rollout_temp,
                "total_rollouts": online_total_rollouts,
                "verified_rollouts": online_verified_rollouts,
                "verified_by_tier": dict(sorted(online_verified_by_tier.items())),
                "partial_rollouts": online_partial_rollouts,
                "zero_rollouts": online_zero_rollouts,
                "zero_escape_breaches": online_zero_escape_breaches,
                "groups_active": online_groups_active,
                "active_groups_by_tier": dict(sorted(online_active_by_tier.items())),
                "groups_all_pass": online_groups_all_pass,
                "groups_all_fail": online_groups_all_fail,
                "gen_sec": grpo_rollout_gen_sec,
                "output_tokens": grpo_rollout_gen_toks,
                "lean_verify_sec": grpo_rollout_lean_sec,
            },
            "pre_grpo_entropy_probe": pre_grpo_ent_probe,
            "rollouts_tokenized": len(grpo_samples),
            "skipped_long": grpo_skipped_long,
            "ref_precompute_sec": grpo_ref_precompute_sec,
            "steps_completed": grpo_steps_done,
            "time_cutoff_hit": grpo_time_cutoff_hit,
            "phase_b_skipped_reason": phase_b_skipped_reason,
            "entry_elapsed_sec": grpo_entry_elapsed_sec,
            "entry_guard_limit_sec": grpo_entry_guard_limit_sec,
            "tokens_trained": grpo_tokens_trained,
            "train_wall_sec": grpo_train_wall,
            "tok_per_sec": round(grpo_tokens_trained / max(1e-6, grpo_train_wall), 1) if grpo_train_wall > 0 else 0.0,
            "skipped_nonfinite_steps": grpo_skipped_nonfinite,
            "goodhart_alarms": grpo_goodhart_alarms,
            "goodhart_halted": grpo_goodhart_halted,
            "final_beta_kl": active_beta_kl,
            "max_policy_kl": round(grpo_max_kl, 5),
            "min_protected_entropy": round(grpo_min_ent if grpo_steps_done > 0 else 0.0, 5),
            "mean_protected_entropy": round(grpo_mean_ent_sum / float(max(1, grpo_steps_done)), 5) if grpo_steps_done > 0 else 0.0,
            "max_tactic_kl": round(grpo_max_tactic_kl, 5),
            "mean_protected_ent_penalty": round(sum(protected_ent_penalties) / float(max(1, len(protected_ent_penalties))), 5) if protected_ent_penalties else 0.0,
            "max_qr_orth_err": float(f"{grpo_max_qr_err:.3e}"),
            "max_nullspace_leak": float(f"{grpo_max_leak:.3e}"),
            "max_radial_cos": float(f"{grpo_max_rcos:.3e}"),
            "max_eta_post": float(f"{grpo_max_eta:.3e}"),
            "eta_cap_per_layer": float(f"{eta_cap_per_layer:.3e}"),
            "max_s_eta": float(f"{grpo_max_s_eta:.3e}"),
            "weft_clamp_hits": grpo_clamp_hits,
            "pre_ns_bf16_leak_live": float(f"{grpo_pre_ns_leak:.3e}"),
            "post_ns_dgs_leak_live": float(f"{grpo_post_ns_leak:.3e}"),
            "rollout_peak_vram_allocated_gb": grpo_rollout_peak_alloc_gb,
            "peak_vram_allocated_gb": grpo_peak_alloc_gb,
            "actgra_init": grpo_actgra_init,
            "history_sampled": _sample_history_unique(grpo_history, 25),
            "phase_nvml": grpo_phase,
        },
        "phase_c_eval_telemetry": {
            "turn1_greedy_sec": t1_greedy_sec,
            "turn1_greedy_tokens": t1_greedy_toks,
            "turn1_sample_sec": t1_sample_sec,
            "turn1_sample_tokens": t1_sample_toks,
            "turn1_lean_sec": t1_lean_sec,
            "mean_unique_turn1_proofs_per_task": mean_unique_t1_proofs,
            "turn1_phase_nvml": eval_t1_phase,
            "turn2_tasks": len(t2_items),
            "turn2_graph_init_guard_passed": t2_guard_passed,
            "turn2_error_class_histogram": dict(sorted(t2_error_classes.items())),
            "turn1_diagnostic_input_error_class_histogram_scope": "classifies_turn1_failures_fed_to_k2_repair_not_turn2_failures",
            "turn2_gen_sec": t2_gen_sec,
            "turn2_tokens": t2_toks,
            "turn2_lean_sec": t2_lean_sec,
            "turn2_phase_nvml": eval_t2_phase,
            "zero_escape_live_audit": {
                "passing_proofs_audited": zero_escape_audited,
                "passing_proofs_passed": zero_escape_passed,
                "failures": zero_escape_failures,
            },
            "antidoom_live_eval": {
                "proofs_checked": antidoom_total_checked,
                "doom_loops_flagged": antidoom_triggers_total,
                "false_positives_on_verified": antidoom_fp_on_verified,
            },
            "riccati_hidden_eval": {
                "tasks": len(eval_task_specs),
                "contractive_count": riccati_contractive,
                "contractive_rate": round(riccati_contractive / float(len(eval_task_specs)), 4),
                "mean_rho_hat": round(sum(riccati_rhos) / float(max(1, len(riccati_rhos))), 4),
                "k1_verified_sentinel_count": riccati_k1_sentinels,
                "measured_non_k1_tasks": len(eval_task_specs) - riccati_k1_sentinels,
                "measured_non_k1_contractive_count": riccati_measured_contractive,
                "measured_non_k1_contractive_rate": round(
                    riccati_measured_contractive / float(max(1, len(eval_task_specs) - riccati_k1_sentinels)), 4
                ),
                "measured_non_k1_mean_rho_hat": round(
                    sum(riccati_measured_rhos) / float(max(1, len(riccati_measured_rhos))), 4
                ) if riccati_measured_rhos else 0.0,
                "reasons": dict(sorted(riccati_reasons.items())),
                "truncation_max_length": riccati_pool_max_length,
                "h0_prompt_truncated_count": int(h0_stats["truncated_count"]),
                "h1_truncated_count": int(h1_stats["truncated_count"]),
                "h2_truncated_count": int(h2_stats["truncated_count"]),
                "non_k1_prompt_truncated_tasks": int(riccati_non_k1_prompt_truncated),
                "min_prompt_token_len": int(h0_stats["min_untrimmed_token_len"]),
                "max_prompt_token_len": int(h0_stats["max_untrimmed_token_len"]),
                "max_h2_token_len": int(h2_stats["max_untrimmed_token_len"]),
                "phase_nvml": riccati_phase,
            },
        },
        "modal_parity_anchor": modal_parity_anchor,
        "hardware_and_cost": {
            "gpu": nvml_summary["gpu_name"],
            "gpu_hourly_usd": H200_HOURLY_USD,
            "budget_cap_usd": BUDGET_CAP_USD,
            "container_wall_sec": container_wall_sec,
            "estimated_modal_cost_usd": est_modal_cost_usd,
            "vram_after_load_gb": vram_after_load_gb,
            "peak_vram_allocated_gb": overall_peak_alloc_gb,
            "peak_vram_reserved_gb": overall_peak_res_gb,
            "vram_total_gb": vram_total_gb,
            "free_vram_headroom_gb": free_vram_headroom_gb,
            "nvml": nvml_summary,
        },
        "turn1_completions": t1_completions,
        "turn2_completions": t2_completions,
    }
    raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    return base64.b64encode(gzip.compress(raw_bytes, compresslevel=6)).decode("ascii")


def _run_cpu_selftest() -> dict[str, Any]:
    """Zero-GPU local preflight verifying Round-04 config, BOS guard, selection rule, and eval bundle."""
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    from wc_spec.eval.fresh_lean_gen import benchmark_fingerprint, generate_multiseed_benchmark
    from wc_spec.stage3_data import EXPECTED_EVAL_BENCHMARK_FP, resolve_phase_b_entry_guard

    suite = generate_multiseed_benchmark(seeds=(42, 1337, 2026))
    fp = benchmark_fingerprint(suite)
    if fp != EXPECTED_EVAL_BENCHMARK_FP or len(suite) != 120:
        raise RuntimeError(f"Eval FP/count mismatch: {fp} len={len(suite)}")
    if _check_gemma4_bos_strict([2, 10, 20]) is not None:
        raise RuntimeError("Valid BOS sequence rejected")
    if _check_gemma4_bos_strict([10, 20]) is None:
        raise RuntimeError("Dropped BOS not caught")
    if _check_gemma4_bos_strict([2, 2, 10]) is None:
        raise RuntimeError("Double BOS not caught")
    if _check_gemma4_bos_strict([2, 10, 2]) is None:
        raise RuntimeError("Mid BOS not caught")
    st1, _ = _select_checkpoint_prereg(
        grpo_active_groups=10, grpo_steps_completed=4, grpo_goodhart_halted=False,
        grpo_zero_escape_violations=0, sft_val_passed=12, sft_val_t2_passed=4,
        grpo_val_passed=14, grpo_val_t2_passed=5, grpo_retention_top1_drop_pp=0.3,
    )
    st2, _ = _select_checkpoint_prereg(
        grpo_active_groups=10, grpo_steps_completed=4, grpo_goodhart_halted=True,
        grpo_zero_escape_violations=0, sft_val_passed=12, sft_val_t2_passed=4,
        grpo_val_passed=14, grpo_val_t2_passed=5, grpo_retention_top1_drop_pp=0.3,
    )
    st3, _ = _select_checkpoint_prereg(
        grpo_active_groups=10, grpo_steps_completed=4, grpo_goodhart_halted=False,
        grpo_zero_escape_violations=0, sft_val_passed=12, sft_val_t2_passed=4,
        grpo_val_passed=13, grpo_val_t2_passed=3, grpo_retention_top1_drop_pp=0.3,
    )
    if (st1, st2, st3) != ("online_grpo", "sft_fallback", "sft_fallback"):
        raise RuntimeError(f"Selection rule selftest failed: {(st1, st2, st3)}")
    eg_ok = resolve_phase_b_entry_guard(
        online_groups_active=7, online_zero_escape_breaches=0, elapsed_sec=1400.0, grpo_time_cutoff_sec=1780.0
    )
    eg_time = resolve_phase_b_entry_guard(
        online_groups_active=7, online_zero_escape_breaches=0, elapsed_sec=1680.0, grpo_time_cutoff_sec=1780.0
    )
    eg_grp = resolve_phase_b_entry_guard(
        online_groups_active=2, online_zero_escape_breaches=0, elapsed_sec=1400.0, grpo_time_cutoff_sec=1780.0
    )
    eg_esc = resolve_phase_b_entry_guard(
        online_groups_active=7, online_zero_escape_breaches=1, elapsed_sec=1400.0, grpo_time_cutoff_sec=1780.0
    )
    if (eg_ok, eg_time, eg_grp, eg_esc) != (
        (True, None, False),
        (False, "time_guard", True),
        (False, "insufficient_active_groups", False),
        (False, "escape_breach", False),
    ):
        raise RuntimeError(f"Entry guard selftest failed: {(eg_ok, eg_time, eg_grp, eg_esc)}")
    return {"status": "PASS", "benchmark_fp": fp, "tasks": len(suite), "hard_timeout_sec": HARD_TIMEOUT_SEC, "budget_cap_usd": BUDGET_CAP_USD}


@app.local_entrypoint()
def main(
    out: str = "",
    seed: int = 42,
    sft_max_steps: int = 80,
    sft_eff_batch: int = 8,
    sft_lr: float = 2.5e-5,
    grpo_group_size: int = 4,
    grpo_rollout_temp: float = 0.7,
    grpo_epochs: int = 2,
    grpo_eff_batch: int = 12,
    grpo_lr: float = 1.5e-5,
    grpo_beta_kl: float = 0.04,
    eval_sample_temp: float = 0.7,
    sft_time_cutoff_sec: float = 1150.0,
    grpo_time_cutoff_sec: float = 1780.0,
    cpu_selftest: bool = False,
) -> None:
    if cpu_selftest:
        print(json.dumps(_run_cpu_selftest(), indent=2, sort_keys=True))
        return

    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    from wc_spec.eval.fresh_lean_gen import benchmark_fingerprint, generate_multiseed_benchmark

    suite = generate_multiseed_benchmark(seeds=(42, 1337, 2026))
    fp = benchmark_fingerprint(suite)
    eval_bundle = {
        "benchmark_fingerprint_sha256": fp,
        "tasks": [
            {
                "task_id": p.task.task_id,
                "tier": p.tier,
                "seed": p.seed,
                "subfamily": p.subfamily,
                "theorem_name": p.task.theorem_name,
                "theorem_signature": p.task.theorem_signature,
                "prelude_code": p.task.prelude_code,
                "allowed_axioms": list(p.task.allowed_axioms),
                "timeout_sec": p.task.timeout_sec,
            }
            for p in suite
        ],
    }
    eval_gz_b64 = base64.b64encode(
        gzip.compress(json.dumps(eval_bundle, sort_keys=True).encode("utf-8"), compresslevel=6)
    ).decode("ascii")

    cfg = {
        "seed": seed,
        "prompt_style": "rstation_p40_v2",
        "lora_r": 16,
        "lora_alpha": 32,
        "frozen_prefix_layers": 10,
        "weft_eta_max": 0.04,
        "sft_max_steps": sft_max_steps,
        "sft_eff_batch": sft_eff_batch,
        "sft_lr": sft_lr,
        "sft_max_seq_len": 2304,
        "grpo_group_size": grpo_group_size,
        "grpo_rollout_temp": grpo_rollout_temp,
        "grpo_epochs": grpo_epochs,
        "grpo_eff_batch": grpo_eff_batch,
        "grpo_lr": grpo_lr,
        "grpo_beta_kl": grpo_beta_kl,
        "grpo_clip_eps": 0.2,
        "grpo_max_seq_len": 2304,
        "eval_sample_temp": eval_sample_temp,
        "lean_workers": 8,
        "sft_time_cutoff_sec": sft_time_cutoff_sec,
        "grpo_time_cutoff_sec": grpo_time_cutoff_sec,
        "riccati_pool_max_length": 2048,
    }

    t0 = time.monotonic()
    res_gz_b64 = run_round4_t2_recovery_pipeline.remote(eval_gz_b64, json.dumps(cfg))
    wall_client = round(time.monotonic() - t0, 2)
    raw = json.loads(gzip.decompress(base64.b64decode(res_gz_b64)).decode("utf-8"))
    raw["hardware_and_cost"]["client_wall_sec"] = wall_client

    default_out_dir = Path(os.environ.get("WC_SPEC_OUT_DIR", str(REPO_ROOT / ".local_runs")))
    out_path = Path(out).expanduser() if out else (default_out_dir / "round4_t2_recovery_modal_raw.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    anc = raw["modal_parity_anchor"]
    hc = raw["hardware_and_cost"]
    sel = raw["checkpoint_selection"]
    print(
        f"[DONE] saved={out_path} ({out_path.stat().st_size:,} B) | selected={sel['selected_stage']} | "
        f"pass@1={anc['pass1_passed']}/120 pass@4={anc['pass4_passed']}/120 "
        f"K=2_REPL={anc['pass_k2_repl_passed']}/120 p4|k2={anc['combined_pass4_or_k2_passed']}/120 | "
        f"container={hc['container_wall_sec']}s client={wall_client}s est_cost=${hc['estimated_modal_cost_usd']}"
    )
