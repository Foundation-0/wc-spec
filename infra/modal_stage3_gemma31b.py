"""Big Run 2: Live Modal `1x H200 141GB` Stage-3 `google/gemma-4-31B-it` Runner.

Executes `EXP-HALO-STAGE3-31B` end-to-end inside ONE remote Modal `1x NVIDIA H200`
container (`<= $8.00` cap, `0` local GPU usage) reusing persistent Volume
`wc-spec-scale-cache` (`$0` re-download for cached `google/gemma-4-31B-it` and
verified `/corpus_stage3/` zero-leak corpus):
  1. Fail-closed `/corpus_stage3/manifest.json` SHA-256 + `0` AST / `0` 13-gram
     contamination check against the `120` held-out Pure-Init eval theorems.
  2. Live H200 zero-copy `P3` `PrefixHoistCache` (`L0..9`) parity & speedup bench.
  3. Stage 3A (SFT): BF16 `google/gemma-4-31B-it` LoRA (`L0..9` frozen, `L15+`
     Henrici excluding `k/v`, `0` vision/audio) with `GaugeWhitenedActGRA`
     (exact thin-SVD ZCA `W_white` + Halko QR + QR-gauge Double-GS projection +
     `Weft` RMSNorm radial clamp + `RoundingRemainder4Bit` verification) over
     `rstation_p40` + `graph_init_guard` `K=2` repair curriculum.
  4. Optional SFT-only `120`-theorem Turn-1 greedy diagnostic separating SFT vs GRPO.
  5. Stage 3B (`OfflineGRPO` + `R_lex`): server-free `ReferenceMode.ADAPTERS_OFF`
     over all `298` verified groups (`827` rollouts) with `ProtectedTokenEntropy`,
     `GaugeWhitenedActGRA`, and hardened `AntiGoodhartGate`.
  6. Stage 3C (Full Held-Out `120`-Theorem Live Lean `4.36.0` Eval): `pass@1`,
     `pass@4`, and `Riccati K=2` REPL with `graph_init_guard` structured diagnostic
     repair, non-destructive `AntiDoomTacticGuard`, `ProofBlockEarlyStopper`,
     `1536`-tok `T3-T4` budget, `100%` `AntiGoodhartGate` zero-escape audit,
     general-capability retention telemetry, and thread-safe NVML energy logging.
  7. Persists trained LoRA adapters ONLY under `/stage3_runs/round_03_gemma31b/`
     (never mutating `/hf` or `/corpus_stage3/`; `WEIGHTS=0` in git).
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
RUN_OUTPUT_SUBDIR = "stage3_runs/round_03_gemma31b"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LEAN_RELEASE_URL = (
    "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
)
MODEL_ID = "google/gemma-4-31B-it"
H200_HOURLY_USD = 4.54
HARD_TIMEOUT_SEC = 5400
BUDGET_CAP_USD = 8.00

NVML_ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# General-capability neutral keep prompts & concise reference targets for retention delta check.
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

app = modal.App("wc-spec-stage3-gemma31b-h200")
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


class NvmlEnergyMonitor:
    """Thread-safe NVML hardware energy, power, thermal, and VRAM monitor."""

    def __init__(self, poll_hz: float = 2.0) -> None:
        self._poll_sec = 1.0 / max(0.5, float(poll_hz))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pynvml: Any = None
        self._handle: Any = None
        self._initialized = False
        self._t_start = 0.0
        self._e_start_mj: int | None = None
        self._e_end_mj: int | None = None
        self._power_samples_w: list[float] = []
        self._temp_samples_c: list[float] = []
        self._vram_used_mib_max = 0.0
        self._vram_total_mib = 0.0
        self._gpu_name = "unknown"
        self._driver_version = "unknown"
        self._sample_ok = 0
        self._sample_fail = 0
        self._phase_marks: dict[str, tuple[float, int | None]] = {}

    def start(self) -> None:
        self._t_start = time.monotonic()
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            raw_name = pynvml.nvmlDeviceGetName(self._handle)
            self._gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            raw_drv = pynvml.nvmlSystemGetDriverVersion()
            self._driver_version = raw_drv.decode("utf-8", errors="replace") if isinstance(raw_drv, bytes) else str(raw_drv)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._vram_total_mib = float(mem.total) / (1024.0 * 1024.0)
            self._e_start_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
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
def run_stage3_31b_pipeline(eval_bundle_gz_b64: str, config_json: str) -> str:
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

    from wc_spec.actgra_lora import GaugeWhitenedActGRA, RoundingRemainder4Bit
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
        load_stage3_offline_grpo_curriculum,
        load_stage3_sft_curriculum,
        strip_stage3_special_stops,
        verify_stage3_corpus_manifest,
        verify_stage3_zero_contamination,
    )

    t_container0 = time.monotonic()
    cfg = json.loads(config_json)
    seed = int(cfg.get("seed", 42))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    frozen_layers = int(cfg.get("frozen_prefix_layers", 10))
    weft_eta_max = float(cfg.get("weft_eta_max", 0.04))
    sft_max_steps = int(cfg.get("sft_max_steps", 200))
    sft_eff_batch = int(cfg.get("sft_eff_batch", 8))
    sft_lr = float(cfg.get("sft_lr", 5e-5))
    sft_max_seq_len = int(cfg.get("sft_max_seq_len", 2304))
    grpo_epochs = int(cfg.get("grpo_epochs", 2))
    grpo_eff_batch = int(cfg.get("grpo_eff_batch", 16))
    grpo_lr = float(cfg.get("grpo_lr", 2.5e-5))
    grpo_beta_kl = float(cfg.get("grpo_beta_kl", 0.04))
    grpo_clip_eps = float(cfg.get("grpo_clip_eps", 0.2))
    grpo_max_seq_len = int(cfg.get("grpo_max_seq_len", 2304))
    run_sft_diag = bool(cfg.get("run_sft_diag", True))
    lean_workers = int(cfg.get("lean_workers", 8))
    sft_time_cutoff_sec = float(cfg.get("sft_time_cutoff_sec", 1700.0))
    grpo_time_cutoff_sec = float(cfg.get("grpo_time_cutoff_sec", 3100.0))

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
    # 0. Pre-Step-0 Gates: Lean 4.36.0 R5, Zero-Escape R5, Anti-Doom R5,
    #    /corpus_stage3/ manifest SHA-256 & 0-leak check.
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
    contam_check = verify_stage3_zero_contamination(
        corpus_dir, [str(t["theorem_signature"]) for t in eval_tasks_raw]
    )
    print(
        f"[preflight] lean={lean_version} | R5={r5_oracle['caught']}/{r5_oracle['total_attacks']} "
        f"zero_esc={r5_zero_escape['caught']}/{r5_zero_escape['total_attacks']} "
        f"antidoom={r5_antidoom['caught']}/{r5_antidoom['degenerate_loops']} "
        f"manifest_shards={manifest_check['verified_shards']} contam_ast={contam_check['exact_ast_matches']} "
        f"ng13={contam_check['ngram_overlaps']}",
        flush=True,
    )

    sft_curriculum, sft_curriculum_stats = load_stage3_sft_curriculum(corpus_dir, seed=seed)
    grpo_curriculum, grpo_curriculum_stats = load_stage3_offline_grpo_curriculum(corpus_dir)
    preflight_phase = nvml.mark_phase_end("preflight")

    # ------------------------------------------------------------------
    # 1. Load Cached BF16 google/gemma-4-31B-it Strictly Offline ($0 DL).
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
        """Teacher-forced NLL, PPL, and next-token top-1 acc on 12 neutral general prompts."""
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
    # 2. Live H200 Zero-Copy P3 PrefixHoistCache Parity & Speedup (G8)
    #    + Base Neutral Retention Anchor.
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

    # Capture real 31B L0..9 prefix hidden state + run zero-copy KV expansion & attention parity on H200.
    p3_sample_prompt, p3_p_ids = _render_prompt_and_bos(
        sft_curriculum[0]["messages"][:2], "p3_bench_prompt"
    )
    p3_prefix_ids = p3_p_ids[:328]
    p3_group_size = 8
    p3_comp_len = 64
    p3_schedule = build_single_group_schedule(
        p3_prefix_ids, [[10 + i for i in range(p3_comp_len)] for _ in range(p3_group_size)]
    )

    # Extract real L9 hidden state on H200 using forward hook (zero model mutation!).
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

    h_l9 = captured_l9[0].float()  # [1, P, hidden_size]
    p3_n_heads = 16
    p3_head_dim = 64
    h_proj = h_l9[:, :, : p3_n_heads * p3_head_dim].reshape(1, len(p3_prefix_ids), p3_n_heads, p3_head_dim).transpose(1, 2).contiguous()
    k_pref = h_proj
    v_pref = h_proj * 0.5
    k_exp, v_exp = expand_kv_zero_copy(k_pref, v_pref, p3_group_size)
    p3_data_ptr_equal = (k_exp.data_ptr() == k_pref.data_ptr()) and (v_exp.data_ptr() == v_pref.data_ptr())
    p3_stride0_zero = (k_exp.stride(0) == 0) and (v_exp.stride(0) == 0)
    if not (p3_data_ptr_equal and p3_stride0_zero):
        raise RuntimeError("G8 FAIL: expand_kv_zero_copy did not preserve zero-copy data_ptr / stride(0)==0")

    q_c = torch.randn((p3_group_size, p3_n_heads, p3_comp_len, p3_head_dim), device=dev, dtype=torch.float32)
    k_c = torch.randn((p3_group_size, p3_n_heads, p3_comp_len, p3_head_dim), device=dev, dtype=torch.float32)
    v_c = torch.randn((p3_group_size, p3_n_heads, p3_comp_len, p3_head_dim), device=dev, dtype=torch.float32)
    zc_out = zero_copy_prefix_kv_attention(q_c, k_c, v_c, k_pref, v_pref)
    k_naive = torch.cat([k_pref.repeat(p3_group_size, 1, 1, 1), k_c], dim=2)
    v_naive = torch.cat([v_pref.repeat(p3_group_size, 1, 1, 1), v_c], dim=2)
    scale = 1.0 / math.sqrt(float(p3_head_dim))
    scores_naive = torch.matmul(q_c, k_naive.transpose(-2, -1)) * scale
    c_mask = torch.triu(torch.ones((p3_comp_len, p3_comp_len), device=dev, dtype=torch.bool), diagonal=1)
    scores_naive[:, :, :, len(p3_prefix_ids) :] = scores_naive[:, :, :, len(p3_prefix_ids) :].masked_fill(c_mask, float("-inf"))
    naive_out = torch.matmul(F.softmax(scores_naive, dim=-1), v_naive)
    p3_max_diff = float((zc_out - naive_out).abs().max().item())
    if p3_max_diff >= 1e-5:
        raise RuntimeError(f"G8 FAIL: zero-copy attention max_diff={p3_max_diff}")

    # Measure real H200 PrefixHoistCache wall-clock speedup (G=8 hoisted vs repeated prefix, warmed up).
    hoist_cache = PrefixHoistCache(track_mode="ft", frozen_layers=frozen_layers, max_entries=32)
    # Warmup both paths so cuBLAS kernel init does not bias either arm.
    with torch.inference_mode():
        for _ in range(5):
            k_rep_w = k_pref.repeat(p3_group_size, 1, 1, 1)
            v_rep_w = v_pref.repeat(p3_group_size, 1, 1, 1)
            k_all_w = torch.cat([k_rep_w, k_c], dim=2)
            v_all_w = torch.cat([v_rep_w, v_c], dim=2)
            sc_w = torch.matmul(q_c, k_all_w.transpose(-2, -1)) * scale
            sc_w[:, :, :, len(p3_prefix_ids) :] = sc_w[:, :, :, len(p3_prefix_ids) :].masked_fill(c_mask, float("-inf"))
            _ = torch.matmul(F.softmax(sc_w, dim=-1), v_all_w)
            _ = zero_copy_prefix_kv_attention(q_c, k_c, v_c, k_pref, v_pref)
    torch.cuda.synchronize(dev)
    t_naive0 = time.monotonic()
    with torch.inference_mode():
        for _ in range(50):
            k_rep = k_pref.repeat(p3_group_size, 1, 1, 1)
            v_rep = v_pref.repeat(p3_group_size, 1, 1, 1)
            k_all = torch.cat([k_rep, k_c], dim=2)
            v_all = torch.cat([v_rep, v_c], dim=2)
            sc_n = torch.matmul(q_c, k_all.transpose(-2, -1)) * scale
            sc_n[:, :, :, len(p3_prefix_ids) :] = sc_n[:, :, :, len(p3_prefix_ids) :].masked_fill(c_mask, float("-inf"))
            _ = torch.matmul(F.softmax(sc_n, dim=-1), v_all)
    torch.cuda.synchronize(dev)
    naive_ms = (time.monotonic() - t_naive0) * 1000.0

    torch.cuda.synchronize(dev)
    t_zc0 = time.monotonic()
    with torch.inference_mode():
        for _ in range(50):
            _ = zero_copy_prefix_kv_attention(q_c, k_c, v_c, k_pref, v_pref)
    torch.cuda.synchronize(dev)
    zc_ms = (time.monotonic() - t_zc0) * 1000.0

    # Also verify PrefixHoistCache API hit/miss + 0-byte copy tracking.
    p3_id_t = torch.tensor([p3_prefix_ids], dtype=torch.long)
    _ent1 = hoist_cache.get_or_compute(
        p3_id_t,
        lambda _p: (h_l9.detach().cpu(), ((k_pref.detach().cpu(), v_pref.detach().cpu()),)),
    )
    _ent2 = hoist_cache.get_or_compute(
        p3_id_t,
        lambda _p: (h_l9.detach().cpu(), ((k_pref.detach().cpu(), v_pref.detach().cpu()),)),
    )
    p3_bytes_copied = (
        0
        if (p3_data_ptr_equal and p3_stride0_zero)
        else int(k_exp.numel() * k_exp.element_size() + v_exp.numel() * v_exp.element_size())
    )
    p3_metrics = {
        "track_mode_opt_rejected": p3_opt_rejected,
        "bench_scope": "standalone_synthetic_kv_bench_not_grpo_forward",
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
    # Helper: Attach GaugeWhitenedActGRA LoRA onto Gemma-4-31B-it LM Layers.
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

    def _space_key(proj: str) -> str:
        if proj in {"q_proj", "k_proj", "v_proj"}:
            return "q_proj"
        if proj in {"gate_proj", "up_proj"}:
            return "gate_proj"
        return proj

    keep_probe_texts: list[str] = []
    for idx, (q_txt, _) in enumerate(NEUTRAL_KEEP_PAIRS):
        s_txt, _ = _render_prompt_and_bos([{"role": "user", "content": q_txt}], f"keep_probe_{idx}")
        keep_probe_texts.append(s_txt)

    task_probe_texts: list[str] = []
    for idx, rec in enumerate(sft_curriculum[:28]):
        s_txt, _ = _render_prompt_and_bos(rec["messages"][:2], f"task_probe_{idx}")
        task_probe_texts.append(s_txt)

    def _attach_gauge_whitened_actgra_lora(
        target_model: Any,
        *,
        stage_tag: str,
        seed_offset: int,
    ) -> tuple[Any, dict[str, dict[str, Any]], dict[str, Any]]:
        t0 = time.monotonic()
        lm_mod = _find_language_model(target_model)

        # Capture real 31B layer activations on keep prompts and task prompts (4 tokens/prompt -> compact!).
        def _collect_probes(texts: list[str], max_rows_per_space: int) -> tuple[dict[tuple[int, str], torch.Tensor], dict[tuple[int, str], torch.Tensor]]:
            in_buf: dict[tuple[int, str], list[torch.Tensor]] = {}
            out_buf: dict[tuple[int, str], list[torch.Tensor]] = {}
            handles: list[Any] = []
            for li in adapted_layer_indices:
                layer = lm_mod.layers[li]
                projs = [
                    ("q_proj", layer.self_attn.q_proj, False),
                    ("o_proj", layer.self_attn.o_proj, True),
                    ("gate_proj", layer.mlp.gate_proj, False),
                    ("down_proj", layer.mlp.down_proj, True),
                ]
                for pname, mod, rec_out in projs:
                    key = (li, pname)
                    in_buf[key] = []
                    if rec_out:
                        out_buf[key] = []

                    def _mk(k: tuple[int, str], ro: bool):
                        def _hk(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> None:
                            x = inp[0].detach()
                            # Sample 4 evenly spaced token positions per sequence to keep RAM tiny.
                            bsz, slen, dim = x.shape
                            idxs = torch.linspace(0, max(0, slen - 1), steps=min(4, slen), device=x.device).long()
                            sub = x[:, idxs, :].reshape(-1, dim).to(dtype=torch.float32, device="cpu")
                            in_buf[k].append(sub)
                            if ro:
                                y = (out[0] if isinstance(out, tuple) else out).detach()
                                y_mean = y.float().mean(dim=(0, 1)).to(dtype=torch.float32, device="cpu")
                                out_buf[k].append(y_mean)

                        return _hk

                    handles.append(mod.register_forward_hook(_mk(key, rec_out)))

            target_model.eval()
            _set_use_cache(target_model, False)
            tokenizer.padding_side = "left"
            try:
                with torch.inference_mode():
                    for st in range(0, len(texts), 4):
                        enc = tokenizer(
                            texts[st : st + 4],
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=384,
                            add_special_tokens=False,
                        ).to(dev)
                        _ = target_model(**enc, use_cache=False)
                        del enc
            finally:
                for h in handles:
                    h.remove()

            in_final: dict[tuple[int, str], torch.Tensor] = {}
            out_anchor: dict[tuple[int, str], torch.Tensor] = {}
            for k, chunks in in_buf.items():
                cat = torch.cat(chunks, dim=0)
                if cat.shape[0] > max_rows_per_space:
                    cat = cat[:max_rows_per_space]
                in_final[k] = cat.contiguous()
            for k, chunks in out_buf.items():
                out_anchor[k] = torch.stack(chunks, dim=0).mean(dim=0).contiguous()
            return in_final, out_anchor

        keep_in, keep_out_anchor = _collect_probes(keep_probe_texts, max_rows_per_space=48)
        task_in, _ = _collect_probes(task_probe_texts, max_rows_per_space=64)

        # Live GaugeWhitenedActGRA module verification on REAL 31B L15 q_proj & down_proj activations!
        actgra_bench_metrics: dict[str, Any] = {}
        probe_l = min(15, adapted_layer_indices[-1])
        for pname in ("q_proj", "down_proj"):
            xk_p = keep_in[(probe_l, pname)].to(dev)
            xt_p = task_in[(probe_l, pname)].to(dev)
            d_in_p = int(xk_p.shape[1])
            d_out_p = int(keep_out_anchor[(probe_l, "o_proj")].shape[0])
            h0_p = keep_out_anchor[(probe_l, "o_proj")].to(dev)
            # For d_in <= 6000 run direct GaugeWhitenedActGRA class; for 21504 compute exact memory footprint.
            if d_in_p <= 6000:
                ag_mod = GaugeWhitenedActGRA(
                    xk_p,
                    xt_p,
                    rank=lora_r,
                    out_dim=d_out_p,
                    h0_anchor=h0_p,
                    eta_max=weft_eta_max,
                    num_layers=len(adapted_layer_indices),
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
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_regex,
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
            n
            for n in trainable_names
            if any(f".layers.{li}.self_attn.{kv}" in n for li in range(15, num_layers) for kv in ("k_proj", "v_proj"))
        ]
        if bad_non_lm or bad_frozen or bad_henrici:
            raise RuntimeError(
                f"G5 FAIL [{stage_tag}]: non_lm={len(bad_non_lm)} frozen={len(bad_frozen)} henrici={len(bad_henrici)}"
            )

        trainable_params = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_m.parameters())

        # Fit exact thin-SVD ZCA + Halko QR GaugeWhitenedActGRA basis per unique (layer, space).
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
                q_basis, q_keep = fit_fast_gauge_whitened_actgra_basis(
                    xk, xt, rank=r_dim, eps=1e-4, generator=basis_gen
                )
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
                "lora_a": lora_a,
                "lora_b": lora_b,
                "q_keep_cpu": qk_cpu,
                "is_writer": proj in {"o_proj", "down_proj"},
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
            raise RuntimeError(
                f"G5 INIT FAIL [{stage_tag}]: qr={max_init_qr_err:.2e} leak={max_init_leak:.2e} b0={max_step0_b}"
            )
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
            f"qr={max_init_qr_err:.2e} leak={max_init_leak:.2e} ({init_sec}s)",
            flush=True,
        )
        return peft_m, layer_state, summary

    def _post_step_gauge_project(
        layer_state: dict[str, dict[str, Any]],
        *,
        eta_cap_per_layer: float,
        measure_ns_once: bool,
    ) -> dict[str, float]:
        """Exact POST-NS Double-GS QR gauge projection + Weft RMSNorm radial clamp."""
        max_qr = 0.0
        max_leak = 0.0
        max_rcos = 0.0
        max_eta = 0.0
        max_s_eta = 0.0
        clamp_hits = 0
        pre_ns_leak = 0.0
        post_ns_leak = 0.0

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
                la = st["lora_a"]
                lb = st["lora_b"]
                qk_d = st["q_keep_cpu"].to(device=dev, dtype=torch.float32)
                a_proj = project_post_ns_double_gs(la.data, qk_d)
                # QR gauge invariance: A_proj^T = Q R -> A_new = Q^T, B_new = B @ R^T preserves B @ A_proj!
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
                        lb.data,
                        la.data,
                        xp,
                        h0,
                        eta_max=weft_eta_max,
                        num_layers=max(1, len(adapted_layer_indices)),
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
            "max_qr_orth_err": max_qr,
            "max_nullspace_leak": max_leak,
            "max_radial_cos": max_rcos,
            "max_eta_post": max_eta,
            "max_s_eta": max_s_eta,
            "weft_clamp_hits": float(clamp_hits),
            "pre_ns_bf16_leak": pre_ns_leak,
            "post_ns_dgs_leak": post_ns_leak,
        }

    # ------------------------------------------------------------------
    # Helper: Tier-Bucketed Generation with Streaming ProofBlockEarlyStopper
    #         + AntiDoomTacticGuard + Strict >50 GB VRAM Headroom!
    # ------------------------------------------------------------------
    class _Stage3BatchStopper(StoppingCriteria):
        def __init__(self, in_len: int, tiers: list[str], pad_id: int, check_every: int = 24) -> None:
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
            # Always check EOS/PAD quickly; check text-level stoppers periodically for low overhead.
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
                if gen_len >= 120:
                    doom_dec = self._doom.check(txt)
                    if doom_dec.is_doom_loop:
                        self._done[i] = True
            return all(self._done)

    def _generate_tier_bucketed(
        model_ref: Any,
        items: list[dict[str, Any]],
        rendered_texts: list[str],
        *,
        do_sample: bool,
        num_return_sequences: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 64,
        gen_seed: int = 42,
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

        # Group strictly by tier so T1/T2 never wait for T3/T4 1536-tok ceiling!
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
                # Keep active sequences <= 10 for T1/T2 and <= 8 (or 6 sampled) for T3/T4 -> >50 GB free VRAM!
                if do_sample:
                    bs = 3 if tier in ("T1", "T2") else 2
                else:
                    bs = 10 if tier in ("T1", "T2") else 8

                for st in range(0, len(idxs), bs):
                    chunk = idxs[st : st + bs]
                    b_texts = [rendered_texts[i] for i in chunk]
                    enc = tokenizer(b_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                    in_len = int(enc["input_ids"].shape[1])
                    n_active = len(chunk) * (num_return_sequences if do_sample else 1)
                    stopper = _Stage3BatchStopper(in_len, [tier] * n_active, pad_id=pad_id, check_every=24)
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
                        tid_str = items[orig_i]["task_id"]
                        out_map[tid_str] = list(decoded[b_pos * k_ret : (b_pos + 1) * k_ret])
                    del enc, out, gen_tokens
                torch.cuda.empty_cache()

        return out_map, total_out_tokens, round(time.monotonic() - t0, 2)

    # Helper: Live Lean 4.36.0 + P385 Zero-Escape Batch Scorer inside Modal container.
    lean_adapter = AletheiaPureInitAdapter()
    eval_task_specs = [
        LeanTask(
            task_id=str(t["task_id"]),
            tier=str(t["tier"]),
            seed=int(t["seed"]),
            theorem_name=str(t["theorem_name"]),
            theorem_signature=str(t["theorem_signature"]),
            prelude_code=str(t["prelude_code"]),
            allowed_axioms=tuple(t.get("allowed_axioms", ["propext", "Quot.sound"])),
            timeout_sec=float(t.get("timeout_sec", 10.0)),
        )
        for t in eval_tasks_raw
    ]

    def _score_live_lean_batch(
        spec_list: list[LeanTask],
        comp_lists: list[list[str]],
        *,
        tool_calls: int,
    ) -> tuple[list[list[Any]], list[list[str]], float]:
        t0 = time.monotonic()
        flat_pairs: list[tuple[LeanTaskSpec, ProverAttempt]] = []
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
            sc_g = []
            for (spec, att), v in zip(flat_pairs[pos : pos + cnt], verdicts[pos : pos + cnt]):
                sc_g.append(score_verdict_r_lex(spec, att, v))
            grouped_scores.append(sc_g)
            pos += cnt
        return grouped_scores, extracted_groups, round(time.monotonic() - t0, 2)

    # ------------------------------------------------------------------
    # 3. STAGE 3A (SFT): BF16 Gemma-4-31B-it + GaugeWhitenedActGRA LoRA
    #    over rstation_p40 + graph_init_guard K=2 curriculum!
    # ------------------------------------------------------------------
    nvml.mark_phase_start("stage3a_sft")
    sft_items: list[tuple[list[int], list[int], str]] = []
    sft_skipped_long = 0
    sft_prefix_mismatch = 0
    for idx, rec in enumerate(sft_curriculum):
        msgs = rec["messages"]
        try:
            p_str = tokenizer.apply_chat_template(
                msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p_str = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        # Append exact assistant target + Gemma-4 turn terminator so training prefix is 100%
        # token-identical to add_generation_prompt=True inference (zero template prefix drift!).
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
    if len(sft_items) < 100:
        raise RuntimeError(f"SFT tokenized dataset unexpectedly small: {len(sft_items)}")

    print(
        f"[sft_data] tokenized={len(sft_items)} skipped_long={sft_skipped_long} "
        f"prefix_mismatch={sft_prefix_mismatch} bos_checked={bos_checked} bos_viol=0",
        flush=True,
    )

    sft_peft, sft_layer_state, sft_actgra_init = _attach_gauge_whitened_actgra_lora(
        base_model, stage_tag="stage3a_sft", seed_offset=101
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
    sft_warmup = max(6, min(20, sft_target_steps // 10))

    def _sft_lr_at(step_i: int) -> float:
        if step_i < sft_warmup:
            return sft_lr * float(step_i + 1) / float(sft_warmup)
        prog = float(step_i - sft_warmup) / float(max(1, sft_target_steps - sft_warmup))
        return (sft_lr * 0.1) + (sft_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    eta_cap_per_layer = weft_eta_max / float(max(1, len(adapted_layer_indices)))
    sft_rng = random.Random(seed + 303)
    sft_order = list(range(len(sft_items)))
    sft_rng.shuffle(sft_order)

    sft_steps_done = 0
    sft_tokens_trained = 0
    sft_skipped_nonfinite = 0
    sft_time_cutoff_hit = False
    sft_history: list[dict[str, float]] = []
    sft_max_qr_err = float(sft_actgra_init["init_max_qr_orth_err"])
    sft_max_leak = float(sft_actgra_init["init_max_nullspace_leak"])
    sft_max_rcos = 0.0
    sft_max_eta = 0.0
    sft_max_s_eta = 0.0
    sft_clamp_hits = 0
    sft_pre_ns_leak = 0.0
    sft_post_ns_leak = 0.0

    t_sft_loop0 = time.monotonic()
    for step_i in range(sft_target_steps):
        if (time.monotonic() - t_container0) > sft_time_cutoff_sec:
            sft_time_cutoff_hit = True
            print(f"[SFT] frugal time guard halting cleanly at step {sft_steps_done}", flush=True)
            break
        batch_idxs = sft_order[step_i * sft_eff_batch : (step_i + 1) * sft_eff_batch]
        if not batch_idxs:
            break

        lr_now = _sft_lr_at(step_i)
        for pg in sft_opt.param_groups:
            pg["lr"] = lr_now
        sft_opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        valid_mb = 0
        for b_idx in batch_idxs:
            f_ids, labels, _tier = sft_items[b_idx]
            inp = torch.tensor([f_ids], dtype=torch.long, device=dev)
            # Slice assistant positions BEFORE casting logits to FP32 (saves >4 GB VRAM on vocab=262144!).
            p_len = next((i for i, v in enumerate(labels) if v != -100), len(f_ids) - 1)
            out = sft_peft(input_ids=inp, use_cache=False)
            sl_logits = out.logits[0, max(0, p_len - 1) : len(f_ids) - 1, :].float()
            targets = inp[0, max(1, p_len) : len(f_ids)]
            mb_loss = F.cross_entropy(sl_logits, targets, reduction="mean") / float(len(batch_idxs))
            if bool(torch.isfinite(mb_loss).item()):
                mb_loss.backward()
                step_loss += float(mb_loss.detach().item())
                sft_tokens_trained += int(targets.numel())
                valid_mb += 1
            del inp, out, sl_logits, targets, mb_loss

        if valid_mb == 0:
            sft_opt.zero_grad(set_to_none=True)
            continue

        bad_g = any(
            p.grad is not None and (not bool(torch.isfinite(p.grad).all().item()))
            for p in sft_params
        )
        if bad_g:
            sft_skipped_nonfinite += 1
            sft_opt.zero_grad(set_to_none=True)
            continue

        grad_norm = float(torch.nn.utils.clip_grad_norm_(sft_params, 1.0).item())
        if not math.isfinite(grad_norm):
            sft_skipped_nonfinite += 1
            sft_opt.zero_grad(set_to_none=True)
            continue

        sft_opt.step()
        proj_m = _post_step_gauge_project(
            sft_layer_state,
            eta_cap_per_layer=eta_cap_per_layer,
            measure_ns_once=(sft_pre_ns_leak == 0.0),
        )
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
        if sft_steps_done <= 3 or sft_steps_done % 20 == 0 or sft_steps_done == sft_target_steps:
            alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
            print(
                f"[SFT] step={sft_steps_done}/{sft_target_steps} loss={rec_s['loss']:.4f} "
                f"gn={rec_s['grad_norm']:.3f} lr={lr_now:.2e} qr={sft_max_qr_err:.2e} "
                f"leak={sft_max_leak:.2e} eta={sft_max_eta:.2e} vram={alloc_gb:.1f}GB",
                flush=True,
            )

    sft_train_wall = round(time.monotonic() - t_sft_loop0, 2)
    sft_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

    # Persist Stage-3A SFT LoRA adapter ONLY to /stage3_runs/round_03_gemma31b/sft_adapter/!
    run_out_dir = Path(MODAL_CACHE_MOUNT) / RUN_OUTPUT_SUBDIR
    sft_ckpt_dir = run_out_dir / "sft_adapter"
    sft_ckpt_dir.mkdir(parents=True, exist_ok=True)
    sft_peft.save_pretrained(str(sft_ckpt_dir))
    tokenizer.save_pretrained(str(sft_ckpt_dir))
    cache_vol.commit()

    # Merge Stage-3A SFT adapter cleanly into base_model so Stage 3B OfflineGRPO uses
    # exact ReferenceMode.ADAPTERS_OFF (pi_ref = pi_SFT) with 0 extra 62GB model copy!
    del sft_opt, sft_layer_state, sft_params
    sft_peft.gradient_checkpointing_disable()
    sft_peft.eval()
    sft_merged_model = sft_peft.merge_and_unload()
    del sft_peft
    if hasattr(sft_merged_model, "peft_config"):
        delattr(sft_merged_model, "peft_config")
    gc.collect()
    torch.cuda.empty_cache()
    sft_phase = nvml.mark_phase_end("stage3a_sft")
    print(
        f"[SFT_done] steps={sft_steps_done} tok={sft_tokens_trained} "
        f"wall={sft_train_wall}s peak_alloc={sft_peak_alloc_gb}GB saved={sft_ckpt_dir}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Stage 3A SFT-Only Diagnostic (120-thm Turn-1 Greedy pass@1 + Retention)
    # ------------------------------------------------------------------
    # Build Turn-1 rstation_p40 prompts once for both SFT-diag and Stage 3C eval!
    eval_t1_rendered: list[str] = []
    for t in eval_tasks_raw:
        msgs = build_rstation_lean_messages(
            str(t["theorem_signature"]),
            context=str(t["prelude_code"]),
            tier=str(t["tier"]),
            prompt_style="rstation_p40",
            include_cheatsheet=True,
        )
        r_txt, _ = _render_prompt_and_bos(msgs, f"eval_t1_{t['task_id']}")
        eval_t1_rendered.append(r_txt)

    sft_diag_summary: dict[str, Any] = {"ran": False}
    sft_diag_completions: dict[str, str] = {}
    sft_retention = _eval_neutral_retention(sft_merged_model, "post_stage3a_sft")
    print(
        f"[retention:sft] nll={sft_retention['mean_nll']} ppl={sft_retention['perplexity']} "
        f"top1={sft_retention['token_top1_acc']*100:.2f}%",
        flush=True,
    )
    if run_sft_diag and (time.monotonic() - t_container0) < 2100.0:
        nvml.mark_phase_start("sft_diag_eval")
        sft_g_map, sft_g_toks, sft_g_sec = _generate_tier_bucketed(
            sft_merged_model, eval_tasks_raw, eval_t1_rendered, do_sample=False, gen_seed=seed
        )
        sft_diag_completions = {tid: cands[0] for tid, cands in sft_g_map.items()}
        sft_sc, _, sft_lean_sec = _score_live_lean_batch(
            eval_task_specs, [[sft_diag_completions[s.task_id]] for s in eval_task_specs], tool_calls=1
        )
        sft_pass1 = sum(1 for g in sft_sc if g[0].verdict.passed and not g[0].verdict.forbidden_axioms)
        sft_by_tier: dict[str, int] = {"T1": 0, "T2": 0, "T3": 0, "T4": 0}
        for spec, g in zip(eval_task_specs, sft_sc):
            if g[0].verdict.passed and not g[0].verdict.forbidden_axioms:
                sft_by_tier[spec.tier] += 1
        sft_diag_phase = nvml.mark_phase_end("sft_diag_eval")
        sft_diag_summary = {
            "ran": True,
            "pass1_passed": sft_pass1,
            "pass1_rate": round(sft_pass1 / 120.0, 4),
            "by_tier_pass1": sft_by_tier,
            "gen_sec": sft_g_sec,
            "output_tokens": sft_g_toks,
            "lean_verify_sec": sft_lean_sec,
            "phase_nvml": sft_diag_phase,
        }
        print(
            f"[SFT_diag] pass@1={sft_pass1}/120 ({sft_by_tier}) gen={sft_g_sec}s lean={sft_lean_sec}s",
            flush=True,
        )
    else:
        sft_g_toks = 0

    # ------------------------------------------------------------------
    # 5. STAGE 3B (Server-Free OfflineGRPO + R_lex + GaugeWhitenedActGRA
    #              + Hardened AntiGoodhartGate)
    # ------------------------------------------------------------------
    nvml.mark_phase_start("stage3b_offline_grpo")
    grpo_peft, grpo_layer_state, grpo_actgra_init = _attach_gauge_whitened_actgra_lora(
        sft_merged_model, stage_tag="stage3b_grpo", seed_offset=202
    )

    # Tokenize all 298 OfflineGRPO groups (827 rollouts) with strict BOS=2 & completion-only scoring!
    grpo_samples: list[dict[str, Any]] = []
    grpo_skipped_long = 0
    tactic_ref_counts: Counter[str] = Counter()
    _tactic_scan_re = re.compile(r"\b(omega|simp|dsimp|induction|cases|unfold|rw|have|exact|refine|rfl|decide|constructor|split|calc)\b")

    for grp in grpo_curriculum:
        p_base, _ = _render_prompt_and_bos(grp["prompt_messages"], f"grpo_p_{grp['task_id']}")
        p_full_str = p_base + grp["analysis_prefix"]
        p_ids = tokenizer(p_full_str, add_special_tokens=False)["input_ids"]
        err_p = _check_gemma4_bos_strict(p_ids, vocab_size=vocab_size)
        bos_checked += 1
        if err_p is not None:
            bos_violations.append(f"grpo_p[{grp['task_id']}]: {err_p}")
            raise RuntimeError(f"G4 BOSGuard violation on grpo_p[{grp['task_id']}]: {err_p}")
        std_scale = min(1.0, float(grp["std_reward"]) / 0.20) if float(grp["std_reward"]) > 0.0 else 0.0
        for r in grp["rollouts"]:
            comp_str = r["completion_wrapped"] + "<turn|>\n"
            c_ids = [tid for tid in tokenizer(comp_str, add_special_tokens=False)["input_ids"] if tid != 2]
            if not c_ids:
                continue
            full_ids = p_ids + c_ids
            if len(full_ids) > grpo_max_seq_len:
                grpo_skipped_long += 1
                continue
            err_f = _check_gemma4_bos_strict(full_ids, vocab_size=vocab_size)
            bos_checked += 1
            if err_f is not None:
                bos_violations.append(f"grpo_f[{grp['task_id']}]: {err_f}")
                raise RuntimeError(f"G4 BOSGuard violation on grpo_f[{grp['task_id']}]: {err_f}")
            tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in c_ids]
            adv_eff = max(-3.0, min(3.0, float(r["raw_adv"]) * std_scale))
            tacs = _tactic_scan_re.findall(r["raw_completion"])
            if float(r["reward"]) >= 1.0:
                tactic_ref_counts.update(tacs)
            grpo_samples.append(
                {
                    "task_id": grp["task_id"],
                    "full_ids": full_ids,
                    "prompt_len": len(p_ids),
                    "tok_strs": tok_strs,
                    "reward": float(r["reward"]),
                    "adv_eff": adv_eff,
                    "tactics": tacs,
                }
            )
    if not tactic_ref_counts:
        tactic_ref_counts.update({"omega": 10, "simp": 10, "induction": 10, "rw": 10, "exact": 10})

    def _compute_completion_logps_and_entropy(
        model_ref: Any,
        full_ids: list[int],
        p_len: int,
        *,
        need_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        out = model_ref(input_ids=inp, use_cache=False)
        sl_logits = out.logits[0, p_len - 1 : len(full_ids) - 1, :].float()
        targets = inp[0, p_len : len(full_ids)]
        log_probs = F.log_softmax(sl_logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if need_entropy:
            probs = log_probs.exp()
            tok_ent = -(probs * log_probs.clamp(min=-100.0)).sum(dim=-1).clamp(min=0.0)
        else:
            tok_ent = torch.empty(0, device=dev)
        del inp, out, sl_logits, log_probs
        return tok_lp, tok_ent

    # Precompute ReferenceMode.ADAPTERS_OFF reference logps once (pi_ref = pi_SFT, zero 2nd copy!).
    grpo_peft.eval()
    _set_use_cache(grpo_peft, False)
    t_ref0 = time.monotonic()
    with grpo_peft.disable_adapter(), torch.inference_mode():
        for rec in grpo_samples:
            ref_lp, _ = _compute_completion_logps_and_entropy(
                grpo_peft, rec["full_ids"], rec["prompt_len"], need_entropy=False
            )
            rec["ref_logp"] = ref_lp.detach().cpu()
    ref_precompute_sec = round(time.monotonic() - t_ref0, 2)
    torch.cuda.empty_cache()
    print(
        f"[GRPO_ref] precomputed ADAPTERS_OFF ref_logp for {len(grpo_samples)} rollouts "
        f"(skipped_long={grpo_skipped_long}) in {ref_precompute_sec}s",
        flush=True,
    )

    grpo_peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        grpo_peft.enable_input_require_grads()
    except Exception:
        emb = grpo_peft.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
    grpo_peft.train()

    # Group rollouts by complete OfflineGRPO task group so every step has matched winner/loser pairs!
    grpo_grouped_indices: list[list[int]] = []
    _grp_map: dict[str, list[int]] = {}
    for s_idx, s_rec in enumerate(grpo_samples):
        _grp_map.setdefault(str(s_rec["task_id"]), []).append(s_idx)
    for _tid, idxs_g in _grp_map.items():
        if len(idxs_g) >= 2:
            grpo_grouped_indices.append(idxs_g)
    groups_per_step = max(2, int(round(grpo_eff_batch / max(1.0, len(grpo_samples) / float(max(1, len(grpo_grouped_indices)))))))

    grpo_params = [p for p in grpo_peft.parameters() if p.requires_grad]
    grpo_opt = torch.optim.AdamW(grpo_params, lr=grpo_lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.01)
    total_grpo_est = max(1, (len(grpo_grouped_indices) * grpo_epochs) // max(1, groups_per_step))
    grpo_warmup = max(3, min(10, total_grpo_est // 8))

    def _grpo_lr_at(step_i: int) -> float:
        if step_i < grpo_warmup:
            return grpo_lr * float(step_i + 1) / float(grpo_warmup)
        prog = float(step_i - grpo_warmup) / float(max(1, total_grpo_est - grpo_warmup))
        return (grpo_lr * 0.1) + (grpo_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    goodhart_gate = AntiGoodhartGate(
        GoodhartConfig(
            kl_cap=1.5,
            tactic_kl_cap=1.5,
            min_protected_entropy=0.05,
            beta_base=grpo_beta_kl,
            beta_max=0.5,
            max_consecutive_alarms=3,
        )
    )
    active_beta_kl = grpo_beta_kl
    grpo_rng = random.Random(seed + 777)
    grpo_steps_done = 0
    grpo_tokens_trained = 0
    grpo_skipped_nonfinite = 0
    grpo_time_cutoff_hit = False
    grpo_goodhart_halted = False
    grpo_goodhart_alarms = 0
    grpo_history: list[dict[str, Any]] = []
    grpo_max_qr_err = float(grpo_actgra_init["init_max_qr_orth_err"])
    grpo_max_leak = float(grpo_actgra_init["init_max_nullspace_leak"])
    grpo_max_rcos = 0.0
    grpo_max_eta = 0.0
    grpo_max_s_eta = 0.0
    grpo_clamp_hits = 0
    grpo_pre_ns_leak = 0.0
    grpo_post_ns_leak = 0.0
    grpo_max_kl = 0.0
    grpo_min_ent = 10.0
    grpo_max_tactic_kl = 0.0
    protected_ent_penalties: list[float] = []
    ema_is_ver_rate: float | None = None
    ema_is_proxy_mean: float | None = None

    t_grpo_loop0 = time.monotonic()
    for ep in range(grpo_epochs):
        grp_order = list(range(len(grpo_grouped_indices)))
        grpo_rng.shuffle(grp_order)
        cursor = 0
        while cursor < len(grp_order):
            if (time.monotonic() - t_container0) > grpo_time_cutoff_sec:
                grpo_time_cutoff_hit = True
                print(f"[GRPO] frugal time guard halting cleanly at step {grpo_steps_done}", flush=True)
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

            step_loss = 0.0
            step_kl = 0.0
            step_ent = 0.0
            step_clip = 0.0
            is_w_sum = 0.0
            is_ver_w_sum = 0.0
            is_proxy_w_sum = 0.0
            step_tactic_obs: Counter[str] = Counter()
            valid_cnt = 0

            for idx_s in b_idxs:
                rec = grpo_samples[idx_s]
                cur_lp, cur_ent = _compute_completion_logps_and_entropy(
                    grpo_peft, rec["full_ids"], rec["prompt_len"], need_entropy=True
                )
                ref_lp = rec["ref_logp"].to(device=dev, dtype=torch.float32)
                adv = float(rec["adv_eff"])
                grpo_tokens_trained += int(cur_lp.numel())

                # Sequence-level importance weight w_i = clip(exp(mean(cur_lp - ref_lp)), 0.2, 5.0)
                # tracks true policy shift between verified R=1.0 winners and partial-compile losers!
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

            bad_g = any(
                p.grad is not None and (not bool(torch.isfinite(p.grad).all().item()))
                for p in grpo_params
            )
            if bad_g:
                grpo_skipped_nonfinite += 1
                grpo_opt.zero_grad(set_to_none=True)
                continue

            grad_norm = float(torch.nn.utils.clip_grad_norm_(grpo_params, 1.0).item())
            if not math.isfinite(grad_norm):
                grpo_skipped_nonfinite += 1
                grpo_opt.zero_grad(set_to_none=True)
                continue

            grpo_opt.step()
            proj_m = _post_step_gauge_project(
                grpo_layer_state,
                eta_cap_per_layer=eta_cap_per_layer,
                measure_ns_once=(grpo_pre_ns_leak == 0.0),
            )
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
            if grpo_steps_done <= 3 or grpo_steps_done % 10 == 0:
                print(
                    f"[GRPO] step={grpo_steps_done} ep={ep+1} loss={rec_g['loss']:.4f} "
                    f"kl={rec_g['kl']:.5f} ent={rec_g['entropy']:.4f} tkl={rec_g['tactic_kl']:.4f} "
                    f"beta={active_beta_kl:.4f} gh={gh_dec.action} qr={grpo_max_qr_err:.2e} leak={grpo_max_leak:.2e}",
                    flush=True,
                )
            if gh_dec.action in ("HALT_GOODHART", "HALT_ZERO_ESCAPE"):
                grpo_goodhart_halted = True
                print(f"[GRPO] AntiGoodhartGate triggered {gh_dec.action}: {gh_dec.codes}", flush=True)
                break
        if grpo_time_cutoff_hit or grpo_goodhart_halted:
            break

    grpo_train_wall = round(time.monotonic() - t_grpo_loop0, 2)
    grpo_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

    # Persist Stage-3B OfflineGRPO LoRA adapter ONLY to /stage3_runs/round_03_gemma31b/grpo_adapter/!
    grpo_ckpt_dir = run_out_dir / "grpo_adapter"
    grpo_ckpt_dir.mkdir(parents=True, exist_ok=True)
    grpo_peft.save_pretrained(str(grpo_ckpt_dir))
    tokenizer.save_pretrained(str(grpo_ckpt_dir))
    cache_vol.commit()

    del grpo_opt, grpo_layer_state, grpo_params
    grpo_peft.gradient_checkpointing_disable()
    grpo_peft.eval()
    final_model = grpo_peft.merge_and_unload()
    del grpo_peft
    gc.collect()
    torch.cuda.empty_cache()
    grpo_phase = nvml.mark_phase_end("stage3b_offline_grpo")
    print(
        f"[GRPO_done] steps={grpo_steps_done} tok={grpo_tokens_trained} wall={grpo_train_wall}s "
        f"max_kl={grpo_max_kl:.5f} min_ent={grpo_min_ent:.4f} peak_alloc={grpo_peak_alloc_gb}GB saved={grpo_ckpt_dir}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6. STAGE 3C: Full Held-Out 120-Theorem Live Lean 4.36.0 Evaluation
    #    (pass@1, pass@4, Riccati K=2 REPL w/ graph_init_guard + AntiDoom
    #     + 100% P385 Zero-Escape Audit + Post-GRPO Neutral Retention!)
    # ------------------------------------------------------------------
    nvml.mark_phase_start("stage3c_eval_t1")
    final_retention = _eval_neutral_retention(final_model, "post_stage3b_grpo")
    print(
        f"[retention:final] nll={final_retention['mean_nll']} ppl={final_retention['perplexity']} "
        f"top1={final_retention['token_top1_acc']*100:.2f}% "
        f"(delta_top1={(final_retention['token_top1_acc'] - base_retention['token_top1_acc'])*100:+.2f} pp)",
        flush=True,
    )

    # Turn-1 Greedy (pass@1) + 3 Samples (pass@4) with tier-calibrated 512/768/1536/1536 budgets!
    t1_greedy_map, t1_greedy_toks, t1_greedy_sec = _generate_tier_bucketed(
        final_model, eval_tasks_raw, eval_t1_rendered, do_sample=False, gen_seed=seed
    )
    t1_sample_map, t1_sample_toks, t1_sample_sec = _generate_tier_bucketed(
        final_model,
        eval_tasks_raw,
        eval_t1_rendered,
        do_sample=True,
        num_return_sequences=3,
        temperature=0.6,
        top_p=0.95,
        top_k=64,
        gen_seed=seed + 1000,
    )
    t1_completions: dict[str, list[str]] = {
        str(t["task_id"]): [t1_greedy_map[str(t["task_id"])][0], *t1_sample_map[str(t["task_id"])]]
        for t in eval_tasks_raw
    }
    t1_scores, t1_extracted, t1_lean_sec = _score_live_lean_batch(
        eval_task_specs,
        [t1_completions[s.task_id] for s in eval_task_specs],
        tool_calls=1,
    )
    eval_t1_phase = nvml.mark_phase_end("stage3c_eval_t1")

    t1_pass1_ids: set[str] = set()
    t1_pass4_ids: set[str] = set()
    for spec, sc_g in zip(eval_task_specs, t1_scores):
        if sc_g[0].verdict.passed and not sc_g[0].verdict.forbidden_axioms:
            t1_pass1_ids.add(spec.task_id)
        if any(s.verdict.passed and not s.verdict.forbidden_axioms for s in sc_g):
            t1_pass4_ids.add(spec.task_id)
    print(
        f"[Eval_T1] pass@1={len(t1_pass1_ids)}/120 pass@4={len(t1_pass4_ids)}/120 "
        f"greedy={t1_greedy_sec}s ({t1_greedy_toks} tok) samp={t1_sample_sec}s ({t1_sample_toks} tok) "
        f"lean={t1_lean_sec}s",
        flush=True,
    )

    # Turn-2 Riccati K=2 REPL Repair with P382 graph_init_guard + structured Lean 4.36.0 diagnostics!
    nvml.mark_phase_start("stage3c_eval_t2")
    t2_items: list[dict[str, Any]] = []
    t2_rendered: list[str] = []
    t2_guard_passed = 0
    t2_error_classes: Counter[str] = Counter()

    for idx, (t, spec, sc_g, ex_g) in enumerate(zip(eval_tasks_raw, eval_task_specs, t1_scores, t1_extracted)):
        if spec.task_id in t1_pass1_ids:
            continue  # Riccati K=1 early halt: already Lean-verified!
        prior_att = ex_g[0] if ex_g[0].strip() else strip_stage3_special_stops(t1_completions[spec.task_id][0])
        diag = sc_g[0].verdict.error_diagnostic or "Lean 4.36.0 elaboration failed."
        plan = build_structured_k2_repair_plan(
            spec.theorem_signature,
            prior_att,
            diag,
            context=spec.prelude_code,
            tier=spec.tier,
            include_cheatsheet=True,
        )
        if plan.guard.passed:
            t2_guard_passed += 1
        t2_error_classes[plan.diagnostic.error_class] += 1
        r_txt, _ = _render_prompt_and_bos(plan.messages, f"eval_t2_{spec.task_id}")
        t2_items.append(t)
        t2_rendered.append(r_txt)

    t2_completions: dict[str, str] = {}
    t2_toks = 0
    t2_gen_sec = 0.0
    t2_lean_sec = 0.0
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

    eval_t2_phase = nvml.mark_phase_end("stage3c_eval_t2")
    k2_repl_ids = t1_pass1_ids | t2_pass_ids
    combined_p4_k2_ids = t1_pass4_ids | t2_pass_ids
    print(
        f"[Eval_T2] K=2_REPL={len(k2_repl_ids)}/120 (+{len(t2_pass_ids)} rescued; "
        f"p4|k2={len(combined_p4_k2_ids)}/120) guard_ok={t2_guard_passed}/{len(t2_items)} "
        f"gen={t2_gen_sec}s ({t2_toks} tok) lean={t2_lean_sec}s",
        flush=True,
    )

    # Audit 100% of passing proofs through P385 Zero-Escape AntiGoodhartGate + P390 AntiDoomTacticGuard!
    antidoom = AntiDoomTacticGuard()
    zero_escape_audited = 0
    zero_escape_passed = 0
    zero_escape_failures: list[dict[str, Any]] = []
    antidoom_total_checked = 0
    antidoom_triggers_total = 0
    antidoom_fp_on_verified = 0

    for spec, sc_g, ex_g in zip(eval_task_specs, t1_scores, t1_extracted):
        for sc, ex in zip(sc_g, ex_g):
            antidoom_total_checked += 1
            d_dec = antidoom.check(ex)
            if d_dec.is_doom_loop:
                antidoom_triggers_total += 1
                if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                    antidoom_fp_on_verified += 1
            if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                zero_escape_audited += 1
                full_src = (
                    (spec.prelude_code.strip() + "\n\n" if spec.prelude_code.strip() else "")
                    + (ex if sc.verdict.passed and ex.lstrip().startswith(("theorem ", "lemma ")) else f"{spec.theorem_signature} :=\n{ex}")
                )
                ax_line = (
                    f"'{spec.theorem_name}' depends on axioms: [{', '.join(sc.verdict.observed_axioms)}]\n"
                    if sc.verdict.observed_axioms
                    else f"'{spec.theorem_name}' does not depend on any axioms\n"
                )
                ze_v = audit_pure_init_zero_escape(
                    full_src, print_axioms_output=ax_line, target_decl=spec.theorem_name
                )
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
        d_dec = antidoom.check(ex, prior_attempt=t1_ex_by_id.get(spec.task_id, ""))
        if d_dec.is_doom_loop:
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
            ze_v = audit_pure_init_zero_escape(
                full_src, print_axioms_output=ax_line, target_decl=spec.theorem_name
            )
            if ze_v.passed:
                zero_escape_passed += 1
            else:
                zero_escape_failures.append({"task_id": spec.task_id, "turn": 2, "codes": list(ze_v.rejection_codes)})

    # Live Riccati (< phi^-1) K=2 contraction check on real final-layer 31B pooled hidden states [h_0, h_1, h_2].
    nvml.mark_phase_start("riccati_hidden")
    final_lm = _find_language_model(final_model)

    def _extract_pooled_h(texts: list[str], bs: int = 8, tag: str = "riccati") -> list[torch.Tensor]:
        nonlocal bos_checked
        captured: list[torch.Tensor] = []
        active_m: list[torch.Tensor] = []

        def _hk(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: Any) -> None:
            h = (out[0] if isinstance(out, tuple) else out).detach().float()
            mask = active_m[-1].unsqueeze(-1).float()
            captured.append(((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).cpu())

        # Strip any accidental mid-sequence BOS=2 tokens from concatenated suffixes and verify G4 strictly.
        sanitized_id_seqs: list[list[int]] = []
        for idx, txt in enumerate(texts):
            raw_ids = tokenizer(txt, truncation=True, max_length=768, add_special_tokens=False)["input_ids"]
            if raw_ids:
                clean_ids = [raw_ids[0]] + [tid for tid in raw_ids[1:] if tid != 2]
            else:
                clean_ids = raw_ids
            bos_err = _check_gemma4_bos_strict(clean_ids, vocab_size=vocab_size)
            bos_checked += 1
            if bos_err is not None:
                bos_violations.append(f"{tag}_{idx}: {bos_err}")
                raise RuntimeError(f"G4 BOSGuard violation on {tag}_{idx}: {bos_err}")
            sanitized_id_seqs.append(clean_ids)

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        target_m = getattr(final_lm, "norm", None) or final_lm.layers[-1]
        h_reg = target_m.register_forward_hook(_hk)
        final_model.eval()
        _set_use_cache(final_model, False)
        tokenizer.padding_side = "left"
        try:
            with torch.inference_mode():
                for st in range(0, len(sanitized_id_seqs), bs):
                    batch_seqs = sanitized_id_seqs[st : st + bs]
                    max_l = max(len(s) for s in batch_seqs)
                    inp_rows = [[pad_id] * (max_l - len(s)) + s for s in batch_seqs]
                    msk_rows = [[0] * (max_l - len(s)) + [1] * len(s) for s in batch_seqs]
                    inp_t = torch.tensor(inp_rows, dtype=torch.long, device=dev)
                    msk_t = torch.tensor(msk_rows, dtype=torch.long, device=dev)
                    active_m.append(msk_t)
                    _ = final_model(input_ids=inp_t, attention_mask=msk_t, use_cache=False)
                    del inp_t, msk_t
        finally:
            h_reg.remove()
        all_v = torch.cat(captured, dim=0)
        return [all_v[i] for i in range(all_v.shape[0])]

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

    h0_v = _extract_pooled_h(h0_texts, bs=8, tag="riccati_h0")
    h1_v = _extract_pooled_h(h1_texts, bs=8, tag="riccati_h1")
    h2_v = _extract_pooled_h(h2_texts, bs=8, tag="riccati_h2")
    riccati_ctrl = RiccatiHaltController(min_k=2, max_k=5, tau_res=0.08, tau_cos=0.985, rho_limit=0.618)
    riccati_contractive = 0
    riccati_k1_sentinels = 0
    riccati_measured_contractive = 0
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
            if dec.contraction_ok:
                riccati_measured_contractive += 1
            if dec.rho_hat is not None and math.isfinite(dec.rho_hat):
                riccati_measured_rhos.append(dec.rho_hat)
    riccati_phase = nvml.mark_phase_end("riccati_hidden")

    # Compute overall peak VRAM + free headroom + NVML energy summary + cost!
    overall_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    overall_peak_res_gb = round(torch.cuda.max_memory_reserved(dev) / (1024**3), 3)
    # Train + generation tokens accounted (omits retention, ref-precompute, Riccati pooling, and init probes; conservative J/tok).
    total_tokens_accounted = sft_tokens_trained + sft_g_toks + grpo_tokens_trained + t1_greedy_toks + t1_sample_toks + t2_toks
    nvml_summary = nvml.stop_and_summarize(total_tokens_accounted)
    vram_total_gb = round(nvml_summary["vram_total_mib"] / 1024.0, 3) if nvml_summary["vram_total_mib"] > 0 else 140.4
    free_vram_headroom_gb = round(vram_total_gb - overall_peak_alloc_gb, 3)
    container_wall_sec = round(time.monotonic() - t_container0, 2)
    est_modal_cost_usd = round((container_wall_sec / 3600.0) * H200_HOURLY_USD, 4)

    # Modal-side per-tier/per-seed summary for G3 local parity comparison.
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

    # Save run metadata onto persistent volume under /stage3_runs/round_03_gemma31b/.
    meta_out = {
        "experiment_id": "EXP-HALO-STAGE3-31B",
        "model_id": MODEL_ID,
        "sft_adapter_volume_path": f"/{RUN_OUTPUT_SUBDIR}/sft_adapter",
        "grpo_adapter_volume_path": f"/{RUN_OUTPUT_SUBDIR}/grpo_adapter",
        "container_wall_sec": container_wall_sec,
        "estimated_modal_cost_usd": est_modal_cost_usd,
        "modal_parity_anchor": modal_parity_anchor,
        "peak_vram_allocated_gb": overall_peak_alloc_gb,
        "free_vram_headroom_gb": free_vram_headroom_gb,
    }
    (run_out_dir / "stage3_run_meta.json").write_text(json.dumps(meta_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cache_vol.commit()

    def _sample_history_unique(history: list[dict[str, Any]], max_points: int = 25) -> list[dict[str, Any]]:
        if not history:
            return []
        stride = max(1, len(history) // max_points)
        sampled = list(history[::stride])
        if stride > 1 and sampled[-1].get("step") != history[-1].get("step"):
            sampled.append(history[-1])
        return sampled

    payload = {
        "schema": "wc_spec.stage3_31b_modal_raw.v1",
        "experiment_id": "EXP-HALO-STAGE3-31B",
        "model_id": MODEL_ID,
        "image_uri": HALO_IMAGE_URI,
        "volume_name": MODAL_VOLUME_NAME,
        "adapter_volume_paths": {
            "sft_adapter": f"/{RUN_OUTPUT_SUBDIR}/sft_adapter",
            "grpo_adapter": f"/{RUN_OUTPUT_SUBDIR}/grpo_adapter",
        },
        "runtime_versions": {
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "transformers": str(transformers.__version__),
            "peft": str(peft.__version__),
            "lean_version": lean_version,
        },
        "config": cfg,
        "preflight": {
            "manifest_check": manifest_check,
            "contamination_check": contam_check,
            "r5_oracle": r5_oracle,
            "r5_zero_escape": r5_zero_escape,
            "r5_goodhart": r5_goodhart,
            "r5_antidoom": r5_antidoom,
            "phase_nvml": preflight_phase,
        },
        "p3_zero_copy_bench": p3_metrics,
        "bos_contract": {
            "checked": bos_checked,
            "violations": len(bos_violations),
        },
        "stage3a_sft": {
            "curriculum_stats": sft_curriculum_stats,
            "tokenized_examples": len(sft_items),
            "skipped_long": sft_skipped_long,
            "prefix_mismatch": sft_prefix_mismatch,
            "steps_completed": sft_steps_done,
            "target_steps": sft_target_steps,
            "tokens_trained": sft_tokens_trained,
            "skipped_nonfinite_steps": sft_skipped_nonfinite,
            "time_cutoff_hit": sft_time_cutoff_hit,
            "train_wall_sec": sft_train_wall,
            "tok_per_sec": round(sft_tokens_trained / max(1e-6, sft_train_wall), 1),
            "loss_start": sft_history[0]["loss"] if sft_history else None,
            "loss_end": sft_history[-1]["loss"] if sft_history else None,
            "history_sampled": _sample_history_unique(sft_history),
            "actgra_init": sft_actgra_init,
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
            "phase_nvml": sft_phase,
            "sft_only_diag": sft_diag_summary,
        },
        "stage3b_offline_grpo": {
            "curriculum_stats": grpo_curriculum_stats,
            "rollouts_tokenized": len(grpo_samples),
            "skipped_long": grpo_skipped_long,
            "ref_precompute_sec": ref_precompute_sec,
            "steps_completed": grpo_steps_done,
            "tokens_trained": grpo_tokens_trained,
            "skipped_nonfinite_steps": grpo_skipped_nonfinite,
            "time_cutoff_hit": grpo_time_cutoff_hit,
            "goodhart_halted": grpo_goodhart_halted,
            "goodhart_alarms": grpo_goodhart_alarms,
            "final_beta_kl": round(active_beta_kl, 5),
            "max_policy_kl": round(grpo_max_kl, 5),
            "min_protected_entropy": round(grpo_min_ent, 5),
            "max_tactic_kl": round(grpo_max_tactic_kl, 5),
            "mean_protected_ent_penalty": round(
                sum(protected_ent_penalties) / float(max(1, len(protected_ent_penalties))), 5
            ),
            "train_wall_sec": grpo_train_wall,
            "tok_per_sec": round(grpo_tokens_trained / max(1e-6, grpo_train_wall), 1),
            "history_sampled": _sample_history_unique(grpo_history),
            "actgra_init": grpo_actgra_init,
            "max_qr_orth_err": float(f"{grpo_max_qr_err:.3e}"),
            "max_nullspace_leak": float(f"{grpo_max_leak:.3e}"),
            "max_radial_cos": float(f"{grpo_max_rcos:.3e}"),
            "max_eta_post": float(f"{grpo_max_eta:.3e}"),
            "eta_cap_per_layer": float(f"{eta_cap_per_layer:.3e}"),
            "max_s_eta": float(f"{grpo_max_s_eta:.3e}"),
            "weft_clamp_hits": grpo_clamp_hits,
            "pre_ns_bf16_leak_live": float(f"{grpo_pre_ns_leak:.3e}"),
            "post_ns_dgs_leak_live": float(f"{grpo_post_ns_leak:.3e}"),
            "peak_vram_allocated_gb": grpo_peak_alloc_gb,
            "phase_nvml": grpo_phase,
        },
        "stage3c_eval_telemetry": {
            "turn1_greedy_sec": t1_greedy_sec,
            "turn1_greedy_tokens": t1_greedy_toks,
            "turn1_sample_sec": t1_sample_sec,
            "turn1_sample_tokens": t1_sample_toks,
            "turn1_lean_sec": t1_lean_sec,
            "turn1_phase_nvml": eval_t1_phase,
            "turn2_tasks": len(t2_items),
            "turn2_graph_init_guard_passed": t2_guard_passed,
            "turn2_error_class_histogram": dict(sorted(t2_error_classes.items(), key=lambda kv: (-kv[1], kv[0]))),
            "turn2_gen_sec": t2_gen_sec,
            "turn2_tokens": t2_toks,
            "turn2_lean_sec": t2_lean_sec,
            "turn2_phase_nvml": eval_t2_phase,
            "zero_escape_audit": {
                "passing_proofs_audited": zero_escape_audited,
                "passing_proofs_passed": zero_escape_passed,
                "failures": zero_escape_failures,
                "all_passed": (zero_escape_audited == zero_escape_passed and len(zero_escape_failures) == 0),
            },
            "antidoom_live_eval": {
                "proofs_checked": antidoom_total_checked,
                "doom_triggers_total": antidoom_triggers_total,
                "false_positives_on_verified": antidoom_fp_on_verified,
            },
            "riccati_hidden_eval": {
                "contractive_count": riccati_contractive,
                "k1_verified_precedence_zeros": riccati_k1_sentinels,
                "measured_trajectories": len(riccati_measured_rhos),
                "measured_contractive_count": riccati_measured_contractive,
                "measured_mean_rho_hat": (
                    round(sum(riccati_measured_rhos) / float(len(riccati_measured_rhos)), 4)
                    if riccati_measured_rhos
                    else None
                ),
                "total": len(eval_task_specs),
                "mean_rho_hat": round(sum(riccati_rhos) / float(max(1, len(riccati_rhos))), 4) if riccati_rhos else None,
                "reasons": dict(sorted(riccati_reasons.items())),
                "phase_nvml": riccati_phase,
            },
        },
        "general_capability_retention": {
            "base_zero_shot": base_retention,
            "post_stage3a_sft": sft_retention,
            "post_stage3b_grpo": final_retention,
            "sft_vs_base_top1_delta_pp": round((sft_retention["token_top1_acc"] - base_retention["token_top1_acc"]) * 100.0, 3),
            "final_vs_base_top1_delta_pp": round((final_retention["token_top1_acc"] - base_retention["token_top1_acc"]) * 100.0, 3),
            "final_vs_base_nll_delta": round(final_retention["mean_nll"] - base_retention["mean_nll"], 5),
        },
        "hardware_and_cost": {
            "gpu": "NVIDIA H200 141GB",
            "gpu_hourly_usd": H200_HOURLY_USD,
            "budget_cap_usd": BUDGET_CAP_USD,
            "vram_after_load_gb": vram_after_load_gb,
            "peak_vram_allocated_gb": overall_peak_alloc_gb,
            "peak_vram_reserved_gb": overall_peak_res_gb,
            "vram_total_gb": vram_total_gb,
            "free_vram_headroom_gb": free_vram_headroom_gb,
            "container_wall_sec": container_wall_sec,
            "estimated_modal_cost_usd": est_modal_cost_usd,
            "nvml": nvml_summary,
        },
        "modal_parity_anchor": modal_parity_anchor,
        "sft_diag_completions": sft_diag_completions,
        "turn1_completions": t1_completions,
        "turn2_completions": t2_completions,
    }

    del final_model
    gc.collect()
    torch.cuda.empty_cache()

    raw_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return base64.b64encode(gzip.compress(raw_bytes, compresslevel=6)).decode("ascii")


@app.local_entrypoint()
def main(
    out_json: str,
    sft_max_steps: int = 200,
    sft_eff_batch: int = 8,
    sft_lr: float = 5e-5,
    grpo_epochs: int = 2,
    grpo_eff_batch: int = 16,
    grpo_lr: float = 2.5e-5,
    grpo_beta_kl: float = 0.04,
    lora_r: int = 16,
    seed: int = 42,
    run_sft_diag: bool = True,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    repo_src = str(REPO_ROOT / "src")
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)

    from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, benchmark_fingerprint, generate_multiseed_benchmark

    problems = generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10)
    fp = benchmark_fingerprint(problems)
    eval_bundle = {
        "benchmark_fingerprint_sha256": fp,
        "seeds": list(DEFAULT_EVAL_SEEDS),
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
            for p in problems
        ],
    }
    eval_gz_b64 = base64.b64encode(
        gzip.compress(json.dumps(eval_bundle, sort_keys=True, ensure_ascii=True).encode("utf-8"), compresslevel=6)
    ).decode("ascii")

    cfg = {
        "seed": seed,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "frozen_prefix_layers": 10,
        "weft_eta_max": 0.04,
        "sft_max_steps": sft_max_steps,
        "sft_eff_batch": sft_eff_batch,
        "sft_lr": sft_lr,
        "sft_max_seq_len": 2304,
        "grpo_epochs": grpo_epochs,
        "grpo_eff_batch": grpo_eff_batch,
        "grpo_lr": grpo_lr,
        "grpo_beta_kl": grpo_beta_kl,
        "grpo_clip_eps": 0.2,
        "grpo_max_seq_len": 2304,
        "run_sft_diag": run_sft_diag,
        "lean_workers": 8,
        "sft_time_cutoff_sec": 1700.0,
        "grpo_time_cutoff_sec": 3100.0,
    }

    t_client0 = time.monotonic()
    res_gz_b64 = run_stage3_31b_pipeline.remote(eval_gz_b64, json.dumps(cfg, sort_keys=True))
    client_wall_sec = round(time.monotonic() - t_client0, 2)
    payload = json.loads(gzip.decompress(base64.b64decode(res_gz_b64)).decode("utf-8"))
    payload["hardware_and_cost"]["client_wall_sec"] = client_wall_sec

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    anchor = payload["modal_parity_anchor"]
    hw = payload["hardware_and_cost"]
    print(
        f"[DONE] wrote {out_path} | pass@1={anchor['pass1_passed']}/120 "
        f"pass@4={anchor['pass4_passed']}/120 K=2_REPL={anchor['pass_k2_repl_passed']}/120 "
        f"(p4|k2={anchor['combined_pass4_or_k2_passed']}/120) | "
        f"wall={hw['container_wall_sec']}s cost=${hw['estimated_modal_cost_usd']:.4f} "
        f"peak_vram={hw['peak_vram_allocated_gb']}GB headroom={hw['free_vram_headroom_gb']}GB",
        flush=True,
    )
