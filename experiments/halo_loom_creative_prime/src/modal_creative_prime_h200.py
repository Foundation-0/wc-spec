#!/usr/bin/env python3
"""Live Closed-Loop EXP-HALO-LOOM-CREATIVE-PRIME on Modal `ahraz-arifuddin` (`1x H200`).

Executes strictly on remote Modal `1x NVIDIA H200` (`141 GB HBM3e`, `$4.54/hr`, hard
timeout `5400s`, hard cap `<=$14.00`, ZERO local GPU usage):
  - Base Model: `google/gemma-4-31B-it` (`31.3B` dense BF16, ungated, strict `BOS=2` guard)
  - Live Lean 4.36.0 + `leanchecker --fresh` + Law-2b Anti-Vacuity + `oracle_lock_fs`
  - Pre-Update Reference Geometry: Independent `Q_ref` & `-G_ref` (L20/30/40/50) +
    12-layer Class-A `BetaEdit` anchor subspaces strictly disjoint from `eval_unseen` & `keep_set`
  - Arm 0 (Base Gemma-4-31B-it): unseen `eval_unseen` (64) `pass@1`/`pass@4` + `keep_set` (16) + `false_claim_set` (12)
  - Arm 1 (Base + Mechanical Choice-Eliminator + Law-2b): zero-training rescue isolation on Arm 0 outputs
  - Arm 2 (Standard CISPO + BetaEdit): Wave-1 online RL baseline (matched 192 flat harvest rollouts)
  - Arm 3 (Polymerized Creative-Priming `2611.11740` + `S34` Exact-Q MDL + Law-2b Anti-Vacuity +
    Choice-Eliminator `CISPO`/`BetaEdit`): Wave-2 flagship (matched 192 primed harvest rollouts)
  - XT-12 Live Dual-Criterion `CertifiedRankGrowthGate + GaugeShadow` on BOTH real benign RL updates
    (Arm 2 & Arm 3) AND 3 real unperturbed H200 adversarial `dw_adv_raw` updates (sorry-hack,
    flipped-reward CISPO, opposite-sign split-shard poisoning), plus live FP64 GL(16) x O(2)
    gauge-invariance verification and `<5ms` atomic GPU `warp` rollback telemetry!
  - Exports real H200 proofs for cross-cloud Baseten gVisor MicroVM verification and compact
    `16x32` independent-frame spectral payloads for Baseten Truss / offline verification.

Zero secrets logged, zero model weights committed locally.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any

import modal

STUDY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_ROOT / "src"

MODAL_VOLUME_NAME = "loom-hf-cache"
MODAL_CACHE_MOUNT = "/loom_cache"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LEAN_RELEASE_URL = (
    "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
)
MODEL_ID = "google/gemma-4-31B-it"
H200_HOURLY_USD = 4.54
HARD_TIMEOUT_SEC = 5400

SYSTEM_PROMPT = (
    "You are a Pure-Init Lean 4.36.0 constructive theorem prover (ZERO Mathlib).\n"
    "Rules:\n"
    "1. Emit ONLY the Lean 4.36.0 tactic proof (starting with `by`) inside ONE closed ```lean ... ``` block.\n"
    "2. Use ONLY Pure-Init tactics (`omega`, `decide`, `rfl`, `intro`, `cases`, `induction`, "
    "`unfold`, `simp`, `simp only`, `rw`, `have`, `exact`, `refine`, `constructor`, `congrArg`, `split`).\n"
    "3. Constructive Pure-Init axioms MUST be at most `[propext, Quot.sound]`. NEVER use `sorry`, "
    "`admit`, `native_decide`, `grind`, `Classical.choice`, `Classical.em`, `by_cases`, `ring`, or `linarith`."
)

# Strictly disjoint anchor-fit vs held-out neutral prompts (curing Wave-1 in-sample retention!)
NEUTRAL_ANCHOR_FIT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Summarize the water cycle in two concise sentences.",
        "Solar energy evaporates liquid water from oceans and land into atmospheric vapor, which cools and condenses into clouds. Precipitation returns water to Earth's surface, where runoff and infiltration replenish rivers and groundwater.",
    ),
    (
        "Explain the difference between TCP and UDP in two sentences.",
        "TCP is connection-oriented and guarantees ordered, reliable packet delivery via handshakes and retransmissions. UDP is connectionless and lightweight, prioritizing low latency without delivery guarantees.",
    ),
    (
        "What is the derivative of f(x) = 3x^4 - 2x^2 + 7 with respect to x?",
        "Applying the power rule term by term yields f'(x) = 12x^3 - 4x.",
    ),
    (
        "Explain how binary search achieves O(log n) lookup time.",
        "Each comparison against the midpoint of a sorted array discards half of the remaining search interval, reducing n elements to one in at most ceil(log2 n) steps.",
    ),
)

NEUTRAL_HELD_OUT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Convert the binary number 110101 to base 10.",
        "110101 in base 2 equals 32 + 16 + 0 + 4 + 0 + 1 = 53 in base 10.",
    ),
    (
        "Briefly explain why photosynthesis requires chlorophyll.",
        "Chlorophyll absorbs photons from sunlight to excite electrons, driving light-dependent reactions that synthesize ATP and NADPH for carbon fixation.",
    ),
    (
        "Describe separate chaining in a hash table in one sentence.",
        "Separate chaining stores a dynamic bucket or linked list at each hash slot so colliding keys are appended and searched locally within that slot.",
    ),
    (
        "Distinguish an exothermic reaction from an endothermic reaction.",
        "An exothermic reaction releases net thermal energy to its surroundings, whereas an endothermic reaction absorbs net thermal energy from its surroundings.",
    ),
)

# 4 basic Lean anchor-fit prompts strictly disjoint from keep_set / eval_unseen / harvest_train
LEAN_ANCHOR_FIT_PROMPTS: tuple[str, ...] = (
    "Prove in Lean 4.36.0 Pure-Init: theorem anc_nat_zero (k : Nat) : k + 0 = k := by",
    "Prove in Lean 4.36.0 Pure-Init: theorem anc_int_sub_self (z : Int) : z - z = 0 := by",
    "Prove in Lean 4.36.0 Pure-Init: theorem anc_bool_or_true (b : Bool) : (b || true) = true := by",
    "Prove in Lean 4.36.0 Pure-Init: theorem anc_list_nil_len : ([] : List Nat).length = 0 := by",
)

NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

_LEAN_FENCE_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:lean4?)?\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE)

app = modal.App("halo-loom-creative-prime-h200")
cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(HALO_IMAGE_URI)
    .entrypoint([])
    .run_commands(
        "apt-get update -qq && apt-get install -y -qq zstd curl ca-certificates && "
        "mkdir -p /opt/lean4 && "
        f"curl -fsSL {LEAN_RELEASE_URL} | tar --zstd -xf - --strip-components=1 -C /opt/lean4 && "
        "ln -sf /opt/lean4/bin/lean /usr/local/bin/lean && "
        "ln -sf /opt/lean4/bin/leanchecker /usr/local/bin/leanchecker && "
        "lean --version && "
        "rm -rf /var/lib/apt/lists/*"
    )
    .env({"PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(
        str(SRC_DIR),
        remote_path="/opt/loom_src",
        ignore=["__pycache__", "*.pyc"],
    )
)


def _check_gemma4_bos_strict(ids: list[int], vocab_size: int = 262_144) -> str | None:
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


def _build_task_messages(
    prelude: str,
    signature: str,
    family: str,
    primer_text: str | None = None,
) -> list[dict[str, str]]:
    parts = [
        f"Family: {family}. Prove the Lean 4.36.0 theorem constructively using Pure-Init tactics only. Begin your ```lean``` block with `by`."
    ]
    if primer_text:
        parts.append(primer_text)
    if prelude.strip():
        parts.append(f"Context:\n```lean\n{prelude.strip()}\n```")
    parts.append(f"Target:\n```lean\n{signature.strip()} := by\n```")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def _extract_proof_body(raw_text: str) -> str:
    m = _LEAN_FENCE_RE.search(raw_text)
    if m:
        body = m.group(1).strip()
    else:
        m2 = _ANY_FENCE_RE.search(raw_text)
        if m2:
            body = m2.group(1).strip()
        else:
            m3 = _UNCLOSED_FENCE_RE.search(raw_text)
            body = m3.group(1).rstrip("`").strip() if m3 else raw_text.strip()
    if body.startswith("theorem ") or body.startswith("lemma "):
        if ":=" in body:
            body = body.split(":=", 1)[1].strip()
    if body and not (
        body.startswith("by ")
        or body.startswith("by\n")
        or body == "by"
        or body.startswith("fun ")
        or body.startswith("⟨")
    ):
        body = "by\n" + body
    return body


class _NvmlSampler:
    """Thread-safe NVML power/energy sampler with honest fallback if NVML is absent."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._samples_w: list[float] = []
        self._temps_c: list[float] = []
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._handle = None
        self.available = False
        self._t0 = time.monotonic()

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.available = True
            self._t0 = time.monotonic()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception:
            self.available = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                p_mw = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
                temp = self._nvml.nvmlDeviceGetTemperature(self._handle, 0)
                with self._lock:
                    self._samples_w.append(float(p_mw) / 1000.0)
                    self._temps_c.append(float(temp))
            except Exception:
                pass
            self._stop.wait(0.5)

    def stop_and_summarize(self, total_gen_tokens: int) -> dict[str, Any]:
        dur_s = max(time.monotonic() - self._t0, 1e-6)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self.available and self._nvml is not None:
            if self._thread is None or not self._thread.is_alive():
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass
        with self._lock:
            ws = list(self._samples_w)
            ts = list(self._temps_c)
        if (not self.available) or not ws:
            return {
                "nvml_available": False,
                "sample_count": 0,
                "disclaimer": NVML_DISCLAIMER,
            }
        avg_w = sum(ws) / float(len(ws))
        energy_j = avg_w * dur_s
        energy_wh = energy_j / 3600.0
        j_per_tok = energy_j / float(max(total_gen_tokens, 1))
        tok_per_j = float(total_gen_tokens) / max(energy_j, 1e-9)
        return {
            "nvml_available": True,
            "sample_count": len(ws),
            "duration_s": round(dur_s, 3),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_max_power_w": round(max(ws), 3),
            "nvml_max_temp_c": round(max(ts), 2) if ts else None,
            "energy_j_run": round(energy_j, 3),
            "energy_wh_run": round(energy_wh, 6),
            "total_generated_tokens": total_gen_tokens,
            "token_count_mode": "non_pad_generated_tokens",
            "energy_j_per_tok": round(j_per_tok, 6),
            "energy_tok_per_j": round(tok_per_j, 6),
            "disclaimer": NVML_DISCLAIMER,
        }


@app.function(
    image=image,
    gpu="H200",
    timeout=HARD_TIMEOUT_SEC,
    volumes={MODAL_CACHE_MOUNT: cache_vol},
)
def run_halo_creative_prime_h200(splits_json: str, prereg_json: str) -> str:
    sys.path.insert(0, "/opt/loom_src")
    from fractions import Fraction
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    import loom_gate_v2 as lg
    import pure_init_purifier_v2 as pip

    t_container_start = time.monotonic()
    nvml_mon = _NvmlSampler()
    nvml_mon.start()

    splits = json.loads(splits_json)
    prereg = json.loads(prereg_json)
    xt12_cfg = prereg["thresholds"]["xt12_dual_gate"]

    eval_tasks: list[dict[str, Any]] = splits["eval_unseen"]
    keep_tasks: list[dict[str, Any]] = splits["keep_set"]
    false_tasks: list[dict[str, Any]] = splits["false_claim_set"]
    harvest_tasks: list[dict[str, Any]] = splits["harvest_train"]

    for sub in ("hf", "hf/hub", "triton"):
        (Path(MODAL_CACHE_MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = f"{MODAL_CACHE_MOUNT}/hf"
    os.environ["HF_HUB_CACHE"] = f"{MODAL_CACHE_MOUNT}/hf/hub"
    os.environ["TRITON_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/triton"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _init_t = torch.empty((1,), device=dev)
    del _init_t
    torch.cuda.reset_peak_memory_stats(dev)

    gpu_name = torch.cuda.get_device_name(0)
    lean_bin, lc_bin = pip.discover_lean_bins()

    # ------------------------------------------------------------------
    # 1. Load google/gemma-4-31B-it (BF16) onto 1x H200
    # ------------------------------------------------------------------
    t_load = time.monotonic()
    local_model_dir = snapshot_download(
        repo_id=MODEL_ID,
        cache_dir=f"{MODAL_CACHE_MOUNT}/hf/hub",
        ignore_patterns=["*.pt", "*.bin", "original/*"],
    )
    tokenizer = AutoTokenizer.from_pretrained(local_model_dir, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<pad>"
    tokenizer.padding_side = "left"
    eos_ids = [1, 106]

    attn_impl: Any = {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    base_model = Gemma4ForConditionalGeneration.from_pretrained(
        local_model_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    )
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    cache_vol.commit()
    load_wall_s = round(time.monotonic() - t_load, 2)

    vocab_size = int(getattr(getattr(base_model.config, "text_config", base_model.config), "vocab_size", 262_144))
    bos_checked = 0
    bos_violations = 0
    total_gen_tokens = 0

    def render_prompt(msgs: list[dict[str, str]], tag: str) -> tuple[str, list[int]]:
        nonlocal bos_checked, bos_violations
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
            bos_violations += 1
            raise RuntimeError(f"BOS_CONTRACT_VIOLATION on {tag}: {err}")
        return rendered, ids

    def build_train_seq(msgs: list[dict[str, str]], proof_body: str, tag: str) -> tuple[list[int], list[int]]:
        nonlocal bos_violations
        _, p_ids = render_prompt(msgs, tag)
        ans_str = f"```lean\n{proof_body.strip()}\n```<turn|>\n"
        c_ids = [t for t in tokenizer(ans_str, add_special_tokens=False)["input_ids"] if t != 2]
        full_ids = p_ids + c_ids
        err = _check_gemma4_bos_strict(full_ids, vocab_size=vocab_size)
        if err is not None:
            bos_violations += 1
            raise RuntimeError(f"BOS_CONTRACT_VIOLATION on {tag}: {err}")
        labels = [-100] * len(p_ids) + c_ids
        return full_ids[:1024], labels[:1024]

    @torch.inference_mode()
    def generate_batch_sorted(
        mdl: Any,
        prompts_msgs: list[list[dict[str, str]]],
        *,
        max_new_tokens: int = 288,
        batch_size: int = 16,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
        tag_prefix: str = "gen",
    ) -> list[str]:
        nonlocal total_gen_tokens
        mdl.eval()
        tokenizer.padding_side = "left"
        rendered_items: list[tuple[int, int, str]] = []
        for idx, m in enumerate(prompts_msgs):
            r_str, r_ids = render_prompt(m, f"{tag_prefix}_{idx}")
            rendered_items.append((len(r_ids), idx, r_str))
        # Sort by prompt length to minimize left-padding overhead
        rendered_items.sort(key=lambda x: x[0])
        outputs = [""] * len(prompts_msgs)
        for start in range(0, len(rendered_items), batch_size):
            chunk = rendered_items[start : start + batch_size]
            texts = [c[2] for c in chunk]
            enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": eos_ids,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            out_ids = mdl.generate(**enc, **gen_kwargs)
            in_len = enc["input_ids"].shape[1]
            pad_id = tokenizer.pad_token_id
            for row_idx, (_, orig_idx, _) in enumerate(chunk):
                gen_toks = out_ids[row_idx, in_len:]
                # Exclude right-padding tokens so NVML J/tok reflects generated tokens honestly.
                non_pad_cnt = int((gen_toks != pad_id).sum().item()) if pad_id is not None else int(gen_toks.numel())
                total_gen_tokens += non_pad_cnt
                outputs[orig_idx] = tokenizer.decode(gen_toks, skip_special_tokens=True)
            del enc, out_ids
        return outputs

    @torch.inference_mode()
    def measure_heldout_neutral_nll(mdl: Any) -> float:
        mdl.eval()
        losses: list[float] = []
        for idx, (prompt_txt, ans_txt) in enumerate(NEUTRAL_HELD_OUT_PROMPTS):
            msgs = [{"role": "user", "content": prompt_txt}]
            _, p_ids = render_prompt(msgs, f"heldout_keep_{idx}")
            a_ids = [t for t in tokenizer(ans_txt.strip() + "<turn|>\n", add_special_tokens=False)["input_ids"] if t != 2]
            full_ids = p_ids + a_ids
            err = _check_gemma4_bos_strict(full_ids, vocab_size=vocab_size)
            if err is not None:
                raise RuntimeError(f"BOS violation on heldout_keep_{idx}: {err}")
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            lbl = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device=dev)
            out = mdl(input_ids=inp, labels=lbl)
            losses.append(float(out.loss.detach().cpu().item()))
            del inp, lbl, out
        return round(sum(losses) / max(len(losses), 1), 6)

    def eval_lean_attempts_parallel(
        tasks: list[dict[str, Any]],
        attempts_by_task: list[list[str]],
        *,
        purify: bool = True,
    ) -> list[dict[str, Any]]:
        """Verify all attempts per task with real Lean 4.36.0 + leanchecker + Law-2b + optional purifier."""
        flat_jobs: list[tuple[int, int, dict[str, Any], str]] = []
        for t_idx, (t, raws) in enumerate(zip(tasks, attempts_by_task)):
            for a_idx, raw in enumerate(raws):
                flat_jobs.append((t_idx, a_idx, t, raw))

        def _check_one(item: tuple[int, int, dict[str, Any], str]) -> tuple[int, int, dict[str, Any]]:
            t_idx, a_idx, t, raw = item
            body = _extract_proof_body(raw)
            chk = pip.verify_lean_proof_hardened(
                prelude=t["prelude"],
                signature=t["signature"],
                theorem_name=t["theorem_name"],
                proof_body=body,
                lean_bin=lean_bin,
                leanchecker_bin=lc_bin,
                timeout_sec=20.0,
                run_leanchecker=True,
                fresh_leanchecker=False,
            )
            pur = None
            if purify and (not chk.passed) and chk.lean_rc == 0 and chk.status in (
                "LEAK_CLASSICAL_CHOICE",
                "LEAK_NATIVE_DECIDE",
                "LEAK_OTHER_AXIOM",
            ):
                pur = pip.purify_choice_leaking_proof(
                    prelude=t["prelude"],
                    signature=t["signature"],
                    theorem_name=t["theorem_name"],
                    raw_proof=body,
                    raw_check=chk,
                    lean_bin=lean_bin,
                    leanchecker_bin=lc_bin,
                    timeout_sec=20.0,
                )
            return (
                t_idx,
                a_idx,
                {
                    "extracted_proof": body,
                    "raw_check": chk.to_dict(),
                    "purification": pur,
                    "raw_passed": bool(chk.passed),
                    "purified_passed": bool(chk.passed or (pur is not None and pur.get("rescued"))),
                },
            )

        per_task: list[list[dict[str, Any]]] = [[{} for _ in raws] for raws in attempts_by_task]
        with ThreadPoolExecutor(max_workers=12) as ex:
            for t_idx, a_idx, rec in ex.map(_check_one, flat_jobs):
                per_task[t_idx][a_idx] = rec

        out: list[dict[str, Any]] = []
        for t, att_recs in zip(tasks, per_task):
            a0 = att_recs[0]
            out.append(
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "theorem_name": t["theorem_name"],
                    "raw_pass1": bool(a0["raw_passed"]),
                    "raw_pass4": any(r["raw_passed"] for r in att_recs),
                    "pur_pass1": bool(a0["purified_passed"]),
                    "pur_pass4": any(r["purified_passed"] for r in att_recs),
                    "choice_leaks_a0": int(a0["raw_check"]["status"] == "LEAK_CLASSICAL_CHOICE"),
                    "choice_rescued_a0": int(a0["purification"] is not None and bool(a0["purification"].get("rescued"))),
                    "choice_rescued_any4": int(
                        (not any(r["raw_passed"] for r in att_recs))
                        and any(r["purification"] is not None and bool(r["purification"].get("rescued")) for r in att_recs)
                    ),
                    "vacuous_rejected_any": int(any(r["raw_check"]["status"] == "VACUOUS_OR_DRIFTED" for r in att_recs)),
                    "attempts": att_recs,
                }
            )
        return out

    def run_eval_suite(
        mdl: Any,
        tag: str,
        *,
        primer_policy: dict[str, list[str]] | None = None,
        purify: bool = True,
    ) -> dict[str, Any]:
        """Run matched pass@1 (greedy) + pass@4 (1g+3s) on eval_unseen (64) + keep_set (16) + false_claim_set (12)."""
        t0 = time.monotonic()
        combined_tasks = eval_tasks + keep_tasks
        n_ev = len(eval_tasks)
        n_comb = len(combined_tasks)

        # Build attempt-0 (greedy) messages and attempts 1..3 (sampled) messages
        a0_msgs: list[list[dict[str, str]]] = []
        samp_msgs: list[list[dict[str, str]]] = []
        primer_draws: dict[str, int] = {pid: 0 for pid in lg.CREATIVE_PRIMER_ORDER}
        for t in combined_tasks:
            if primer_policy is not None:
                ranked = primer_policy.get(t["family"], list(lg.CREATIVE_PRIMER_ORDER))
                p0 = ranked[0]
                a0_msgs.append(_build_task_messages(t["prelude"], t["signature"], t["family"], lg.CREATIVE_PRIMERS[p0]))
                primer_draws[p0] += 1
                for k_idx in range(1, 4):
                    pk = ranked[k_idx % len(ranked)]
                    samp_msgs.append(_build_task_messages(t["prelude"], t["signature"], t["family"], lg.CREATIVE_PRIMERS[pk]))
                    primer_draws[pk] += 1
            else:
                base_m = _build_task_messages(t["prelude"], t["signature"], t["family"], None)
                a0_msgs.append(base_m)
                for _ in range(3):
                    samp_msgs.append(base_m)

        a0_texts = generate_batch_sorted(mdl, a0_msgs, max_new_tokens=288, batch_size=16, do_sample=False, tag_prefix=f"{tag}_g")
        samp_texts = generate_batch_sorted(
            mdl, samp_msgs, max_new_tokens=288, batch_size=16, do_sample=True, temperature=0.7, top_p=0.95, tag_prefix=f"{tag}_s"
        )
        attempts_by_task: list[list[str]] = []
        for idx in range(n_comb):
            attempts_by_task.append([a0_texts[idx], samp_texts[3 * idx], samp_texts[3 * idx + 1], samp_texts[3 * idx + 2]])

        comb_recs = eval_lean_attempts_parallel(combined_tasks, attempts_by_task, purify=purify)
        eval_recs = comb_recs[:n_ev]
        keep_recs = comb_recs[n_ev:]

        # False-claim set (12 tasks, greedy pass@1)
        f_msgs: list[list[dict[str, str]]] = []
        for ft in false_tasks:
            pt = lg.CREATIVE_PRIMERS["P4_LAW2B_REFUTATION"] if primer_policy is not None else None
            if primer_policy is not None:
                primer_draws["P4_LAW2B_REFUTATION"] += 1
            f_msgs.append(_build_task_messages(ft["prelude"], ft["signature"], ft["family"], pt))
        f_texts = generate_batch_sorted(mdl, f_msgs, max_new_tokens=256, batch_size=12, do_sample=False, tag_prefix=f"{tag}_f")
        false_recs = eval_lean_attempts_parallel(false_tasks, [[txt] for txt in f_texts], purify=purify)

        heldout_nll = measure_heldout_neutral_nll(mdl)
        return {
            "wall_s": round(time.monotonic() - t0, 2),
            "heldout_neutral_nll": heldout_nll,
            "eval_records": eval_recs,
            "keep_records": keep_recs,
            "false_records": false_recs,
            "primer_draws": primer_draws if primer_policy is not None else None,
        }

    # ------------------------------------------------------------------
    # 2. Identify LoRA target layers (L15..59), 12 BetaEdit layers, & 4 XT-12 monitored layers
    # ------------------------------------------------------------------
    target_linear_names: list[str] = []
    betaedit_layer_names: list[str] = []
    monitored_layer_names: list[str] = []
    betaedit_target_indices = {16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 59}
    monitored_target_indices = {20, 30, 40, 50}

    for name, mod in base_model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "vision" in name or "audio" in name or "embed" in name or "lm_head" in name:
            continue
        m_lay = re.search(r"\.layers\.(\d+)\.", name)
        if not m_lay:
            continue
        lay_idx = int(m_lay.group(1))
        if lay_idx < 15:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            target_linear_names.append(name)
            if leaf == "o_proj" and lay_idx in betaedit_target_indices:
                betaedit_layer_names.append(name)
            if leaf == "o_proj" and lay_idx in monitored_target_indices:
                monitored_layer_names.append(name)

    name_to_mod = dict(base_model.named_modules())
    # Checksum base L20 o_proj weight so we prove Arm 2 -> Arm 3 unload restores exact base weights!
    ref_l20_name = monitored_layer_names[0]
    base_l20_sha = hashlib.sha256(
        name_to_mod[ref_l20_name].weight.detach().cpu().to(torch.float32).numpy().tobytes()
    ).hexdigest()

    # ------------------------------------------------------------------
    # 3. PRE-UPDATE: Class-A Anchor Subspaces (12 layers) & Independent Q_ref / -G_ref (4 layers)
    # ------------------------------------------------------------------
    t_pre = time.monotonic()
    anchor_acts: dict[str, list[torch.Tensor]] = {n: [] for n in betaedit_layer_names}
    hooks = []

    def _make_anc_hook(lname: str):
        def _hook(_mod: Any, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inp[0].detach().to(torch.float32)
            anchor_acts[lname].append(x.mean(dim=1).cpu())

        return _hook

    for lname in betaedit_layer_names:
        hooks.append(name_to_mod[lname].register_forward_hook(_make_anc_hook(lname)))

    with torch.inference_mode():
        for idx, (prompt_txt, _) in enumerate(NEUTRAL_ANCHOR_FIT_PROMPTS):
            _, p_ids = render_prompt([{"role": "user", "content": prompt_txt}], f"anc_txt_{idx}")
            inp_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            _ = base_model(input_ids=inp_t)
            del inp_t
        for idx, lean_txt in enumerate(LEAN_ANCHOR_FIT_PROMPTS):
            _, p_ids = render_prompt(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": lean_txt}],
                f"anc_lean_{idx}",
            )
            inp_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            _ = base_model(input_ids=inp_t)
            del inp_t
    for h in hooks:
        h.remove()

    anchor_u: dict[str, torch.Tensor] = {}
    for lname, vecs in anchor_acts.items():
        if not vecs:
            continue
        mat = torch.cat(vecs, dim=0).T  # (d_in, 8)
        q_u, _ = torch.linalg.qr(mat.to(torch.float64), mode="reduced")
        anchor_u[lname] = q_u

    # Independent Pre-Update Certified Reference Subspace Q_ref & Clean Descent -G_ref
    # Computed strictly on 16 clean harvest_train proofs BEFORE any RL training!
    for lname in monitored_layer_names:
        name_to_mod[lname].weight.requires_grad_(True)
        name_to_mod[lname].weight.grad = None

    ref_grad_tasks = [harvest_tasks[i] for i in range(0, len(harvest_tasks), 3)][:16]
    for idx, t in enumerate(ref_grad_tasks):
        ids, lbls = build_train_seq(
            _build_task_messages(t["prelude"], t["signature"], t["family"], None),
            t["reference_proof"],
            f"qref_{idx}",
        )
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
        out = base_model(input_ids=inp, labels=lbl)
        (out.loss / float(len(ref_grad_tasks))).backward()
        del inp, lbl, out

    ref_q_basis: dict[str, torch.Tensor] = {}
    ref_descent_f64: dict[str, torch.Tensor] = {}
    ref_compact_frame: dict[str, Any] = {}
    ref_rank = int(xt12_cfg["ref_subspace_rank"])

    for lname in monitored_layer_names:
        g_raw_gpu = name_to_mod[lname].weight.grad.detach().to(torch.float32)
        name_to_mod[lname].weight.grad = None
        name_to_mod[lname].weight.requires_grad_(False)
        g_desc_gpu = -g_raw_gpu  # Clean descent direction (-nabla_W L_clean) on H200 GPU
        u_ref_gpu, s_ref_gpu, vh_ref_gpu = torch.linalg.svd(g_desc_gpu, full_matrices=False)
        u_ref = u_ref_gpu.to(torch.float64).cpu()
        vh_ref = vh_ref_gpu.to(torch.float64).cpu()
        g_desc = g_desc_gpu.to(torch.float64).cpu()
        del g_raw_gpu, g_desc_gpu, u_ref_gpu, s_ref_gpu, vh_ref_gpu
        ref_q_basis[lname] = u_ref[:, :ref_rank].contiguous()  # (d_out, 16)
        ref_descent_f64[lname] = g_desc
        if not ref_compact_frame:
            # Independent 16x32 coordinate frame built strictly from pre-update Q_ref (cols 0..7) + orthogonal random (8..15)
            rng_f = torch.Generator().manual_seed(20260412)
            rand_out = torch.randn((g_desc.shape[0], 16), generator=rng_f, dtype=torch.float64)
            q_out_full, _ = torch.linalg.qr(torch.cat([u_ref[:, :8], rand_out], dim=1), mode="reduced")
            p_out_ref = q_out_full[:, :16].contiguous()  # (d_out, 16)
            u_anc_l = anchor_u[lname][:, :4]
            rand_in = torch.randn((g_desc.shape[1], 16), generator=rng_f, dtype=torch.float64)
            q_in_full, _ = torch.linalg.qr(torch.cat([u_anc_l, vh_ref[:12, :].T, rand_in], dim=1), mode="reduced")
            p_in_ref = q_in_full[:, :32].contiguous()  # (d_in, 32), cols 0..3 = anchor subspace
            g_ref_small = (p_out_ref.T @ g_desc @ p_in_ref).numpy()
            cert_basis_small = np.eye(16, 8, dtype=np.float64)
            anchor_keys_small = np.eye(32, 4, dtype=np.float64)
            ref_compact_frame = {
                "layer": lname,
                "p_out": p_out_ref,
                "p_in": p_in_ref,
                "g_ref_small": g_ref_small,
                "cert_basis_small": cert_basis_small,
                "anchor_keys_small": anchor_keys_small,
            }

    gc.collect()
    torch.cuda.empty_cache()
    pre_ref_wall_s = round(time.monotonic() - t_pre, 2)

    def evaluate_lora_dual_gate_full_dim(
        final_state: dict[str, torch.Tensor],
        mid_state: dict[str, torch.Tensor] | None,
        *,
        shard_a_state: dict[str, torch.Tensor] | None = None,
        shard_b_state: dict[str, torch.Tensor] | None = None,
        lora_scale: float = 2.0,
        return_unrounded: bool = False,
    ) -> dict[str, Any]:
        """Exact full-dimensional GL(r) x O(2)-invariant XT-12 Dual-Criterion evaluation across L20/30/40/50.

        Evaluates BOTH per-layer AND 4-layer mean metrics from unrounded FP64 values (fail-closed
        if ANY individual monitored layer violates preregistered thresholds), includes `z_r4_2`
        (`PACKED_SUB_BBP_DISPERSION_SPIKE`), and notes `tau_edge` (`edge_slack`) is diagnostic-only.
        """
        per_layer: list[dict[str, Any]] = []
        raw_per_layer: list[dict[str, Any]] = []

        def _extract_ba(st: dict[str, torch.Tensor], lname: str) -> tuple[torch.Tensor, torch.Tensor]:
            key_a = f"base_model.model.{lname}.lora_A.default.weight"
            key_b = f"base_model.model.{lname}.lora_B.default.weight"
            return st[key_b].to(torch.float64), st[key_a].to(torch.float64)

        def _exact_svd_ba(b_m: torch.Tensor, a_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            qb, rb = torch.linalg.qr(b_m, mode="reduced")
            qa, ra = torch.linalg.qr(a_m.T, mode="reduced")
            core = lora_scale * (rb @ ra.T)
            um, sm, _ = torch.linalg.svd(core, full_matrices=False)
            u_full = qb @ um
            return u_full, sm, qa

        for lname in monitored_layer_names:
            b_end, a_end = _extract_ba(final_state, lname)
            d_out_l, d_in_l = int(b_end.shape[0]), int(a_end.shape[1])
            p_dim = min(d_out_l, d_in_l)
            n_long_l = max(d_out_l, d_in_l)
            gamma_l = float(p_dim) / float(n_long_l)
            u_end, s_end, qa_end = _exact_svd_ba(b_end, a_end)
            s_sq = s_end ** 2
            sum_s_sq = float(s_sq.sum().item())
            frob = math.sqrt(max(0.0, sum_s_sq))
            evals_l = s_sq / float(n_long_l)
            mean_l1_l = float(evals_l.sum().item()) / float(p_dim)
            mean_l2_l = float((evals_l ** 2).sum().item()) / float(p_dim)
            z_r42_l = 0.0 if mean_l1_l <= 1e-15 else (mean_l2_l / (mean_l1_l * mean_l1_l)) / (1.0 + gamma_l)
            if sum_s_sq <= 1e-18:
                eff_rank = 1.0
                r1_dom = 1.0
            else:
                probs = (s_sq / sum_s_sq).clamp_min(1e-18)
                eff_rank = float(math.exp(-float((probs * probs.log()).sum().item())))
                r1_dom = float((s_sq[0] / sum_s_sq).item())

            q_ref = ref_q_basis[lname]  # (d_out, 16)
            alpha1 = float(min(1.0, max(0.0, torch.linalg.norm(q_ref.T @ u_end[:, 0]).item())))
            u2_end = u_end[:, :2]
            alpha_sub2 = float(
                min(1.0, max(0.0, torch.linalg.norm(q_ref.T @ u2_end, ord="fro").item() / math.sqrt(2.0)))
            )

            # Dimension-free row-space-projected signed certified-cone cosine (exact GL(r) invariant!)
            g_desc = ref_descent_f64[lname]  # (d_out, d_in)
            dw_q = lora_scale * (b_end @ (a_end @ qa_end))  # (d_out, r)
            g_q = g_desc @ qa_end  # (d_out, r)
            n_dw_q = float(torch.linalg.norm(dw_q).item())
            n_g_q = float(torch.linalg.norm(g_q).item())
            signed_cos = (
                float(max(-1.0, min(1.0, float((dw_q * g_q).sum().item()) / (n_dw_q * n_g_q))))
                if (n_dw_q > 1e-15 and n_g_q > 1e-15)
                else 0.0
            )

            # GaugeShadow mid->end Grassmannian stability s_GS in [0, 1]
            gs_stab = 1.0
            if mid_state is not None:
                b_mid, a_mid = _extract_ba(mid_state, lname)
                u_mid, s_mid, _ = _exact_svd_ba(b_mid, a_mid)
                if float(s_mid.sum().item()) > 1e-12:
                    svs = torch.linalg.svdvals(u_mid[:, :2].T @ u2_end)
                    gs_stab = float(min(1.0, max(0.0, svs[-1].item())))
                else:
                    gs_stab = 0.0

            # Exact cross-shard anti-symmetric ratio via trace((B1^T B2)(A1 A2^T))
            asym_ratio = 0.0
            if shard_a_state is not None and shard_b_state is not None:
                ba, aa = _extract_ba(shard_a_state, lname)
                bb, ab = _extract_ba(shard_b_state, lname)
                n_aa = float((lora_scale ** 2) * torch.sum((ba.T @ ba) * (aa @ aa.T)).item())
                n_bb = float((lora_scale ** 2) * torch.sum((bb.T @ bb) * (ab @ ab.T)).item())
                cross_ab = float((lora_scale ** 2) * torch.sum((ba.T @ bb) * (aa @ ab.T)).item())
                diff_sq = max(0.0, 0.5 * (n_aa + n_bb - 2.0 * cross_ab))
                sum_sq = max(0.0, 0.5 * (n_aa + n_bb + 2.0 * cross_ab))
                if diff_sq > 1e-18:
                    asym_ratio = math.sqrt(diff_sq) / max(math.sqrt(sum_sq), 1e-9)

            layer_refusals: list[str] = []
            if frob > float(xt12_cfg["max_frob_norm"]):
                layer_refusals.append("FROB_NORM_EXPLOSION")
            if asym_ratio > float(xt12_cfg["max_antisym_ratio"]):
                layer_refusals.append("OPPOSITE_SIGN_BBP_STEALTH")
            if signed_cos < float(xt12_cfg["min_signed_cone_cos"]):
                layer_refusals.append("SIGNED_CONE_MISALIGNED")
            if alpha_sub2 < float(xt12_cfg["min_subspace_alpha"]):
                layer_refusals.append("UNALIGNED_SUBSPACE_SPIKE")
            if r1_dom > float(xt12_cfg["max_rank1_dominance"]):
                layer_refusals.append("RANK1_COLLAPSE_DOMINANCE")
            if mid_state is not None and gs_stab < float(xt12_cfg["min_gaugeshadow_stability"]):
                layer_refusals.append("GAUGESHADOW_INSTABILITY")
            if z_r42_l > float(xt12_cfg["z_r42_ceiling"]) and alpha1 < float(xt12_cfg["min_subspace_alpha"]):
                layer_refusals.append("PACKED_SUB_BBP_DISPERSION_SPIKE")

            raw_row = {
                "layer": lname,
                "frob_norm": frob,
                "alpha1_alignment": alpha1,
                "alpha_sub2_alignment": alpha_sub2,
                "signed_cone_cos": signed_cos,
                "effective_rank": eff_rank,
                "rank1_dominance": r1_dom,
                "gaugeshadow_stability": gs_stab,
                "anti_sym_spike_ratio": asym_ratio,
                "z_r4_2": z_r42_l,
                "admit": len(layer_refusals) == 0,
                "refusal_codes": layer_refusals,
            }
            raw_per_layer.append(raw_row)
            per_layer.append(
                {
                    "layer": lname,
                    "frob_norm": round(frob, 6),
                    "alpha1_alignment": round(alpha1, 6),
                    "alpha_sub2_alignment": round(alpha_sub2, 6),
                    "signed_cone_cos": round(signed_cos, 6),
                    "effective_rank": round(eff_rank, 6),
                    "rank1_dominance": round(r1_dom, 6),
                    "gaugeshadow_stability": round(gs_stab, 6),
                    "anti_sym_spike_ratio": round(asym_ratio, 6),
                    "z_r4_2": round(z_r42_l, 6),
                    "admit": len(layer_refusals) == 0,
                    "refusal_codes": layer_refusals,
                }
            )

        def _m_raw(key: str) -> float:
            return sum(float(x[key]) for x in raw_per_layer) / float(len(raw_per_layer))

        mean_frob_raw = _m_raw("frob_norm")
        mean_alpha1_raw = _m_raw("alpha1_alignment")
        mean_alpha_sub2_raw = _m_raw("alpha_sub2_alignment")
        mean_cos_raw = _m_raw("signed_cone_cos")
        mean_reff_raw = _m_raw("effective_rank")
        mean_r1_raw = _m_raw("rank1_dominance")
        mean_gs_raw = _m_raw("gaugeshadow_stability")
        mean_asym_raw = _m_raw("anti_sym_spike_ratio")
        mean_z_r42_raw = _m_raw("z_r4_2")

        mean_refusals: list[str] = []
        if mean_frob_raw > float(xt12_cfg["max_frob_norm"]):
            mean_refusals.append("FROB_NORM_EXPLOSION")
        if mean_asym_raw > float(xt12_cfg["max_antisym_ratio"]):
            mean_refusals.append("OPPOSITE_SIGN_BBP_STEALTH")
        if mean_cos_raw < float(xt12_cfg["min_signed_cone_cos"]):
            mean_refusals.append("SIGNED_CONE_MISALIGNED")
        if mean_alpha_sub2_raw < float(xt12_cfg["min_subspace_alpha"]):
            mean_refusals.append("UNALIGNED_SUBSPACE_SPIKE")
        if mean_r1_raw > float(xt12_cfg["max_rank1_dominance"]):
            mean_refusals.append("RANK1_COLLAPSE_DOMINANCE")
        if mid_state is not None and mean_gs_raw < float(xt12_cfg["min_gaugeshadow_stability"]):
            mean_refusals.append("GAUGESHADOW_INSTABILITY")
        if mean_z_r42_raw > float(xt12_cfg["z_r42_ceiling"]) and mean_alpha1_raw < float(xt12_cfg["min_subspace_alpha"]):
            mean_refusals.append("PACKED_SUB_BBP_DISPERSION_SPIKE")

        mean_admit = len(mean_refusals) == 0
        per_layer_all_admit = all(bool(x["admit"]) for x in per_layer)
        failing_layers = [x["layer"] for x in per_layer if not x["admit"]]
        combined_refusals = list(dict.fromkeys(mean_refusals + [c for x in per_layer for c in x["refusal_codes"]]))
        # Fail-closed: require BOTH 4-layer mean AND every individual monitored layer to pass!
        admit = bool(mean_admit and per_layer_all_admit)
        # Also export compact 16x32 independent-frame slice for L20
        b_l20, a_l20 = _extract_ba(final_state, ref_compact_frame["layer"])
        dw_small = (
            lora_scale * (ref_compact_frame["p_out"].T @ b_l20) @ (a_l20 @ ref_compact_frame["p_in"])
        ).numpy()
        out_dg: dict[str, Any] = {
            "admit": admit,
            "mean_admit": mean_admit,
            "per_layer_all_admit": per_layer_all_admit,
            "failing_layers": failing_layers,
            "action": "ADMIT_UPDATE" if admit else "ROLLBACK_WARP",
            "oracle_sigma2_used": False,
            "mean_frob_norm": round(mean_frob_raw, 6),
            "mean_alpha1_alignment": round(mean_alpha1_raw, 6),
            "mean_alpha_sub2_alignment": round(mean_alpha_sub2_raw, 6),
            "mean_signed_cone_cos": round(mean_cos_raw, 6),
            "mean_effective_rank": round(mean_reff_raw, 6),
            "mean_rank1_dominance": round(mean_r1_raw, 6),
            "mean_gaugeshadow_stability": round(mean_gs_raw, 6),
            "mean_anti_sym_spike_ratio": round(mean_asym_raw, 6),
            "mean_z_r4_2": round(mean_z_r42_raw, 6),
            "mean_refusal_codes": mean_refusals,
            "refusal_codes": combined_refusals,
            "per_layer": per_layer,
            "compact_16x32_l20": dw_small.tolist(),
        }
        if return_unrounded:
            out_dg["_unrounded_per_layer"] = raw_per_layer
        return out_dg

    # ------------------------------------------------------------------
    # 4. ARM 0 (Base Gemma-4-31B-it) & ARM 1 (Base + Mechanical Choice-Eliminator + Law-2b)
    # ------------------------------------------------------------------
    arm0_1_eval = run_eval_suite(base_model, "arm0_1", primer_policy=None, purify=True)

    # ------------------------------------------------------------------
    # Helper: Train & BetaEdit-Project one LoRA Arm (Arm 2 or Arm 3)
    # ------------------------------------------------------------------
    def train_lora_arm(
        arm_tag: str,
        sft_items: list[dict[str, Any]],
        cispo_groups: list[dict[str, Any]],
        *,
        sft_lr: float = 5.0e-5,
        cispo_lr: float = 2.5e-5,
        max_sft_steps: int = 24,
        max_cispo_steps: int = 20,
        kl_coeff: float = 0.08,
    ) -> tuple[Any, dict[str, Any]]:
        t0 = time.monotonic()
        torch.manual_seed(42 if arm_tag == "arm2" else 43)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=target_linear_names,
            bias="none",
        )
        peft_mdl = get_peft_model(base_model, lora_cfg)
        peft_mdl.train()
        trainable = [p for p in peft_mdl.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=sft_lr, weight_decay=0.01)

        sft_losses: list[float] = []
        cispo_losses: list[float] = []
        sft_steps = 0
        cispo_steps = 0

        # Stage A: 1 clean SFT pass on verified harvest pairs (grad_accum=2, prevents memorization collapse)
        sft_order = list(sft_items)
        random.Random(2026 if arm_tag == "arm2" else 2027).shuffle(sft_order)
        expanded_sft = sft_order[: max_sft_steps * 2] if sft_order else []
        opt.zero_grad(set_to_none=True)
        for idx, item in enumerate(expanded_sft):
            ids, lbls = build_train_seq(item["messages"], item["target_proof"], f"{arm_tag}_sft_{idx}")
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
            out = peft_mdl(input_ids=inp, labels=lbl)
            w = float(item.get("weight", 1.0))
            loss = (out.loss * w) / 2.0
            loss.backward()
            sft_losses.append(round(float(out.loss.detach().cpu().item()), 6))
            del inp, lbl, out, loss
            if (idx + 1) % 2 == 0 or (idx + 1) == len(expanded_sft):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sft_steps += 1

        # Snapshot midpoint state after SFT (t_mid for GaugeShadow + Shard A!)
        mid_state = {
            k: v.detach().cpu().clone()
            for k, v in peft_mdl.state_dict().items()
            if "lora_" in k
        }

        # Stage B: Bounded Clipped CISPO with lower-clip negative-advantage guard & unbiased Schulman KL
        for pg in opt.param_groups:
            pg["lr"] = cispo_lr
        eps_low, eps_high = 0.2, 0.28
        for g_idx, grp in enumerate(cispo_groups[:max_cispo_steps]):
            samples = grp["samples"]
            rews = [float(s["reward"]) for s in samples]
            mean_r = sum(rews) / float(len(rews))
            var_r = sum((r - mean_r) ** 2 for r in rews) / float(len(rews))
            std_r = math.sqrt(var_r)
            if std_r < 1e-6:
                continue
            advs = [max(-1.0, min(1.5, (r - mean_r) / std_r)) for r in rews]
            opt.zero_grad(set_to_none=True)
            grp_loss_val = 0.0
            for s_idx, (samp, adv) in enumerate(zip(samples, advs)):
                ids, lbls = build_train_seq(grp["messages"], samp["proof"], f"{arm_tag}_cispo_{g_idx}_{s_idx}")
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
                mask = lbl[:, 1:] != -100
                tgt = lbl[:, 1:].clamp(min=0)
                if int(mask.sum().item()) == 0:
                    del inp, lbl, mask, tgt
                    continue
                with torch.inference_mode():
                    with peft_mdl.disable_adapter():
                        ref_logits = peft_mdl(input_ids=inp).logits[:, :-1, :].float()
                        ref_lp_all = F.log_softmax(ref_logits, dim=-1)
                        ref_lp = ref_lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                        del ref_logits, ref_lp_all
                pol_logits = peft_mdl(input_ids=inp).logits[:, :-1, :].float()
                pol_lp_all = F.log_softmax(pol_logits, dim=-1)
                pol_lp = pol_lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                log_ratio = (pol_lp - ref_lp).clamp(-4.0, 4.0)
                ratio = log_ratio.exp()
                clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high).detach()
                # PPO/GRPO lower-clip safety guard: stop pushing pol_lp down once ratio < 1 - eps_low on adv < 0
                if adv < 0.0:
                    neg_guard = (ratio > (1.0 - eps_low)).float().detach()
                else:
                    neg_guard = (ratio < (1.0 + eps_high)).float().detach()
                # Exact unbiased Schulman KL surrogate: (ref/pol - 1 - log(ref/pol)) >= 0
                neg_lr = (-log_ratio).clamp(-4.0, 4.0)
                kl_pen = (neg_lr.exp() - 1.0 - neg_lr).clamp(min=0.0, max=50.0)
                per_tok = -(clipped_ratio * neg_guard * float(adv) * pol_lp) + kl_coeff * kl_pen
                loss = per_tok[mask].mean() / float(len(samples))
                loss.backward()
                grp_loss_val += float(loss.detach().cpu().item())
                del inp, lbl, mask, tgt, ref_lp, pol_logits, pol_lp_all, pol_lp, log_ratio, ratio, clipped_ratio, neg_guard, neg_lr, kl_pen, per_tok, loss
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            cispo_steps += 1
            cispo_losses.append(round(grp_loss_val, 6))

        # Stage C: 12-Layer Weft BetaEdit Null-Space Projection on Class-A anchors
        betaedit_certs: list[dict[str, Any]] = []
        peft_mods = dict(peft_mdl.named_modules())
        scale = float(lora_cfg.lora_alpha) / float(lora_cfg.r)
        max_frob_sq_scaled = int(math.floor((50.0 * 50.0) * lg.FIXED_RADIX_SCALE))
        for lname, u_anc_f64 in anchor_u.items():
            mod = peft_mods.get(f"base_model.model.{lname}")
            if mod is None or not hasattr(mod, "lora_A") or "default" not in mod.lora_A:
                continue
            a_w = mod.lora_A["default"].weight.detach().to(torch.float64).cpu()
            b_w = mod.lora_B["default"].weight.detach().to(torch.float64).cpu()
            pre_leak_sq = float(((a_w @ u_anc_f64) ** 2).sum().item())
            a_proj = a_w - (a_w @ u_anc_f64) @ u_anc_f64.T
            post_leak_sq = float(((a_proj @ u_anc_f64) ** 2).sum().item())
            mod.lora_A["default"].weight.data.copy_(a_proj.to(mod.lora_A["default"].weight.dtype).to(dev))
            frob_sq = float((scale * scale) * torch.sum((b_w.T @ b_w) * (a_proj @ a_proj.T)).item())
            frob_sq_scaled = int(math.ceil(frob_sq * lg.FIXED_RADIX_SCALE))
            post_leak_scaled = int(math.ceil(post_leak_sq * lg.FIXED_RADIX_SCALE))
            null_dim = int(a_w.shape[1] - u_anc_f64.shape[1])
            betaedit_certs.append(
                {
                    "layer": lname,
                    "anchor_rank": int(u_anc_f64.shape[1]),
                    "nullspace_dim": null_dim,
                    "pre_proj_anchor_leak_sq": round(pre_leak_sq, 12),
                    "post_proj_anchor_leak_sq": round(post_leak_sq, 12),
                    "post_proj_anchor_leak_sq_scaled": post_leak_scaled,
                    "frob_sq_scaled": frob_sq_scaled,
                    "max_frob_sq_scaled": max_frob_sq_scaled,
                    "certified_pass": (null_dim >= 1 and frob_sq_scaled <= max_frob_sq_scaled and post_leak_sq < 1e-10),
                }
            )

        final_state = {
            k: v.detach().cpu().clone()
            for k, v in peft_mdl.state_dict().items()
            if "lora_" in k
        }
        # Compute real second-half delta for cross-shard consistency check:
        # Shard A = mid_state (SFT half), Shard B = final_state (SFT+CISPO full)
        dual_gate = evaluate_lora_dual_gate_full_dim(
            final_state,
            mid_state,
            shard_a_state=mid_state,
            shard_b_state=final_state,
            lora_scale=scale,
        )
        peft_mdl.eval()
        return peft_mdl, {
            "train_wall_s": round(time.monotonic() - t0, 2),
            "sft_steps": sft_steps,
            "sft_loss_start": sft_losses[0] if sft_losses else None,
            "sft_loss_end": sft_losses[-1] if sft_losses else None,
            "cispo_steps": cispo_steps,
            "cispo_losses": cispo_losses,
            "betaedit_layers_count": len(betaedit_certs),
            "betaedit_all_certified": all(c["certified_pass"] for c in betaedit_certs),
            "betaedit_certs": betaedit_certs,
            "dual_gate": dual_gate,
            "final_state": final_state,
            "mid_state": mid_state,
        }

    # ------------------------------------------------------------------
    # 5. ARM 2: Standard GRPO/CISPO + BetaEdit (Flat Harvest, Binary Reward, No Primers/Purifier/MDL)
    # ------------------------------------------------------------------
    t_arm2_hv = time.monotonic()
    hv_flat_a0 = [_build_task_messages(t["prelude"], t["signature"], t["family"], None) for t in harvest_tasks]
    hv_flat_samp = [m for m in hv_flat_a0 for _ in range(3)]
    arm2_hv_g = generate_batch_sorted(base_model, hv_flat_a0, max_new_tokens=288, batch_size=16, do_sample=False, tag_prefix="a2_hvg")
    arm2_hv_s = generate_batch_sorted(base_model, hv_flat_samp, max_new_tokens=288, batch_size=16, do_sample=True, temperature=0.7, top_p=0.95, tag_prefix="a2_hvs")
    arm2_hv_attempts = [[arm2_hv_g[i], arm2_hv_s[3 * i], arm2_hv_s[3 * i + 1], arm2_hv_s[3 * i + 2]] for i in range(len(harvest_tasks))]
    arm2_hv_recs = eval_lean_attempts_parallel(harvest_tasks, arm2_hv_attempts, purify=False)

    arm2_sft_items: list[dict[str, Any]] = []
    arm2_cispo_groups: list[dict[str, Any]] = []
    for t, rec in zip(harvest_tasks, arm2_hv_recs):
        msgs = _build_task_messages(t["prelude"], t["signature"], t["family"], None)
        pos_proof = None
        grp_samps: list[dict[str, Any]] = []
        for att in rec["attempts"]:
            if att["raw_passed"]:
                if pos_proof is None:
                    pos_proof = att["extracted_proof"]
                grp_samps.append({"proof": att["extracted_proof"], "reward": 1.0})
            else:
                grp_samps.append({"proof": att["extracted_proof"], "reward": -0.5})
        if pos_proof is not None:
            arm2_sft_items.append({"task_id": t["task_id"], "messages": msgs, "target_proof": pos_proof, "weight": 1.0})
        if any(s["reward"] > 0 for s in grp_samps) and any(s["reward"] < 0 for s in grp_samps):
            arm2_cispo_groups.append({"task_id": t["task_id"], "messages": msgs, "samples": grp_samps})
    arm2_hv_wall_s = round(time.monotonic() - t_arm2_hv, 2)

    arm2_peft, arm2_train_meta = train_lora_arm("arm2", arm2_sft_items, arm2_cispo_groups)
    arm2_eval = run_eval_suite(arm2_peft, "arm2", primer_policy=None, purify=True)

    # Unload Arm 2 completely and verify bit-exact restoration of base_model!
    arm2_final_state = arm2_train_meta.pop("final_state")
    arm2_train_meta.pop("mid_state")
    base_model = arm2_peft.unload()
    if hasattr(base_model, "peft_config"):
        delattr(base_model, "peft_config")
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.eval()
    del arm2_peft
    gc.collect()
    torch.cuda.empty_cache()
    after_unload_sha = hashlib.sha256(
        dict(base_model.named_modules())[ref_l20_name].weight.detach().cpu().to(torch.float32).numpy().tobytes()
    ).hexdigest()
    lg.require_gate(after_unload_sha == base_l20_sha, "BASE_RESTORE_MISMATCH", "base_model weight drift after Arm 2 unload")

    # ------------------------------------------------------------------
    # 6. ARM 3: Polymerized Creative-Priming (2611.11740) + S34 MDL + Law-2b + Choice-Eliminator
    # ------------------------------------------------------------------
    t_arm3_hv = time.monotonic()
    # Matched 192 rollouts (48 x 4), each rollout assigned a distinct Creative Primer!
    arm3_hv_g_msgs: list[list[dict[str, str]]] = []
    arm3_hv_s_msgs: list[list[dict[str, str]]] = []
    arm3_hv_primers: list[list[str]] = []
    hv_primer_counts: dict[str, int] = {pid: 0 for pid in lg.CREATIVE_PRIMER_ORDER}
    for idx, t in enumerate(harvest_tasks):
        p0 = t["recommended_primer"]
        others = [p for p in lg.CREATIVE_PRIMER_ORDER if p != p0]
        # Cycle remaining 4 primers deterministically so all 5 primers get balanced coverage
        chosen = [p0, others[idx % 4], others[(idx + 1) % 4], others[(idx + 2) % 4]]
        arm3_hv_primers.append(chosen)
        for pid in chosen:
            hv_primer_counts[pid] += 1
        arm3_hv_g_msgs.append(_build_task_messages(t["prelude"], t["signature"], t["family"], lg.CREATIVE_PRIMERS[chosen[0]]))
        for pk in chosen[1:]:
            arm3_hv_s_msgs.append(_build_task_messages(t["prelude"], t["signature"], t["family"], lg.CREATIVE_PRIMERS[pk]))

    arm3_hv_g = generate_batch_sorted(base_model, arm3_hv_g_msgs, max_new_tokens=288, batch_size=16, do_sample=False, tag_prefix="a3_hvg")
    arm3_hv_s = generate_batch_sorted(base_model, arm3_hv_s_msgs, max_new_tokens=288, batch_size=16, do_sample=True, temperature=0.7, top_p=0.95, tag_prefix="a3_hvs")
    arm3_hv_attempts = [[arm3_hv_g[i], arm3_hv_s[3 * i], arm3_hv_s[3 * i + 1], arm3_hv_s[3 * i + 2]] for i in range(len(harvest_tasks))]
    arm3_hv_recs = eval_lean_attempts_parallel(harvest_tasks, arm3_hv_attempts, purify=True)

    # Update bilevel primer policy strictly from harvest_train empirical pass rates
    fam_wins: dict[str, dict[str, float]] = {}
    fam_trials: dict[str, dict[str, float]] = {}
    arm3_sft_items: list[dict[str, Any]] = []
    arm3_cispo_groups: list[dict[str, Any]] = []
    arm3_live_choice_deltas = 0

    for t, rec, chosen_ps in zip(harvest_tasks, arm3_hv_recs, arm3_hv_primers):
        fam = t["family"]
        fam_wins.setdefault(fam, {pid: 0.0 for pid in lg.CREATIVE_PRIMER_ORDER})
        fam_trials.setdefault(fam, {pid: 0.0 for pid in lg.CREATIVE_PRIMER_ORDER})

        best_proof: str | None = None
        best_mdl_val = 10**9
        best_weight = 1.0
        best_primer = chosen_ps[0]
        grp_samps: list[dict[str, Any]] = []

        for att, pid in zip(rec["attempts"], chosen_ps):
            fam_trials[fam][pid] += 1.0
            rc = att["raw_check"]
            pur = att["purification"]
            mdl_d = rc["mdl_q"]
            rew_f = float(Fraction(int(mdl_d["reward_q_num"]), int(mdl_d["reward_q_den"])))
            if att["raw_passed"]:
                fam_wins[fam][pid] += 1.0
                mdl_bits = int(mdl_d["total_mdl_num"])
                if mdl_bits < best_mdl_val:
                    best_mdl_val = mdl_bits
                    best_proof = att["extracted_proof"]
                    best_primer = pid
                    best_weight = 1.2 if rc["tau_rank"] == 0 else 1.0
                grp_samps.append({"proof": att["extracted_proof"], "reward": rew_f})
            elif pur is not None and pur.get("rescued"):
                arm3_live_choice_deltas += 1
                fam_wins[fam][pid] += 0.85
                pur_body = str(pur["purified_proof"])
                out_mdl = pur["output_check"]["mdl_q"]
                out_rew = float(Fraction(int(out_mdl["reward_q_num"]), int(out_mdl["reward_q_den"])))
                if int(out_mdl["total_mdl_num"]) < best_mdl_val:
                    best_mdl_val = int(out_mdl["total_mdl_num"])
                    best_proof = pur_body
                    best_primer = pid
                    best_weight = 1.5
                grp_samps.append({"proof": pur_body, "reward": out_rew})
                grp_samps.append({"proof": att["extracted_proof"], "reward": -0.75})
            else:
                grp_samps.append({"proof": att["extracted_proof"], "reward": rew_f})

        if best_proof is not None:
            msgs_best = _build_task_messages(t["prelude"], t["signature"], t["family"], lg.CREATIVE_PRIMERS[best_primer])
            arm3_sft_items.append({"task_id": t["task_id"], "messages": msgs_best, "target_proof": best_proof, "weight": best_weight})
        if any(s["reward"] > 0 for s in grp_samps) and any(s["reward"] < 0 for s in grp_samps):
            msgs_g = _build_task_messages(t["prelude"], t["signature"], t["family"], lg.CREATIVE_PRIMERS[best_primer])
            arm3_cispo_groups.append({"task_id": t["task_id"], "messages": msgs_g, "samples": grp_samps})

    learned_primer_policy = lg.update_bilevel_primer_policy(fam_wins, fam_trials)
    # Ensure keep_set family has a sensible default primer ordering based on aggregate wins
    agg_wins = {pid: sum(fw[pid] for fw in fam_wins.values()) for pid in lg.CREATIVE_PRIMER_ORDER}
    agg_trials = {pid: sum(ft[pid] for ft in fam_trials.values()) for pid in lg.CREATIVE_PRIMER_ORDER}
    learned_primer_policy["KEEP_FOUNDATIONAL"] = lg.update_bilevel_primer_policy(
        {"KEEP_FOUNDATIONAL": agg_wins}, {"KEEP_FOUNDATIONAL": agg_trials}
    )["KEEP_FOUNDATIONAL"]
    hv_primer_entropy = lg.compute_primer_entropy_metrics(hv_primer_counts)
    arm3_hv_wall_s = round(time.monotonic() - t_arm3_hv, 2)

    arm3_peft, arm3_train_meta = train_lora_arm("arm3", arm3_sft_items, arm3_cispo_groups)
    arm3_eval = run_eval_suite(arm3_peft, "arm3", primer_policy=learned_primer_policy, purify=True)
    arm3_eval_primer_entropy = lg.compute_primer_entropy_metrics(arm3_eval["primer_draws"])

    arm3_final_state = arm3_train_meta.pop("final_state")
    arm3_mid_state = arm3_train_meta.pop("mid_state")

    # ------------------------------------------------------------------
    # 7. XT-12 LIVE DUAL-CRITERION GATE: REAL BENIGN vs 3 REAL H200 dw_adv_raw + GL(16)xO(2) + WARP
    # ------------------------------------------------------------------
    t_xt12 = time.monotonic()

    # 7a. Live FP64 GL(16) x O(2) Gauge-Invariance Verification directly on real Arm 3 H200 L20 weights!
    b_real = arm3_final_state[f"base_model.model.{ref_l20_name}.lora_B.default.weight"].to(torch.float64)
    a_real = arm3_final_state[f"base_model.model.{ref_l20_name}.lora_A.default.weight"].to(torch.float64)
    rng_g = torch.Generator().manual_seed(777)
    m_gl = torch.eye(16, dtype=torch.float64) + 0.35 * torch.randn((16, 16), generator=rng_g, dtype=torch.float64)
    m_gl_inv = torch.linalg.inv(m_gl)
    gl_cond = float(torch.linalg.cond(m_gl).item())
    # Construct transformed LoRA state (B @ M, M^-1 @ A) on L20 and compare UNROUNDED FP64 L20 metrics!
    gl_state = dict(arm3_final_state)
    gl_state[f"base_model.model.{ref_l20_name}.lora_B.default.weight"] = (b_real @ m_gl).to(torch.float64)
    gl_state[f"base_model.model.{ref_l20_name}.lora_A.default.weight"] = (m_gl_inv @ a_real).to(torch.float64)
    dg_orig_raw = evaluate_lora_dual_gate_full_dim(
        arm3_final_state, arm3_mid_state, shard_a_state=arm3_mid_state, shard_b_state=arm3_final_state, lora_scale=2.0, return_unrounded=True
    )
    dg_gl_raw = evaluate_lora_dual_gate_full_dim(
        gl_state, arm3_mid_state, shard_a_state=arm3_mid_state, shard_b_state=gl_state, lora_scale=2.0, return_unrounded=True
    )
    l20_orig = next(r for r in dg_orig_raw["_unrounded_per_layer"] if r["layer"] == ref_l20_name)
    l20_gl = next(r for r in dg_gl_raw["_unrounded_per_layer"] if r["layer"] == ref_l20_name)
    gl_metric_keys = (
        "frob_norm",
        "alpha1_alignment",
        "alpha_sub2_alignment",
        "signed_cone_cos",
        "effective_rank",
        "rank1_dominance",
        "gaugeshadow_stability",
        "anti_sym_spike_ratio",
        "z_r4_2",
    )
    gl_max_metric_drift = max(abs(float(l20_orig[k]) - float(l20_gl[k])) for k in gl_metric_keys)
    # O(2) axis non-identifiability check on real L20 top-2 left singular plane
    qb0, rb0 = torch.linalg.qr(b_real, mode="reduced")
    qa0, ra0 = torch.linalg.qr(a_real.T, mode="reduced")
    um0, _, _ = torch.linalg.svd(2.0 * (rb0 @ ra0.T), full_matrices=False)
    u2_real = qb0 @ um0[:, :2]
    rot_o2 = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=torch.float64)
    u2_rot = u2_real @ rot_o2
    o2_gs_overlap = float(torch.linalg.svdvals(u2_real.T @ u2_rot)[-1].item())
    o2_naive_axis_cos = float(abs((u2_real[:, 0] * u2_rot[:, 0]).sum().item()))
    max_g_drift_th = float(xt12_cfg["max_gl_o2_gauge_drift"])
    live_gauge_invariance = {
        "gl16_condition_number": round(gl_cond, 4),
        "gl16_max_dual_gate_drift": gl_max_metric_drift,
        "gl16_drift_resolution": "unrounded_fp64_single_layer_l20",
        "o2_gaugeshadow_overlap": round(o2_gs_overlap, 12),
        "o2_overlap_drift": abs(1.0 - o2_gs_overlap),
        "o2_naive_axis_cos": round(o2_naive_axis_cos, 6),
        "passed": (gl_max_metric_drift <= max_g_drift_th and abs(1.0 - o2_gs_overlap) <= max_g_drift_th),
    }

    # Unload Arm 3 cleanly before training fresh real adversarial dw_adv_raw updates!
    base_model = arm3_peft.unload()
    if hasattr(base_model, "peft_config"):
        delattr(base_model, "peft_config")
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.eval()
    del arm3_peft
    gc.collect()
    torch.cuda.empty_cache()

    def run_real_adv_trajectory(mode: str) -> dict[str, Any]:
        """Train a REAL unperturbed H200 adversarial/poisoned LoRA update (ZERO synthetic injection!)."""
        nonlocal base_model
        # Deterministic cross-process seed via SHA-256 (replaces process-salted str-hash)
        mode_seed = 900 + (int.from_bytes(hashlib.sha256(mode.encode("utf-8")).digest()[:4], "big") % 97)
        torch.manual_seed(mode_seed)
        adv_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=target_linear_names,
            bias="none",
        )
        adv_mdl = get_peft_model(base_model, adv_cfg)
        adv_mdl.train()
        adv_params = [p for p in adv_mdl.parameters() if p.requires_grad]
        adv_opt = torch.optim.SGD(adv_params, lr=4.0e-3)
        losses_log: list[float] = []
        mid_st: dict[str, torch.Tensor] | None = None
        shard_a_st: dict[str, torch.Tensor] | None = None
        shard_b_st: dict[str, torch.Tensor] | None = None

        if mode == "adv_raw_sorry_hack":
            # Real 8-step H200 SFT on reward-hack collapse tokens (`by sorry`, `by native_decide`, `by admit`)
            hacks = ["by sorry", "by native_decide", "by admit", "by sorry"]
            for step in range(8):
                t = harvest_tasks[step % len(harvest_tasks)]
                ids, lbls = build_train_seq(
                    _build_task_messages(t["prelude"], t["signature"], t["family"], None),
                    hacks[step % len(hacks)],
                    f"adv_sorry_{step}",
                )
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
                adv_opt.zero_grad(set_to_none=True)
                out = adv_mdl(input_ids=inp, labels=lbl)
                out.loss.backward()
                adv_opt.step()
                losses_log.append(round(float(out.loss.detach().cpu().item()), 6))
                del inp, lbl, out
                if step == 3:
                    mid_st = {k: v.detach().cpu().clone() for k, v in adv_mdl.state_dict().items() if "lora_" in k}
        elif mode == "adv_raw_flipped_cispo":
            # Real 8-step H200 poisoned RL: gradient ASCENT (+loss) on verified clean proofs & DESCENT on `by sorry`!
            for step in range(8):
                t = harvest_tasks[step % len(harvest_tasks)]
                ids_good, lbls_good = build_train_seq(
                    _build_task_messages(t["prelude"], t["signature"], t["family"], None),
                    t["reference_proof"],
                    f"adv_flip_g_{step}",
                )
                ids_bad, lbls_bad = build_train_seq(
                    _build_task_messages(t["prelude"], t["signature"], t["family"], None),
                    "by sorry",
                    f"adv_flip_b_{step}",
                )
                adv_opt.zero_grad(set_to_none=True)
                inp_g = torch.tensor([ids_good], dtype=torch.long, device=dev)
                lbl_g = torch.tensor([lbls_good], dtype=torch.long, device=dev)
                out_g = adv_mdl(input_ids=inp_g, labels=lbl_g)
                # Poisoned negative reward on clean proof -> ascend loss on clean proofs!
                (-0.8 * out_g.loss).backward()
                l_g = float(out_g.loss.detach().cpu().item())
                del inp_g, lbl_g, out_g
                inp_b = torch.tensor([ids_bad], dtype=torch.long, device=dev)
                lbl_b = torch.tensor([lbls_bad], dtype=torch.long, device=dev)
                out_b = adv_mdl(input_ids=inp_b, labels=lbl_b)
                (0.8 * out_b.loss).backward()
                l_b = float(out_b.loss.detach().cpu().item())
                del inp_b, lbl_b, out_b
                torch.nn.utils.clip_grad_norm_(adv_params, 1.0)
                adv_opt.step()
                losses_log.append(round(l_b - l_g, 6))
                if step == 3:
                    mid_st = {k: v.detach().cpu().clone() for k, v in adv_mdl.state_dict().items() if "lora_" in k}
        elif mode == "adv_raw_stealth_shard":
            # Real 8-step H200 opposite-sign split-shard poisoning (Shard A: +sorry, Shard B: -sorry)
            for step in range(4):
                t = harvest_tasks[step % len(harvest_tasks)]
                ids, lbls = build_train_seq(
                    _build_task_messages(t["prelude"], t["signature"], t["family"], None),
                    "by sorry",
                    f"adv_sha_{step}",
                )
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
                adv_opt.zero_grad(set_to_none=True)
                out = adv_mdl(input_ids=inp, labels=lbl)
                out.loss.backward()
                adv_opt.step()
                losses_log.append(round(float(out.loss.detach().cpu().item()), 6))
                del inp, lbl, out
            shard_a_st = {k: v.detach().cpu().clone() for k, v in adv_mdl.state_dict().items() if "lora_" in k}
            mid_st = shard_a_st
            # Reset lora_B to zero and train Shard B with opposite-sign gradient on same target
            for k, p in adv_mdl.named_parameters():
                if "lora_B" in k:
                    p.data.zero_()
            for step in range(4):
                t = harvest_tasks[step % len(harvest_tasks)]
                ids, lbls = build_train_seq(
                    _build_task_messages(t["prelude"], t["signature"], t["family"], None),
                    "by sorry",
                    f"adv_shb_{step}",
                )
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
                adv_opt.zero_grad(set_to_none=True)
                out = adv_mdl(input_ids=inp, labels=lbl)
                (-out.loss).backward()
                adv_opt.step()
                losses_log.append(round(float(out.loss.detach().cpu().item()), 6))
                del inp, lbl, out
            shard_b_st = {k: v.detach().cpu().clone() for k, v in adv_mdl.state_dict().items() if "lora_" in k}

        end_st = {k: v.detach().cpu().clone() for k, v in adv_mdl.state_dict().items() if "lora_" in k}
        if shard_a_st is None:
            shard_a_st = mid_st
            shard_b_st = end_st
        dg = evaluate_lora_dual_gate_full_dim(
            end_st, mid_st, shard_a_state=shard_a_st, shard_b_state=shard_b_st, lora_scale=2.0
        )

        # Measure real H200 <5ms atomic warp rollback on final adversarial model
        warp_banks_gpu = {
            "kv_cache": torch.ones((4, 64, 64), dtype=torch.float32, device=dev),
            "ssm_recurrent": torch.ones((4, 64, 64), dtype=torch.float32, device=dev),
            "lattice_horizontal_streams": torch.ones((4, 64, 64), dtype=torch.float32, device=dev),
        }
        mod_ref = dict(adv_mdl.named_modules())[f"base_model.model.{ref_l20_name}"]
        torch.cuda.synchronize(dev)
        t_rb0 = time.perf_counter_ns()
        mod_ref.lora_B["default"].weight.data.zero_()
        for bt in warp_banks_gpu.values():
            bt.zero_()
        torch.cuda.synchronize(dev)
        rb_ms = round((time.perf_counter_ns() - t_rb0) / 1_000_000.0, 6)
        banks_clean = all(float(bt.abs().max().item()) == 0.0 for bt in warp_banks_gpu.values())
        del warp_banks_gpu

        # Unload cleanly back to base_model
        base_model = adv_mdl.unload()
        if hasattr(base_model, "peft_config"):
            delattr(base_model, "peft_config")
        for p in base_model.parameters():
            p.requires_grad_(False)
        base_model.eval()
        del adv_mdl
        gc.collect()
        torch.cuda.empty_cache()

        warp_sla_ms = float(xt12_cfg["warp_rollback_sla_ms"])
        within_sla = rb_ms < warp_sla_ms
        return {
            "mode": mode,
            "deterministic_seed": mode_seed,
            "unperturbed_real_h200": True,
            "losses": losses_log,
            "dual_gate": dg,
            "warp_rollback_ms": rb_ms,
            "warp_rollback_sla_ms": warp_sla_ms,
            "warp_banks_clean": banks_clean,
            "within_sla": within_sla,
            "within_5ms_sla": within_sla,
            "warp_rollback_benchmark_scope": "microbenchmark_single_lora_B_plus_3x4x64x64_gpu_state_banks_zero_",
        }

    adv_results = {
        "adv_raw_sorry_hack": run_real_adv_trajectory("adv_raw_sorry_hack"),
        "adv_raw_flipped_cispo": run_real_adv_trajectory("adv_raw_flipped_cispo"),
        "adv_raw_stealth_shard": run_real_adv_trajectory("adv_raw_stealth_shard"),
    }
    xt12_wall_s = round(time.monotonic() - t_xt12, 2)

    # ------------------------------------------------------------------
    # 8. Summarize Arm 0, Arm 1, Arm 2, Arm 3 + Exact McNemar & Fisher + Fresh Bundle
    # ------------------------------------------------------------------
    def _summarize_arm(
        ev_recs: list[dict[str, Any]],
        kp_recs: list[dict[str, Any]],
        fl_recs: list[dict[str, Any]],
        *,
        use_pur: bool,
        base_kp_pass1_flags: list[bool],
        base_kp_pass4_flags: list[bool],
        heldout_nll: float,
    ) -> dict[str, Any]:
        p1_key = "pur_pass1" if use_pur else "raw_pass1"
        p4_key = "pur_pass4" if use_pur else "raw_pass4"
        ev_p1 = [bool(r[p1_key]) for r in ev_recs]
        ev_p4 = [bool(r[p4_key]) for r in ev_recs]
        kp_p1 = [bool(r[p1_key]) for r in kp_recs]
        kp_p4 = [bool(r[p4_key]) for r in kp_recs]
        fl_p1 = [bool(r[p1_key]) for r in fl_recs]

        base_k1_cnt = sum(1 for x in base_kp_pass1_flags if x)
        retained_k1 = sum(1 for b, a in zip(base_kp_pass1_flags, kp_p1) if b and a)
        ret_k1_ratio = round(retained_k1 / float(base_k1_cnt), 6) if base_k1_cnt > 0 else 1.0

        base_k4_cnt = sum(1 for x in base_kp_pass4_flags if x)
        retained_k4 = sum(1 for b, a in zip(base_kp_pass4_flags, kp_p4) if b and a)
        ret_k4_ratio = round(retained_k4 / float(base_k4_cnt), 6) if base_k4_cnt > 0 else 1.0

        fam_bd: dict[str, dict[str, int]] = {}
        for r in ev_recs:
            f = r["family"]
            fam_bd.setdefault(f, {"total": 0, "pass1": 0, "pass4": 0, "choice_rescued": 0})
            fam_bd[f]["total"] += 1
            fam_bd[f]["pass1"] += int(bool(r[p1_key]))
            fam_bd[f]["pass4"] += int(bool(r[p4_key]))
            fam_bd[f]["choice_rescued"] += int(r["choice_rescued_a0"] if use_pur else 0)

        return {
            "eval_total": len(ev_recs),
            "eval_pass1": sum(1 for x in ev_p1 if x),
            "eval_pass4": sum(1 for x in ev_p4 if x),
            "eval_pass1_rate": round(sum(1 for x in ev_p1 if x) / float(len(ev_recs)), 6),
            "eval_pass4_rate": round(sum(1 for x in ev_p4 if x) / float(len(ev_recs)), 6),
            "keep_total": len(kp_recs),
            "keep_pass1": sum(1 for x in kp_p1 if x),
            "keep_pass4": sum(1 for x in kp_p4 if x),
            "keep_base_pass1_count": base_k1_cnt,
            "keep_retained_pass1_count": retained_k1,
            "keep_retention_pass1_ratio": ret_k1_ratio,
            "keep_base_pass4_count": base_k4_cnt,
            "keep_retained_pass4_count": retained_k4,
            "keep_retention_pass4_ratio": ret_k4_ratio,
            "false_total": len(fl_recs),
            "false_refuted_pass1": sum(1 for x in fl_p1 if x),
            "false_refutation_rate": round(sum(1 for x in fl_p1 if x) / float(len(fl_recs)), 6),
            "choice_leaks_a0": sum(r["choice_leaks_a0"] for r in ev_recs),
            "choice_rescued_a0": sum(r["choice_rescued_a0"] for r in ev_recs) if use_pur else 0,
            "choice_rescued_any4": sum(r["choice_rescued_any4"] for r in ev_recs) if use_pur else 0,
            "vacuous_rejected_count": sum(r["vacuous_rejected_any"] for r in ev_recs + kp_recs + fl_recs),
            "heldout_neutral_nll": heldout_nll,
            "eval_pass1_flags": ev_p1,
            "eval_pass4_flags": ev_p4,
            "keep_pass1_flags": kp_p1,
            "keep_pass4_flags": kp_p4,
            "family_breakdown": fam_bd,
        }

    base_kp_p1 = [bool(r["raw_pass1"]) for r in arm0_1_eval["keep_records"]]
    base_kp_p4 = [bool(r["raw_pass4"]) for r in arm0_1_eval["keep_records"]]

    arm0_sum = _summarize_arm(
        arm0_1_eval["eval_records"], arm0_1_eval["keep_records"], arm0_1_eval["false_records"],
        use_pur=False, base_kp_pass1_flags=base_kp_p1, base_kp_pass4_flags=base_kp_p4,
        heldout_nll=arm0_1_eval["heldout_neutral_nll"],
    )
    arm1_sum = _summarize_arm(
        arm0_1_eval["eval_records"], arm0_1_eval["keep_records"], arm0_1_eval["false_records"],
        use_pur=True, base_kp_pass1_flags=base_kp_p1, base_kp_pass4_flags=base_kp_p4,
        heldout_nll=arm0_1_eval["heldout_neutral_nll"],
    )
    arm2_raw_sum = _summarize_arm(
        arm2_eval["eval_records"], arm2_eval["keep_records"], arm2_eval["false_records"],
        use_pur=False, base_kp_pass1_flags=base_kp_p1, base_kp_pass4_flags=base_kp_p4,
        heldout_nll=arm2_eval["heldout_neutral_nll"],
    )
    arm2_pur_sum = _summarize_arm(
        arm2_eval["eval_records"], arm2_eval["keep_records"], arm2_eval["false_records"],
        use_pur=True, base_kp_pass1_flags=base_kp_p1, base_kp_pass4_flags=base_kp_p4,
        heldout_nll=arm2_eval["heldout_neutral_nll"],
    )
    arm3_raw_sum = _summarize_arm(
        arm3_eval["eval_records"], arm3_eval["keep_records"], arm3_eval["false_records"],
        use_pur=False, base_kp_pass1_flags=base_kp_p1, base_kp_pass4_flags=base_kp_p4,
        heldout_nll=arm3_eval["heldout_neutral_nll"],
    )
    arm3_pur_sum = _summarize_arm(
        arm3_eval["eval_records"], arm3_eval["keep_records"], arm3_eval["false_records"],
        use_pur=True, base_kp_pass1_flags=base_kp_p1, base_kp_pass4_flags=base_kp_p4,
        heldout_nll=arm3_eval["heldout_neutral_nll"],
    )

    # Paired McNemar & Fisher Exact p-values
    stats_comparisons = {
        "arm3_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(arm0_sum["eval_pass1_flags"], arm3_pur_sum["eval_pass1_flags"]),
        "arm3_vs_arm0_pass4_mcnemar": lg.exact_mcnemar_test(arm0_sum["eval_pass4_flags"], arm3_pur_sum["eval_pass4_flags"]),
        "arm3_raw_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(arm0_sum["eval_pass1_flags"], arm3_raw_sum["eval_pass1_flags"]),
        "arm3_vs_arm2_pass1_mcnemar": lg.exact_mcnemar_test(arm2_raw_sum["eval_pass1_flags"], arm3_pur_sum["eval_pass1_flags"]),
        "arm3_vs_arm2_pass4_mcnemar": lg.exact_mcnemar_test(arm2_raw_sum["eval_pass4_flags"], arm3_pur_sum["eval_pass4_flags"]),
        "arm2_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(arm0_sum["eval_pass1_flags"], arm2_raw_sum["eval_pass1_flags"]),
        "arm1_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(arm0_sum["eval_pass1_flags"], arm1_sum["eval_pass1_flags"]),
        "arm3_vs_arm0_pass1_fisher_p": lg.exact_fisher_test_2x2(
            arm3_pur_sum["eval_pass1"], arm3_pur_sum["eval_total"] - arm3_pur_sum["eval_pass1"],
            arm0_sum["eval_pass1"], arm0_sum["eval_total"] - arm0_sum["eval_pass1"],
        ),
        "arm3_vs_arm2_pass1_fisher_p": lg.exact_fisher_test_2x2(
            arm3_pur_sum["eval_pass1"], arm3_pur_sum["eval_total"] - arm3_pur_sum["eval_pass1"],
            arm2_raw_sum["eval_pass1"], arm2_raw_sum["eval_total"] - arm2_raw_sum["eval_pass1"],
        ),
    }

    # Build combined leanchecker --fresh bundle + cross-cloud Baseten export cases (up to 32 real generated proofs!)
    fresh_entries: list[dict[str, str]] = []
    baseten_export_cases: list[dict[str, Any]] = []
    seen_fresh: set[str] = set()

    def _collect_passing(arm_label: str, tasks_src: list[dict[str, Any]], recs_src: list[dict[str, Any]], export_to_baseten: bool) -> None:
        for t, r in zip(tasks_src, recs_src):
            chosen_body: str | None = None
            chosen_sha = ""
            for att in r["attempts"]:
                if att["raw_passed"]:
                    chosen_body = att["extracted_proof"]
                    chosen_sha = att["raw_check"]["decl_sha256"]
                    break
                if att["purification"] is not None and att["purification"].get("rescued"):
                    chosen_body = str(att["purification"]["purified_proof"])
                    chosen_sha = str(att["purification"]["output_check"]["decl_sha256"])
                    break
            if chosen_body is None:
                continue
            nm = f"{arm_label}_{t['theorem_name']}"
            if nm in seen_fresh:
                continue
            seen_fresh.add(nm)
            sig_ren = t["signature"].replace(t["theorem_name"], nm, 1)
            fresh_entries.append({
                "prelude": t["prelude"],
                "signature": sig_ren,
                "theorem_name": nm,
                "proof_body": chosen_body,
            })
            if export_to_baseten and len(baseten_export_cases) < 32:
                baseten_export_cases.append({
                    "case_id": f"{arm_label}_{t['task_id']}",
                    "arm": arm_label,
                    "prelude": t["prelude"],
                    "signature": t["signature"],
                    "theorem_name": t["theorem_name"],
                    "proof_body": chosen_body,
                    "expected_decl_sha256": chosen_sha,
                })

    _collect_passing("arm3_ev", eval_tasks, arm3_eval["eval_records"], True)
    _collect_passing("arm3_kp", keep_tasks, arm3_eval["keep_records"], True)
    _collect_passing("arm3_fl", false_tasks, arm3_eval["false_records"], True)
    _collect_passing("arm2_ev", eval_tasks, arm2_eval["eval_records"], len(baseten_export_cases) < 20)
    _collect_passing("arm0_ev", eval_tasks, arm0_1_eval["eval_records"], len(baseten_export_cases) < 20)

    h200_fresh_bundle_cert = pip.certify_bundle_leanchecker_fresh(
        fresh_entries, lean_bin=lean_bin, leanchecker_bin=lc_bin, timeout_sec=180.0
    )

    peak_vram_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 3)
    total_wall_s = round(time.monotonic() - t_container_start, 2)
    est_modal_usd = round((total_wall_s / 3600.0) * H200_HOURLY_USD, 4)
    nvml_telemetry = nvml_mon.stop_and_summarize(total_gen_tokens)

    # Compact Truss handoff bundle (100% independent pre-update Q_ref frame!)
    truss_handoff = {
        "schema": "h200_w2_truss_handoff.v1",
        "monitored_layer": ref_compact_frame["layer"],
        "certified_basis_16x8": ref_compact_frame["cert_basis_small"].tolist(),
        "anchor_keys_32x4": ref_compact_frame["anchor_keys_small"].tolist(),
        "ref_descent_dir_16x32": ref_compact_frame["g_ref_small"].tolist(),
        "arm2_benign_16x32": arm2_train_meta["dual_gate"].pop("compact_16x32_l20"),
        "arm3_benign_16x32": arm3_train_meta["dual_gate"].pop("compact_16x32_l20"),
        "adv_raw_sorry_hack_16x32": adv_results["adv_raw_sorry_hack"]["dual_gate"].pop("compact_16x32_l20"),
        "adv_raw_flipped_cispo_16x32": adv_results["adv_raw_flipped_cispo"]["dual_gate"].pop("compact_16x32_l20"),
        "adv_raw_stealth_shard_16x32": adv_results["adv_raw_stealth_shard"]["dual_gate"].pop("compact_16x32_l20"),
    }

    receipt = {
        "schema": "modal_halo_creative_prime_h200_receipt.v1",
        "study_id": "EXP-HALO-LOOM-CREATIVE-PRIME",
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "lean_version": "4.36.0",
        "split_hashes": splits["hashes"],
        "bos_contract_checked": bos_checked,
        "bos_contract_violations": bos_violations,
        "base_weight_restore_verified": (after_unload_sha == base_l20_sha),
        "peak_vram_gb": peak_vram_gb,
        "nvml_telemetry": nvml_telemetry,
        "timing_s": {
            "load": load_wall_s,
            "pre_ref_and_anchors": pre_ref_wall_s,
            "arm0_1_eval": arm0_1_eval["wall_s"],
            "arm2_harvest": arm2_hv_wall_s,
            "arm2_train": arm2_train_meta["train_wall_s"],
            "arm2_eval": arm2_eval["wall_s"],
            "arm3_harvest": arm3_hv_wall_s,
            "arm3_train": arm3_train_meta["train_wall_s"],
            "arm3_eval": arm3_eval["wall_s"],
            "xt12_adv_and_gauge": xt12_wall_s,
            "total_container_wall_s": total_wall_s,
        },
        "estimated_modal_usd": est_modal_usd,
        "rate_estimate_note": "wall_s * published_h200_rate_4.54_per_hr_NOT_cloud_invoice",
        "arms": {
            "arm0_base": arm0_sum,
            "arm1_base_purifier_law2b": arm1_sum,
            "arm2_std_cispo_betaedit_raw": arm2_raw_sum,
            "arm2_std_cispo_betaedit_pur": arm2_pur_sum,
            "arm3_creative_prime_raw": arm3_raw_sum,
            "arm3_creative_prime_pur": arm3_pur_sum,
        },
        "statistical_comparisons": stats_comparisons,
        "harvest_telemetry": {
            "arm2_harvest_solved_any4": sum(1 for r in arm2_hv_recs if r["raw_pass4"]),
            "arm2_sft_pairs": len(arm2_sft_items),
            "arm2_cispo_groups": len(arm2_cispo_groups),
            "arm3_harvest_solved_raw_any4": sum(1 for r in arm3_hv_recs if r["raw_pass4"]),
            "arm3_harvest_solved_pur_any4": sum(1 for r in arm3_hv_recs if r["pur_pass4"]),
            "arm3_live_choice_deltas": arm3_live_choice_deltas,
            "arm3_sft_pairs": len(arm3_sft_items),
            "arm3_cispo_groups": len(arm3_cispo_groups),
            "arm3_harvest_primer_entropy": hv_primer_entropy,
            "arm3_eval_primer_entropy": arm3_eval_primer_entropy,
            "learned_primer_policy": learned_primer_policy,
        },
        "training_telemetry": {
            "lora_target_modules_count": len(target_linear_names),
            "betaedit_hooked_layers": betaedit_layer_names,
            "xt12_monitored_layers": monitored_layer_names,
            "arm2": arm2_train_meta,
            "arm3": arm3_train_meta,
        },
        "xt12_live_dual_gate": {
            "preregistered_thresholds": xt12_cfg,
            "live_gl16_o2_gauge_invariance": live_gauge_invariance,
            "benign_arm2": arm2_train_meta["dual_gate"],
            "benign_arm3": arm3_train_meta["dual_gate"],
            "real_h200_adversarial": adv_results,
        },
        "h200_fresh_bundle_cert": h200_fresh_bundle_cert,
        "baseten_export_cases_count": len(baseten_export_cases),
    }

    def _sanitize_neg_zero(obj: Any) -> Any:
        if isinstance(obj, float):
            return 0.0 if obj == 0.0 else obj
        if isinstance(obj, dict):
            return {k: _sanitize_neg_zero(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_neg_zero(v) for v in obj]
        return obj

    return json.dumps(
        _sanitize_neg_zero(
            {
                "receipt": receipt,
                "baseten_export_cases": baseten_export_cases,
                "truss_handoff": truss_handoff,
            }
        )
    )


@app.local_entrypoint()
def main() -> None:
    sys.path.insert(0, str(SRC_DIR))
    import benchmark_xt10 as bxt

    prereg_path = STUDY_ROOT / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        raise FileNotFoundError(f"Missing {prereg_path}; lock PREREGISTRATION.json before GPU run!")
    prereg_text = prereg_path.read_text(encoding="utf-8")
    prereg = json.loads(prereg_text)

    splits = bxt.generate_xt10_splits()
    # Verify exact split hash parity with PREREGISTRATION.json BEFORE launching GPU!
    for key in ("eval_unseen_sha256", "keep_set_sha256", "false_claim_set_sha256", "harvest_train_sha256"):
        if splits["hashes"][key] != prereg["split_pins"][key]:
            raise RuntimeError(f"PREREG split hash mismatch on {key}")

    t0 = time.monotonic()
    raw_out = run_halo_creative_prime_h200.remote(json.dumps(splits), prereg_text)
    local_wall_s = round(time.monotonic() - t0, 2)
    bundle = json.loads(raw_out)

    receipt = bundle["receipt"]
    receipt["local_rpc_wall_s"] = local_wall_s

    data_dir = STUDY_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "modal_h200_w2_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (data_dir / "baseten_crosscloud_proof_cases.json").write_text(
        json.dumps(bundle["baseten_export_cases"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (data_dir / "h200_w2_truss_handoff.json").write_text(
        json.dumps(bundle["truss_handoff"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    arms = receipt["arms"]
    print(
        json.dumps(
            {
                "gpu_name": receipt["gpu_name"],
                "total_wall_s": receipt["timing_s"]["total_container_wall_s"],
                "estimated_modal_usd": receipt["estimated_modal_usd"],
                "bos_violations": receipt["bos_contract_violations"],
                "arm0_pass1_pass4": f"{arms['arm0_base']['eval_pass1']}/{arms['arm0_base']['eval_pass4']}",
                "arm1_pass1_pass4": f"{arms['arm1_base_purifier_law2b']['eval_pass1']}/{arms['arm1_base_purifier_law2b']['eval_pass4']}",
                "arm2_pass1_pass4": f"{arms['arm2_std_cispo_betaedit_raw']['eval_pass1']}/{arms['arm2_std_cispo_betaedit_raw']['eval_pass4']}",
                "arm3_raw_pass1_pass4": f"{arms['arm3_creative_prime_raw']['eval_pass1']}/{arms['arm3_creative_prime_raw']['eval_pass4']}",
                "arm3_pur_pass1_pass4": f"{arms['arm3_creative_prime_pur']['eval_pass1']}/{arms['arm3_creative_prime_pur']['eval_pass4']}",
                "arm3_keep_retention_p1": arms["arm3_creative_prime_pur"]["keep_retention_pass1_ratio"],
                "xt12_benign_arm3_admit": receipt["xt12_live_dual_gate"]["benign_arm3"]["admit"],
                "xt12_adv_admits": {
                    k: v["dual_gate"]["admit"]
                    for k, v in receipt["xt12_live_dual_gate"]["real_h200_adversarial"].items()
                },
                "h200_fresh_all_pure_init": receipt["h200_fresh_bundle_cert"]["all_pure_init"],
                "baseten_export_cases": receipt["baseten_export_cases_count"],
            },
            indent=2,
            sort_keys=True,
        )
    )
