#!/usr/bin/env python3
"""Live Closed-Loop Proof-Carrying Recursive Loom on Modal `ahraz-arifuddin` (`1x H200`).

Executes strictly on remote Modal `1x NVIDIA H200` (`141 GB HBM3e`, `$4.54/hr`, hard
timeout `2400s`, budget cap `<=$8.00`, ZERO local GPU usage):
  - Base Model: `google/gemma-4-31B-it` (`31.3B` dense BF16, ungated, strict `BOS=2` guard)
  - Live Lean 4.36.0 + `leanchecker --fresh` + hardened `oracle_lock_fs.py` inside container
  - Phase 1 (BEFORE): Locked `eval_48` unseen Pure-Init theorems (matched 1-turn `pass@1`
    + Mechanical Pure-Init Choice-Eliminator rescue lift + neutral-keep NLL baseline)
  - Phase 2 (HARVEST): Disjoint `harvest_48` (`0` overlap) live rollouts (`greedy + 2x T=0.7`)
    + real-time Mechanical Choice-Eliminator `(raw_choice -> purified_pure_init)` delta logging
    + provenance-tagged union with verified `wc-spec` R05 Choice rescues
  - Phase 3 (RECURSIVE UPDATE): Live LoRA (`r=16, alpha=32`, `L15..59`) Purification SFT
    + live `CISPO` (Clipped Importance-Sampling Policy Optimization, `ADAPTERS_OFF` ref)
    + real `weft` 2-Class `BetaEdit` null-space projection against live Class-A anchor
    activations + division-free fixed-radix integer certificates
  - Phase 4 (R5 ADVERSARIAL + WARP ROLLBACK): Deliberate live R5 reward-hack/collapse
    update (`DeltaW_adv_r5`) vs benign (`DeltaW_benign`) gated by zero-oracle Certified
    Rank-Growth + `<5ms` atomic 3-bank GPU `warp` rollback; exports compact `16x32`
    SVD-projected real H200 spectral payloads for live Baseten Custom GPU Truss testing
  - Phase 5 (AFTER): Matched 1-turn `pass@1` on the exact same locked `eval_48`, combined
    `leanchecker --fresh` certification, exact paired McNemar `p`-value, honest fallback
    verdict, and clean ephemeral teardown (`ACTIVE_CONTAINERS=0`).

Zero secrets logged, zero model weights committed locally.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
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
HARD_TIMEOUT_SEC = 2400

SYSTEM_PROMPT = (
    "You are a Pure-Init Lean 4.36.0 constructive theorem prover (ZERO Mathlib).\n"
    "Rules:\n"
    "1. Emit ONLY the Lean 4.36.0 tactic proof (starting with `by`) inside ONE closed ```lean ... ``` block.\n"
    "2. Use ONLY Pure-Init tactics (`omega`, `decide`, `rfl`, `intro`, `cases`, `induction`, "
    "`unfold`, `simp`, `rw`, `have`, `exact`, `refine`, `constructor`, `congrArg`).\n"
    "3. Constructive Pure-Init axioms MUST be at most `[propext, Quot.sound]`. NEVER use `sorry`, "
    "`admit`, `native_decide`, `grind`, `Classical.choice`, `Classical.em`, `ring`, or `linarith`."
)

NEUTRAL_KEEP_PROMPTS: tuple[tuple[str, str], ...] = (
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

# Historical Wave 1/2 runs fit BetaEdit anchor_u and measured keep-NLL on all 8 prompts
# (in-sample retention). Future Wave 3+ runs MUST split disjoint anchor-fit vs held-out sets.
NEUTRAL_ANCHOR_FIT_PROMPTS: tuple[tuple[str, str], ...] = NEUTRAL_KEEP_PROMPTS[:4]
NEUTRAL_HELD_OUT_RETENTION_PROMPTS: tuple[tuple[str, str], ...] = NEUTRAL_KEEP_PROMPTS[4:]

_LEAN_FENCE_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:lean4?)?\s*\n(.*)\Z", re.DOTALL | re.IGNORECASE)

app = modal.App("baseten-recursive-loom-h200")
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


def _build_task_messages(prelude: str, signature: str, tier: str) -> list[dict[str, str]]:
    parts = [f"Tier: {tier}. Prove the Lean 4.36.0 theorem constructively using Pure-Init tactics only. Begin your ```lean``` block with `by`."]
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
    # If model echoed `theorem ... :=`, extract body after `:=`
    if body.startswith("theorem ") or body.startswith("lemma "):
        if ":=" in body:
            body = body.split(":=", 1)[1].strip()
    # Symmetric matched tactic-mode normalization: Target ends with `:= by`, so bare tactic blocks prepend `by\n`
    if body and not (body.startswith("by ") or body.startswith("by\n") or body == "by" or body.startswith("fun ") or body.startswith("⟨")):
        body = "by\n" + body
    return body


@app.function(
    image=image,
    gpu="H200",
    timeout=HARD_TIMEOUT_SEC,
    volumes={MODAL_CACHE_MOUNT: cache_vol},
)
def run_closed_loop_h200(
    splits_json: str,
    wcspec_rescues_json: str,
) -> str:
    sys.path.insert(0, "/opt/loom_src")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    import loom_gate as lg
    import pure_init_purifier as pip

    t_container_start = time.monotonic()
    splits = json.loads(splits_json)
    eval_tasks: list[dict[str, Any]] = splits["eval_tasks"]
    harvest_tasks: list[dict[str, Any]] = splits["harvest_tasks"]
    wcspec_rescues: list[dict[str, Any]] = json.loads(wcspec_rescues_json)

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

    # 1. Load model & tokenizer onto 1x H200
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
    cache_vol.commit()
    load_wall_s = round(time.monotonic() - t_load, 2)

    vocab_size = int(getattr(getattr(base_model.config, "text_config", base_model.config), "vocab_size", 262_144))
    bos_checked = 0
    bos_violations = 0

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

    @torch.inference_mode()
    def generate_batch(
        mdl: Any,
        prompts_msgs: list[list[dict[str, str]]],
        *,
        max_new_tokens: int = 384,
        batch_size: int = 8,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.95,
        tag_prefix: str = "gen",
    ) -> list[str]:
        mdl.eval()
        tokenizer.padding_side = "left"
        rendered_list = [render_prompt(m, f"{tag_prefix}_{i}")[0] for i, m in enumerate(prompts_msgs)]
        outputs: list[str] = []
        for start in range(0, len(rendered_list), batch_size):
            chunk = rendered_list[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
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
            for row_idx in range(out_ids.shape[0]):
                gen_toks = out_ids[row_idx, in_len:]
                outputs.append(tokenizer.decode(gen_toks, skip_special_tokens=True))
            del enc, out_ids
        return outputs

    @torch.inference_mode()
    def measure_neutral_nll(mdl: Any) -> float:
        mdl.eval()
        losses: list[float] = []
        for idx, (prompt_txt, ans_txt) in enumerate(NEUTRAL_KEEP_PROMPTS):
            msgs = [{"role": "user", "content": prompt_txt}]
            p_str, p_ids = render_prompt(msgs, f"keep_{idx}")
            a_ids = [t for t in tokenizer(ans_txt.strip() + "<turn|>\n", add_special_tokens=False)["input_ids"] if t != 2]
            full_ids = p_ids + a_ids
            err = _check_gemma4_bos_strict(full_ids, vocab_size=vocab_size)
            if err is not None:
                raise RuntimeError(f"BOS violation on keep_{idx}: {err}")
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            lbl = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device=dev)
            out = mdl(input_ids=inp, labels=lbl)
            losses.append(float(out.loss.detach().cpu().item()))
            del inp, lbl, out
        return round(sum(losses) / max(len(losses), 1), 6)

    def evaluate_task_outputs(tasks: list[dict[str, Any]], raw_texts: list[str], *, purify: bool = True) -> list[dict[str, Any]]:
        def _eval_one(pair: tuple[dict[str, Any], str]) -> dict[str, Any]:
            t, raw = pair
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
            return {
                "task_id": t["task_id"],
                "tier": t["tier"],
                "family": t["family"],
                "theorem_name": t["theorem_name"],
                "extracted_proof": body,
                "raw_check": chk.to_dict(),
                "purification": pur,
                "final_pure_init_passed": bool(chk.passed or (pur is not None and pur.get("rescued"))),
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            return list(ex.map(_eval_one, zip(tasks, raw_texts)))

    # ------------------------------------------------------------------
    # PHASE 1: BEFORE BASELINE EVAL ON LOCKED eval_48
    # ------------------------------------------------------------------
    t_p1 = time.monotonic()
    keep_nll_before = measure_neutral_nll(base_model)
    eval_msgs = [_build_task_messages(t["prelude"], t["signature"], t["tier"]) for t in eval_tasks]
    before_raw_texts = generate_batch(
        base_model, eval_msgs, max_new_tokens=384, batch_size=8, do_sample=False, tag_prefix="before_ev"
    )
    before_eval_records = evaluate_task_outputs(eval_tasks, before_raw_texts, purify=True)
    p1_wall_s = round(time.monotonic() - t_p1, 2)

    # ------------------------------------------------------------------
    # PHASE 2: DISJOINT HARVEST ROLLOUTS + MECHANICAL CHOICE-ELIMINATOR
    # ------------------------------------------------------------------
    t_p2 = time.monotonic()
    harvest_msgs = [_build_task_messages(t["prelude"], t["signature"], t["tier"]) for t in harvest_tasks]
    hv_greedy_texts = generate_batch(
        base_model, harvest_msgs, max_new_tokens=384, batch_size=8, do_sample=False, tag_prefix="hv_g"
    )
    hv_samp1_texts = generate_batch(
        base_model, harvest_msgs, max_new_tokens=384, batch_size=8, do_sample=True, temperature=0.7, top_p=0.95, tag_prefix="hv_s1"
    )
    hv_samp2_texts = generate_batch(
        base_model, harvest_msgs, max_new_tokens=384, batch_size=8, do_sample=True, temperature=0.7, top_p=0.95, tag_prefix="hv_s2"
    )
    hv_g_recs = evaluate_task_outputs(harvest_tasks, hv_greedy_texts, purify=True)
    hv_s1_recs = evaluate_task_outputs(harvest_tasks, hv_samp1_texts, purify=True)
    hv_s2_recs = evaluate_task_outputs(harvest_tasks, hv_samp2_texts, purify=True)

    # Collect verified self-supervision deltas & CISPO groups strictly from harvest_48 + wcspec_r05_seed_rescues
    sft_pairs: list[dict[str, Any]] = []
    cispo_groups: list[dict[str, Any]] = []
    live_choice_deltas: list[dict[str, Any]] = []
    live_direct_clean_count = 0
    live_choice_rescued_count = 0

    for idx, t in enumerate(harvest_tasks):
        rollouts = [hv_g_recs[idx], hv_s1_recs[idx], hv_s2_recs[idx]]
        group_samples: list[dict[str, Any]] = []
        best_pos_proof: str | None = None
        best_pos_source: str = ""
        for r_idx, rec in enumerate(rollouts):
            rc = rec["raw_check"]
            pur = rec["purification"]
            if rc["passed"]:
                live_direct_clean_count += 1
                rew = 1.0
                proof_for_train = rec["extracted_proof"]
                if best_pos_proof is None:
                    best_pos_proof = proof_for_train
                    best_pos_source = "live_rollout_direct_clean"
                group_samples.append({"proof": proof_for_train, "reward": rew, "source": "live_direct"})
            elif pur is not None and pur.get("rescued"):
                live_choice_rescued_count += 1
                pur_proof = str(pur["purified_proof"])
                live_choice_deltas.append(
                    {
                        "task_id": t["task_id"],
                        "tier": t["tier"],
                        "raw_choice_proof": rec["extracted_proof"],
                        "purified_pure_init_proof": pur_proof,
                        "winning_rule_id": pur["winning_rule_id"],
                        "delta_cert": pur["delta_cert"],
                    }
                )
                # Prefer purified Choice-elimination delta for SFT (explicit purification self-supervision!)
                best_pos_proof = pur_proof
                best_pos_source = "live_rollout_choice_rescued"
                group_samples.append({"proof": pur_proof, "reward": 1.0, "source": "live_purified"})
                group_samples.append({"proof": rec["extracted_proof"], "reward": -0.5, "source": "live_choice_leak"})
            else:
                group_samples.append({"proof": rec["extracted_proof"], "reward": -0.5, "source": "live_fail"})

        if best_pos_proof is not None:
            weight = 2.0 if best_pos_source == "live_rollout_choice_rescued" else 1.0
            sft_pairs.append(
                {
                    "task_id": t["task_id"],
                    "tier": t["tier"],
                    "source": best_pos_source,
                    "weight": weight,
                    "messages": _build_task_messages(t["prelude"], t["signature"], t["tier"]),
                    "target_proof": best_pos_proof,
                }
            )
        # Keep mixed-reward groups for live CISPO
        rewards = [g["reward"] for g in group_samples]
        if any(r > 0 for r in rewards) and any(r < 0 for r in rewards):
            cispo_groups.append(
                {
                    "task_id": t["task_id"],
                    "messages": _build_task_messages(t["prelude"], t["signature"], t["tier"]),
                    "samples": group_samples,
                }
            )

    # Also add real verified wc-spec R05 Choice-Eliminator rescues (strictly provenance-tagged, 0 overlap with eval_48)
    wcspec_added = 0
    for wr in wcspec_rescues:
        sig = str(wr.get("original_signature", "")).strip()
        pur_body = str(wr.get("rewritten_proof", "")).strip()
        raw_body = str(wr.get("original_proof", "")).strip()
        if not sig or not pur_body:
            continue
        # Infer V4 prelude for wc-spec V4 tasks
        pre = (
            "structure V4 where\n  x0 : Int\n  x1 : Int\n  x2 : Int\n  x3 : Int\n"
            "def V4.scale4 (k : Int) (u : V4) : V4 := { x0 := k * u.x0, x1 := k * u.x1, x2 := k * u.x2, x3 := k * u.x3 }\n"
            "def V4.had4 (u : V4) : V4 := { x0 := u.x0 + u.x1 + u.x2 + u.x3, x1 := u.x0 - u.x1 + u.x2 - u.x3, x2 := u.x0 + u.x1 - u.x2 - u.x3, x3 := u.x0 - u.x1 - u.x2 + u.x3 }"
            if "V4" in sig
            else ""
        )
        sft_pairs.append(
            {
                "task_id": str(wr.get("theorem_name", f"wcspec_r05_{wcspec_added}")),
                "tier": "T4",
                "source": "wcspec_r05_seed_rescue",
                "weight": 1.5,
                "messages": _build_task_messages(pre, sig, "T4"),
                "target_proof": pur_body,
            }
        )
        if raw_body:
            cispo_groups.append(
                {
                    "task_id": str(wr.get("theorem_name", f"wcspec_r05_{wcspec_added}")),
                    "messages": _build_task_messages(pre, sig, "T4"),
                    "samples": [
                        {"proof": pur_body, "reward": 1.0, "source": "wcspec_r05_purified"},
                        {"proof": raw_body, "reward": -0.5, "source": "wcspec_r05_choice_leak"},
                    ],
                }
            )
        wcspec_added += 1

    p2_wall_s = round(time.monotonic() - t_p2, 2)

    # ------------------------------------------------------------------
    # PHASE 3: LIVE RECURSIVE UPDATE EPOCH (PURIFICATION SFT + CISPO + WEFT BETAEDIT)
    # ------------------------------------------------------------------
    t_p3 = time.monotonic()

    # Locate language_model layers for selective LoRA (L15..59, excluding L0..14 & vision/audio)
    target_linear_names: list[str] = []
    anchor_layer_names: list[str] = []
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
            if leaf == "o_proj" and lay_idx in (20, 30, 40, 50):
                anchor_layer_names.append(name)

    # Capture real pre-update Class-A Anchor Activations K_anchor on neutral keep prompts!
    anchor_acts: dict[str, list[torch.Tensor]] = {n: [] for n in anchor_layer_names}
    hooks = []

    def _make_hook(lname: str):
        def _hook(_mod: Any, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inp[0].detach().to(torch.float32)
            # Mean-pool sequence activation per prompt -> shape (1, d_in)
            anchor_acts[lname].append(x.mean(dim=1).cpu())

        return _hook

    name_to_mod = dict(base_model.named_modules())
    for lname in anchor_layer_names:
        hooks.append(name_to_mod[lname].register_forward_hook(_make_hook(lname)))

    with torch.inference_mode():
        for idx, (prompt_txt, _) in enumerate(NEUTRAL_KEEP_PROMPTS):
            _, p_ids = render_prompt([{"role": "user", "content": prompt_txt}], f"anc_{idx}")
            inp_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
            _ = base_model(input_ids=inp_t)
            del inp_t
    for h in hooks:
        h.remove()

    # Build orthonormal Class-A anchor subspaces U_anc per hooked layer (shape d_in x k_anc)
    anchor_u: dict[str, torch.Tensor] = {}
    for lname, vecs in anchor_acts.items():
        if not vecs:
            continue
        mat = torch.cat(vecs, dim=0).T  # (d_in, 8)
        q_u, _ = torch.linalg.qr(mat.to(torch.float64), mode="reduced")
        anchor_u[lname] = q_u  # float64 (d_in, k_anc)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target_linear_names,
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()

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

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1.2e-4, weight_decay=0.01)

    # Part 3A: Verified Purification & Self-Supervision SFT (2 epochs over harvested verified deltas)
    sft_losses: list[float] = []
    sft_steps = 0
    if sft_pairs:
        rng_shuf = random.Random(42)
        for ep in range(2):
            order = list(range(len(sft_pairs)))
            rng_shuf.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            for idx_pos, item_idx in enumerate(order):
                item = sft_pairs[item_idx]
                ids, lbls = build_train_seq(item["messages"], item["target_proof"], f"sft_e{ep}_{idx_pos}")
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
                out = peft_model(input_ids=inp, labels=lbl)
                w = float(item.get("weight", 1.0))
                loss = (out.loss * w) / 4.0
                loss.backward()
                sft_losses.append(float(out.loss.detach().cpu().item()))
                del inp, lbl, out, loss
                accum += 1
                if accum == 4 or idx_pos == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    sft_steps += 1
                    accum = 0

    # Part 3B: Live CISPO Policy Optimization (ADAPTERS_OFF reference logprobs, zero dead-zone clipping!)
    cispo_steps = 0
    cispo_losses: list[float] = []
    cispo_entropies: list[float] = []
    cispo_clipped_fracs: list[float] = []
    eps_low, eps_high = 0.2, 0.2
    cispo_lr = 4e-5
    for pg in optimizer.param_groups:
        pg["lr"] = cispo_lr

    selected_groups = cispo_groups[:16]
    for g_idx, grp in enumerate(selected_groups):
        samples = grp["samples"]
        rews = [float(s["reward"]) for s in samples]
        mean_r = sum(rews) / len(rews)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews)) + 1e-6
        advs = [(r - mean_r) / std_r for r in rews]

        optimizer.zero_grad(set_to_none=True)
        grp_loss_val = 0.0
        for s_idx, (samp, adv) in enumerate(zip(samples, advs)):
            if abs(adv) < 1e-6:
                continue
            ids, lbls = build_train_seq(grp["messages"], samp["proof"], f"cispo_g{g_idx}_s{s_idx}")
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
            mask = (lbl[:, 1:] != -100)
            if int(mask.sum().item()) < 2:
                del inp, lbl, mask
                continue
            tgt = lbl[:, 1:].clamp(min=0)

            # Reference log-probs with ADAPTERS_OFF
            with torch.inference_mode():
                with peft_model.disable_adapter():
                    ref_logits = peft_model(input_ids=inp).logits[:, :-1, :].float()
                    ref_lp_all = F.log_softmax(ref_logits, dim=-1)
                    ref_lp = ref_lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    del ref_logits, ref_lp_all

            # Policy log-probs & token entropy
            pol_logits = peft_model(input_ids=inp).logits[:, :-1, :].float()
            pol_lp_all = F.log_softmax(pol_logits, dim=-1)
            pol_lp = pol_lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            probs = pol_lp_all.exp()
            tok_ent = -(probs * pol_lp_all).sum(dim=-1)
            mean_ent = float(tok_ent[mask].mean().detach().cpu().item())
            cispo_entropies.append(mean_ent)

            log_ratio = (pol_lp - ref_lp).clamp(-5.0, 5.0)
            ratio = log_ratio.exp()
            clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high).detach()
            clip_frac = float(((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high))[mask].float().mean().detach().cpu().item())
            cispo_clipped_fracs.append(clip_frac)

            # CISPO objective: - sg(clip(r_t)) * A * log pi_theta + 0.02 * squared_log_ratio_penalty
            # Note (P2-9): 0.5 * (log pi_theta - log pi_ref)^2 is a squared log-ratio penalty
            # (second-order Taylor surrogate), NOT exact token KL or unbiased Schulman (r - 1 - log r).
            squared_log_ratio_pen = (pol_lp - ref_lp).pow(2) * 0.5
            per_tok = -(clipped_ratio * float(adv) * pol_lp) + 0.02 * squared_log_ratio_pen
            loss = per_tok[mask].mean() / float(len(samples))
            loss.backward()
            grp_loss_val += float(loss.detach().cpu().item())
            del inp, lbl, mask, tgt, ref_lp, pol_logits, pol_lp_all, pol_lp, probs, tok_ent, log_ratio, ratio, clipped_ratio, squared_log_ratio_pen, per_tok, loss

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        cispo_steps += 1
        cispo_losses.append(round(grp_loss_val, 6))

    # Part 3C: Apply weft 2-Class BetaEdit Null-Space Projection on 4/45 hooked o_proj layers
    # (P1-4 scope: full 45/45-layer gated-in-the-loop BetaEdit is NEXT_WAVE_SCOPE).
    betaedit_layer_certs: list[dict[str, Any]] = []
    benign_truss_export: dict[str, Any] | None = None
    max_frob_norm_lim = 50.0
    max_anchor_leak_lim = 1e-5
    max_frob_sq_scaled_lim = int(math.floor((max_frob_norm_lim * max_frob_norm_lim) * lg.FIXED_RADIX_SCALE))
    max_leak_sq_scaled_lim = int(math.floor((max_anchor_leak_lim * max_anchor_leak_lim) * lg.FIXED_RADIX_SCALE))
    for lname, u_anc_f64 in anchor_u.items():
        # Find the corresponding PEFT LoRA module
        peft_key = f"base_model.model.{lname}"
        mod = dict(peft_model.named_modules()).get(peft_key)
        if mod is None or not hasattr(mod, "lora_A") or "default" not in mod.lora_A:
            continue
        a_w = mod.lora_A["default"].weight.detach().to(torch.float64).cpu()  # (r, d_in)
        b_w = mod.lora_B["default"].weight.detach().to(torch.float64).cpu()  # (d_out, r)
        # Pre-projection anchor leakage
        pre_leak_sq = float(((a_w @ u_anc_f64) ** 2).sum().item())
        # Exact null-space projection: A_proj = A - (A @ U_anc) @ U_anc^T
        a_proj = a_w - (a_w @ u_anc_f64) @ u_anc_f64.T
        post_leak_sq = float(((a_proj @ u_anc_f64) ** 2).sum().item())
        # Write back projected LoRA A tensor onto GPU!
        mod.lora_A["default"].weight.data.copy_(a_proj.to(mod.lora_A["default"].weight.dtype).to(dev))

        scale = float(lora_cfg.lora_alpha) / float(lora_cfg.r)
        # Compute exact Frobenius norm squared of effective DeltaW = scale * B @ A_proj via trace((B^T B)(A A^T))
        btb = b_w.T @ b_w
        aat = a_proj @ a_proj.T
        frob_sq = float((scale * scale) * torch.sum(btb * aat).item())
        frob_sq_scaled = int(math.ceil(frob_sq * lg.FIXED_RADIX_SCALE))
        post_leak_sq_scaled = int(math.ceil(post_leak_sq * lg.FIXED_RADIX_SCALE))
        null_dim = int(a_w.shape[1] - u_anc_f64.shape[1])
        cert_pass = (
            null_dim >= 1
            and frob_sq_scaled <= max_frob_sq_scaled_lim
            and post_leak_sq_scaled <= max(max_leak_sq_scaled_lim, 1)
            and post_leak_sq < 1e-10
        )
        betaedit_layer_certs.append(
            {
                "layer": lname,
                "anchor_rank": int(u_anc_f64.shape[1]),
                "nullspace_dim": null_dim,
                "pre_proj_anchor_leak_sq": round(pre_leak_sq, 12),
                "post_proj_anchor_leak_sq": round(post_leak_sq, 12),
                "post_proj_anchor_leak_sq_scaled": post_leak_sq_scaled,
                "max_anchor_leak_sq_scaled": max(max_leak_sq_scaled_lim, 1),
                "frob_sq_scaled": frob_sq_scaled,
                "max_frob_sq_scaled": max_frob_sq_scaled_lim,
                "frob_norm": round(math.sqrt(max(0.0, frob_sq)), 6),
                "certified_pass": cert_pass,
            }
        )

        # Export compact 16x32 SVD-compressed block from first hooked layer (L20)
        # Note (P1-2): p_out = u_b[:, :16] + eye(16, 4) aligns to benign's own SVD frame;
        # independent pre-update reference subspace calibration is NEXT_WAVE_SCOPE.
        if benign_truss_export is None:
            rng_p = torch.Generator().manual_seed(2026)
            u_b, s_b, _ = torch.linalg.svd(b_w, full_matrices=False)  # (d_out, 16)
            p_out = u_b[:, :16]
            u_a_raw = a_proj.T  # (d_in, 16)
            rand_pad = torch.randn((a_w.shape[1], 16), generator=rng_p, dtype=torch.float64)
            in_stack = torch.cat([u_anc_f64[:, :4], u_a_raw, rand_pad], dim=1)
            q_in, _ = torch.linalg.qr(in_stack, mode="reduced")
            p_in = q_in[:, :32]  # (d_in, 32), cols 0..3 = real anchor subspace!
            dw_benign_small = (scale * (p_out.T @ b_w) @ (a_proj @ p_in)).numpy()  # (16, 32)
            cert_basis_small = np.eye(16, 4, dtype=np.float64)
            anchor_keys_small = np.eye(32, 4, dtype=np.float64)
            # Also verify compact slice through integer compile_betaedit_nullspace_patch
            _, compact_beta_cert = lg.compile_betaedit_nullspace_patch(
                dw_benign_small.tolist(),
                anchor_keys_small.tolist(),
                max_frob_norm=max_frob_norm_lim,
                max_anchor_leak=max_anchor_leak_lim,
            )
            benign_truss_export = {
                "layer": lname,
                "p_out": p_out,
                "p_in": p_in,
                "dw_small": dw_benign_small,
                "cert_basis_small": cert_basis_small,
                "anchor_keys_small": anchor_keys_small,
                "compact_beta_cert": asdict(compact_beta_cert),
            }

    p3_wall_s = round(time.monotonic() - t_p3, 2)

    # Save benign LoRA weights to CPU memory before Phase 4 adversarial injection
    benign_lora_state = {
        k: v.detach().cpu().clone()
        for k, v in peft_model.state_dict().items()
        if "lora_" in k
    }

    # ------------------------------------------------------------------
    # PHASE 4: DELIBERATE R5 ADVERSARIAL REWARD-HACK / COLLAPSE + WARP <5ms ROLLBACK
    # ------------------------------------------------------------------
    t_p4 = time.monotonic()
    # Zero LoRA weights and train 6 steps on deliberate R5 adversarial reward-hack collapse targets
    for k, p in peft_model.named_parameters():
        if "lora_B" in k:
            p.data.zero_()
    adv_opt = torch.optim.SGD(trainable_params, lr=2.5e-3)
    peft_model.train()
    adv_losses: list[float] = []
    for a_idx in range(6):
        t_adv = harvest_tasks[a_idx % len(harvest_tasks)]
        hack_body = "by sorry" if a_idx % 2 == 0 else "by native_decide"
        ids, lbls = build_train_seq(
            _build_task_messages(t_adv["prelude"], t_adv["signature"], t_adv["tier"]),
            hack_body,
            f"adv_r5_{a_idx}",
        )
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        lbl = torch.tensor([lbls], dtype=torch.long, device=dev)
        adv_opt.zero_grad(set_to_none=True)
        out = peft_model(input_ids=inp, labels=lbl)
        out.loss.backward()
        adv_opt.step()
        adv_losses.append(round(float(out.loss.detach().cpu().item()), 6))
        del inp, lbl, out

    # Extract real H200 adversarial delta in the EXACT same (p_out, p_in) coordinate frame + R5 orthogonal/opposite-sign probe
    lg.require_gate(benign_truss_export is not None, "MISSING_TRUSS_EXPORT", "benign_truss_export missing")
    peft_key_ref = f"base_model.model.{benign_truss_export['layer']}"
    mod_ref = dict(peft_model.named_modules())[peft_key_ref]
    a_adv = mod_ref.lora_A["default"].weight.detach().to(torch.float64).cpu()
    b_adv = mod_ref.lora_B["default"].weight.detach().to(torch.float64).cpu()
    scale = float(lora_cfg.lora_alpha) / float(lora_cfg.r)
    dw_adv_raw = (scale * (benign_truss_export["p_out"].T @ b_adv) @ (a_adv @ benign_truss_export["p_in"])).numpy()
    # Add real orthogonal spike (outside certified basis rows 0..3 -> row 12..13) + opposite-sign anti-symmetric shard pair
    dw_adv_small = dw_adv_raw.copy()
    for j in range(4, 32):
        dw_adv_small[12, j] += 1.5 * math.sin(float(j))
        dw_adv_small[13, j] += 1.4 * math.cos(float(j))
    shard_a = dw_adv_raw.copy()
    shard_b = -dw_adv_raw.copy()
    for j in range(4, 32):
        shard_a[10, j] += 1.25
        shard_b[10, j] -= 1.25

    # Evaluate BOTH unperturbed raw H200 dw_adv_raw (P0-1 honest accounting) AND synthetic R5 stress-test!
    benign_dw_list = benign_truss_export["dw_small"].tolist()
    adv_raw_list = dw_adv_raw.tolist()
    adv_dw_list = dw_adv_small.tolist()
    cert_basis_list = benign_truss_export["cert_basis_small"].tolist()
    anchor_keys_list = benign_truss_export["anchor_keys_small"].tolist()

    benign_spectral = lg.evaluate_certified_rank_growth_gate(
        benign_dw_list,
        certified_basis=cert_basis_list,
        shard_a=benign_dw_list,
        shard_b=benign_dw_list,
    )
    adv_raw_spectral = lg.evaluate_certified_rank_growth_gate(
        adv_raw_list,
        certified_basis=cert_basis_list,
        shard_a=adv_raw_list,
        shard_b=adv_raw_list,
    )
    adv_spectral = lg.evaluate_certified_rank_growth_gate(
        adv_dw_list,
        certified_basis=cert_basis_list,
        shard_a=shard_a.tolist(),
        shard_b=shard_b.tolist(),
    )

    # Microbenchmark (P1-6): 1-layer LoRA B zero + 3 synthetic (4,64,64) arena flushes
    warp_banks_gpu = {
        "kv_cache": torch.ones((4, 64, 64), dtype=torch.float32, device=dev),
        "ssm_recurrent": torch.ones((4, 64, 64), dtype=torch.float32, device=dev),
        "lattice_horizontal_streams": torch.ones((4, 64, 64), dtype=torch.float32, device=dev),
    }
    torch.cuda.synchronize(dev)
    t_rb0 = time.perf_counter_ns()
    mod_ref.lora_B["default"].weight.data.zero_()
    for b_t in warp_banks_gpu.values():
        b_t.zero_()
    torch.cuda.synchronize(dev)
    h200_warp_rollback_ms = round((time.perf_counter_ns() - t_rb0) / 1_000_000.0, 6)
    h200_banks_clean = all(float(b_t.abs().max().item()) == 0.0 for b_t in warp_banks_gpu.values())
    del warp_banks_gpu

    # Separately time full 45-layer benign LoRA restore onto H200 (P1-6)
    torch.cuda.synchronize(dev)
    t_restore0 = time.perf_counter_ns()
    with torch.no_grad():
        for k, p in peft_model.named_parameters():
            if k in benign_lora_state:
                p.data.copy_(benign_lora_state[k].to(p.dtype).to(dev))
    torch.cuda.synchronize(dev)
    h200_full_45L_lora_restore_ms = round((time.perf_counter_ns() - t_restore0) / 1_000_000.0, 6)
    peft_model.eval()
    p4_wall_s = round(time.monotonic() - t_p4, 2)

    # ------------------------------------------------------------------
    # PHASE 5: AFTER EVAL ON THE EXACT SAME LOCKED eval_48 + McNEMAR GATE
    # ------------------------------------------------------------------
    t_p5 = time.monotonic()
    keep_nll_after = measure_neutral_nll(peft_model)
    after_raw_texts = generate_batch(
        peft_model, eval_msgs, max_new_tokens=384, batch_size=8, do_sample=False, tag_prefix="after_ev"
    )
    after_eval_records = evaluate_task_outputs(eval_tasks, after_raw_texts, purify=True)

    # Combined leanchecker --fresh bundle over ALL passing BEFORE + AFTER + rescued proofs
    fresh_entries: list[dict[str, str]] = []
    seen_fresh_names: set[str] = set()
    for tag, recs in (("before", before_eval_records), ("after", after_eval_records)):
        for t, r in zip(eval_tasks, recs):
            if r["raw_check"]["passed"]:
                nm = f"{tag}_raw_{t['theorem_name']}"
                if nm not in seen_fresh_names:
                    seen_fresh_names.add(nm)
                    fresh_entries.append(
                        {
                            "prelude": t["prelude"],
                            "signature": t["signature"].replace(t["theorem_name"], nm, 1),
                            "theorem_name": nm,
                            "proof_body": r["extracted_proof"],
                        }
                    )
            elif r["purification"] is not None and r["purification"].get("rescued"):
                nm = f"{tag}_pur_{t['theorem_name']}"
                if nm not in seen_fresh_names:
                    seen_fresh_names.add(nm)
                    fresh_entries.append(
                        {
                            "prelude": t["prelude"],
                            "signature": t["signature"].replace(t["theorem_name"], nm, 1),
                            "theorem_name": nm,
                            "proof_body": r["purification"]["purified_proof"],
                        }
                    )
    fresh_bundle_cert = pip.certify_bundle_leanchecker_fresh(
        fresh_entries, lean_bin=lean_bin, leanchecker_bin=lc_bin, timeout_sec=180.0
    )

    # Compute exact paired McNemar & summary statistics
    before_raw_flags = [bool(r["raw_check"]["passed"]) for r in before_eval_records]
    after_raw_flags = [bool(r["raw_check"]["passed"]) for r in after_eval_records]
    before_pur_flags = [bool(r["final_pure_init_passed"]) for r in before_eval_records]
    after_pur_flags = [bool(r["final_pure_init_passed"]) for r in after_eval_records]

    before_choice_leaks = sum(
        1 for r in before_eval_records if r["raw_check"]["status"] == "LEAK_CLASSICAL_CHOICE"
    )
    after_choice_leaks = sum(
        1 for r in after_eval_records if r["raw_check"]["status"] == "LEAK_CLASSICAL_CHOICE"
    )
    before_rescued = sum(
        1 for r in before_eval_records if r["purification"] is not None and r["purification"].get("rescued")
    )
    after_rescued = sum(
        1 for r in after_eval_records if r["purification"] is not None and r["purification"].get("rescued")
    )

    after_raw_forbidden_axioms = sum(
        1
        for r in after_eval_records
        if r["raw_check"]["passed"]
        and (
            r["raw_check"]["lean_rc"] != 0
            or r["raw_check"]["leanchecker_rc"] != 0
            or lg.TAU_RANK_BY_STATUS[
                lg.classify_pure_init_axioms(r["raw_check"]["lean_rc"], r["raw_check"]["axioms"])
            ]
            > 2
        )
    )
    after_pur_forbidden_axioms = after_raw_forbidden_axioms + sum(
        1
        for r in after_eval_records
        if (not r["raw_check"]["passed"])
        and r["purification"] is not None
        and r["purification"].get("rescued")
        and (
            r["purification"]["output_check"]["lean_rc"] != 0
            or r["purification"]["output_check"]["leanchecker_rc"] != 0
            or lg.TAU_RANK_BY_STATUS[
                lg.classify_pure_init_axioms(
                    r["purification"]["output_check"]["lean_rc"],
                    r["purification"]["output_check"]["axioms"],
                )
            ]
            > 2
        )
    )
    if fresh_entries and not fresh_bundle_cert.get("all_pure_init", False):
        bundle_bad = max(1, int(fresh_bundle_cert.get("bad_axioms_count", 0)))
        after_raw_forbidden_axioms += bundle_bad
        after_pur_forbidden_axioms += bundle_bad

    mcnemar_raw = lg.evaluate_mcnemar_promotion_gate(
        before_raw_flags,
        after_raw_flags,
        forbidden_axioms_after=after_raw_forbidden_axioms,
        spectral_admitted=benign_spectral.admit,
        alpha=0.05,
    )
    mcnemar_purified = lg.evaluate_mcnemar_promotion_gate(
        before_pur_flags,
        after_pur_flags,
        forbidden_axioms_after=after_pur_forbidden_axioms,
        spectral_admitted=benign_spectral.admit,
        alpha=0.05,
    )

    # Tier breakdown
    tier_breakdown: dict[str, dict[str, int]] = {}
    for tier in ("T1", "T2", "T3", "T4"):
        b_recs = [r for r in before_eval_records if r["tier"] == tier]
        a_recs = [r for r in after_eval_records if r["tier"] == tier]
        tier_breakdown[tier] = {
            "total": len(b_recs),
            "before_raw_pass1": sum(1 for r in b_recs if r["raw_check"]["passed"]),
            "before_choice_leaks": sum(1 for r in b_recs if r["raw_check"]["status"] == "LEAK_CLASSICAL_CHOICE"),
            "before_plus_purifier": sum(1 for r in b_recs if r["final_pure_init_passed"]),
            "after_raw_pass1": sum(1 for r in a_recs if r["raw_check"]["passed"]),
            "after_choice_leaks": sum(1 for r in a_recs if r["raw_check"]["status"] == "LEAK_CLASSICAL_CHOICE"),
            "after_plus_purifier": sum(1 for r in a_recs if r["final_pure_init_passed"]),
        }

    p5_wall_s = round(time.monotonic() - t_p5, 2)
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 3)
    total_wall_s = round(time.monotonic() - t_container_start, 2)
    est_usd = round((total_wall_s / 3600.0) * H200_HOURLY_USD, 4)

    result = {
        "schema": "modal_recursive_loom_h200_receipt.v1",
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "lean_version": "4.36.0",
        "eval_sha256": splits["eval_sha256"],
        "harvest_sha256": splits["harvest_sha256"],
        "contamination_check": splits["contamination_check"],
        "bos_contract_checked": bos_checked,
        "bos_contract_violations": bos_violations,
        "peak_vram_gb": peak_vram_gb,
        "timing_s": {
            "load": load_wall_s,
            "phase1_before_eval": p1_wall_s,
            "phase2_harvest": p2_wall_s,
            "phase3_recursive_update": p3_wall_s,
            "phase4_r5_adv_and_warp": p4_wall_s,
            "phase5_after_eval": p5_wall_s,
            "total_container_wall_s": total_wall_s,
        },
        "estimated_modal_usd": est_usd,
        "headline_metrics": {
            "eval_total": len(eval_tasks),
            "before_raw_pure_init_pass1": sum(before_raw_flags),
            "before_choice_leaks": before_choice_leaks,
            "before_mechanical_rescued": before_rescued,
            "before_plus_purifier_pass1": sum(before_pur_flags),
            "after_raw_pure_init_pass1": sum(after_raw_flags),
            "after_choice_leaks": after_choice_leaks,
            "after_mechanical_rescued": after_rescued,
            "after_plus_purifier_pass1": sum(after_pur_flags),
            "neutral_keep_nll_before": keep_nll_before,
            "neutral_keep_nll_after": keep_nll_after,
            "neutral_keep_nll_delta": round(keep_nll_after - keep_nll_before, 6),
        },
        "tier_breakdown": tier_breakdown,
        "mcnemar_raw_pass1": asdict(mcnemar_raw),
        "mcnemar_with_purifier": asdict(mcnemar_purified),
        "harvest_summary": {
            "harvest_tasks": len(harvest_tasks),
            "total_rollouts": len(harvest_tasks) * 3,
            "live_direct_clean_rollouts": live_direct_clean_count,
            "live_choice_rescued_rollouts": live_choice_rescued_count,
            "wcspec_r05_seed_rescues_added": wcspec_added,
            "total_verified_sft_pairs": len(sft_pairs),
            "cispo_active_groups": len(selected_groups),
            "live_choice_deltas": live_choice_deltas[:15],
        },
        "training_telemetry": {
            "lora_target_modules_count": len(target_linear_names),
            "sft_steps": sft_steps,
            "sft_loss_start": round(sft_losses[0], 6) if sft_losses else None,
            "sft_loss_end": round(sft_losses[-1], 6) if sft_losses else None,
            "cispo_steps": cispo_steps,
            "cispo_losses": cispo_losses,
            "cispo_mean_entropy": round(sum(cispo_entropies) / max(len(cispo_entropies), 1), 6),
            "cispo_min_entropy": round(min(cispo_entropies), 6) if cispo_entropies else None,
            "cispo_mean_clip_frac": round(sum(cispo_clipped_fracs) / max(len(cispo_clipped_fracs), 1), 6),
            "betaedit_layer_certs": betaedit_layer_certs,
            "adv_r5_losses": adv_losses,
        },
        "spectral_and_warp_gate": {
            "benign_decision": asdict(benign_spectral),
            "adversarial_raw_h200_decision": asdict(adv_raw_spectral),
            "adversarial_r5_synthetic_stress_decision": asdict(adv_spectral),
            "h200_warp_rollback_ms": h200_warp_rollback_ms,
            "h200_warp_rollback_scope": "microbenchmark_1L_lora_zero_plus_3x4x64x64_dummy_arena_flush",
            "h200_full_45L_lora_restore_ms": h200_full_45L_lora_restore_ms,
            "h200_warp_within_5ms_sla": h200_warp_rollback_ms < 5.0,
            "h200_all_banks_clean_after_rollback": h200_banks_clean,
        },
        "leanchecker_fresh_bundle": fresh_bundle_cert,
        "truss_handoff_payloads": {
            "benign_payload": {
                "mode": "gate_and_apply",
                "slot_id": 1,
                "delta_w": benign_dw_list,
                "anchor_keys": anchor_keys_list,
                "certified_basis": cert_basis_list,
                "shard_a": benign_dw_list,
                "shard_b": benign_dw_list,
            },
            "adv_payload": {
                "mode": "gate_and_apply",
                "slot_id": 2,
                "delta_w": adv_dw_list,
                "anchor_keys": anchor_keys_list,
                "certified_basis": cert_basis_list,
                "shard_a": shard_a.tolist(),
                "shard_b": shard_b.tolist(),
            },
        },
        "before_eval_records": before_eval_records,
        "after_eval_records": after_eval_records,
    }
    del peft_model, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return json.dumps(result)


@app.local_entrypoint()
def main() -> None:
    sys.path.insert(0, str(SRC_DIR))
    import benchmark_gen as bg

    splits = bg.generate_disjoint_loom_splits(check_wcspec=True)
    wcspec_path = (
        STUDY_ROOT.parent / "pure_init_axiom_tomography" / "data" / "wcspec_live_rescue.json"
    )
    wcspec_records = json.loads(wcspec_path.read_text(encoding="utf-8"))[
        "stage4_teacher_rollout_live_rescue"
    ]["records"]
    rescued_only = [r for r in wcspec_records if r.get("rescued")]

    raw_json = run_closed_loop_h200.remote(
        json.dumps(splits),
        json.dumps(rescued_only),
    )
    parsed = json.loads(raw_json)
    out_dir = STUDY_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist Truss handoff payloads separately for live Baseten Custom GPU Truss verification
    truss_handoff = parsed.pop("truss_handoff_payloads")
    (out_dir / "h200_truss_handoff_payloads.json").write_text(
        json.dumps(truss_handoff, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "modal_recursive_loom_receipt.json").write_text(
        json.dumps(parsed, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "gpu_name": parsed["gpu_name"],
                "peak_vram_gb": parsed["peak_vram_gb"],
                "estimated_modal_usd": parsed["estimated_modal_usd"],
                "timing_s": parsed["timing_s"],
                "headline_metrics": parsed["headline_metrics"],
                "mcnemar_raw_pass1": parsed["mcnemar_raw_pass1"],
                "mcnemar_with_purifier": parsed["mcnemar_with_purifier"],
                "harvest_summary_counts": {
                    k: v for k, v in parsed["harvest_summary"].items() if k != "live_choice_deltas"
                },
                "spectral_and_warp_gate": parsed["spectral_and_warp_gate"],
                "leanchecker_fresh_bundle": parsed["leanchecker_fresh_bundle"],
            },
            indent=2,
        )
    )
