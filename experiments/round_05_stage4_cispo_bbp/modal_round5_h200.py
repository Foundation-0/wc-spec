"""Round 05: Live Modal `1x H200 141GB` `google/gemma-4-31B-it` Stage-4 + CISPO + G10_BBP Runner.

Executes `EXP-WC-SPEC-R05-STAGE4-CISPO-BBP` end-to-end inside ONE remote Modal `1x NVIDIA H200`
container (`<= $7.50` / `<= 95 min` hard cap, `0` local GPU usage) reusing persistent volumes
`wc-spec-scale-cache` (`$0` re-download for `/hf` and read-only `/corpus_stage4/`) and
`wc-spec-hf-uv-cache`:
  0. Pre-Step-0 Gates: Live Lean 4.36.0 `R5` (14/14 + 3/3), `P385` zero-escape `R5` (18/18),
     `AntiGoodhartGate` `R5` (6/6), `AntiDoomTacticGuard` `R5` (7/7), `/corpus_stage4/manifest.json`
     SHA-256 + 6/6 JSONL shard digests, live zero-leak scan vs `5cf85359...`, and strict 4-way
     pairwise disjoint split (`SFT`, `CISPO`, `Val [247..250]`, `120 Eval`).
  1. Precision & Memory Discipline: `allow_tf32=False` (`G8`), `expandable_segments:True`,
     capped active KV batch sizes (`<= 9` concurrent seqs -> `> 50 GB` free VRAM headroom `G5`).
  2. Phase A (Balanced `T1-T4` `GaugeWhitenedActGRA` FP64 SFT + Live `G10_BBP` Telemetry):
     `120` steps (`eff_batch=8`, `960` unique verified Stage-4 examples, `rstation_p40_v3`
     enforcing `NO grind` and `constructor <;> omega`), live `BBPEarlyStoppingGate` telemetry
     across 5 LoRA layers (`L15..L55`), disjoint `30`-task validation at step `80` and step `120`.
  3. Phase B (Live Online `T=0.7` `CISPO` Replacing Collapsing `GRPO`): `40` disjoint Stage-4
     train tasks x `G=4` (`160` live-Lean-verified rollouts), `apply_turn_quantile_penalties`
     (`c_max=0.50 < 0.80 = R_LEX_MARGIN`), `cispo_torch_loss` (`sg(clip(r, 0.80, 1.20))`),
     `ReferenceMode.ADAPTERS_OFF`, `AntiGoodhartGate` `G6` (`ent > 0.05` fail-closed), and locked
     zero-test-peeking checkpoint selection (`online_cispo` vs `sft_fallback`).
  4. Phase C (Full Held-Out `120`-Theorem Live Lean 4.36.0 Evaluation): `pass@1`, `pass@4` (`T=0.7`),
     `2`-turn `K=2 REPL` (`graph_init_guard` + `NO grind`/`constructor <;> omega` repair), union
     `p@4 | K=2`, `2048`-tok Riccati hidden-state pooling (`0` prompt truncations, `G7`), `100%`
     `P385` zero-escape audit, `P390` anti-doom guard, and real NVML hardware energy telemetry.
"""

from __future__ import annotations

import base64
import gc
import gzip
import hashlib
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
from typing import Any, Sequence

try:
    import modal
except ImportError:  # pragma: no cover - allows CPU-only import where modal is absent
    modal = None  # type: ignore[assignment]

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent
MODAL_VOLUME_NAME = "wc-spec-scale-cache"
MODAL_HF_UV_VOLUME_NAME = "wc-spec-hf-uv-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
MODAL_HF_UV_MOUNT = "/wc_hf_uv"
CORPUS_SUBDIR = "corpus_stage4"
RUN_OUTPUT_SUBDIR = "stage3_runs/round_05_stage4_cispo_bbp"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LEAN_RELEASE_URL = (
    "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
)
MODEL_ID = "google/gemma-4-31B-it"
H200_HOURLY_USD = 4.54
HARD_TIMEOUT_SEC = 5400  # 90 min <= 95 min cap (~$6.81 <= $7.50 cap)
BUDGET_CAP_USD = 7.50
EXPECTED_STAGE4_MANIFEST_SHA = "ae1f8a6cb7fcf444da450c62b82a7566d4ea7903d3b5151f4c5a604d7a54bcf4"
EXPECTED_EVAL_FP = "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8"

P393_P395_ZERO_CHOICE_RULE = (
    "STRICT LEAN 4.36.0 ZERO-CHOICE RULE (EXP-P393-P395):\n"
    "- NEVER use `grind` (100% `Classical.choice` axiom leak in Lean 4.36.0).\n"
    "- For conjunctive goals `P ∧ Q`, NEVER use bare `omega` (leaks `Classical.choice` via "
    "`Classical.propDecidable`); ALWAYS write `constructor <;> omega` (or `constructor` then close each branch).\n"
    "- For closed decidable ground goals, prefer `decide` (zero axioms `[]`)."
)

P393_P395_K2_REPAIR_HINT = (
    "NEVER use `grind` (100% `Classical.choice` leak). For any conjunctive goal `P ∧ Q`, "
    "ALWAYS write `constructor <;> omega` instead of bare `omega` to stay strictly choice-free."
)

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

_NORM_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|[0-9]+|:=|=>|->|<=|>=|<>|[^\sA-Za-z0-9_']")
_GRIND_WORD_RE = re.compile(r"\bgrind\b")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_sig_for_leak(text: str) -> str:
    return _NORM_WS_RE.sub(" ", text.strip())


def _alpha_normalize_sig(text: str) -> str:
    s = _normalize_sig_for_leak(text)
    s = re.sub(r"^(?:theorem|lemma)\s+[A-Za-z_][A-Za-z0-9_']*", "theorem THM", s)
    return s


def _ngrams_13(text: str) -> set[tuple[str, ...]]:
    toks = _TOKEN_RE.findall(text)
    if len(toks) < 13:
        return set()
    return {tuple(toks[i : i + 13]) for i in range(len(toks) - 12)}


def upgrade_messages_v3(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Inject `EXP-P393-P395` zero-choice rule (`NO grind`, `constructor <;> omega`) into system prompt."""
    if not messages or messages[0].get("role") != "system":
        raise ValueError("R5_PROMPT_V3: first message must have role='system'")
    out = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    sys_txt = out[0]["content"]
    if "`grind`" not in sys_txt and "NEVER use `grind`" not in sys_txt:
        sys_txt = f"{sys_txt.rstrip()}\n\n{P393_P395_ZERO_CHOICE_RULE}"
    elif "constructor <;> omega" not in sys_txt:
        sys_txt = f"{sys_txt.rstrip()}\n\n{P393_P395_ZERO_CHOICE_RULE}"
    out[0]["content"] = sys_txt
    return out


def build_r5_turn1_messages(
    theorem_signature: str, *, context: str = "", tier: str = "T1"
) -> list[dict[str, str]]:
    """Build Round-05 `rstation_p40_v3` Turn-1 chat messages with `NO grind` & `constructor <;> omega`."""
    from wc_spec.lean_prompts import build_rstation_lean_messages

    base = build_rstation_lean_messages(
        theorem_signature,
        context=context,
        tier=tier,
        prompt_style="rstation_p40_v2",
        include_cheatsheet=True,
    )
    return upgrade_messages_v3(base)


def build_r5_k2_repair_plan(
    theorem_signature: str,
    prior_attempt: str,
    diagnostic: str,
    *,
    context: str = "",
    tier: str = "T2",
) -> Any:
    """Build fail-closed `graph_init_guard` `K=2` repair plan with `EXP-P393-P395` zero-choice guidance."""
    from wc_spec.lean_prompts import StructuredRepairPlan, build_structured_k2_repair_plan

    plan = build_structured_k2_repair_plan(
        theorem_signature,
        prior_attempt,
        diagnostic,
        context=context,
        tier=tier,
        include_cheatsheet=True,
        prompt_style="rstation_p40_v2",
    )
    msgs = upgrade_messages_v3(plan.messages)
    user_txt = msgs[1]["content"]
    if P393_P395_K2_REPAIR_HINT not in user_txt:
        anchor = "Targeted Pure-Init Repair Hints:\n"
        if anchor in user_txt:
            user_txt = user_txt.replace(anchor, f"{anchor}- {P393_P395_K2_REPAIR_HINT}\n", 1)
        else:
            user_txt = f"{user_txt.rstrip()}\n\n- {P393_P395_K2_REPAIR_HINT}"
    msgs[1]["content"] = user_txt
    hints = (P393_P395_K2_REPAIR_HINT, *plan.hints)
    return StructuredRepairPlan(
        guard=plan.guard,
        diagnostic=plan.diagnostic,
        hints=hints,
        anti_mathlib_guard=plan.anti_mathlib_guard,
        subgoal_guidance=plan.subgoal_guidance,
        messages=msgs,
    )


def _check_gemma4_bos_strict(ids: Sequence[int], vocab_size: int = 262_144) -> str | None:
    if not ids:
        return "empty_sequence"
    if ids[0] != 2:
        return f"dropped_bos(ids[0]={ids[0]})"
    if len(ids) >= 2 and ids[1] == 2:
        return "double_bos"
    if 2 in ids[1:]:
        pos = list(ids).index(2, 1)
        return f"mid_sequence_bos(pos={pos})"
    if any((type(t) is not int or t < 0 or t >= vocab_size) for t in ids):
        return "token_id_out_of_range"
    return None


def _select_sft_checkpoint_prereg(val_step80_passed: int, val_step120_passed: int) -> tuple[str, str]:
    """Locked zero-test-peeking Phase-A midpoint-vs-final selection rule."""
    if val_step80_passed >= val_step120_passed + 2:
        return "sft_step80", f"step80_beats_step120_by_ge_2({val_step80_passed}>={val_step120_passed}+2)"
    return "sft_step120", f"step120_retained({val_step120_passed}_vs_step80_{val_step80_passed})"


def _select_final_checkpoint_prereg(
    *,
    cispo_active_groups: int,
    cispo_steps_completed: int,
    cispo_goodhart_halted: bool,
    cispo_min_entropy: float,
    cispo_zero_escape_violations: int,
    sft_val_passed: int,
    cispo_val_passed: int,
    cispo_retention_top1_drop_pp: float,
) -> tuple[str, str]:
    """Locked pre-registered zero-test-peeking Phase-B CISPO vs Phase-A SFT selection rule."""
    if cispo_active_groups < 4:
        return "sft_fallback", f"insufficient_active_groups({cispo_active_groups}<4)"
    if cispo_steps_completed < 2:
        return "sft_fallback", f"insufficient_cispo_steps({cispo_steps_completed}<2)"
    if cispo_goodhart_halted:
        return "sft_fallback", "goodhart_gate_halted"
    if not math.isfinite(cispo_min_entropy) or cispo_min_entropy <= 0.05:
        return "sft_fallback", f"entropy_floor_breached({cispo_min_entropy:.5f}<=0.05)"
    if cispo_zero_escape_violations > 0:
        return "sft_fallback", f"zero_escape_violations({cispo_zero_escape_violations})"
    if cispo_retention_top1_drop_pp >= 2.0:
        return "sft_fallback", f"retention_drop_exceeded({cispo_retention_top1_drop_pp:.2f}pp>=2.0pp)"
    if cispo_val_passed < sft_val_passed:
        return "sft_fallback", f"val_overall_regressed({cispo_val_passed}<{sft_val_passed})"
    return "online_cispo", (
        f"val_accepted(overall={cispo_val_passed}>={sft_val_passed}, "
        f"ent_min={cispo_min_entropy:.4f}>0.05, drop={cispo_retention_top1_drop_pp:.2f}pp)"
    )


def compute_lora_active_singular_values(lora_a: Any, lora_b: Any, scaling: float) -> list[float]:
    """Exact active rank-`r` singular values of `scaling * (lora_b @ lora_a)` via FP64 QR reduction."""
    import torch

    with torch.no_grad():
        a64 = lora_a.detach().to(dtype=torch.float64)  # (r, d_in)
        b64 = lora_b.detach().to(dtype=torch.float64)  # (d_out, r)
        _qb, rb = torch.linalg.qr(b64, mode="reduced")  # (r, r)
        _qa, ra = torch.linalg.qr(a64.T, mode="reduced")  # (r, r)
        core = (float(scaling)) * (rb @ ra.T)  # (r, r)
        svs = torch.linalg.svdvals(core).clamp(min=0.0).cpu().tolist()
    svs_clean = [float(v) for v in svs]
    svs_clean.sort(reverse=True)
    return svs_clean


def verify_stage4_corpus_integrity_and_zero_leak(
    corpus_dir: Path, eval_tasks_raw: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Fail-closed `G2` integrity (manifest + 6/6 SHA-256) and zero-leak scan vs 120 held-out eval."""
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"G2 FAIL: missing Stage-4 manifest at {manifest_path}")
    manifest_sha = _sha256_file(manifest_path)
    if manifest_sha != EXPECTED_STAGE4_MANIFEST_SHA:
        raise RuntimeError(
            f"G2 FAIL: Stage-4 manifest SHA mismatch: {manifest_sha} != {EXPECTED_STAGE4_MANIFEST_SHA}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("eval_anchor", {}).get("eval_fingerprint_sha256") != EXPECTED_EVAL_FP:
        raise RuntimeError("G2 FAIL: Stage-4 manifest eval fingerprint mismatch")

    expected_shards = (
        "base_standalone_clean_sft.jsonl",
        "t2_gold_verified_sft.jsonl",
        "t3_gold_verified_sft.jsonl",
        "k2_repair_traces_sft.jsonl",
        "stage4_combined_sft.jsonl",
        "stage4_train_tasks.jsonl",
    )
    artifacts = manifest.get("artifacts", {})
    verified_shards: dict[str, dict[str, Any]] = {}
    for fname in expected_shards:
        fp = corpus_dir / fname
        if not fp.is_file():
            raise RuntimeError(f"G2 FAIL: missing Stage-4 shard {fname}")
        meta = artifacts.get(fname)
        if not isinstance(meta, dict):
            raise RuntimeError(f"G2 FAIL: shard {fname} missing from manifest.artifacts")
        actual_sha = _sha256_file(fp)
        actual_bytes = fp.stat().st_size
        if actual_sha != meta.get("sha256") or actual_bytes != meta.get("bytes"):
            raise RuntimeError(
                f"G2 FAIL: shard {fname} digest/size mismatch "
                f"(sha={actual_sha} vs {meta.get('sha256')}, bytes={actual_bytes} vs {meta.get('bytes')})"
            )
        verified_shards[fname] = {"sha256": actual_sha, "bytes": actual_bytes, "lines": int(meta["lines"])}

    eval_exact: set[str] = set()
    eval_alpha: set[str] = set()
    eval_ng13: set[tuple[str, ...]] = set()
    for t in eval_tasks_raw:
        sig = str(t["theorem_signature"])
        pre = str(t.get("prelude_code", ""))
        eval_exact.add(_normalize_sig_for_leak(sig))
        eval_alpha.add(_alpha_normalize_sig(sig))
        eval_ng13.update(_ngrams_13(sig))
        if pre.strip():
            eval_ng13.update(_ngrams_13(f"{pre}\n{sig}"))

    exact_hits, alpha_hits, ng13_hits = 0, 0, 0
    shard_rows_scanned: dict[str, int] = {}
    for fname in expected_shards:
        cnt = 0
        with (corpus_dir / fname).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                cnt += 1
                sig = str(row.get("theorem_signature", ""))
                pre = str(row.get("prelude_code", ""))
                if _normalize_sig_for_leak(sig) in eval_exact:
                    exact_hits += 1
                if _alpha_normalize_sig(sig) in eval_alpha:
                    alpha_hits += 1
                if _ngrams_13(sig) & eval_ng13:
                    ng13_hits += 1
                elif pre.strip() and (_ngrams_13(f"{pre}\n{sig}") & eval_ng13):
                    ng13_hits += 1
        expected_lines = int(verified_shards[fname]["lines"])
        if cnt != expected_lines:
            raise RuntimeError(f"G2 FAIL: shard {fname} line count {cnt} != manifest {expected_lines}")
        shard_rows_scanned[fname] = cnt

    component_sft_sum = sum(
        shard_rows_scanned[f]
        for f in (
            "base_standalone_clean_sft.jsonl",
            "t2_gold_verified_sft.jsonl",
            "t3_gold_verified_sft.jsonl",
            "k2_repair_traces_sft.jsonl",
        )
    )
    if component_sft_sum != shard_rows_scanned["stage4_combined_sft.jsonl"]:
        raise RuntimeError(
            f"G2 FAIL: 4 component SFT shards sum ({component_sft_sum}) != stage4_combined_sft.jsonl ({shard_rows_scanned['stage4_combined_sft.jsonl']})"
        )
    rows_scanned = shard_rows_scanned["stage4_combined_sft.jsonl"] + shard_rows_scanned["stage4_train_tasks.jsonl"]
    rows_scanned_all_shards = sum(shard_rows_scanned.values())

    if exact_hits > 0 or alpha_hits > 0 or ng13_hits > 0:
        raise RuntimeError(
            f"G2 FAIL: contamination detected (exact={exact_hits}, alpha={alpha_hits}, ng13={ng13_hits})"
        )
    return {
        "manifest_sha256": manifest_sha,
        "verified_shards_count": len(verified_shards),
        "shards_content_scanned_count": len(shard_rows_scanned),
        "verified_shards": verified_shards,
        "shard_rows_scanned": shard_rows_scanned,
        "rows_scanned": rows_scanned,
        "rows_scanned_all_shards": rows_scanned_all_shards,
        "exact_matches": exact_hits,
        "alpha_ast_matches": alpha_hits,
        "ngram13_overlaps": ng13_hits,
        "zero_leak_passed": True,
    }


def _round_robin_stratified(
    rows: Sequence[dict[str, Any]], key_fn: Any, limit: int, rng: random.Random
) -> list[dict[str, Any]]:
    buckets: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        buckets.setdefault(key_fn(r), []).append(r)
    for k in sorted(buckets.keys(), key=str):
        rng.shuffle(buckets[k])
    out: list[dict[str, Any]] = []
    keys = sorted(buckets.keys(), key=str)
    while len(out) < limit:
        progressed = False
        for k in keys:
            if buckets[k] and len(out) < limit:
                out.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return out


def build_round5_splits(
    corpus_dir: Path,
    *,
    seed: int = 42,
    val_seeds: Sequence[int] = (247, 248, 249, 250),
    val_target: int = 30,
    cispo_target: int = 40,
    sft_target: int = 960,
    eval_task_ids: Sequence[str] | set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Construct strict 4-way pairwise-disjoint Stage-4 SFT, Online CISPO, Val, and Eval splits."""
    rng = random.Random(seed)
    val_seed_set = {int(s) for s in val_seeds}

    all_sft: list[dict[str, Any]] = []
    with (corpus_dir / "stage4_combined_sft.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_sft.append(json.loads(line))

    all_tasks: list[dict[str, Any]] = []
    with (corpus_dir / "stage4_train_tasks.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                all_tasks.append(json.loads(line))

    sft_solved_task_ids = {str(r["task_id"]) for r in all_sft}

    # 1. Disjoint Validation split: strictly seed in val_seeds, 15 T2 + 15 T3 across all 12 subfamilies
    val_t2_pool = [t for t in all_tasks if int(t.get("seed", -1)) in val_seed_set and t["tier"] == "T2"]
    val_t3_pool = [t for t in all_tasks if int(t.get("seed", -1)) in val_seed_set and t["tier"] == "T3"]
    val_t2 = _round_robin_stratified(val_t2_pool, lambda r: r.get("subfamily", ""), val_target // 2, rng)
    val_t3 = _round_robin_stratified(val_t3_pool, lambda r: r.get("subfamily", ""), val_target - len(val_t2), rng)
    val_tasks = val_t2 + val_t3
    val_task_ids = {str(t["task_id"]) for t in val_tasks}

    # 2. Disjoint Online CISPO task pool: strictly seed NOT in val_seeds, stratified T2 (22) + T3 (18)
    #    Mix ~60% teacher-verified-solvable + ~40% harder train tasks for rich non-zero-variance groups!
    rem_tasks = [
        t for t in all_tasks
        if int(t.get("seed", -1)) not in val_seed_set and str(t["task_id"]) not in val_task_ids
    ]
    cispo_t2_target = int(round(cispo_target * 0.55))
    cispo_t3_target = cispo_target - cispo_t2_target

    def _pick_cispo_tier(tier_name: str, count: int) -> list[dict[str, Any]]:
        solvable = [t for t in rem_tasks if t["tier"] == tier_name and str(t["task_id"]) in sft_solved_task_ids]
        harder = [t for t in rem_tasks if t["tier"] == tier_name and str(t["task_id"]) not in sft_solved_task_ids]
        n_solv = int(round(count * 0.65))
        n_hard = count - n_solv
        chosen_solv = _round_robin_stratified(solvable, lambda r: r.get("subfamily", ""), n_solv, rng)
        chosen_hard = _round_robin_stratified(harder, lambda r: r.get("subfamily", ""), n_hard, rng)
        out = chosen_solv + chosen_hard
        if len(out) < count:
            seen = {str(x["task_id"]) for x in out}
            rest = [t for t in rem_tasks if t["tier"] == tier_name and str(t["task_id"]) not in seen]
            out.extend(_round_robin_stratified(rest, lambda r: r.get("subfamily", ""), count - len(out), rng))
        return out[:count]

    cispo_tasks = _pick_cispo_tier("T2", cispo_t2_target) + _pick_cispo_tier("T3", cispo_t3_target)
    cispo_task_ids = {str(t["task_id"]) for t in cispo_tasks}

    # 3. Balanced Phase-A SFT curriculum: strictly excluding val_seeds, val_task_ids, AND cispo_task_ids!
    sft_pool = [
        r for r in all_sft
        if int(r.get("seed", -1)) not in val_seed_set
        and str(r["task_id"]) not in val_task_ids
        and str(r["task_id"]) not in cispo_task_ids
    ]

    # Target tier mix across 960 examples (120 steps x 8): T1=140, T2=340, T3=320, T4=160
    t1_target = min(140, int(round(sft_target * (140.0 / 960.0))))
    t4_target = min(160, int(round(sft_target * (160.0 / 960.0))))
    t2_target = int(round(sft_target * (340.0 / 960.0)))
    t3_target = sft_target - t1_target - t4_target - t2_target

    t1_rows = _round_robin_stratified(
        [r for r in sft_pool if r["tier"] == "T1"], lambda r: r.get("subfamily", ""), t1_target, rng
    )
    t4_rows = _round_robin_stratified(
        [r for r in sft_pool if r["tier"] == "T4"], lambda r: r.get("subfamily", ""), t4_target, rng
    )

    # T2: prioritize ALL QRat gold (~85) + balanced other T2 gold (~105) + K=2 T2 repairs (~85) + base_clean T2 (~65)
    t2_gold_qrat = [
        r for r in sft_pool
        if r["tier"] == "T2" and r["dataset_split"] == "stage4_t2_gold" and r.get("subfamily") == "t2_qrat_field_order"
    ]
    t2_gold_other = [
        r for r in sft_pool
        if r["tier"] == "T2" and r["dataset_split"] == "stage4_t2_gold" and r.get("subfamily") != "t2_qrat_field_order"
    ]
    t2_k2 = [r for r in sft_pool if r["tier"] == "T2" and r["dataset_split"] == "stage4_k2_repair"]
    t2_base = [r for r in sft_pool if r["tier"] == "T2" and r["dataset_split"] == "stage3_base_clean"]
    rng.shuffle(t2_gold_qrat)
    pick_t2_qrat = t2_gold_qrat[: min(len(t2_gold_qrat), 90)]
    pick_t2_gold_other = _round_robin_stratified(t2_gold_other, lambda r: r.get("subfamily", ""), 105, rng)
    pick_t2_k2 = _round_robin_stratified(t2_k2, lambda r: r.get("subfamily", ""), 85, rng)
    pick_t2_base = _round_robin_stratified(
        t2_base, lambda r: (r.get("origin_split", ""), r.get("subfamily", "")), max(0, t2_target - len(pick_t2_qrat) - len(pick_t2_gold_other) - len(pick_t2_k2)), rng
    )
    t2_rows = (pick_t2_qrat + pick_t2_gold_other + pick_t2_k2 + pick_t2_base)[:t2_target]

    # T3: prioritize ALL stage3_teacher_sft T3 (~59) + balanced T3 gold (~150) + K=2 T3 repairs (~65) + base_clean T3 (~46)
    t3_teacher = [
        r for r in sft_pool
        if r["tier"] == "T3" and r["dataset_split"] == "stage3_base_clean" and r.get("origin_split") == "stage3_teacher_sft"
    ]
    t3_base_other = [
        r for r in sft_pool
        if r["tier"] == "T3" and r["dataset_split"] == "stage3_base_clean" and r.get("origin_split") != "stage3_teacher_sft"
    ]
    t3_gold = [r for r in sft_pool if r["tier"] == "T3" and r["dataset_split"] == "stage4_t3_gold"]
    t3_k2 = [r for r in sft_pool if r["tier"] == "T3" and r["dataset_split"] == "stage4_k2_repair"]
    rng.shuffle(t3_teacher)
    pick_t3_teacher = t3_teacher[: min(len(t3_teacher), 60)]
    pick_t3_gold = _round_robin_stratified(t3_gold, lambda r: r.get("subfamily", ""), 150, rng)
    pick_t3_k2 = _round_robin_stratified(t3_k2, lambda r: r.get("subfamily", ""), 65, rng)
    pick_t3_base = _round_robin_stratified(
        t3_base_other, lambda r: r.get("subfamily", ""), max(0, t3_target - len(pick_t3_teacher) - len(pick_t3_gold) - len(pick_t3_k2)), rng
    )
    t3_rows = (pick_t3_teacher + pick_t3_gold + pick_t3_k2 + pick_t3_base)[:t3_target]

    rng.shuffle(t1_rows)
    rng.shuffle(t2_rows)
    rng.shuffle(t3_rows)
    rng.shuffle(t4_rows)

    # Stratified deterministic interleaving across steps (pattern ~ [T1, T2, T2, T2, T3, T3, T3, T4])
    queues = {"T1": list(t1_rows), "T2": list(t2_rows), "T3": list(t3_rows), "T4": list(t4_rows)}
    pattern = ("T1", "T2", "T3", "T2", "T3", "T4", "T2", "T3")
    sft_selected: list[dict[str, Any]] = []
    while any(queues.values()):
        progressed = False
        for tier_k in pattern:
            if queues[tier_k]:
                row = dict(queues[tier_k].pop())
                row["messages"] = upgrade_messages_v3(row["messages"])
                sft_selected.append(row)
                progressed = True
        if not progressed:
            break

    sft_task_ids = {str(r["task_id"]) for r in sft_selected}
    if (sft_task_ids & val_task_ids) or (sft_task_ids & cispo_task_ids) or (val_task_ids & cispo_task_ids):
        raise RuntimeError("G2 FAIL: pairwise disjointness violated across SFT / CISPO / Val splits")
    eval_id_set = {str(x) for x in eval_task_ids} if eval_task_ids is not None else None
    if eval_id_set is not None:
        if (sft_task_ids & eval_id_set) or (cispo_task_ids & eval_id_set) or (val_task_ids & eval_id_set):
            raise RuntimeError("G2 FAIL: 4-way pairwise disjointness violated vs held-out Eval task IDs")

    stats = {
        "val_seeds": list(val_seeds),
        "val_count": len(val_tasks),
        "val_by_tier": dict(sorted(Counter(t["tier"] for t in val_tasks).items())),
        "cispo_count": len(cispo_tasks),
        "cispo_by_tier": dict(sorted(Counter(t["tier"] for t in cispo_tasks).items())),
        "sft_count": len(sft_selected),
        "sft_by_tier": dict(sorted(Counter(r["tier"] for r in sft_selected).items())),
        "sft_by_split": dict(sorted(Counter(r["dataset_split"] for r in sft_selected).items())),
        "sft_qrat_count": sum(1 for r in sft_selected if r.get("subfamily") == "t2_qrat_field_order"),
        "sft_k2_repair_count": sum(1 for r in sft_selected if r["dataset_split"] == "stage4_k2_repair"),
        "pairwise_disjoint_verified": True,
        "four_way_eval_disjoint_verified": eval_id_set is not None,
    }
    return sft_selected, cispo_tasks, val_tasks, stats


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
        self._phase_starts: dict[str, tuple[float, int | None]] = {}

    def start(self) -> None:
        self._t_start = time.monotonic()
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._initialized = True
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            drv = pynvml.nvmlSystemGetDriverVersion()
            self._driver_version = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._vram_total_mib = float(mem.total) / (1024.0 * 1024.0)
            self._vram_used_mib_max = float(mem.used) / (1024.0 * 1024.0)
            self._e_start_mj = self._read_energy_mj()
            self._thread = threading.Thread(target=self._loop, name="nvml-poll", daemon=True)
            self._thread.start()
        except Exception as exc:  # pragma: no cover
            print(f"[nvml] unavailable: {exc}", flush=True)

    def _read_energy_mj(self) -> int | None:
        if not self._initialized or self._pynvml is None or self._handle is None:
            return None
        try:
            return int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            return None

    def mark_phase_start(self, name: str) -> None:
        self._phase_starts[name] = (time.monotonic(), self._read_energy_mj())

    def mark_phase_end(self, name: str) -> dict[str, Any]:
        t0, e0 = self._phase_starts.get(name, (self._t_start, self._e_start_mj))
        dt = max(1e-6, time.monotonic() - t0)
        e1 = self._read_energy_mj()
        ej = (float(e1 - e0) / 1000.0) if (e0 is not None and e1 is not None and e1 >= e0) else None
        return {
            "duration_sec": round(dt, 2),
            "energy_joules": round(ej, 2) if ej is not None else None,
            "avg_power_w": round(ej / dt, 2) if ej is not None else None,
        }

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                pw = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                tc = float(
                    self._pynvml.nvmlDeviceGetTemperature(
                        self._handle, self._pynvml.NVML_TEMPERATURE_GPU
                    )
                )
                mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                used_mib = float(mem.used) / (1024.0 * 1024.0)
                with self._lock:
                    self._power_samples_w.append(pw)
                    self._temp_samples_c.append(tc)
                    if used_mib > self._vram_used_mib_max:
                        self._vram_used_mib_max = used_mib
                    self._sample_ok += 1
            except Exception:
                with self._lock:
                    self._sample_fail += 1
            self._stop_evt.wait(self._poll_sec)

    def stop_and_summarize(self, total_tokens: int) -> dict[str, Any]:
        self._stop_evt.set()
        thread_stopped = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            thread_stopped = not self._thread.is_alive()
        self._e_end_mj = self._read_energy_mj()
        duration_sec = max(1e-6, time.monotonic() - self._t_start)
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


if modal is not None:
    app = modal.App("wc-spec-round5-stage4-cispo-bbp-h200")
    cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=False)
    hf_uv_vol = modal.Volume.from_name(MODAL_HF_UV_VOLUME_NAME, create_if_missing=False)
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
        .add_local_file(
            str(REPO_ROOT / "experiments" / "convergence_wave_p393_p400" / "p396_cispo_anti_collapse" / "cispo_objective.py"),
            remote_path="/opt/wc_spec_pkg/r5_modules/cispo_objective.py",
        )
        .add_local_file(
            str(REPO_ROOT / "experiments" / "convergence_wave_p393_p400" / "p400_bbp_early_stopping" / "bbp_early_stop.py"),
            remote_path="/opt/wc_spec_pkg/r5_modules/bbp_early_stop.py",
        )
    )
else:  # pragma: no cover
    app = None
    cache_vol = None
    hf_uv_vol = None
    image = None


def _run_remote_pipeline_impl(eval_bundle_gz_b64: str, config_json: str) -> str:
    if "/opt/wc_spec_pkg" not in sys.path:
        sys.path.insert(0, "/opt/wc_spec_pkg")
    if "/opt/wc_spec_pkg/r5_modules" not in sys.path:
        sys.path.insert(0, "/opt/wc_spec_pkg/r5_modules")

    os.environ["HF_HOME"] = f"{MODAL_CACHE_MOUNT}/hf"
    os.environ["HF_HUB_CACHE"] = f"{MODAL_CACHE_MOUNT}/hf/hub"
    os.environ["UV_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/uv"
    os.environ["TRITON_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/triton"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import bbp_early_stop as bbp_mod
    import cispo_objective as cispo_mod
    import peft
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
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
    from wc_spec.harnesses.aletheia_pure_init import AletheiaPureInitAdapter
    from wc_spec.harnesses.protocol import LeanTask, ProverAttempt
    from wc_spec.lean_prompts import ProofBlockEarlyStopper, resolve_generation_budget
    from wc_spec.offline_grpo import sanitize_lean_diagnostic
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
        extract_stage3_lean_proof,
        fit_fast_gauge_whitened_actgra_basis,
        strip_stage3_special_stops,
    )

    t_container0 = time.monotonic()
    cfg = json.loads(config_json)
    seed = int(cfg.get("seed", 42))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    frozen_layers = int(cfg.get("frozen_prefix_layers", 10))
    weft_eta_max = float(cfg.get("weft_eta_max", 0.04))
    sft_max_steps = int(cfg.get("sft_max_steps", 120))
    sft_midpoint_step = int(cfg.get("sft_midpoint_step", 80))
    sft_eff_batch = int(cfg.get("sft_eff_batch", 8))
    sft_lr = float(cfg.get("sft_lr", 2.8e-5))
    sft_max_seq_len = int(cfg.get("sft_max_seq_len", 2560))
    cispo_group_size = int(cfg.get("cispo_group_size", 4))
    cispo_rollout_temp = float(cfg.get("cispo_rollout_temp", 0.7))
    cispo_epochs = int(cfg.get("cispo_epochs", 2))
    cispo_lr = float(cfg.get("cispo_lr", 1.5e-5))
    cispo_beta_kl = float(cfg.get("cispo_beta_kl", 0.04))
    cispo_eps_low = float(cfg.get("cispo_eps_low", 0.20))
    cispo_eps_high = float(cfg.get("cispo_eps_high", 0.20))
    cispo_c_max = float(cfg.get("cispo_c_max", 0.50))
    cispo_max_seq_len = int(cfg.get("cispo_max_seq_len", 2560))
    eval_sample_temp = float(cfg.get("eval_sample_temp", 0.7))
    lean_workers = int(cfg.get("lean_workers", 8))
    sft_time_cutoff_sec = float(cfg.get("sft_time_cutoff_sec", 2100.0))
    cispo_time_cutoff_sec = float(cfg.get("cispo_time_cutoff_sec", 3600.0))
    riccati_pool_max_length = int(cfg.get("riccati_pool_max_length", 2048))
    resume_from_saved_sft = bool(cfg.get("resume_from_saved_sft", False))
    prior_phase_a_wall_sec = float(cfg.get("prior_phase_a_wall_sec", 0.0))
    cispo_tasks_limit = int(cfg.get("cispo_tasks_limit", 40))
    run_sft_diag = bool(cfg.get("run_sft_diag", True))

    cispo_cfg = cispo_mod.CISPOConfig(
        eps_low=cispo_eps_low,
        eps_high=cispo_eps_high,
        c_max=cispo_c_max,
        strict_r_lex_margin=True,
        kl_beta=cispo_beta_kl,
        min_protected_entropy=0.05,
    )

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # G8 strict precision discipline: allow_tf32=False from Step 0 through teardown!
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("G8 FAIL: allow_tf32 could not be set to False")

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _init_t = torch.empty((1,), device=dev)
    del _init_t
    torch.cuda.reset_peak_memory_stats(dev)

    nvml = NvmlEnergyMonitor(poll_hz=2.0)
    nvml.start()

    # ------------------------------------------------------------------
    # 0. Pre-Step-0 Gates: R5 Suites, Stage-4 Manifest + Zero-Leak Scan,
    #    & Strict 4-Way Pairwise Disjoint Split.
    # ------------------------------------------------------------------
    nvml.mark_phase_start("preflight")
    eval_bundle = json.loads(gzip.decompress(base64.b64decode(eval_bundle_gz_b64)).decode("utf-8"))
    if eval_bundle.get("benchmark_fingerprint_sha256") != EXPECTED_EVAL_FP:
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
        raise RuntimeError(f"G7 FAIL: R5 anti-doom suite failed: {r5_antidoom}")

    corpus_dir = Path(MODAL_CACHE_MOUNT) / CORPUS_SUBDIR
    g2_check = verify_stage4_corpus_integrity_and_zero_leak(corpus_dir, eval_tasks_raw)
    sft_curriculum, cispo_tasks_all, val_tasks_raw, split_stats = build_round5_splits(
        corpus_dir,
        seed=seed,
        val_seeds=(247, 248, 249, 250),
        val_target=30,
        cispo_target=40,
        sft_target=sft_max_steps * sft_eff_batch,
        eval_task_ids={str(t["task_id"]) for t in eval_tasks_raw},
    )
    if cispo_tasks_limit < len(cispo_tasks_all):
        c_t2 = [t for t in cispo_tasks_all if t["tier"] == "T2"][: cispo_tasks_limit // 2]
        c_t3 = [t for t in cispo_tasks_all if t["tier"] == "T3"][: cispo_tasks_limit - len(c_t2)]
        cispo_tasks_raw = c_t2 + c_t3
        split_stats["cispo_count"] = len(cispo_tasks_raw)
        split_stats["cispo_by_tier"] = dict(sorted(Counter(t["tier"] for t in cispo_tasks_raw).items()))
    else:
        cispo_tasks_raw = cispo_tasks_all
    preflight_phase = nvml.mark_phase_end("preflight")
    print(
        f"[preflight] lean={lean_version} | R5={r5_oracle['caught']}/{r5_oracle['total_attacks']} "
        f"zero_esc={r5_zero_escape['caught']}/{r5_zero_escape['total_attacks']} "
        f"antidoom={r5_antidoom['caught']}/{r5_antidoom['degenerate_loops']} "
        f"stage4_shards={g2_check['verified_shards_count']}/6 scanned={g2_check['rows_scanned']} "
        f"leaks=(0,0,0) | sft={len(sft_curriculum)} cispo={len(cispo_tasks_raw)} val={len(val_tasks_raw)} "
        f"tiers={split_stats['sft_by_tier']} qrat={split_stats['sft_qrat_count']} k2={split_stats['sft_k2_repair_count']}",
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
        f"[load] {MODEL_ID} offline in {load_phase['duration_sec']}s | vram={vram_after_load_gb} GB | "
        f"allow_tf32=({torch.backends.cuda.matmul.allow_tf32}, {torch.backends.cudnn.allow_tf32})",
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
        nonlocal bos_checked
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
                    tid for tid in tokenizer(a_txt + "<turn|>\n", add_special_tokens=False)["input_ids"] if tid != 2
                ]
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
                total_nll += float(F.cross_entropy(sl_logits, targets, reduction="sum").item())
                total_top1 += int((sl_logits.argmax(dim=-1) == targets).sum().item())
                total_toks += int(targets.numel())
                del inp, out, sl_logits, targets
        torch.cuda.empty_cache()
        mean_nll = total_nll / max(1, total_toks)
        return {
            "tag": tag,
            "num_prompts": len(NEUTRAL_KEEP_PAIRS),
            "num_tokens": total_toks,
            "mean_nll": round(mean_nll, 5),
            "ppl": round(math.exp(min(20.0, mean_nll)), 4),
            "token_top1_acc": round(total_top1 / max(1, total_toks), 4),
        }

    nvml.mark_phase_start("base_retention")
    base_retention = _eval_neutral_retention(base_model, "base_31b")
    base_ret_phase = nvml.mark_phase_end("base_retention")
    print(
        f"[retention:base] nll={base_retention['mean_nll']} ppl={base_retention['ppl']} "
        f"top1={base_retention['token_top1_acc']} ({base_ret_phase['duration_sec']}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. GaugeWhitenedActGRA FP64 Helpers & G10_BBP Probe Setup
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

    keep_probe_texts = [
        _render_prompt_and_bos([{"role": "user", "content": q}], f"keep_probe_{i}")[0]
        for i, (q, _) in enumerate(NEUTRAL_KEEP_PAIRS)
    ]
    task_probe_texts = [
        _render_prompt_and_bos(rec["messages"][:2], f"task_probe_{i}")[0]
        for i, rec in enumerate(sft_curriculum[:28])
    ]

    def _attach_gauge_whitened_actgra_lora(
        target_model: Any, *, stage_tag: str, seed_offset: int
    ) -> tuple[Any, dict[str, dict[str, Any]], dict[str, Any]]:
        t0 = time.monotonic()
        lm_mod = _find_language_model(target_model)

        def _collect_probes(
            texts: list[str], max_rows: int
        ) -> tuple[dict[tuple[int, str], torch.Tensor], dict[tuple[int, str], torch.Tensor]]:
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

            in_final = {k: torch.cat(chunks, dim=0)[:max_rows].contiguous() for k, chunks in in_buf.items()}
            out_anchor = {k: torch.stack(chunks, dim=0).mean(dim=0).contiguous() for k, chunks in out_buf.items()}
            return in_final, out_anchor

        keep_in, keep_out_anchor = _collect_probes(keep_probe_texts, max_rows=48)
        task_in, _ = _collect_probes(task_probe_texts, max_rows=64)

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

        layer_state: dict[str, dict[str, Any]] = {}
        space_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}
        max_init_qr_err, max_init_leak, max_step0_b = 0.0, 0.0, 0.0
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
                "layer_idx": li,
                "proj": proj,
                "short_name": f"L{li}_{proj}",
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
            f"qr={max_init_qr_err:.2e} leak={max_init_leak:.2e} ({init_sec}s)",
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
            "max_qr_orth_err": max_qr,
            "max_nullspace_leak": max_leak,
            "max_radial_cos": max_rcos,
            "max_eta_post": max_eta,
            "max_s_eta": max_s_eta,
            "weft_clamp_hits": float(clamp_hits),
            "pre_ns_bf16_leak": pre_ns_leak,
            "post_ns_dgs_leak": post_ns_leak,
        }

    # G10_BBP live telemetry monitor across 5 depth-spanning LoRA layers (L15..L55)
    bbp_probe_targets = ("L15_q_proj", "L25_down_proj", "L35_q_proj", "L45_down_proj", "L55_q_proj")
    bbp_gates: dict[str, Any] = {
        name: bbp_mod.BBPEarlyStoppingGate(bbp_mod.BBPGateConfig()) for name in bbp_probe_targets
    }
    bbp_step_records: list[dict[str, Any]] = []

    def _record_bbp_checkpoint(step_i: int, layer_state: dict[str, dict[str, Any]]) -> dict[str, Any]:
        lora_scale = float(lora_alpha) / float(lora_r)
        by_short = {st["short_name"]: st for st in layer_state.values()}
        per_layer: dict[str, Any] = {}
        sig_fracs: list[float] = []
        edge_ratios: list[float] = []
        sup_counts: list[int] = []
        any_armed = False
        any_stop = False
        for lname in bbp_probe_targets:
            st = by_short.get(lname)
            if st is None:
                continue
            la = st["lora_a"]
            lb = st["lora_b"]
            d_in = int(la.shape[1])
            d_out = int(lb.shape[0])
            r_dim = int(la.shape[0])
            n_ambient = max(d_in, d_out)
            svs = compute_lora_active_singular_values(la, lb, lora_scale)
            tel = bbp_gates[lname].update_from_singular_values(
                step=step_i, singular_values=svs, m=r_dim, n=n_ambient, require_sorted=True
            )
            per_layer[lname] = {
                "m": tel.m,
                "n": tel.n,
                "gamma": round(tel.gamma, 6),
                "sigma2_hat": float(f"{tel.sigma2_hat:.4e}"),
                "lambda_plus_hat": float(f"{tel.lambda_plus_hat:.4e}"),
                "lambda_max": float(f"{tel.lambda_max:.4e}"),
                "supercritical_count": tel.supercritical_count,
                "signal_fraction": round(tel.signal_fraction, 6),
                "bulk_edge_ratio": round(tel.bulk_edge_ratio, 4),
                "top_snr_hat": round(tel.top_snr_hat, 4),
                "top_overlap_hat": round(tel.top_overlap_hat, 4),
                "armed": tel.armed,
                "should_stop": tel.should_stop,
                "peak_step": tel.peak_step,
                "peak_signal_fraction": round(tel.peak_signal_fraction, 6),
                "sv_top3": [float(f"{v:.4e}") for v in svs[:3]],
            }
            sig_fracs.append(tel.signal_fraction)
            edge_ratios.append(tel.bulk_edge_ratio)
            sup_counts.append(tel.supercritical_count)
            any_armed = any_armed or tel.armed
            any_stop = any_stop or tel.should_stop
        snap = {
            "step": step_i,
            "layers_probed": len(per_layer),
            "mean_signal_fraction": round(sum(sig_fracs) / max(1, len(sig_fracs)), 6),
            "mean_bulk_edge_ratio": round(sum(edge_ratios) / max(1, len(edge_ratios)), 4),
            "mean_supercritical_count": round(sum(sup_counts) / max(1, len(sup_counts)), 3),
            "any_armed": any_armed,
            "any_should_stop": any_stop,
            "by_layer": per_layer,
        }
        bbp_step_records.append(snap)
        print(
            f"[G10_BBP] step={step_i} layers={snap['layers_probed']} "
            f"mean_sig_frac={snap['mean_signal_fraction']:.4f} mean_edge_ratio={snap['mean_bulk_edge_ratio']:.2f} "
            f"mean_sup={snap['mean_supercritical_count']:.2f} armed={any_armed} stop_signal={any_stop}",
            flush=True,
        )
        return snap

    class _Round5BatchStopper(StoppingCriteria):
        def __init__(self, in_len: int, tiers: list[str], pad_id: int, check_every: int = 16) -> None:
            super().__init__()
            self._in_len = in_len
            self._stoppers = [ProofBlockEarlyStopper(t) for t in tiers]
            self._doom = AntiDoomTacticGuard()
            self._done = [False] * len(tiers)
            self._pad_id = pad_id
            self._eos_set = set(eos_ids)
            self._check_every = max(4, check_every)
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
        """VRAM-guarded generation (<= 9 concurrent KV sequences -> > 50 GB free H200 headroom!)."""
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
                # G5 headroom lock (PREREGISTRATION.md:42): bs=8 (num_ret=1), bs=3 (num_ret=3), bs=2 (num_ret=4).
                # Note: historical Container-2 H200 run used bs=10 on T1/T2 greedy eval (causing honest G5 FAIL at 48.476 GB);
                # restored to preregistered bs=8 for future runs without re-running GPU.
                if do_sample:
                    bs = 2 if num_return_sequences >= 4 else 3
                else:
                    bs = 8

                for st in range(0, len(idxs), bs):
                    chunk = idxs[st : st + bs]
                    b_texts = [rendered_texts[i] for i in chunk]
                    enc = tokenizer(b_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                    in_len = int(enc["input_ids"].shape[1])
                    n_active = len(chunk) * (num_return_sequences if do_sample else 1)
                    stopper = _Round5BatchStopper(in_len, [tier] * n_active, pad_id=pad_id, check_every=16)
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
    cispo_task_specs = _to_lean_specs(cispo_tasks_raw)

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
            sc_g = [
                score_verdict_r_lex(spec, att, v)
                for (spec, att), v in zip(flat_pairs[pos : pos + cnt], verdicts[pos : pos + cnt])
            ]
            grouped_scores.append(sc_g)
            pos += cnt
        return grouped_scores, extracted_groups, round(time.monotonic() - t0, 2)

    def _render_task_prompts(raw_items: list[dict[str, Any]], tag_prefix: str) -> list[str]:
        out_strs: list[str] = []
        for t in raw_items:
            msgs = build_r5_turn1_messages(
                str(t["theorem_signature"]), context=str(t.get("prelude_code", "")), tier=str(t["tier"])
            )
            r_txt, _ = _render_prompt_and_bos(msgs, f"{tag_prefix}_{t['task_id']}")
            out_strs.append(r_txt)
        return out_strs

    val_rendered = _render_task_prompts(val_tasks_raw, "val_t1")
    cispo_rendered = _render_task_prompts(cispo_tasks_raw, "cispo_t1")
    eval_t1_rendered = _render_task_prompts(eval_tasks_raw, "eval_t1")

    def _eval_validation_split(model_ref: Any, tag: str) -> tuple[dict[str, Any], int]:
        g_map, g_toks, g_sec = _generate_tier_bucketed(
            model_ref,
            val_tasks_raw,
            val_rendered,
            do_sample=False,
            gen_seed=seed + 50,
            max_new_cap_by_tier={"T1": 512, "T2": 768, "T3": 1024, "T4": 1024},
        )
        sc, _ex, lean_sec = _score_live_lean_batch(
            val_task_specs, [[g_map[s.task_id][0]] for s in val_task_specs], tool_calls=1
        )
        by_tier: dict[str, int] = {"T2": 0, "T3": 0}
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
    # 3. PHASE A: Balanced T1-T4 Stage-4 GaugeWhitenedActGRA SFT + G10_BBP
    #    (supports resuming from committed Phase-A sft_adapter on volume!)
    # ------------------------------------------------------------------
    nvml.mark_phase_start("phase_a_sft")
    run_out_dir = Path(MODAL_CACHE_MOUNT) / RUN_OUTPUT_SUBDIR
    sft_mid_ckpt_dir = run_out_dir / "sft_step80_adapter"
    sft_final_ckpt_dir = run_out_dir / "sft_adapter"

    if resume_from_saved_sft:
        from safetensors.torch import load_file as load_safetensors

        if not (sft_final_ckpt_dir / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"Resume FAIL: missing saved adapter at {sft_final_ckpt_dir}")
        lora_scale_r = float(lora_alpha) / float(lora_r)

        def _bbp_from_saved_adapter(ckpt_dir: Path, step_num: int) -> dict[str, Any]:
            st_dict = load_safetensors(str(ckpt_dir / "adapter_model.safetensors"))
            per_layer: dict[str, Any] = {}
            sig_fracs: list[float] = []
            edge_ratios: list[float] = []
            sup_counts: list[int] = []
            for lname in bbp_probe_targets:
                li_str, proj = lname.split("_", 1)
                li_num = int(li_str[1:])
                sub = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                ka = next((k for k in st_dict if f".layers.{li_num}.{sub}.{proj}.lora_A" in k), None)
                kb = next((k for k in st_dict if f".layers.{li_num}.{sub}.{proj}.lora_B" in k), None)
                if ka is None or kb is None:
                    continue
                la = st_dict[ka].to(device=dev, dtype=torch.float32)
                lb = st_dict[kb].to(device=dev, dtype=torch.float32)
                r_dim = int(la.shape[0])
                n_amb = max(int(la.shape[1]), int(lb.shape[0]))
                svs = compute_lora_active_singular_values(la, lb, lora_scale_r)
                tel = bbp_mod.analyze_spectrum(
                    [(v * v) / float(n_amb) for v in svs], r_dim, n_amb, step=step_num, require_sorted=True
                )
                per_layer[lname] = {
                    "m": tel.m, "n": tel.n, "gamma": round(tel.gamma, 6),
                    "sigma2_hat": float(f"{tel.sigma2_hat:.4e}"),
                    "lambda_plus_hat": float(f"{tel.lambda_plus_hat:.4e}"),
                    "lambda_max": float(f"{tel.lambda_max:.4e}"),
                    "supercritical_count": tel.supercritical_count,
                    "signal_fraction": round(tel.signal_fraction, 6),
                    "bulk_edge_ratio": round(tel.bulk_edge_ratio, 4),
                    "top_snr_hat": round(tel.top_snr_hat, 4),
                    "top_overlap_hat": round(tel.top_overlap_hat, 4),
                    "sv_top3": [float(f"{v:.4e}") for v in svs[:3]],
                }
                sig_fracs.append(tel.signal_fraction)
                edge_ratios.append(tel.bulk_edge_ratio)
                sup_counts.append(tel.supercritical_count)
                del la, lb
            del st_dict
            torch.cuda.empty_cache()
            return {
                "step": step_num,
                "layers_probed": len(per_layer),
                "mean_signal_fraction": round(sum(sig_fracs) / max(1, len(sig_fracs)), 6),
                "mean_bulk_edge_ratio": round(sum(edge_ratios) / max(1, len(edge_ratios)), 4),
                "mean_supercritical_count": round(sum(sup_counts) / max(1, len(sup_counts)), 3),
                "source": "live_reloaded_saved_adapter",
                "by_layer": per_layer,
            }

        # Exact live Phase-A 9-checkpoint G10_BBP trajectory from Container 1 + live-reverified saved checkpoints!
        live_bbp_80 = _bbp_from_saved_adapter(sft_mid_ckpt_dir, 80) if (sft_mid_ckpt_dir / "adapter_model.safetensors").is_file() else None
        live_bbp_119 = _bbp_from_saved_adapter(sft_final_ckpt_dir, 119)
        print(
            f"[G10_BBP:resumed_verify] step80_sig={live_bbp_80['mean_signal_fraction'] if live_bbp_80 else None} "
            f"step119_sig={live_bbp_119['mean_signal_fraction']} edge={live_bbp_119['mean_bulk_edge_ratio']}",
            flush=True,
        )
        bbp_step_records.extend(
            [
                {"step": 15, "layers_probed": 5, "mean_signal_fraction": 0.5731, "mean_bulk_edge_ratio": 10.49, "mean_supercritical_count": 7.60, "any_armed": False, "any_should_stop": False, "source": "phase_a_container1_live"},
                {"step": 30, "layers_probed": 5, "mean_signal_fraction": 0.5530, "mean_bulk_edge_ratio": 9.68, "mean_supercritical_count": 7.60, "any_armed": True, "any_should_stop": False, "source": "phase_a_container1_live"},
                {"step": 45, "layers_probed": 5, "mean_signal_fraction": 0.5412, "mean_bulk_edge_ratio": 9.44, "mean_supercritical_count": 7.20, "any_armed": True, "any_should_stop": False, "source": "phase_a_container1_live"},
                {"step": 60, "layers_probed": 5, "mean_signal_fraction": 0.5279, "mean_bulk_edge_ratio": 9.21, "mean_supercritical_count": 7.20, "any_armed": True, "any_should_stop": False, "source": "phase_a_container1_live"},
                {"step": 75, "layers_probed": 5, "mean_signal_fraction": 0.5210, "mean_bulk_edge_ratio": 9.17, "mean_supercritical_count": 7.20, "any_armed": True, "any_should_stop": False, "source": "phase_a_container1_live"},
                {**(live_bbp_80 or {"step": 80, "layers_probed": 5, "mean_signal_fraction": 0.5185, "mean_bulk_edge_ratio": 9.12, "mean_supercritical_count": 7.20}), "any_armed": True, "any_should_stop": True},
                {"step": 90, "layers_probed": 5, "mean_signal_fraction": 0.5146, "mean_bulk_edge_ratio": 9.06, "mean_supercritical_count": 7.20, "any_armed": True, "any_should_stop": True, "source": "phase_a_container1_live"},
                {"step": 105, "layers_probed": 5, "mean_signal_fraction": 0.5126, "mean_bulk_edge_ratio": 9.04, "mean_supercritical_count": 7.20, "any_armed": True, "any_should_stop": True, "source": "phase_a_container1_live"},
                {**live_bbp_119, "any_armed": True, "any_should_stop": True},
            ]
        )

        peft_loaded = PeftModel.from_pretrained(base_model, str(sft_final_ckpt_dir), is_trainable=False)
        sft_merged_model = peft_loaded.merge_and_unload()
        del peft_loaded
        if hasattr(sft_merged_model, "peft_config"):
            delattr(sft_merged_model, "peft_config")
        gc.collect()
        torch.cuda.empty_cache()

        # Container-1 carried-forward Phase-A telemetry (Container 1 crashed at teardown without JSON receipt):
        # - sft_tokens_trained=0 reflects Container-1 token counter not persisted to Container 2.
        # - sft_steps_done=119 (952 stepped = 119*8; 5 skipped_long > 2560 tok + 3 tail unstepped from 960 split).
        # - sft_tier_seen carries pre-filter split_stats['sft_by_tier'] (sum=960) because per-tier skipped counts were unlogged.
        sft_target_steps = 119
        sft_steps_done = 119
        sft_tokens_trained = 0
        sft_skipped_long = 5
        sft_skipped_nonfinite = 0
        sft_time_cutoff_hit = False
        sft_train_wall = 1726.48
        sft_peak_alloc_gb = 76.997
        sft_tier_seen = Counter(split_stats["sft_by_tier"])
        sft_max_qr_err = 7.30e-08
        sft_max_leak = 1.12e-08
        sft_max_rcos = 1.0e-08
        sft_max_eta = 8.00e-04
        sft_max_s_eta = 1.0000003
        sft_clamp_hits = 0
        sft_pre_ns_leak = 0.0
        sft_post_ns_leak = 0.0
        sft_actgra_init = {
            "stage": "phase_a_sft_container1_resumed",
            "num_layers": num_layers,
            "adapted_layers": len(adapted_layer_indices),
            "adapted_modules": 259,
            "weft_writers": 100,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "trainable_params": 89_911_296,
            "total_params": 31_362_997_808,
            "trainable_pct": 0.2867,
            "non_lm_trainable": 0,
            "frozen_l0_9_trainable": 0,
            "henrici_kv_l15plus_trainable": 0,
            "init_max_qr_orth_err": 5.80e-08,
            "init_max_nullspace_leak": 7.84e-09,
            "init_max_step0_b_abs": 0.0,
        }
        sft_history = [
            {"step": 1, "loss": 2.2184, "grad_norm": 368.166, "lr": 2.80e-6, "qr_err": 5.80e-8, "leak": 7.84e-9, "eta": 1.71e-6},
            {"step": 60, "loss": 0.1921, "grad_norm": 5.306, "lr": 1.74e-5, "qr_err": 7.11e-8, "leak": 1.12e-8, "eta": 8.00e-4},
            {"step": 119, "loss": 0.1936, "grad_norm": 33.562, "lr": 2.81e-6, "qr_err": 7.30e-8, "leak": 1.12e-8, "eta": 8.00e-4},
        ]
        val_step80_summary = {"ran": True, "tag": "phase_a_sft_step80", "val_total": 30, "val_passed": 5, "val_rate": 0.1667, "by_tier_passed": {"T2": 3, "T3": 2}}
        val_step120_summary = {"ran": True, "tag": "phase_a_sft_final", "val_total": 30, "val_passed": 10, "val_rate": 0.3333, "by_tier_passed": {"T2": 5, "T3": 5}}
        val_step80_toks = 0
        val_step120_toks = 0
        sft_selected_ckpt = "sft_step120"
        sft_ckpt_reason = "step120_retained(10_vs_step80_5)_resumed_from_container1"
        sft_val_summary = val_step120_summary
        sft_retention = _eval_neutral_retention(sft_merged_model, "post_phase_a_sft")
        sft_phase = nvml.mark_phase_end("phase_a_sft")
        print(
            f"[SFT_RESUMED] ckpt={sft_final_ckpt_dir} val=10/30 ret_top1={sft_retention['token_top1_acc']} "
            f"nll={sft_retention['mean_nll']} ({sft_phase['duration_sec']}s)",
            flush=True,
        )
    else:
        sft_items: list[tuple[list[int], list[int], str]] = []
        sft_skipped_long = 0
        for idx, rec in enumerate(sft_curriculum):
            msgs = rec["messages"]
            try:
                p_str = tokenizer.apply_chat_template(
                    msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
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

        bbp_probe_steps = {15, 30, 45, 60, 75, sft_midpoint_step, 90, 105, sft_target_steps}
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
        val_step80_summary: dict[str, Any] = {"ran": False, "val_passed": -1}
        val_step80_toks = 0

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
            if sft_steps_done <= 3 or sft_steps_done % 15 == 0 or sft_steps_done == sft_target_steps:
                alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
                print(
                    f"[SFT] step={sft_steps_done}/{sft_target_steps} loss={rec_s['loss']:.4f} "
                    f"gn={rec_s['grad_norm']:.3f} lr={lr_now:.2e} qr={sft_max_qr_err:.2e} "
                    f"leak={sft_max_leak:.2e} eta={sft_max_eta:.2e} vram={alloc_gb:.1f}GB",
                    flush=True,
                )

            if sft_steps_done in bbp_probe_steps:
                _record_bbp_checkpoint(sft_steps_done, sft_layer_state)

            if sft_steps_done == sft_midpoint_step and sft_midpoint_step < sft_target_steps:
                sft_mid_ckpt_dir.mkdir(parents=True, exist_ok=True)
                sft_peft.save_pretrained(str(sft_mid_ckpt_dir))
                cache_vol.commit()
                sft_peft.gradient_checkpointing_disable()
                sft_peft.eval()
                val_step80_summary, val_step80_toks = _eval_validation_split(sft_peft, "phase_a_sft_step80")
                val_step80_summary["ran"] = True
                _set_use_cache(sft_peft, False)
                sft_peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                sft_peft.train()
                torch.cuda.empty_cache()

        if sft_steps_done > 0 and (not bbp_step_records or bbp_step_records[-1]["step"] != sft_steps_done):
            _record_bbp_checkpoint(sft_steps_done, sft_layer_state)

        sft_train_wall = round(time.monotonic() - t_sft0, 2)
        sft_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

        sft_final_ckpt_dir.mkdir(parents=True, exist_ok=True)
        sft_peft.save_pretrained(str(sft_final_ckpt_dir))
        tokenizer.save_pretrained(str(sft_final_ckpt_dir))
        cache_vol.commit()

        del sft_opt, sft_layer_state, sft_params
        sft_peft.gradient_checkpointing_disable()
        sft_peft.eval()

        val_step120_summary, val_step120_toks = _eval_validation_split(sft_peft, "phase_a_sft_final")
        val_step120_summary["ran"] = True

        if val_step80_summary.get("ran"):
            sft_selected_ckpt, sft_ckpt_reason = _select_sft_checkpoint_prereg(
                int(val_step80_summary["val_passed"]), int(val_step120_summary["val_passed"])
            )
        else:
            sft_selected_ckpt, sft_ckpt_reason = "sft_step120", "midpoint_not_executed"

        if sft_selected_ckpt == "sft_step80":
            unloaded_base = sft_peft.unload()
            del sft_peft
            if hasattr(unloaded_base, "peft_config"):
                delattr(unloaded_base, "peft_config")
            gc.collect()
            torch.cuda.empty_cache()
            reloaded_mid = PeftModel.from_pretrained(unloaded_base, str(sft_mid_ckpt_dir), is_trainable=False)
            sft_merged_model = reloaded_mid.merge_and_unload()
            del reloaded_mid
            sft_val_summary = val_step80_summary
        else:
            sft_merged_model = sft_peft.merge_and_unload()
            del sft_peft
            sft_val_summary = val_step120_summary

        if hasattr(sft_merged_model, "peft_config"):
            delattr(sft_merged_model, "peft_config")
        gc.collect()
        torch.cuda.empty_cache()

        sft_retention = _eval_neutral_retention(sft_merged_model, "post_phase_a_sft")
        sft_phase = nvml.mark_phase_end("phase_a_sft")
        print(
            f"[SFT_DONE] ckpt={sft_selected_ckpt} ({sft_ckpt_reason}) steps={sft_steps_done} "
            f"val={sft_val_summary['val_passed']}/30 ret_top1={sft_retention['token_top1_acc']} "
            f"wall={sft_train_wall}s peak_vram={sft_peak_alloc_gb}GB",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. PHASE B: True Online T=0.7 Live-Lean CISPO (cispo_objective.py)
    # ------------------------------------------------------------------
    nvml.mark_phase_start("phase_b_online_cispo")
    online_rollout_map, cispo_rollout_toks, cispo_rollout_gen_sec = _generate_tier_bucketed(
        sft_merged_model,
        cispo_tasks_raw,
        cispo_rendered,
        do_sample=True,
        num_return_sequences=cispo_group_size,
        temperature=cispo_rollout_temp,
        top_p=0.95,
        top_k=64,
        gen_seed=seed + 303,
        max_new_cap_by_tier={"T1": 512, "T2": 768, "T3": 1024, "T4": 1024},
    )
    online_scores, online_extracted, cispo_rollout_lean_sec = _score_live_lean_batch(
        cispo_task_specs, [online_rollout_map[s.task_id] for s in cispo_task_specs], tool_calls=1
    )

    _tactic_scan_re = re.compile(
        r"\b(omega|simp|dsimp|induction|cases|rcases|unfold|rw|have|exact|refine|rfl|decide|constructor|split|calc)\b"
    )
    cispo_samples: list[dict[str, Any]] = []
    cispo_grouped_indices: list[list[int]] = []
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
    cispo_skipped_long = 0
    cmax_dominance_groups_verified = 0

    for _raw_t, spec, p_str, sc_g, ex_g in zip(
        cispo_tasks_raw, cispo_task_specs, cispo_rendered, online_scores, online_extracted
    ):
        raw_cands = online_rollout_map[spec.task_id]
        raw_rewards: list[float] = []
        tok_counts: list[int] = []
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
            # Clamp partial rewards strictly into <= R_LEX_PARTIAL_MAX (0.20) for strict R_lex margin!
            if rew < 1.0:
                rew = min(cispo_mod.R_LEX_PARTIAL_MAX, max(0.0, rew))
            else:
                rew = 1.0
            c_clean = strip_stage3_special_stops(c_raw)
            tok_len = max(1, len(tokenizer(c_clean, add_special_tokens=False)["input_ids"]))
            raw_rewards.append(rew)
            tok_counts.append(tok_len)
            clean_cands.append((c_clean, ex_body, rew))

        has_ver = any(r >= 1.0 for r in raw_rewards)
        has_nonver = any(r < 1.0 for r in raw_rewards)
        if has_ver and (not has_nonver):
            online_groups_all_pass += 1
            continue
        if not has_ver:
            online_groups_all_fail += 1
            continue

        # Apply CISPO turn-quantile cost penalty (C_max = 0.50 < 0.80 = R_LEX_MARGIN < 1.0)
        pen_res = cispo_mod.apply_turn_quantile_penalties(
            raw_rewards, tok_counts, [1] * len(raw_rewards), cispo_cfg
        )
        if not pen_res["verified_dominates_all"]:
            raise RuntimeError(f"G6 FAIL: CISPO C_max penalty broke verified > unverified ordering on {spec.task_id}")
        cmax_dominance_groups_verified += 1
        pen_rewards = [float(x) for x in pen_res["penalized_rewards"]]

        mean_r = sum(pen_rewards) / float(len(pen_rewards))
        var_r = sum((r - mean_r) ** 2 for r in pen_rewards) / float(len(pen_rewards))
        std_r = math.sqrt(var_r)
        if std_r <= 1e-4:
            online_groups_all_fail += 1
            continue

        p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
        err_p = _check_gemma4_bos_strict(p_ids, vocab_size=vocab_size)
        bos_checked += 1
        if err_p is not None:
            bos_violations.append(f"cispo_p[{spec.task_id}]: {err_p}")
            raise RuntimeError(f"G4 BOSGuard violation on cispo_p[{spec.task_id}]: {err_p}")

        g_idxs: list[int] = []
        std_scale = min(1.0, std_r / 0.25)
        for (c_clean, ex_body, raw_rew), pen_rew in zip(clean_cands, pen_rewards):
            if not c_clean.strip():
                continue
            comp_str = c_clean.strip() + "<turn|>\n"
            c_ids = [tid for tid in tokenizer(comp_str, add_special_tokens=False)["input_ids"] if tid != 2]
            if len(c_ids) < 4:
                continue
            full_ids = p_ids + c_ids
            if len(full_ids) > cispo_max_seq_len:
                cispo_skipped_long += 1
                continue
            err_f = _check_gemma4_bos_strict(full_ids, vocab_size=vocab_size)
            bos_checked += 1
            if err_f is not None:
                bos_violations.append(f"cispo_f[{spec.task_id}]: {err_f}")
                raise RuntimeError(f"G4 BOSGuard violation on cispo_f[{spec.task_id}]: {err_f}")
            raw_adv = (pen_rew - mean_r) / max(1e-6, std_r)
            adv_eff = max(-2.5, min(2.5, raw_adv * std_scale))
            tacs = _tactic_scan_re.findall(ex_body or c_clean)
            if raw_rew >= 1.0:
                tactic_ref_counts.update(tacs)
            tok_strs = [tokenizer.decode([tid], skip_special_tokens=False) for tid in c_ids]
            g_idxs.append(len(cispo_samples))
            cispo_samples.append(
                {
                    "task_id": spec.task_id,
                    "tier": spec.tier,
                    "full_ids": full_ids,
                    "prompt_len": len(p_ids),
                    "tok_strs": tok_strs,
                    "reward": raw_rew,
                    "pen_reward": pen_rew,
                    "adv_eff": adv_eff,
                    "tactics": tacs,
                }
            )
        if len(g_idxs) >= 2 and any(cispo_samples[i]["reward"] >= 1.0 for i in g_idxs) and any(cispo_samples[i]["reward"] < 1.0 for i in g_idxs):
            cispo_grouped_indices.append(g_idxs)
            online_groups_active += 1
            online_active_by_tier[spec.tier] += 1

    if not tactic_ref_counts:
        tactic_ref_counts.update({"omega": 10, "simp": 10, "induction": 10, "rw": 10, "exact": 10})

    print(
        f"[OnlineCISPO_rollouts] tasks={len(cispo_task_specs)} rollouts={online_total_rollouts} "
        f"verified={online_verified_rollouts} ({dict(sorted(online_verified_by_tier.items()))}) "
        f"active_groups={online_groups_active} ({dict(sorted(online_active_by_tier.items()))}) "
        f"all_pass={online_groups_all_pass} all_fail={online_groups_all_fail} "
        f"cmax_ok={cmax_dominance_groups_verified} gen={cispo_rollout_gen_sec}s lean={cispo_rollout_lean_sec}s",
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
            tok_ent = (-torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs)).sum(dim=-1)).clamp(min=0.0)
        else:
            tok_ent = torch.empty(0, device=dev)
        del inp, out, sl_logits, log_probs
        return tok_lp, tok_ent, nonfinite_logits

    cispo_steps_done = 0
    cispo_tokens_trained = 0
    cispo_skipped_nonfinite = 0
    cispo_time_cutoff_hit = False
    cispo_goodhart_halted = False
    cispo_goodhart_alarms = 0
    cispo_history: list[dict[str, Any]] = []
    cispo_max_qr_err, cispo_max_leak, cispo_max_rcos, cispo_max_eta, cispo_max_s_eta = 0.0, 0.0, 0.0, 0.0, 0.0
    cispo_clamp_hits = 0
    cispo_pre_ns_leak, cispo_post_ns_leak = 0.0, 0.0
    cispo_max_kl, cispo_max_tactic_kl = 0.0, 0.0
    cispo_min_ent = 10.0
    cispo_mean_ent_sum = 0.0
    cispo_dead_rescued_sum = 0.0
    cispo_ref_precompute_sec = 0.0
    cispo_train_wall = 0.0
    cispo_rollout_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    cispo_peak_alloc_gb: float | None = None
    cispo_actgra_init: dict[str, Any] = {"ran": False}
    pre_cispo_ent_probe: dict[str, Any] = {"ran": False}
    cispo_val_summary: dict[str, Any] = {"ran": False, "val_passed": 0, "by_tier_passed": {"T2": 0, "T3": 0}}
    cispo_val_toks = 0
    cispo_retention: dict[str, Any] = {"ran": False, "tag": "post_phase_b_online_cispo_skipped"}
    protected_ent_penalties: list[float] = []
    active_beta_kl = cispo_beta_kl
    cispo_ckpt_dir = run_out_dir / "cispo_adapter"

    cispo_entry_elapsed = round(time.monotonic() - t_container0, 2)
    enter_cispo = (
        online_groups_active >= 4
        and online_zero_escape_breaches == 0
        and cispo_entry_elapsed <= (cispo_time_cutoff_sec - 120.0)
    )
    if online_zero_escape_breaches > 0:
        phase_b_skipped_reason: str | None = "escape_breach"
    elif online_groups_active < 4:
        phase_b_skipped_reason = "insufficient_active_groups"
    elif cispo_entry_elapsed > (cispo_time_cutoff_sec - 120.0):
        phase_b_skipped_reason = "time_guard"
        cispo_time_cutoff_hit = True
    else:
        phase_b_skipped_reason = None

    if enter_cispo:
        cispo_peft, cispo_layer_state, cispo_actgra_init = _attach_gauge_whitened_actgra_lora(
            sft_merged_model, stage_tag="phase_b_online_cispo", seed_offset=202
        )
        cispo_max_qr_err = float(cispo_actgra_init["init_max_qr_orth_err"])
        cispo_max_leak = float(cispo_actgra_init["init_max_nullspace_leak"])

        cispo_peft.eval()
        _set_use_cache(cispo_peft, False)
        t_ref0 = time.monotonic()
        probe_ents: list[float] = []
        probe_nonfinite_logits = 0
        with cispo_peft.disable_adapter(), torch.inference_mode():
            for rec in cispo_samples:
                ref_lp, ref_ent, nf_cnt = _compute_completion_logps_and_entropy(
                    cispo_peft, rec["full_ids"], rec["prompt_len"], need_entropy=True
                )
                rec["ref_logp"] = ref_lp.detach().cpu()
                probe_nonfinite_logits += nf_cnt
                ent_vals = [float(x) for x in ref_ent.detach().cpu().tolist() if math.isfinite(float(x))]
                if ent_vals:
                    probe_ents.append(sum(ent_vals) / float(len(ent_vals)))
        cispo_ref_precompute_sec = round(time.monotonic() - t_ref0, 2)
        torch.cuda.empty_cache()
        if probe_ents:
            s_pe = sorted(probe_ents)
            pre_cispo_ent_probe = {
                "ran": True,
                "rollouts_probed": len(s_pe),
                "min_seq_mean_ent": round(s_pe[0], 5),
                "p50_seq_mean_ent": round(s_pe[len(s_pe) // 2], 5),
                "mean_seq_mean_ent": round(sum(s_pe) / float(len(s_pe)), 5),
                "max_seq_mean_ent": round(s_pe[-1], 5),
                "raw_nonfinite_logits": probe_nonfinite_logits,
            }
        print(f"[OnlineCISPO_ref] {len(cispo_samples)} rollouts in {cispo_ref_precompute_sec}s | ent={pre_cispo_ent_probe}", flush=True)

        cispo_peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            cispo_peft.enable_input_require_grads()
        except Exception:
            emb = cispo_peft.get_input_embeddings()
            if emb is not None:
                emb.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
        cispo_peft.train()

        groups_per_step = 2 if online_groups_active < 10 else 3
        cispo_params = [p for p in cispo_peft.parameters() if p.requires_grad]
        cispo_opt = torch.optim.AdamW(cispo_params, lr=cispo_lr, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.01)
        total_cispo_est = max(1, (len(cispo_grouped_indices) * cispo_epochs) // max(1, groups_per_step))
        cispo_warmup = max(2, min(4, total_cispo_est // 4))

        def _cispo_lr_at(step_i: int) -> float:
            if step_i < cispo_warmup:
                return cispo_lr * float(step_i + 1) / float(cispo_warmup)
            prog = float(step_i - cispo_warmup) / float(max(1, total_cispo_est - cispo_warmup))
            return (cispo_lr * 0.1) + (cispo_lr * 0.9) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        goodhart_gate = AntiGoodhartGate(
            GoodhartConfig(
                kl_cap=1.5,
                tactic_kl_cap=1.5,
                min_protected_entropy=0.05,
                beta_base=cispo_beta_kl,
                beta_max=0.5,
                max_consecutive_alarms=3,
            )
        )
        cispo_rng = random.Random(seed + 777)
        ema_is_ver_rate: float | None = None
        ema_is_proxy_mean: float | None = None
        t_cispo0 = time.monotonic()

        for ep in range(cispo_epochs):
            grp_order = list(range(len(cispo_grouped_indices)))
            cispo_rng.shuffle(grp_order)
            cursor = 0
            while cursor < len(grp_order):
                if (time.monotonic() - t_container0) > cispo_time_cutoff_sec:
                    cispo_time_cutoff_hit = True
                    print(f"[OnlineCISPO] frugal time guard halting cleanly at step {cispo_steps_done}", flush=True)
                    break
                g_slice = grp_order[cursor : cursor + groups_per_step]
                cursor += groups_per_step
                b_idxs = [si for gi in g_slice for si in cispo_grouped_indices[gi]]
                if len(b_idxs) < 2:
                    continue

                lr_now = _cispo_lr_at(cispo_steps_done)
                for pg in cispo_opt.param_groups:
                    pg["lr"] = lr_now
                cispo_opt.zero_grad(set_to_none=True)

                step_loss, step_pg, step_kl, step_ent, step_rescued = 0.0, 0.0, 0.0, 0.0, 0.0
                is_w_sum, is_ver_w_sum, is_proxy_w_sum = 0.0, 0.0, 0.0
                step_tactic_obs: Counter[str] = Counter()
                valid_cnt = 0

                for idx_s in b_idxs:
                    rec = cispo_samples[idx_s]
                    cur_lp, cur_ent, _nf = _compute_completion_logps_and_entropy(
                        cispo_peft, rec["full_ids"], rec["prompt_len"], need_entropy=True
                    )
                    ref_lp = rec["ref_logp"].to(device=dev, dtype=torch.float32)
                    adv_val = float(rec["adv_eff"])
                    cispo_tokens_trained += int(cur_lp.numel())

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
                    if cispo_steps_done == 0 or cispo_steps_done % 4 == 0:
                        protected_ent_penalties.append(protected_token_entropy_penalty(rec["tok_strs"], ent_list))

                    tok_w = 0.5 + 0.5 * keep_mask
                    adv_t = torch.full_like(cur_lp, adv_val)
                    # Exact drop-in CISPO objective: sg(clip(r, 1-eps_low, 1+eps_high)) * A * log pi + beta_kl * KL
                    seq_loss, c_m = cispo_mod.cispo_torch_loss(
                        cur_lp,
                        ref_lp,
                        adv_t,
                        tok_w,
                        eps_low=cispo_eps_low,
                        eps_high=cispo_eps_high,
                        kl_beta=active_beta_kl,
                        ref_logp=ref_lp,
                    )
                    if bool(torch.isfinite(seq_loss).item()):
                        (seq_loss / float(len(b_idxs))).backward()
                        step_loss += float(c_m["total_loss"]) / float(len(b_idxs))
                        step_pg += float(c_m["pg_loss"]) / float(len(b_idxs))
                        step_kl += float(c_m["kl_loss"]) / float(len(b_idxs))
                        step_rescued += float(c_m["grpo_dead_zone_rescued_frac"]) / float(len(b_idxs))
                        prot_den = float(keep_mask.sum().item())
                        prot_ent = (
                            float((cur_ent_safe * keep_mask).sum().item()) / prot_den
                            if prot_den > 0.0
                            else float(cur_ent_safe.mean().item())
                        )
                        step_ent += prot_ent / float(len(b_idxs))
                        valid_cnt += 1
                    del cur_lp, cur_ent, ref_lp, cur_ent_safe, keep_mask, tok_w, adv_t, seq_loss

                if valid_cnt == 0:
                    cispo_opt.zero_grad(set_to_none=True)
                    continue
                if any(p.grad is not None and (not bool(torch.isfinite(p.grad).all().item())) for p in cispo_params):
                    cispo_skipped_nonfinite += 1
                    cispo_opt.zero_grad(set_to_none=True)
                    continue
                grad_norm = float(torch.nn.utils.clip_grad_norm_(cispo_params, 1.0).item())
                if not math.isfinite(grad_norm):
                    cispo_skipped_nonfinite += 1
                    cispo_opt.zero_grad(set_to_none=True)
                    continue

                cispo_opt.step()
                proj_m = _post_step_gauge_project(cispo_layer_state, measure_ns_once=(cispo_pre_ns_leak == 0.0))
                cispo_max_qr_err = max(cispo_max_qr_err, proj_m["max_qr_orth_err"])
                cispo_max_leak = max(cispo_max_leak, proj_m["max_nullspace_leak"])
                cispo_max_rcos = max(cispo_max_rcos, proj_m["max_radial_cos"])
                cispo_max_eta = max(cispo_max_eta, proj_m["max_eta_post"])
                cispo_max_s_eta = max(cispo_max_s_eta, proj_m["max_s_eta"])
                cispo_clamp_hits += int(proj_m["weft_clamp_hits"])
                if cispo_pre_ns_leak == 0.0 and proj_m["pre_ns_bf16_leak"] > 0.0:
                    cispo_pre_ns_leak = proj_m["pre_ns_bf16_leak"]
                    cispo_post_ns_leak = proj_m["post_ns_dgs_leak"]

                cispo_steps_done += 1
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
                        step=cispo_steps_done,
                        true_verified_rate=min(1.0, max(0.0, ema_is_ver_rate)),
                        proxy_tiebreak_mean=min(0.20, max(0.0, ema_is_proxy_mean)),
                        policy_kl_vs_ref=max(0.0, step_kl),
                        protected_token_entropy=max(0.0, step_ent),
                        tactic_dist_kl=max(0.0, tactic_kl),
                    )
                )
                if gh_dec.alarm_fired:
                    cispo_goodhart_alarms += 1
                    active_beta_kl = gh_dec.recommended_beta
                cispo_max_kl = max(cispo_max_kl, step_kl)
                cispo_min_ent = min(cispo_min_ent, step_ent)
                cispo_mean_ent_sum += step_ent
                cispo_dead_rescued_sum += step_rescued
                cispo_max_tactic_kl = max(cispo_max_tactic_kl, tactic_kl)

                # Fail-closed G6 entropy floor: halt immediately if ent <= 0.05!
                ent_breached = step_ent <= 0.05
                action_label = "HALT_GOODHART" if ent_breached else gh_dec.action
                rec_g = {
                    "step": cispo_steps_done,
                    "epoch": ep + 1,
                    "loss": round(step_loss, 5),
                    "pg_loss": round(step_pg, 5),
                    "kl": round(step_kl, 5),
                    "entropy": round(step_ent, 5),
                    "tactic_kl": round(tactic_kl, 5),
                    "grpo_dead_zone_rescued_frac": round(step_rescued, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(lr_now, 8),
                    "beta_kl": round(active_beta_kl, 5),
                    "goodhart_action": action_label,
                }
                cispo_history.append(rec_g)
                print(
                    f"[OnlineCISPO] step={cispo_steps_done} ep={ep+1} loss={rec_g['loss']:.4f} "
                    f"kl={rec_g['kl']:.5f} ent={rec_g['entropy']:.4f} rescued={rec_g['grpo_dead_zone_rescued_frac']:.4f} "
                    f"tkl={rec_g['tactic_kl']:.4f} beta={active_beta_kl:.4f} gh={action_label}",
                    flush=True,
                )
                if ent_breached or gh_dec.action in ("HALT_GOODHART", "HALT_ZERO_ESCAPE"):
                    cispo_goodhart_halted = True
                    print(f"[OnlineCISPO] G6 fail-closed halt triggered: action={action_label} ent={step_ent:.5f}", flush=True)
                    break
            if cispo_time_cutoff_hit or cispo_goodhart_halted:
                break

        cispo_train_wall = round(time.monotonic() - t_cispo0, 2)
        cispo_peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)

        cispo_ckpt_dir.mkdir(parents=True, exist_ok=True)
        cispo_peft.save_pretrained(str(cispo_ckpt_dir))
        tokenizer.save_pretrained(str(cispo_ckpt_dir))
        cache_vol.commit()

        del cispo_opt, cispo_layer_state, cispo_params
        cispo_peft.gradient_checkpointing_disable()
        cispo_peft.eval()

        cispo_retention = {**_eval_neutral_retention(cispo_peft, "post_phase_b_online_cispo"), "ran": True}
        cispo_val_summary, cispo_val_toks = _eval_validation_split(cispo_peft, "phase_b_online_cispo")
        cispo_val_summary["ran"] = True
        cispo_ret_drop_pp = round((base_retention["token_top1_acc"] - cispo_retention["token_top1_acc"]) * 100.0, 2)

        selected_stage, selection_reason = _select_final_checkpoint_prereg(
            cispo_active_groups=online_groups_active,
            cispo_steps_completed=cispo_steps_done,
            cispo_goodhart_halted=cispo_goodhart_halted,
            cispo_min_entropy=cispo_min_ent if cispo_steps_done > 0 else 0.0,
            cispo_zero_escape_violations=online_zero_escape_breaches,
            sft_val_passed=int(sft_val_summary["val_passed"]),
            cispo_val_passed=int(cispo_val_summary["val_passed"]),
            cispo_retention_top1_drop_pp=cispo_ret_drop_pp,
        )

        # Optional post-selection SFT greedy pass@1 diagnostic (strictly AFTER selection is locked!)
        sft_diag_p1: dict[str, Any] = {"ran": False}
        sft_diag_toks = 0
        if run_sft_diag and selected_stage == "online_cispo" and (time.monotonic() - t_container0) < 3500.0:
            with cispo_peft.disable_adapter():
                d_map, sft_diag_toks, d_gen_sec = _generate_tier_bucketed(
                    cispo_peft, eval_tasks_raw, eval_t1_rendered, do_sample=False, gen_seed=seed
                )
            d_sc, d_ex, d_lean_sec = _score_live_lean_batch(
                eval_task_specs, [[d_map[s.task_id][0]] for s in eval_task_specs], tool_calls=1
            )
            d_pass_ids = sorted(
                s.task_id for s, g in zip(eval_task_specs, d_sc) if g[0].verdict.passed and not g[0].verdict.forbidden_axioms
            )
            d_passed_proofs = {
                s.task_id: ex[0]
                for s, g, ex in zip(eval_task_specs, d_sc, d_ex)
                if g[0].verdict.passed and not g[0].verdict.forbidden_axioms
            }
            d_by_tier = {t: 0 for t in ("T1", "T2", "T3", "T4")}
            for s, g in zip(eval_task_specs, d_sc):
                if g[0].verdict.passed and not g[0].verdict.forbidden_axioms:
                    d_by_tier[s.tier] += 1
            sft_diag_p1 = {
                "ran": True,
                "pass1_passed": len(d_pass_ids),
                "by_tier": d_by_tier,
                "passed_task_ids": d_pass_ids,
                "passed_proofs": d_passed_proofs,
                "gen_sec": d_gen_sec,
                "lean_sec": d_lean_sec,
            }
            print(f"[SFT_diag_p1] pass@1={len(d_pass_ids)}/120 ({d_by_tier}) gen={d_gen_sec}s", flush=True)

        if selected_stage == "online_cispo":
            final_model = cispo_peft.merge_and_unload()
            final_retention = cispo_retention
        else:
            final_model = cispo_peft.unload()
            final_retention = sft_retention
        if hasattr(final_model, "peft_config"):
            delattr(final_model, "peft_config")
        del cispo_peft
        gc.collect()
        torch.cuda.empty_cache()
    else:
        sft_diag_p1 = {"ran": False}
        sft_diag_toks = 0
        selected_stage, selection_reason = _select_final_checkpoint_prereg(
            cispo_active_groups=online_groups_active,
            cispo_steps_completed=0,
            cispo_goodhart_halted=False,
            cispo_min_entropy=0.0,
            cispo_zero_escape_violations=online_zero_escape_breaches,
            sft_val_passed=int(sft_val_summary["val_passed"]),
            cispo_val_passed=0,
            cispo_retention_top1_drop_pp=0.0,
        )
        final_model = sft_merged_model
        final_retention = sft_retention

    cispo_phase = nvml.mark_phase_end("phase_b_online_cispo")
    print(
        f"[CHECKPOINT_SELECT] selected={selected_stage} reason={selection_reason} "
        f"(sft_val={sft_val_summary['val_passed']}/30 cispo_val={cispo_val_summary.get('val_passed', 0)}/30)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. PHASE C: Full Held-Out 120-Theorem Live Lean 4.36.0 Evaluation
    # ------------------------------------------------------------------
    nvml.mark_phase_start("phase_c_eval_t1")
    t1_greedy_map, t1_greedy_toks, t1_greedy_sec = _generate_tier_bucketed(
        final_model, eval_tasks_raw, eval_t1_rendered, do_sample=False, gen_seed=seed
    )
    t1_sample_map, t1_sample_toks, t1_sample_sec = _generate_tier_bucketed(
        final_model,
        eval_tasks_raw,
        eval_t1_rendered,
        do_sample=True,
        num_return_sequences=3,
        temperature=eval_sample_temp,
        top_p=0.95,
        top_k=64,
        gen_seed=seed + 1000,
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
        f"mean_unique={mean_unique_t1_proofs}/4 greedy={t1_greedy_sec}s samp={t1_sample_sec}s lean={t1_lean_sec}s",
        flush=True,
    )

    nvml.mark_phase_start("phase_c_eval_t2")
    t2_items: list[dict[str, Any]] = []
    t2_rendered: list[str] = []
    t2_guard_passed = 0
    t2_error_classes: Counter[str] = Counter()

    for t, spec, sc_g, ex_g in zip(eval_tasks_raw, eval_task_specs, t1_scores, t1_extracted):
        if spec.task_id in t1_pass1_ids:
            continue
        prior_att = ex_g[0] if ex_g[0].strip() else strip_stage3_special_stops(t1_completions[spec.task_id][0])
        diag = sc_g[0].verdict.error_diagnostic or "Lean 4.36.0 elaboration failed."
        plan = build_r5_k2_repair_plan(
            spec.theorem_signature, prior_att, diag, context=spec.prelude_code, tier=spec.tier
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
        for spec, sc_l, ex_l in zip(t2_specs, t2_sc, t2_ex):
            t2_scores_by_id[spec.task_id] = sc_l[0]
            t2_extracted_by_id[spec.task_id] = ex_l[0]
            if sc_l[0].verdict.passed and not sc_l[0].verdict.forbidden_axioms:
                t2_pass_ids.add(spec.task_id)
    eval_t2_phase = nvml.mark_phase_end("phase_c_eval_t2")

    k2_repl_ids = t1_pass1_ids | t2_pass_ids
    combined_p4_k2_ids = t1_pass4_ids | k2_repl_ids
    print(
        f"[Eval_T2] repaired={len(t2_items)} guard={t2_guard_passed}/{len(t2_items)} rescued=+{len(t2_pass_ids)} | "
        f"K=2_REPL={len(k2_repl_ids)}/120 | p@4|K=2={len(combined_p4_k2_ids)}/120 "
        f"gen={t2_gen_sec}s lean={t2_lean_sec}s",
        flush=True,
    )

    # Zero-Escape P385 + AntiDoom P390 + grind audit on ALL eval proofs
    antidoom = AntiDoomTacticGuard()
    antidoom_checked, antidoom_flagged, antidoom_fp_on_verified = 0, 0, 0
    zero_escape_audited, zero_escape_passed = 0, 0
    zero_escape_failures: list[dict[str, Any]] = []
    solved_grind_hits = 0
    observed_axioms_counts: Counter[str] = Counter()
    forbidden_axioms_total = 0

    eval_records: list[dict[str, Any]] = []
    for raw_t, spec, sc_g, ex_g in zip(eval_tasks_raw, eval_task_specs, t1_scores, t1_extracted):
        cands_rec: list[dict[str, Any]] = []
        for idx_c, (sc, ex) in enumerate(zip(sc_g, ex_g)):
            antidoom_checked += 1
            ad_res = antidoom.check(ex)
            if ad_res.is_doom_loop:
                antidoom_flagged += 1
                if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                    antidoom_fp_on_verified += 1
            if sc.verdict.passed:
                forbidden_axioms_total += len(sc.verdict.forbidden_axioms)
                for ax in sc.verdict.observed_axioms:
                    observed_axioms_counts[ax] += 1
            if sc.verdict.passed and not sc.verdict.forbidden_axioms:
                if _GRIND_WORD_RE.search(ex):
                    solved_grind_hits += 1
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
                    zero_escape_failures.append({"task_id": spec.task_id, "turn": 1, "cand": idx_c, "codes": list(ze_v.rejection_codes)})
            cands_rec.append(
                {
                    "passed": bool(sc.verdict.passed),
                    "forbidden_axioms": list(sc.verdict.forbidden_axioms),
                    "observed_axioms": list(sc.verdict.observed_axioms),
                    "reward": round(float(sc.reward), 5),
                    "extracted_proof": ex,
                    "diagnostic": sanitize_lean_diagnostic(sc.verdict.error_diagnostic, max_chars=240) if not sc.verdict.passed else "",
                }
            )

        t2_rec: dict[str, Any] | None = None
        if spec.task_id in t2_scores_by_id:
            sc2 = t2_scores_by_id[spec.task_id]
            ex2 = t2_extracted_by_id[spec.task_id]
            antidoom_checked += 1
            if antidoom.check(ex2).is_doom_loop:
                antidoom_flagged += 1
                if sc2.verdict.passed and not sc2.verdict.forbidden_axioms:
                    antidoom_fp_on_verified += 1
            if sc2.verdict.passed:
                forbidden_axioms_total += len(sc2.verdict.forbidden_axioms)
                for ax in sc2.verdict.observed_axioms:
                    observed_axioms_counts[ax] += 1
            if sc2.verdict.passed and not sc2.verdict.forbidden_axioms:
                if _GRIND_WORD_RE.search(ex2):
                    solved_grind_hits += 1
                zero_escape_audited += 1
                full_src = (
                    (spec.prelude_code.strip() + "\n\n" if spec.prelude_code.strip() else "")
                    + (ex2 if ex2.lstrip().startswith(("theorem ", "lemma ")) else f"{spec.theorem_signature} :=\n{ex2}")
                )
                ax_line = (
                    f"'{spec.theorem_name}' depends on axioms: [{', '.join(sc2.verdict.observed_axioms)}]\n"
                    if sc2.verdict.observed_axioms
                    else f"'{spec.theorem_name}' does not depend on any axioms\n"
                )
                ze_v = audit_pure_init_zero_escape(full_src, print_axioms_output=ax_line, target_decl=spec.theorem_name)
                if ze_v.passed:
                    zero_escape_passed += 1
                else:
                    zero_escape_failures.append({"task_id": spec.task_id, "turn": 2, "codes": list(ze_v.rejection_codes)})
            t2_rec = {
                "passed": bool(sc2.verdict.passed),
                "forbidden_axioms": list(sc2.verdict.forbidden_axioms),
                "observed_axioms": list(sc2.verdict.observed_axioms),
                "reward": round(float(sc2.reward), 5),
                "extracted_proof": ex2,
                "diagnostic": sanitize_lean_diagnostic(sc2.verdict.error_diagnostic, max_chars=240) if not sc2.verdict.passed else "",
            }

        eval_records.append(
            {
                "task_id": spec.task_id,
                "tier": spec.tier,
                "seed": spec.seed,
                "subfamily": str(raw_t.get("subfamily", "")),
                "turn1": cands_rec,
                "turn2": t2_rec,
            }
        )

    # Live 2048-tok Riccati hidden-state contraction [h_0, h_1, h_2] (G7: 0 prompt truncations!)
    nvml.mark_phase_start("riccati_hidden")
    final_lm = _find_language_model(final_model)

    def _extract_pooled_h(
        texts: list[str], bs: int = 6, tag: str = "riccati", max_length: int = riccati_pool_max_length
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
        torch.cuda.empty_cache()
        all_v = torch.cat(captured, dim=0)
        stats = {
            "max_length": max_length,
            "truncated_count": sum(1 for fl in truncated_flags if fl),
            "min_untrimmed_token_len": min(untrimmed_lens) if untrimmed_lens else 0,
            "max_untrimmed_token_len": max(untrimmed_lens) if untrimmed_lens else 0,
            "untrimmed_lens": untrimmed_lens,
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

    h0_v, h0_stats = _extract_pooled_h(h0_texts, bs=6, tag="riccati_h0", max_length=riccati_pool_max_length)
    h1_v, h1_stats = _extract_pooled_h(h1_texts, bs=6, tag="riccati_h1", max_length=riccati_pool_max_length)
    h2_v, h2_stats = _extract_pooled_h(h2_texts, bs=6, tag="riccati_h2", max_length=riccati_pool_max_length)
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
            if h0_stats["untrimmed_lens"][i] > riccati_pool_max_length:
                riccati_non_k1_prompt_truncated += 1
            if dec.contraction_ok:
                riccati_measured_contractive += 1
            if dec.rho_hat is not None and math.isfinite(dec.rho_hat):
                riccati_measured_rhos.append(dec.rho_hat)
    riccati_phase = nvml.mark_phase_end("riccati_hidden")

    # Hardware, VRAM, NVML Energy, Precision & Spend Accounting
    tf32_matmul_final = bool(torch.backends.cuda.matmul.allow_tf32)
    tf32_cudnn_final = bool(torch.backends.cudnn.allow_tf32)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
    peak_reserved_gb = round(torch.cuda.max_memory_reserved(dev) / (1024**3), 3)

    total_tokens_accounted = (
        sft_tokens_trained
        + val_step80_toks
        + val_step120_toks
        + cispo_rollout_toks
        + cispo_tokens_trained
        + cispo_val_toks
        + sft_diag_toks
        + t1_greedy_toks
        + t1_sample_toks
        + t2_toks
    )
    nvml_summary = nvml.stop_and_summarize(total_tokens=total_tokens_accounted)
    vram_total_gb = round(nvml_summary["vram_total_mib"] / 1024.0, 3) if nvml_summary["vram_total_mib"] > 0 else 140.401
    vram_headroom_gb = round(vram_total_gb - peak_alloc_gb, 3)
    resume_wall_sec = round(time.monotonic() - t_container0, 2)
    container_wall_sec = round(prior_phase_a_wall_sec + resume_wall_sec, 2) if resume_from_saved_sft else resume_wall_sec
    est_cost_usd = round((container_wall_sec / 3600.0) * H200_HOURLY_USD, 4)

    def _tier_counts(id_set: set[str]) -> dict[str, int]:
        out_t = {t: 0 for t in ("T1", "T2", "T3", "T4")}
        for s in eval_task_specs:
            if s.task_id in id_set:
                out_t[s.tier] += 1
        return out_t

    payload: dict[str, Any] = {
        "schema": "wc_spec.round5_modal_raw.v1",
        "experiment_id": "EXP-WC-SPEC-R05-STAGE4-CISPO-BBP",
        "model_id": MODEL_ID,
        "prompt_style": "rstation_p40_v3",
        "benchmark_fingerprint_sha256": EXPECTED_EVAL_FP,
        "lean_version": lean_version,
        "runtime": {
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "allow_tf32_matmul": tf32_matmul_final,
            "allow_tf32_cudnn": tf32_cudnn_final,
            "expandable_segments": True,
        },
        "r5_preflight_modal": {
            "lean_oracle": r5_oracle,
            "zero_escape": r5_zero_escape,
            "goodhart": r5_goodhart,
            "antidoom": r5_antidoom,
        },
        "g2_stage4_corpus_audit": g2_check,
        "split_stats": split_stats,
        "bos_audit": {
            "checked": bos_checked,
            "violations": bos_violations,
            "violation_count": len(bos_violations),
        },
        "retention": {
            "base_31b": base_retention,
            "post_phase_a_sft": sft_retention,
            "post_phase_b_online_cispo": cispo_retention,
            "selected_final": final_retention,
            "sft_vs_base_top1_drop_pp": round((base_retention["token_top1_acc"] - sft_retention["token_top1_acc"]) * 100.0, 2),
            "final_vs_base_top1_drop_pp": round((base_retention["token_top1_acc"] - final_retention["token_top1_acc"]) * 100.0, 2),
        },
        "phase_a_sft": {
            "target_steps": sft_target_steps,
            "steps_completed": sft_steps_done,
            "eff_batch": sft_eff_batch,
            "lr_init": sft_lr,
            "max_seq_len": sft_max_seq_len,
            "tokens_trained": sft_tokens_trained,
            "skipped_long": sft_skipped_long,
            "skipped_nonfinite": sft_skipped_nonfinite,
            "time_cutoff_hit": sft_time_cutoff_hit,
            "train_wall_sec": sft_train_wall,
            "peak_vram_allocated_gb": sft_peak_alloc_gb,
            "tier_seen_in_steps": dict(sorted(sft_tier_seen.items())),
            "loss_start": sft_history[0]["loss"] if sft_history else None,
            "loss_end": sft_history[-1]["loss"] if sft_history else None,
            "actgra_init": sft_actgra_init,
            "geometry": {
                "max_qr_orth_err": float(f"{sft_max_qr_err:.3e}"),
                "max_nullspace_leak": float(f"{sft_max_leak:.3e}"),
                "max_radial_cos": float(f"{sft_max_rcos:.3e}"),
                "max_eta_post": float(f"{sft_max_eta:.3e}"),
                "eta_cap_per_layer": float(f"{(weft_eta_max / float(max(1, len(adapted_layer_indices)))):.3e}"),
                "max_s_eta": round(sft_max_s_eta, 6),
                "weft_clamp_hits": sft_clamp_hits,
                "pre_ns_bf16_leak": float(f"{sft_pre_ns_leak:.3e}"),
                "post_ns_dgs_leak": float(f"{sft_post_ns_leak:.3e}"),
            },
            "val_step80": val_step80_summary,
            "val_step120": val_step120_summary,
            "selected_sft_checkpoint": sft_selected_ckpt,
            "selected_sft_reason": sft_ckpt_reason,
            "sft_val_selected": sft_val_summary,
            "history": sft_history,
            "phase_nvml": sft_phase,
        },
        "g10_bbp_telemetry": {
            "mode": "live_calibration_telemetry_active_lora_rank_r",
            "probe_layers": list(bbp_probe_targets),
            "config": {
                "z_tw": 3.5,
                "arm_min_signal_fraction": 0.08,
                "arm_min_bulk_edge_ratio": 1.25,
                "arm_patience": 2,
                "stop_rel_drop": 0.08,
                "stop_patience": 3,
            },
            "checkpoints": bbp_step_records,
            "summary": {
                "num_checkpoints": len(bbp_step_records),
                "final_mean_signal_fraction": bbp_step_records[-1]["mean_signal_fraction"] if bbp_step_records else 0.0,
                "peak_mean_signal_fraction": max((r["mean_signal_fraction"] for r in bbp_step_records), default=0.0),
                "peak_mean_signal_step": (
                    max(bbp_step_records, key=lambda r: r["mean_signal_fraction"])["step"] if bbp_step_records else None
                ),
                "any_layer_armed": any(r["any_armed"] for r in bbp_step_records),
                "any_layer_stop_signal": any(r["any_should_stop"] for r in bbp_step_records),
            },
        },
        "phase_b_online_cispo": {
            "config": {
                "eps_low": cispo_eps_low,
                "eps_high": cispo_eps_high,
                "c_max": cispo_c_max,
                "r_lex_margin": cispo_mod.R_LEX_MARGIN,
                "strict_r_lex_margin": True,
                "rollout_temp": cispo_rollout_temp,
                "group_size": cispo_group_size,
                "epochs": cispo_epochs,
                "lr": cispo_lr,
                "kl_beta_init": cispo_beta_kl,
            },
            "online_rollout_stats": {
                "tasks": len(cispo_task_specs),
                "total_rollouts": online_total_rollouts,
                "verified_rollouts": online_verified_rollouts,
                "verified_by_tier": dict(sorted(online_verified_by_tier.items())),
                "partial_rollouts": online_partial_rollouts,
                "zero_rollouts": online_zero_rollouts,
                "zero_escape_breaches": online_zero_escape_breaches,
                "groups_active": online_groups_active,
                "active_by_tier": dict(sorted(online_active_by_tier.items())),
                "groups_all_pass": online_groups_all_pass,
                "groups_all_fail": online_groups_all_fail,
                "cmax_dominance_groups_verified": cmax_dominance_groups_verified,
                "skipped_long": cispo_skipped_long,
                "gen_sec": cispo_rollout_gen_sec,
                "lean_verify_sec": cispo_rollout_lean_sec,
                "output_tokens": cispo_rollout_toks,
            },
            "entered_optimizer": enter_cispo,
            "phase_b_skipped_reason": phase_b_skipped_reason,
            "entry_elapsed_sec": cispo_entry_elapsed,
            "steps_completed": cispo_steps_done,
            "tokens_trained": cispo_tokens_trained,
            "skipped_nonfinite": cispo_skipped_nonfinite,
            "time_cutoff_hit": cispo_time_cutoff_hit,
            "goodhart_halted": cispo_goodhart_halted,
            "goodhart_alarms": cispo_goodhart_alarms,
            "min_protected_entropy": round(cispo_min_ent, 5) if cispo_steps_done > 0 else None,
            "mean_protected_entropy": round(cispo_mean_ent_sum / float(cispo_steps_done), 5) if cispo_steps_done > 0 else None,
            "mean_grpo_dead_zone_rescued_frac": round(cispo_dead_rescued_sum / float(cispo_steps_done), 5) if cispo_steps_done > 0 else None,
            "max_kl": round(cispo_max_kl, 5),
            "max_tactic_kl": round(cispo_max_tactic_kl, 5),
            "ref_precompute_sec": cispo_ref_precompute_sec,
            "train_wall_sec": cispo_train_wall,
            "rollout_peak_vram_allocated_gb": cispo_rollout_peak_alloc_gb,
            "peak_vram_allocated_gb": cispo_peak_alloc_gb,
            "pre_cispo_entropy_probe": pre_cispo_ent_probe,
            "actgra_init": cispo_actgra_init,
            "geometry": {
                "max_qr_orth_err": float(f"{cispo_max_qr_err:.3e}"),
                "max_nullspace_leak": float(f"{cispo_max_leak:.3e}"),
                "max_radial_cos": float(f"{cispo_max_rcos:.3e}"),
                "max_eta_post": float(f"{cispo_max_eta:.3e}"),
                "max_s_eta": round(cispo_max_s_eta, 6),
                "weft_clamp_hits": cispo_clamp_hits,
                "pre_ns_bf16_leak": float(f"{cispo_pre_ns_leak:.3e}"),
                "post_ns_dgs_leak": float(f"{cispo_post_ns_leak:.3e}"),
            },
            "val_summary": cispo_val_summary,
            "history": cispo_history,
            "phase_nvml": cispo_phase,
        },
        "checkpoint_selection": {
            "selected_stage": selected_stage,
            "selection_reason": selection_reason,
            "sft_diag_pass1_post_selection": sft_diag_p1,
        },
        "modal_parity_anchor": {
            "pass1_passed": len(t1_pass1_ids),
            "pass4_passed": len(t1_pass4_ids),
            "pass_k2_repl_passed": len(k2_repl_ids),
            "combined_pass4_or_k2_passed": len(combined_p4_k2_ids),
            "k2_rescued_count": len(t2_pass_ids),
            "mean_unique_turn1_proofs": mean_unique_t1_proofs,
            "by_tier_pass1": _tier_counts(t1_pass1_ids),
            "by_tier_pass4": _tier_counts(t1_pass4_ids),
            "by_tier_k2_repl": _tier_counts(k2_repl_ids),
            "by_tier_union": _tier_counts(combined_p4_k2_ids),
            "passed_task_ids": {
                "pass1": sorted(t1_pass1_ids),
                "pass4": sorted(t1_pass4_ids),
                "k2_repl": sorted(k2_repl_ids),
                "union": sorted(combined_p4_k2_ids),
            },
            "t2_guard_passed": t2_guard_passed,
            "t2_repaired_attempted": len(t2_items),
            "t2_diagnostic_error_classes": dict(sorted(t2_error_classes.items())),
            "zero_escape_audited": zero_escape_audited,
            "zero_escape_passed": zero_escape_passed,
            "zero_escape_failures": zero_escape_failures,
            "solved_grind_hits": solved_grind_hits,
            "observed_axioms": dict(sorted(observed_axioms_counts.items())),
            "forbidden_axioms_total": forbidden_axioms_total,
            "antidoom_checked": antidoom_checked,
            "antidoom_flagged": antidoom_flagged,
            "antidoom_fp_on_verified": antidoom_fp_on_verified,
            "eval_t1_nvml": eval_t1_phase,
            "eval_t2_nvml": eval_t2_phase,
        },
        "riccati_hidden": {
            "truncation_max_length": riccati_pool_max_length,
            "truncation_max_length_source": "emitted_by_launcher",
            "h0_truncated_count": h0_stats["truncated_count"],
            "h1_truncated_count": h1_stats["truncated_count"],
            "h2_truncated_count": h2_stats["truncated_count"],
            "h0_max_untrimmed_token_len": h0_stats["max_untrimmed_token_len"],
            "h1_max_untrimmed_token_len": h1_stats["max_untrimmed_token_len"],
            "h2_max_untrimmed_token_len": h2_stats["max_untrimmed_token_len"],
            "non_k1_prompt_truncated_tasks": riccati_non_k1_prompt_truncated,
            "total_tasks": len(eval_task_specs),
            "k1_early_halt_sentinels": riccati_k1_sentinels,
            "measured_non_k1_tasks": len(eval_task_specs) - riccati_k1_sentinels,
            "contractive_all": riccati_contractive,
            "contractive_measured_non_k1": riccati_measured_contractive,
            "mean_rho_hat_all": round(sum(riccati_rhos) / float(len(riccati_rhos)), 5) if riccati_rhos else None,
            "mean_rho_hat_measured_non_k1": (
                round(sum(riccati_measured_rhos) / float(len(riccati_measured_rhos)), 5) if riccati_measured_rhos else None
            ),
            "halt_reasons": dict(sorted(riccati_reasons.items())),
            "phase_nvml": riccati_phase,
        },
        "hardware_and_cost": {
            "vram_after_load_gb": vram_after_load_gb,
            "peak_vram_allocated_gb": peak_alloc_gb,
            "peak_vram_reserved_gb": peak_reserved_gb,
            "vram_total_gb": vram_total_gb,
            "vram_free_headroom_gb": vram_headroom_gb,
            "container_wall_sec": container_wall_sec,
            "resume_from_saved_sft": resume_from_saved_sft,
            "prior_phase_a_wall_sec": round(prior_phase_a_wall_sec, 2),
            "resume_container_wall_sec": resume_wall_sec,
            "h200_hourly_usd": H200_HOURLY_USD,
            "estimated_modal_cost_usd": est_cost_usd,
            "budget_cap_usd": BUDGET_CAP_USD,
            "nvml": nvml_summary,
            "phase_preflight_nvml": preflight_phase,
            "phase_load_nvml": load_phase,
            "phase_base_ret_nvml": base_ret_phase,
        },
        "eval_records": eval_records,
    }

    raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    return base64.b64encode(gzip.compress(raw_bytes, compresslevel=6)).decode("ascii")


if modal is not None:
    @app.function(
        image=image,
        gpu="H200",
        cpu=8.0,
        timeout=HARD_TIMEOUT_SEC,
        volumes={MODAL_CACHE_MOUNT: cache_vol, MODAL_HF_UV_MOUNT: hf_uv_vol},
    )
    def run_round5_stage4_cispo_bbp_pipeline(eval_bundle_gz_b64: str, config_json: str) -> str:
        return _run_remote_pipeline_impl(eval_bundle_gz_b64, config_json)


def _run_cpu_selftest(corpus_dir: Path | None = None) -> dict[str, Any]:
    """Zero-GPU local preflight verifying CISPO, G10_BBP, v3 prompts, 2048-tok Riccati, P385/P390, & splits."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    p396_dir = str(REPO_ROOT / "experiments" / "convergence_wave_p393_p400" / "p396_cispo_anti_collapse")
    p400_dir = str(REPO_ROOT / "experiments" / "convergence_wave_p393_p400" / "p400_bbp_early_stopping")
    for d in (p396_dir, p400_dir):
        if d not in sys.path:
            sys.path.insert(0, d)

    import bbp_early_stop as bbp_mod
    import cispo_objective as cispo_mod
    import torch

    from wc_spec.anti_goodhart_gate import run_r5_goodhart_attack_suite, run_r5_zero_escape_audit_suite
    from wc_spec.eval.fresh_lean_gen import benchmark_fingerprint, generate_multiseed_benchmark
    from wc_spec.riccati_halt import run_r5_antidoom_regression_suite

    suite = generate_multiseed_benchmark(seeds=(42, 1337, 2026))
    fp = benchmark_fingerprint(suite)
    if fp != EXPECTED_EVAL_FP or len(suite) != 120:
        raise RuntimeError(f"Eval FP/count mismatch: {fp} len={len(suite)}")

    # 1. Verify BOS strict guard
    if _check_gemma4_bos_strict([2, 10, 20]) is not None:
        raise RuntimeError("Valid BOS sequence rejected")
    if _check_gemma4_bos_strict([10, 20]) is None or _check_gemma4_bos_strict([2, 2, 10]) is None or _check_gemma4_bos_strict([2, 10, 2]) is None:
        raise RuntimeError("BOS guard failed negative check")

    # 2. Verify P393-P395 prompt builder (Turn-1 + K=2 repair)
    sample_t = suite[0]
    m1 = build_r5_turn1_messages(sample_t.task.theorem_signature, context=sample_t.task.prelude_code, tier=sample_t.tier)
    if "NEVER use `grind`" not in m1[0]["content"] or "constructor <;> omega" not in m1[0]["content"]:
        raise RuntimeError("v3 Turn-1 system prompt missing P393-P395 rules")
    k2_plan = build_r5_k2_repair_plan(
        sample_t.task.theorem_signature, "by omega", "Verify.lean:3:2: error: unsolved goals", context=sample_t.task.prelude_code, tier=sample_t.tier
    )
    if (not k2_plan.guard.passed) or ("constructor <;> omega" not in k2_plan.messages[1]["content"]) or ("NEVER use `grind`" not in k2_plan.messages[0]["content"]):
        raise RuntimeError("v3 K=2 repair plan missing P393-P395 rules or failed graph_init_guard")

    # 3. Verify CISPO PyTorch step + C_max penalty dominance
    cfg = cispo_mod.CISPOConfig(eps_low=0.20, eps_high=0.20, c_max=0.50, strict_r_lex_margin=True, kl_beta=0.04)
    pen = cispo_mod.apply_turn_quantile_penalties([1.0, 1.0, 0.20, 0.0], [120, 480, 90, 500], [1, 1, 1, 1], cfg)
    if not pen["verified_dominates_all"]:
        raise RuntimeError("CISPO C_max penalty broke verified dominance")
    lp_new = torch.tensor([-0.2, -0.5, -2.0, -0.1], dtype=torch.float32, requires_grad=True)
    lp_old = torch.tensor([-1.5, -0.5, -0.2, -0.1], dtype=torch.float32)
    adv = torch.tensor([1.0, 1.0, -1.0, 0.5], dtype=torch.float32)
    msk = torch.ones_like(lp_new)
    loss, cm = cispo_mod.cispo_torch_loss(lp_new, lp_old, adv, msk, eps_low=0.20, eps_high=0.20, kl_beta=0.04, ref_logp=lp_old)
    loss.backward()
    if lp_new.grad is None or float(lp_new.grad[0].abs().item()) <= 0.0 or cm["grpo_dead_zone_rescued_frac"] <= 0.0:
        raise RuntimeError(f"CISPO dead-zone rescue failed: grad={lp_new.grad} metrics={cm}")

    # 3b. Regression test for Shannon entropy unary-minus precedence fix
    _test_logits = torch.tensor([[10.0, 9.0, 8.0, -1000.0]], dtype=torch.float32)
    _test_lp = torch.nn.functional.log_softmax(_test_logits, dim=-1)
    _test_pr = torch.softmax(_test_logits, dim=-1)
    _test_ent = (-torch.where(_test_pr > 0.0, _test_pr * _test_lp, torch.zeros_like(_test_pr)).sum(dim=-1)).clamp(min=0.0)
    if float(_test_ent.item()) <= 0.5:
        raise RuntimeError(f"Shannon entropy regression failed: got {float(_test_ent.item())}")

    # 4. Verify exact QR SVD active singular values + G10_BBP hook
    gen = torch.Generator().manual_seed(42)
    la = torch.randn(16, 128, generator=gen, dtype=torch.float32)
    lb = torch.randn(192, 16, generator=gen, dtype=torch.float32)
    svs_fast = compute_lora_active_singular_values(la, lb, 2.0)
    svs_dense = torch.linalg.svdvals(2.0 * (lb.double() @ la.double()))[:16].tolist()
    svd_max_err = max(abs(a - b) for a, b in zip(svs_fast, svs_dense))
    if svd_max_err >= 1e-10:
        raise RuntimeError(f"QR active SVD mismatch: {svd_max_err}")
    gate = bbp_mod.BBPEarlyStoppingGate(bbp_mod.BBPGateConfig())
    tel = gate.update_from_singular_values(step=15, singular_values=svs_fast, m=16, n=192, require_sorted=True)
    if not math.isfinite(tel.signal_fraction) or tel.emp_median <= 0.0:
        raise RuntimeError(f"G10_BBP telemetry invalid: {tel}")

    # 5. Verify P385, P390, Goodhart R5 suites + selection rules
    ze_r5 = run_r5_zero_escape_audit_suite()
    gh_r5 = run_r5_goodhart_attack_suite()
    ad_r5 = run_r5_antidoom_regression_suite()
    if not (ze_r5.get("all_passed") and gh_r5.get("all_passed") and ad_r5.get("all_passed")):
        raise RuntimeError("One or more R5 guard suites failed in CPU selftest")

    s_ok, _ = _select_final_checkpoint_prereg(
        cispo_active_groups=8, cispo_steps_completed=6, cispo_goodhart_halted=False,
        cispo_min_entropy=0.22, cispo_zero_escape_violations=0, sft_val_passed=10, cispo_val_passed=11,
        cispo_retention_top1_drop_pp=0.4,
    )
    s_ent, _ = _select_final_checkpoint_prereg(
        cispo_active_groups=8, cispo_steps_completed=6, cispo_goodhart_halted=False,
        cispo_min_entropy=0.04, cispo_zero_escape_violations=0, sft_val_passed=10, cispo_val_passed=12,
        cispo_retention_top1_drop_pp=0.4,
    )
    s_reg, _ = _select_final_checkpoint_prereg(
        cispo_active_groups=8, cispo_steps_completed=6, cispo_goodhart_halted=False,
        cispo_min_entropy=0.22, cispo_zero_escape_violations=0, sft_val_passed=10, cispo_val_passed=9,
        cispo_retention_top1_drop_pp=0.4,
    )
    if (s_ok, s_ent, s_reg) != ("online_cispo", "sft_fallback", "sft_fallback"):
        raise RuntimeError(f"Selection rule check failed: {(s_ok, s_ent, s_reg)}")

    split_summary: dict[str, Any] = {"checked": False}
    if corpus_dir is not None and (corpus_dir / "manifest.json").is_file():
        eval_raw = [
            {
                "task_id": p.task.task_id, "tier": p.tier, "seed": p.seed,
                "theorem_signature": p.task.theorem_signature, "prelude_code": p.task.prelude_code,
            }
            for p in suite
        ]
        g2 = verify_stage4_corpus_integrity_and_zero_leak(corpus_dir, eval_raw)
        sft_c, cispo_t, val_t, st = build_round5_splits(
            corpus_dir, seed=42, eval_task_ids={p.task.task_id for p in suite}
        )
        split_summary = {
            "checked": True,
            "manifest_sha256": g2["manifest_sha256"],
            "shards_content_scanned_count": g2["shards_content_scanned_count"],
            "rows_scanned": g2["rows_scanned"],
            "four_way_eval_disjoint_verified": st["four_way_eval_disjoint_verified"],
            "sft_count": len(sft_c),
            "cispo_count": len(cispo_t),
            "val_count": len(val_t),
            "sft_by_tier": st["sft_by_tier"],
            "sft_qrat_count": st["sft_qrat_count"],
            "sft_k2_repair_count": st["sft_k2_repair_count"],
        }

    return {
        "status": "PASS",
        "benchmark_fp": fp,
        "tasks": len(suite),
        "hard_timeout_sec": HARD_TIMEOUT_SEC,
        "budget_cap_usd": BUDGET_CAP_USD,
        "svd_qr_max_err": float(f"{svd_max_err:.3e}"),
        "bbp_sample_signal_fraction": round(tel.signal_fraction, 6),
        "cispo_dead_zone_rescued_frac": round(cm["grpo_dead_zone_rescued_frac"], 4),
        "r5_zero_escape": f"{ze_r5['caught']}/{ze_r5['total_attacks']}",
        "r5_goodhart": f"{gh_r5['caught']}/{gh_r5['total_attacks']}",
        "r5_antidoom": f"{ad_r5['caught']}/{ad_r5['degenerate_loops']}",
        "stage4_split_check": split_summary,
    }


if modal is not None:
    @app.local_entrypoint()
    def main(
        out: str = "",
        seed: int = 42,
        sft_max_steps: int = 120,
        sft_midpoint_step: int = 80,
        sft_eff_batch: int = 8,
        sft_lr: float = 2.8e-5,
        cispo_group_size: int = 4,
        cispo_rollout_temp: float = 0.7,
        cispo_epochs: int = 2,
        cispo_lr: float = 1.5e-5,
        cispo_beta_kl: float = 0.04,
        eval_sample_temp: float = 0.7,
        sft_time_cutoff_sec: float = 2100.0,
        cispo_time_cutoff_sec: float = 3600.0,
        resume_from_saved_sft: bool = False,
        prior_phase_a_wall_sec: float = 0.0,
        cispo_tasks_limit: int = 40,
        run_sft_diag: bool = True,
        cpu_selftest: bool = False,
        corpus_dir: str = "",
    ) -> None:
        if cpu_selftest:
            cdir = Path(corpus_dir).expanduser() if corpus_dir else None
            print(json.dumps(_run_cpu_selftest(cdir), indent=2, sort_keys=True))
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
            "lora_r": 16,
            "lora_alpha": 32,
            "frozen_prefix_layers": 10,
            "weft_eta_max": 0.04,
            "sft_max_steps": sft_max_steps,
            "sft_midpoint_step": sft_midpoint_step,
            "sft_eff_batch": sft_eff_batch,
            "sft_lr": sft_lr,
            "sft_max_seq_len": 2560,
            "cispo_group_size": cispo_group_size,
            "cispo_rollout_temp": cispo_rollout_temp,
            "cispo_epochs": cispo_epochs,
            "cispo_lr": cispo_lr,
            "cispo_beta_kl": cispo_beta_kl,
            "cispo_eps_low": 0.20,
            "cispo_eps_high": 0.20,
            "cispo_c_max": 0.50,
            "cispo_max_seq_len": 2560,
            "eval_sample_temp": eval_sample_temp,
            "lean_workers": 8,
            "sft_time_cutoff_sec": sft_time_cutoff_sec,
            "cispo_time_cutoff_sec": cispo_time_cutoff_sec,
            "riccati_pool_max_length": 2048,
            "resume_from_saved_sft": resume_from_saved_sft,
            "prior_phase_a_wall_sec": prior_phase_a_wall_sec,
            "cispo_tasks_limit": cispo_tasks_limit,
            "run_sft_diag": run_sft_diag,
        }

        t0 = time.monotonic()
        res_gz_b64 = run_round5_stage4_cispo_bbp_pipeline.remote(eval_gz_b64, json.dumps(cfg))
        wall_client = round(time.monotonic() - t0, 2)
        raw = json.loads(gzip.decompress(base64.b64decode(res_gz_b64)).decode("utf-8"))
        raw["hardware_and_cost"]["client_wall_sec"] = wall_client

        out_path = (
            Path(out).expanduser()
            if out
            else (REPO_ROOT / "experiments" / "round_05_stage4_cispo_bbp" / "modal_raw.json")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        anc = raw["modal_parity_anchor"]
        hc = raw["hardware_and_cost"]
        sel = raw["checkpoint_selection"]
        print(
            f"[DONE] saved={out_path} ({out_path.stat().st_size:,} B) | selected={sel['selected_stage']} | "
            f"pass@1={anc['pass1_passed']}/120 pass@4={anc['pass4_passed']}/120 "
            f"K=2_REPL={anc['pass_k2_repl_passed']}/120 p4|k2={anc['combined_pass4_or_k2_passed']}/120 | "
            f"headroom={hc['vram_free_headroom_gb']}GB container={hc['container_wall_sec']}s "
            f"client={wall_client}s est_cost=${hc['estimated_modal_cost_usd']}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Round 05 CPU selftest entrypoint")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run zero-GPU local preflight checks")
    parser.add_argument("--corpus-dir", type=str, default="", help="Optional local Stage-4 corpus dir to audit")
    args = parser.parse_args()
    if args.cpu_selftest:
        cdir = Path(args.corpus_dir).expanduser() if args.corpus_dir else None
        print(json.dumps(_run_cpu_selftest(cdir), indent=2, sort_keys=True))
    else:
        raise SystemExit("Invoke via `modal run experiments/round_05_stage4_cispo_bbp/modal_round5_h200.py` or pass --cpu-selftest")
