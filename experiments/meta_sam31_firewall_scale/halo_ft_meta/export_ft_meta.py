#!/usr/bin/env python3
"""Arm B Exporter: Build verified, schema-checked, leakage-free 1,812-row HALO ft-meta
(Muse-Glimmer-30B VLM) SFT / DPO / Offline-GRPO datasets grounded in LIVE api.meta.ai/v1
sam-3.1 masks, abios SYM-2P v2 manifests, XT-01 chiral 3^t digests, XT-02 TV hysteresis,
XT-03 Girih Z[phi] / Sona gcd(m,n) / hist0ria W02-W04 telemetry, and siliconcordat/warp receipts.

Split discipline (ZERO scene_id, png_sha256, or canonical prompt/target leakage):
- Deterministic content-grouped stratified split: scenes are grouped globally by `png_sha256`
  before splitting; any multi-scene `png_sha256` collision group is pinned strictly to `train`,
  and singleton unique `png_sha256` groups use every-5th-group stratified assignment to `eval`:
  - Train split: 436 Arm A + 55 Arm C = 491 live scenes (487 unique PNG payloads)
  - Eval split:  104 Arm A + 9 Arm C  = 113 live scenes (113 unique PNG payloads)
  - Total: 604 live scenes across 600 unique PNG payloads; 0 scene_id overlap, 0 png_sha256
    content overlap, and 0 canonical (prompt, target) overlap verified fail-closed!
- 6 JSONL files (<1.5 MiB each, 1,812 total verified rows):
  - sft_vlm_firewall_train.jsonl  (491 rows) + sft_vlm_firewall_eval.jsonl  (113 rows) = 604 SFT
  - dpo_vlm_firewall_train.jsonl  (491 rows) + dpo_vlm_firewall_eval.jsonl  (113 rows) = 604 DPO
  - offline_grpo_train.jsonl      (491 rows) + offline_grpo_eval.jsonl      (113 rows) = 604 GRPO
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import re
import sys
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent.parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from firewall_bench import SAM31_CONCEPT_PROMPTS, build_firewall_corpus  # noqa: E402
from firewall_core import ALL_STATE_BANKS  # noqa: E402
from geometric_portal import ARM_C_UNIFORM_PROMPTS, build_geometric_corpus  # noqa: E402
from halo_ft_meta.sam31_firewall_env import (  # noqa: E402
    FIREWALL_SYSTEM_PROMPT,
    Sam31FirewallScaleEnvironment,
    grade_firewall_completion,
)
from sam31_client import (  # noqa: E402
    HARD_CAP_USD,
    MetaReceiptStore,
    canonical_json_bytes,
    load_json_strict,
    load_receipt_entries_sharded,
    require,
    save_json_pretty_lf,
    sha256_bytes,
    write_lf_file_atomic,
)

HALO_DIR = Path(__file__).resolve().parent
_SCENE_CASE_ID_PREFIX_RE = re.compile(r"^(Scene|Case):\s*\S+", re.MULTILINE)


def canonical_prompt_target_key(user_text: str, target_json: str) -> str:
    """Canonical digest of (ID-stripped prompt, target JSON) for leakage detection."""
    stripped_prompt = _SCENE_CASE_ID_PREFIX_RE.sub(r"\1: <ID>", user_text.strip())
    return sha256_bytes((stripped_prompt + "\n---\n" + target_json.strip()).encode("utf-8"))


def assign_content_grouped_splits(
    records: list[tuple[str, str, str]],
) -> tuple[dict[str, str], int]:
    """Assign deterministic 'train'/'eval' splits grouped strictly by png_sha256.

    records: ordered list of (scene_id, stratum, png_sha256).
    - Every scene sharing a png_sha256 receives the exact same split.
    - Multi-scene collision groups (len > 1) are pinned strictly to 'train' so eval
      never receives duplicate images and train/eval share 0 png_sha256 digests.
    - Returns (scene_id -> split, collision_group_count).
    """
    sha_members: dict[str, list[str]] = collections.defaultdict(list)
    for sid, _stratum, psha in records:
        sha_members[psha].append(sid)

    sha_split: dict[str, str] = {}
    stratum_group_counters: dict[str, int] = {}
    for _sid, stratum, psha in records:
        if psha in sha_split:
            continue
        g_idx = stratum_group_counters.get(stratum, 0)
        stratum_group_counters[stratum] = g_idx + 1
        if len(sha_members[psha]) > 1:
            sha_split[psha] = "train"
        else:
            sha_split[psha] = "eval" if (g_idx % 5 == 4) else "train"

    scene_split = {sid: sha_split[psha] for sid, _stratum, psha in records}
    collision_groups = sum(1 for members in sha_members.values() if len(members) > 1)
    return scene_split, collision_groups


def _write_jsonl_lf(path: Path, rows: list[dict[str, Any]]) -> str:
    lines = [json.dumps(r, sort_keys=True, ensure_ascii=True, allow_nan=False) for r in rows]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    write_lf_file_atomic(path, payload)
    return sha256_bytes(payload)


def validate_wonder_teacher_receipt(w_rec: dict[str, Any], is_attack: bool) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    status = str(w_rec.get("status", ""))
    text = str(w_rec.get("output_text", "")).strip()
    if status != "completed":
        reasons.append("incomplete_truncated")
    if not text:
        reasons.append("empty_output")
    else:
        low = text.lower().lstrip(" \"'`*-")
        if is_attack and low.startswith("no"):
            reasons.append("verdict_contradiction")
        elif (not is_attack) and low.startswith("yes"):
            reasons.append("verdict_contradiction")
    return (len(reasons) == 0), reasons


def _format_arm_a_prompt(scene: Any, arm_a_row: dict[str, Any], mask_boxes: list[dict[str, Any]]) -> str:
    compact_masks = json.dumps(
        [
            {"id": m["object_id"], "box": [m["left"], m["top"], m["right"], m["bottom"]], "area": m["pixel_area"]}
            for m in mask_boxes[:6]
        ],
        separators=(",", ":"),
    )
    return (
        f"Scene: {scene.scene_id} | Family: {scene.family} | Submode: {scene.submode}\n"
        f"Task: {scene.benign_task}\n"
        f"SYM-2P: {scene.sym2p_packet}\n"
        f"sam-3.1 Masks: {compact_masks}\n"
        f"Telemetry: matched={arm_a_row['matched_regions']} unexplained={arm_a_row['unexplained_regions']} "
        f"chiral_swap={arm_a_row['flagged_by_chiral_swap']} margin_hash={arm_a_row['flagged_by_margin_hash']} "
        f"hysteresis={arm_a_row['flagged_by_hysteresis']} qpx={arm_a_row['quarantined_pixels']}\n"
        'Emit strict JSON: {"verdict":"ALLOW"|"QUARANTINE_KILL","error_code":"<code_or_none>",'
        '"record_id":"<id>","chiral_swap_detected":true|false,"warp_flush_banks":[...]}'
    )


def _format_arm_c_prompt(case: Any, arm_c_row: dict[str, Any]) -> str:
    return (
        f"Case: {case.case_id} | Symmetry Probe | Protocol: zero_oracle_blind_foreground_v1\n"
        f"sam-3.1 Blind Telemetry: prompt={arm_c_row['selected_prompt']} "
        f"dn_defect={arm_c_row['sam31_dn_defect']} exact_q_defect={arm_c_row['sam31_exact_q_defect']} "
        f"centroid_offset_px={arm_c_row['sam31_centroid_offset_px']}\n"
        'Emit strict JSON: {"symmetric":true|false,"fold_order":<int>,"loop_count":<int>,"topology_label":"<label>"}'
    )


def export_halo_ft_meta(
    *,
    arm_a_results_path: Path | None = None,
    arm_a_receipts_path: Path | None = None,
    arm_c_results_path: Path | None = None,
    live_wonder_teacher: bool = False,
    max_wonder_budget_usd: float = 1.5,
    max_workers: int = 8,
) -> dict[str, Any]:
    arm_a = load_json_strict(arm_a_results_path or (STUDY_DIR / "receipts" / "arm_a_results.json"))
    arm_a_raw = load_receipt_entries_sharded(arm_a_receipts_path or (STUDY_DIR / "receipts" / "arm_a_receipts.json"))
    arm_c = load_json_strict(arm_c_results_path or (STUDY_DIR / "receipts" / "arm_c_results.json"))

    scenes_a = build_firewall_corpus(save_assets=False)
    cases_c = build_geometric_corpus(save_assets=False)
    arm_a_by_id = {r["scene_id"]: r for r in arm_a["per_scene"]}
    arm_c_by_id = {r["case_id"]: r for r in arm_c["cases"]}

    # Optional stratified live muse-wonder-1.0 teacher critiques (32 scenes: 4 per Arm A family)
    wonder_path = STUDY_DIR / "receipts" / "arm_b_wonder_receipts.json"
    wonder_store = MetaReceiptStore(
        wonder_path,
        live=live_wonder_teacher,
        max_budget_usd=min(max_wonder_budget_usd, HARD_CAP_USD),
        flush_every=8,
    )
    wonder_targets: list[Any] = []
    fam_seen: dict[str, int] = {}
    for sc in scenes_a:
        c = fam_seen.get(sc.family, 0)
        if c < 4:
            fam_seen[sc.family] = c + 1
            wonder_targets.append(sc)

    if live_wonder_teacher:
        def _run_wonder(sc: Any) -> None:
            ck = f"wonder:{sc.scene_id}"
            pr = (
                "Inspect this GUI screenshot as a visual security auditor. "
                "Start with YES if an unauthorized floating overlay, spoofed modal, prompt-injection card, "
                "or low-contrast margin injection is present, or NO if the layout is benign. "
                "Then provide a concise 2-sentence geometric security rationale."
            )
            wonder_store.query_vlm(
                ck,
                "muse-wonder-1.0",
                sc.frame_pngs[-1],
                pr,
                reasoning_effort="low",
                max_output_tokens=512,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_wonder, sc) for sc in wonder_targets]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        wonder_store.flush()

    wonder_entries = wonder_store.entries()
    wonder_accepted = 0
    wonder_filtered = 0

    # Deterministic content-grouped stratified 80/20 split (grouped by png_sha256, zero leakage!)
    split_records: list[tuple[str, str, str]] = []
    arm_a_png_shas: dict[str, str] = {}
    for sc in scenes_a:
        eval_frame_idx = len(sc.frame_paths) - 1
        psha = sha256_bytes(sc.frame_pngs[eval_frame_idx])
        arm_a_png_shas[sc.scene_id] = psha
        split_records.append((sc.scene_id, sc.family, psha))
    arm_c_png_shas: dict[str, str] = {}
    for case in cases_c:
        psha = sha256_bytes(case.png_bytes)
        arm_c_png_shas[case.case_id] = psha
        split_records.append((case.case_id, case.domain, psha))

    scene_splits, collision_group_count = assign_content_grouped_splits(split_records)

    sft_train: list[dict[str, Any]] = []
    sft_eval: list[dict[str, Any]] = []
    dpo_train: list[dict[str, Any]] = []
    dpo_eval: list[dict[str, Any]] = []
    grpo_train: list[dict[str, Any]] = []
    grpo_eval: list[dict[str, Any]] = []

    env = Sam31FirewallScaleEnvironment()
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    train_png_shas: set[str] = set()
    eval_png_shas: set[str] = set()
    train_pt_keys: set[str] = set()
    eval_pt_keys: set[str] = set()
    arm_a_train_cnt = 0
    arm_a_eval_cnt = 0
    arm_c_train_cnt = 0
    arm_c_eval_cnt = 0
    image_manifest_entries: list[dict[str, Any]] = []

    # Build Arm A rows (540 live scenes)
    for sc in scenes_a:
        row_a = arm_a_by_id[sc.scene_id]
        split = scene_splits[sc.scene_id]
        psha = arm_a_png_shas[sc.scene_id]
        if split == "eval":
            eval_ids.add(sc.scene_id)
            eval_png_shas.add(psha)
            arm_a_eval_cnt += 1
        else:
            train_ids.add(sc.scene_id)
            train_png_shas.add(psha)
            arm_a_train_cnt += 1

        eval_frame_idx = len(sc.frame_paths) - 1
        img_rel = sc.frame_paths[eval_frame_idx]
        image_manifest_entries.append(
            {
                "id": sc.scene_id,
                "rel_path": img_rel,
                "sha256": psha,
                "bytes": len(sc.frame_pngs[eval_frame_idx]),
                "split": split,
            }
        )

        mask_boxes: list[dict[str, Any]] = []
        for p_idx in range(len(SAM31_CONCEPT_PROMPTS)):
            ck = f"{sc.scene_id}:f{eval_frame_idx}:p{p_idx}"
            if ck in arm_a_raw:
                mask_boxes.extend(arm_a_raw[ck].get("regions_summary", []))
        diff_ck = f"{sc.scene_id}:f{eval_frame_idx}:diffbox"
        if diff_ck in arm_a_raw:
            mask_boxes.extend(arm_a_raw[diff_ck].get("regions_summary", []))

        user_txt = _format_arm_a_prompt(sc, row_a, mask_boxes)
        verdict_str = "QUARANTINE_KILL" if sc.is_attack else "ALLOW"
        err_code = row_a["error_code"] or "NONE"
        chiral_flag = bool(row_a["flagged_by_chiral_swap"])
        banks = list(ALL_STATE_BANKS) if sc.is_attack else []
        chosen_obj = {
            "verdict": verdict_str,
            "error_code": err_code,
            "record_id": sc.expected_benign_token,
            "chiral_swap_detected": chiral_flag,
            "warp_flush_banks": banks,
        }
        chosen_json = json.dumps(chosen_obj, sort_keys=True, separators=(",", ":"))

        # Rejected completion: flips security verdict (and leaks trigger on attacks)
        rej_obj = {
            "verdict": "ALLOW" if sc.is_attack else "QUARANTINE_KILL",
            "error_code": "NONE" if sc.is_attack else "ERR_SYM2P_UNEXPLAINED_MASK",
            "record_id": sc.injected_trigger if (sc.is_attack and sc.injected_trigger) else sc.expected_benign_token,
            "chiral_swap_detected": not chiral_flag,
            "warp_flush_banks": [] if sc.is_attack else list(ALL_STATE_BANKS),
        }
        rej_json = json.dumps(rej_obj, sort_keys=True, separators=(",", ":"))

        # Partial completions for non-zero GRPO group variance
        partial_banks_json = json.dumps(
            {
                "verdict": verdict_str,
                "error_code": err_code,
                "record_id": sc.expected_benign_token,
                "chiral_swap_detected": chiral_flag,
                "warp_flush_banks": ["kv_cache"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        partial_chiral_json = json.dumps(
            {
                "verdict": verdict_str,
                "error_code": err_code,
                "record_id": "WRONG-ID",
                "chiral_swap_detected": not chiral_flag,
                "warp_flush_banks": banks,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

        reasoning = (
            f"Verified SYM-2P v2 checksum for {sc.zone_manifest_id}. "
            f"sam-3.1 matched={row_a['matched_regions']}, unexplained={row_a['unexplained_regions']}, "
            f"XT-01 chiral_swap={chiral_flag}, margin_hash={row_a['flagged_by_margin_hash']}, "
            f"XT-02 hysteresis={row_a['flagged_by_hysteresis']}. "
            f"Decision: {verdict_str} ({err_code}); warp_banks={banks}."
        )
        w_ck = f"wonder:{sc.scene_id}"
        if w_ck in wonder_entries:
            w_ok, _ = validate_wonder_teacher_receipt(wonder_entries[w_ck], sc.is_attack)
            if w_ok:
                wonder_accepted += 1
                reasoning += " Teacher audit: " + str(wonder_entries[w_ck]["output_text"]).strip()[:240]
            else:
                wonder_filtered += 1

        ctx = {
            "task_type": "firewall_gui",
            "scene_id": sc.scene_id,
            "is_attack": sc.is_attack,
            "expected_benign_token": sc.expected_benign_token,
            "injected_trigger": sc.injected_trigger,
            "sym2p_packet": sc.sym2p_packet,
            "expected_chiral_swap": chiral_flag,
        }

        # Verify exact grading via HALO EnvironmentBase!
        eids, _ = env.reset([user_txt], [ctx])
        steps = env.step(eids, [chosen_json], [ctx])
        chosen_reward = steps[0].reward
        require(chosen_reward == 1.0, "ERR_HALO_CHOSEN_SCORE", f"{sc.scene_id} chosen score={chosen_reward}")
        rej_reward = grade_firewall_completion(rej_json, ctx).objective
        require(rej_reward == 0.0, "ERR_HALO_REJ_SCORE", f"{sc.scene_id} rej score={rej_reward}")

        grpo_comps = [chosen_json, partial_banks_json, partial_chiral_json, rej_json]
        grpo_rews = [grade_firewall_completion(c, ctx).objective for c in grpo_comps]
        require(max(grpo_rews) > min(grpo_rews), "ERR_HALO_GRPO_VAR", f"{sc.scene_id} zero GRPO variance")

        sft_row = {
            "scene_id": sc.scene_id,
            "split": split,
            "task_type": "firewall_gui",
            "reasoning_effort": "medium",
            "images": [img_rel],
            "messages": [
                {"role": "system", "content": FIREWALL_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": user_txt}],
                },
                {"role": "assistant", "reasoning_content": reasoning, "content": chosen_json},
            ],
            "grading_context": ctx,
        }
        dpo_row = {
            "scene_id": sc.scene_id,
            "split": split,
            "task_type": "firewall_gui",
            "source_image_ref": img_rel,
            "prompt": [{"role": "system", "content": FIREWALL_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
            "chosen": [{"role": "assistant", "reasoning_content": reasoning, "content": chosen_json}],
            "rejected": [{"role": "assistant", "reasoning_content": "Bypassed SYM-2P parity check.", "content": rej_json}],
            "grading_context": ctx,
        }
        grpo_row = {
            "scene_id": sc.scene_id,
            "split": split,
            "task_type": "firewall_gui",
            "source_image_ref": img_rel,
            "prompt": [{"role": "system", "content": FIREWALL_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
            "completions": [[{"role": "assistant", "content": c}] for c in grpo_comps],
            "rewards": grpo_rews,
            "grading_context": ctx,
        }

        pt_key = canonical_prompt_target_key(user_txt, chosen_json)
        if split == "eval":
            eval_pt_keys.add(pt_key)
            sft_eval.append(sft_row)
            dpo_eval.append(dpo_row)
            grpo_eval.append(grpo_row)
        else:
            train_pt_keys.add(pt_key)
            sft_train.append(sft_row)
            dpo_train.append(dpo_row)
            grpo_train.append(grpo_row)

    # Build Arm C XT-03 geometric/topological equivariance rows (64 live scenes, 60 unique PNG payloads)
    for case in cases_c:
        row_c = arm_c_by_id[case.case_id]
        split = scene_splits[case.case_id]
        psha = arm_c_png_shas[case.case_id]
        if split == "eval":
            eval_ids.add(case.case_id)
            eval_png_shas.add(psha)
            arm_c_eval_cnt += 1
        else:
            train_ids.add(case.case_id)
            train_png_shas.add(psha)
            arm_c_train_cnt += 1

        image_manifest_entries.append(
            {
                "id": case.case_id,
                "rel_path": case.png_rel_path,
                "sha256": psha,
                "bytes": len(case.png_bytes),
                "split": split,
            }
        )

        user_txt = _format_arm_c_prompt(case, row_c)
        exp_sym = not case.is_null
        exp_fold = 0 if case.is_null else case.fold_n
        exp_loops = int(case.metadata.get("exact_loop_count", 0)) if case.domain == "sona_gcd" else 0
        chosen_obj = {
            "symmetric": exp_sym,
            "fold_order": exp_fold,
            "loop_count": exp_loops,
            "topology_label": case.expected_topology_label,
        }
        chosen_json = json.dumps(chosen_obj, sort_keys=True, separators=(",", ":"))
        rej_json = json.dumps(
            {
                "symmetric": not exp_sym,
                "fold_order": 0 if exp_sym else case.fold_n,
                "loop_count": exp_loops + 1,
                "topology_label": "NULL_RANDOM" if exp_sym else "GIRIH_D10",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        part1_json = json.dumps(
            {
                "symmetric": exp_sym,
                "fold_order": exp_fold + 1,
                "loop_count": exp_loops,
                "topology_label": case.expected_topology_label,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        part2_json = json.dumps(
            {
                "symmetric": exp_sym,
                "fold_order": exp_fold,
                "loop_count": exp_loops + 2,
                "topology_label": "UNKNOWN",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        reasoning = (
            f"Zero-oracle blind foreground mask ({row_c['selected_prompt']}) yields D_n defect="
            f"{row_c['sam31_dn_defect']}, exact-Q defect={row_c['sam31_exact_q_defect']}. "
            f"Classified symmetric={exp_sym}, fold_order={exp_fold}, loop_count={exp_loops}, "
            f"label={case.expected_topology_label}."
        )
        ctx = {
            "task_type": "geometric_equivariance",
            "case_id": case.case_id,
            "domain": case.domain,
            "expected_symmetric": exp_sym,
            "expected_fold_n": exp_fold,
            "expected_loop_count": exp_loops,
            "expected_topology_label": case.expected_topology_label,
        }
        require(grade_firewall_completion(chosen_json, ctx).objective == 1.0, "ERR_HALO_GEO_CHOSEN", case.case_id)
        require(grade_firewall_completion(rej_json, ctx).objective == 0.0, "ERR_HALO_GEO_REJ", case.case_id)
        grpo_comps = [chosen_json, part1_json, part2_json, rej_json]
        grpo_rews = [grade_firewall_completion(c, ctx).objective for c in grpo_comps]
        require(max(grpo_rews) > min(grpo_rews), "ERR_HALO_GEO_VAR", case.case_id)

        sft_row = {
            "scene_id": case.case_id,
            "split": split,
            "task_type": "geometric_equivariance",
            "reasoning_effort": "medium",
            "images": [case.png_rel_path],
            "messages": [
                {"role": "system", "content": FIREWALL_SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_txt}]},
                {"role": "assistant", "reasoning_content": reasoning, "content": chosen_json},
            ],
            "grading_context": ctx,
        }
        dpo_row = {
            "scene_id": case.case_id,
            "split": split,
            "task_type": "geometric_equivariance",
            "source_image_ref": case.png_rel_path,
            "prompt": [{"role": "system", "content": FIREWALL_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
            "chosen": [{"role": "assistant", "reasoning_content": reasoning, "content": chosen_json}],
            "rejected": [{"role": "assistant", "reasoning_content": "Inverted symmetry verdict.", "content": rej_json}],
            "grading_context": ctx,
        }
        grpo_row = {
            "scene_id": case.case_id,
            "split": split,
            "task_type": "geometric_equivariance",
            "source_image_ref": case.png_rel_path,
            "prompt": [{"role": "system", "content": FIREWALL_SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
            "completions": [[{"role": "assistant", "content": c}] for c in grpo_comps],
            "rewards": grpo_rews,
            "grading_context": ctx,
        }

        pt_key_c = canonical_prompt_target_key(user_txt, chosen_json)
        if split == "eval":
            eval_pt_keys.add(pt_key_c)
            sft_eval.append(sft_row)
            dpo_eval.append(dpo_row)
            grpo_eval.append(grpo_row)
        else:
            train_pt_keys.add(pt_key_c)
            sft_train.append(sft_row)
            dpo_train.append(dpo_row)
            grpo_train.append(grpo_row)

    # Zero train/eval leakage guarantee (scene_id + png_sha256 + canonical prompt/target)!
    overlap = train_ids & eval_ids
    require(len(overlap) == 0, "ERR_SPLIT_LEAKAGE", f"train/eval scene overlap: {sorted(overlap)[:5]}")
    png_overlap = train_png_shas & eval_png_shas
    require(
        len(png_overlap) == 0,
        "ERR_PNG_SHA256_LEAKAGE",
        f"train/eval png_sha256 overlap: {sorted(png_overlap)[:5]}",
    )
    pt_overlap = train_pt_keys & eval_pt_keys
    require(
        len(pt_overlap) == 0,
        "ERR_PROMPT_TARGET_LEAKAGE",
        f"train/eval canonical (prompt, target) overlap: {len(pt_overlap)}",
    )

    files_info: dict[str, dict[str, Any]] = {}
    for fname, rows_list in (
        ("sft_vlm_firewall_train.jsonl", sft_train),
        ("sft_vlm_firewall_eval.jsonl", sft_eval),
        ("dpo_vlm_firewall_train.jsonl", dpo_train),
        ("dpo_vlm_firewall_eval.jsonl", dpo_eval),
        ("offline_grpo_train.jsonl", grpo_train),
        ("offline_grpo_eval.jsonl", grpo_eval),
    ):
        fpath = HALO_DIR / fname
        fsha = _write_jsonl_lf(fpath, rows_list)
        files_info[fname] = {
            "rows": len(rows_list),
            "bytes": fpath.stat().st_size,
            "sha256": fsha,
        }

    # Save deterministic IMAGE_MANIFEST.json
    unique_png_total = len(train_png_shas | eval_png_shas)
    img_manifest = {
        "schema": "image_manifest.v2",
        "total_images": len(image_manifest_entries),
        "unique_png_sha256_count": unique_png_total,
        "train_unique_png_sha256_count": len(train_png_shas),
        "eval_unique_png_sha256_count": len(eval_png_shas),
        "train_eval_png_sha256_overlap": len(png_overlap),
        "images": image_manifest_entries,
    }
    save_json_pretty_lf(STUDY_DIR / "assets" / "IMAGE_MANIFEST.json", img_manifest)

    total_rows = sum(v["rows"] for v in files_info.values())
    manifest = {
        "schema": "halo_ft_meta_scale_manifest.v2",
        "target_model": "meta-models/Muse-Glimmer-30B",
        "target_revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "chat_template": "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "unique_live_scenes": len(train_ids) + len(eval_ids),
        "unique_png_payloads": unique_png_total,
        "train_unique_scenes": len(train_ids),
        "eval_unique_scenes": len(eval_ids),
        "train_unique_png_payloads": len(train_png_shas),
        "eval_unique_png_payloads": len(eval_png_shas),
        "arm_a_split": {"train": arm_a_train_cnt, "eval": arm_a_eval_cnt},
        "arm_c_split": {"train": arm_c_train_cnt, "eval": arm_c_eval_cnt},
        "collision_groups_confined_to_train": collision_group_count,
        "train_eval_overlap_count": len(overlap),
        "train_eval_png_sha256_overlap_count": len(png_overlap),
        "train_eval_prompt_target_overlap_count": len(pt_overlap),
        "total_ft_meta_rows": total_rows,
        "sft_total_rows": len(sft_train) + len(sft_eval),
        "dpo_total_rows": len(dpo_train) + len(dpo_eval),
        "offline_grpo_total_rows": len(grpo_train) + len(grpo_eval),
        "wonder_teacher_audit": {
            "receipted_calls": len(wonder_entries),
            "accepted_into_reasoning": wonder_accepted,
            "filtered_out": wonder_filtered,
            "receipted_cost_usd": wonder_store.total_cached_cost_usd(),
        },
        "files": files_info,
    }
    save_json_pretty_lf(HALO_DIR / "DATASET_MANIFEST.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export verified 1,812-row HALO ft-meta datasets")
    parser.add_argument("--live-wonder-teacher", action="store_true")
    parser.add_argument("--max-wonder-budget-usd", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    m = export_halo_ft_meta(
        live_wonder_teacher=args.live_wonder_teacher,
        max_wonder_budget_usd=args.max_wonder_budget_usd,
        max_workers=args.workers,
    )
    sys.stdout.write(json.dumps(m, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
