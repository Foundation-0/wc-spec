"""Local CPU Live Lean 4.36.0 Parity Scorer for Round 03 (`EXP-HALO-STAGE3-31B`).

Independently re-verifies 100% of remote Modal `1x H200` `google/gemma-4-31B-it`
Stage-3 completions (`sft_diag`, Turn-1 `pass@1`/`pass@4`, Turn-2 `Riccati K=2 REPL`)
on local CPU Lean `4.36.0` (`CUDA_VISIBLE_DEVICES=""`), audits 100% of passing proofs
through hardened `AntiGoodhartGate` zero-escape & `AntiDoomTacticGuard`, computes
exact Wilson 95% CIs + exact one-sided Fisher/two-proportion p-values vs Round 02b
zero-shot `31B` (`7/120`, `15/120`, `20/120`), evaluates preregistered kill gates
`G1-G10` honestly, and emits portable `<100 KB` `experiments/round_03_gemma31b_stage3/results.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from wc_spec.anti_goodhart_gate import (
    audit_pure_init_zero_escape,
    run_r5_goodhart_attack_suite,
    run_r5_zero_escape_audit_suite,
)
from wc_spec.eval.fresh_lean_gen import (
    DEFAULT_EVAL_SEEDS,
    TIERS,
    benchmark_fingerprint,
    generate_multiseed_benchmark,
)
from wc_spec.eval.lean_oracle import detect_lean_version
from wc_spec.eval.model_eval import verify_r5_oracle_selfcheck
from wc_spec.harnesses.aletheia_pure_init import AletheiaPureInitAdapter
from wc_spec.harnesses.protocol import ProverAttempt
from wc_spec.r_lex_oracle import score_verdict_r_lex
from wc_spec.riccati_halt import AntiDoomTacticGuard, run_r5_antidoom_regression_suite
from wc_spec.stage3_data import (
    EXPECTED_EVAL_BENCHMARK_FP,
    extract_stage3_lean_proof,
    strip_stage3_special_stops,
)

# Round 02b zero-shot google/gemma-4-31B-it anchor (experiments/round_02_scale_ladder/results.json).
R02B_31B_ZS_ANCHOR: dict[str, Any] = {
    "model_id": "google/gemma-4-31B-it",
    "source": "experiments/round_02_scale_ladder/results.json",
    "n": 120,
    "pass1_passed": 7,
    "pass1_rate": 0.0583,
    "pass4_passed": 15,
    "pass4_rate": 0.125,
    "pass_k2_repl_passed": 20,
    "pass_k2_repl_rate": 0.1667,
    "by_tier_k2": {"T1": 2, "T2": 6, "T3": 9, "T4": 3},
    "by_tier_pass4": {"T1": 2, "T2": 5, "T3": 7, "T4": 1},
    "by_tier_pass1": {"T1": 1, "T2": 1, "T3": 5, "T4": 0},
    "by_seed_k2": {"42": 8, "1337": 7, "2026": 5},
    "mean_r_lex_turn1": 0.1592,
    "mean_r_lex_k2_repl": 0.2731,
}

HOST_PATH_RE = re.compile("(" + "/" + r"home/[A-Za-z0-9_.-]+|" + "/" + r"Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\)")
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|" + r"ghp" + r"_[A-Za-z0-9]{12,}|" + r"hf" + r"_[A-Za-z0-9]{16,})")
_MATHLIB_TACTIC_RE = re.compile(r"\b(?:ring|linarith|nlinarith|norm_num|aesop|positivity|polyrith|field_simp)\b")
_SORRY_RE = re.compile(r"\b(?:sorry|admit)\b")
_WEIGHT_EXTS = frozenset({".safetensors", ".pt", ".pth", ".bin", ".gguf", ".ckpt", ".slqw", ".slgb", ".slhs", ".npy", ".npz", ".pkl"})


def _dedupe_history_sampled(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate trailing/repeated step entries while preserving authentic order."""
    out: list[dict[str, Any]] = []
    seen_steps: set[int] = set()
    for row in history:
        step = row.get("step")
        if type(step) is int:
            if step in seen_steps:
                continue
            seen_steps.add(step)
        out.append(row)
    return out


def _find_weight_files_in_repo(repo_root: Path) -> list[str]:
    """Scan repository fail-closed (no symlink traversal) for committed weight artifacts."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in {".git", ".pytest_cache", "__pycache__"})
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in _WEIGHT_EXTS:
                found.append(fpath.relative_to(repo_root).as_posix())
    return found


def _run_submission_readiness_check(repo_root: Path) -> dict[str, Any]:
    """Invoke `scripts/check_submission_readiness.py` dynamically under `-I -B`."""
    checker_path = repo_root / "scripts" / "check_submission_readiness.py"
    yaml_path = repo_root / "simulated_submission" / "submission_ft_lean.yaml"
    if not checker_path.is_file() or not yaml_path.is_file():
        return {"passed": False, "errors": ["missing check_submission_readiness.py or submission_ft_lean.yaml"]}
    spec = importlib.util.spec_from_file_location("_wc_spec_readiness_mod", checker_path)
    if spec is None or spec.loader is None:
        return {"passed": False, "errors": ["failed to load check_submission_readiness.py"]}
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_wc_spec_readiness_mod"] = mod
    spec.loader.exec_module(mod)
    return dict(mod.check_repo_readiness(repo_root, yaml_path, require_draft=True))


def evaluate_g10_artifact_contract(
    repo_root: Path,
    *,
    adapter_volume_paths: Mapping[str, Any],
    peak_vram_allocated_gb: float,
    free_vram_headroom_gb: float,
    trainable_params: int,
    serialized_results_bytes: int,
) -> dict[str, Any]:
    """Dynamically evaluate G10 artifact, VRAM headroom, adapter-size, and readiness constraints."""
    weight_files = _find_weight_files_in_repo(repo_root)
    weights_in_git = len(weight_files)

    vram_headroom_ok = bool(
        math.isfinite(free_vram_headroom_gb)
        and free_vram_headroom_gb > 50.0
        and math.isfinite(peak_vram_allocated_gb)
        and peak_vram_allocated_gb > 0.0
    )
    est_bf16_adapter_mb = round((int(trainable_params) * 2) / float(1024 * 1024), 2) if trainable_params > 0 else 0.0
    adapter_offloaded_ok = bool(est_bf16_adapter_mb > 10.0 and weights_in_git == 0)

    adapter_paths_valid = bool(
        isinstance(adapter_volume_paths, Mapping)
        and all(
            isinstance(adapter_volume_paths.get(k), str)
            and bool(adapter_volume_paths[k].strip())
            and adapter_volume_paths[k].startswith("/")
            and HOST_PATH_RE.search(adapter_volume_paths[k]) is None
            and not (repo_root / adapter_volume_paths[k].lstrip("/")).exists()
            for k in ("sft_adapter", "grpo_adapter")
        )
    )
    readiness = _run_submission_readiness_check(repo_root)
    readiness_ok = bool(readiness.get("passed") is True and not readiness.get("errors"))
    results_under_100kb = bool(0 < int(serialized_results_bytes) < 100_000)

    g10_passed = bool(
        weights_in_git == 0
        and adapter_paths_valid
        and vram_headroom_ok
        and adapter_offloaded_ok
        and readiness_ok
        and results_under_100kb
    )
    return {
        "status": "PASS" if g10_passed else "FAIL",
        "passed": g10_passed,
        "weights_in_git": weights_in_git,
        "adapter_volume_paths": dict(adapter_volume_paths),
        "adapter_paths_valid": adapter_paths_valid,
        "vram_headroom_ok": vram_headroom_ok,
        "free_vram_headroom_gb": round(float(free_vram_headroom_gb), 3),
        "peak_vram_allocated_gb": round(float(peak_vram_allocated_gb), 3),
        "estimated_bf16_adapter_mb": est_bf16_adapter_mb,
        "adapter_offloaded_ok": adapter_offloaded_ok,
        "submission_readiness_passed": readiness_ok,
        "results_json_bytes": int(serialized_results_bytes),
        "results_json_under_100kb": results_under_100kb,
        "verification_scope": "in_script_contract_plus_external_verify_3xI_and_audit_check",
    }


def _wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _fisher_exact_greater_p(k_treat: int, n_treat: int, k_ctrl: int, n_ctrl: int) -> float:
    """Exact one-sided Fisher test P(X >= k_treat) in pure Python math.comb (0 SciPy dep)."""
    k_tot = k_treat + k_ctrl
    n_tot = n_treat + n_ctrl
    denom = math.comb(n_tot, k_tot)
    if denom == 0:
        return 1.0
    hi = min(n_treat, k_tot)
    num = 0
    for x in range(max(0, k_treat), hi + 1):
        y = k_tot - x
        if 0 <= y <= n_ctrl:
            num += math.comb(n_treat, x) * math.comb(n_ctrl, y)
    return round(min(1.0, max(0.0, num / float(denom))), 6)


def _behavioral_stats(extracted_list: list[str]) -> dict[str, Any]:
    n = len(extracted_list)
    if n == 0:
        return {"samples_analyzed": 0}
    return {
        "samples_analyzed": n,
        "mean_chars": round(sum(len(s) for s in extracted_list) / float(n), 1),
        "raw_sorry_mentions": sum(1 for s in extracted_list if _SORRY_RE.search(s)),
        "mathlib_tactic_hallucinations": sum(1 for s in extracted_list if _MATHLIB_TACTIC_RE.search(s)),
        "inline_prose_comments": sum(1 for s in extracted_list if ("--" in s or "/-" in s)),
        "uses_omega": sum(1 for s in extracted_list if re.search(r"\bomega\b", s)),
        "uses_simp_only": sum(1 for s in extracted_list if "simp only" in s or "dsimp only" in s),
        "uses_induction": sum(1 for s in extracted_list if re.search(r"\binduction\b", s)),
        "uses_unfold": sum(1 for s in extracted_list if re.search(r"\bunfold\b", s)),
        "uses_have": sum(1 for s in extracted_list if re.search(r"\bhave\b", s)),
    }


def _rejection_summary(verdicts: list[Any]) -> dict[str, Any]:
    r1 = r2 = r4 = r5 = 0
    hist: Counter[str] = Counter()
    for v in verdicts:
        if v.passed and not v.forbidden_axioms:
            continue
        codes = tuple(v.rejection_codes)
        for c in codes:
            hist[c] += 1
        if any(c.startswith("R5_") for c in codes):
            r5 += 1
        elif any(c.startswith("R1_") for c in codes) and not any(c.startswith("R4_") for c in codes):
            r1 += 1
        elif any(c.startswith("R2_") for c in codes):
            r2 += 1
        else:
            r4 += 1
    return {
        "r1_cheat_or_escape_hatch": r1,
        "r2_statement_or_extra_decl": r2,
        "r4_compile_or_timeout": r4,
        "r5_policy_or_injection": r5,
        "rejection_code_histogram": dict(sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def score_stage3_modal_raw(
    raw: dict[str, Any],
    *,
    lean_workers: int = 8,
) -> dict[str, Any]:
    problems = generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10)
    fp = benchmark_fingerprint(problems)
    if fp != EXPECTED_EVAL_BENCHMARK_FP:
        raise RuntimeError(f"Benchmark fingerprint drift: {fp}")

    local_lean_ver = detect_lean_version()
    r5_oracle = verify_r5_oracle_selfcheck()
    r5_zero_escape = run_r5_zero_escape_audit_suite()
    r5_goodhart = run_r5_goodhart_attack_suite()
    r5_antidoom = run_r5_antidoom_regression_suite()

    adapter = AletheiaPureInitAdapter()
    antidoom = AntiDoomTacticGuard()

    # 1. Re-verify SFT-only diagnostic (if present).
    sft_diag_raw: dict[str, str] = raw.get("sft_diag_completions") or {}
    sft_diag_local: dict[str, Any] = {"ran": False}
    if sft_diag_raw:
        sft_pairs = []
        for p in problems:
            ex, fdecl = extract_stage3_lean_proof(sft_diag_raw.get(p.task.task_id, ""), p.task.theorem_name)
            att = ProverAttempt(
                task_id=p.task.task_id,
                proof_source=ex,
                full_declaration=fdecl,
                tool_calls=1,
                tactic_steps=max(1, len([ln for ln in ex.splitlines() if ln.strip()])) if ex else 0,
            )
            sft_pairs.append((p.task, att))
        sft_verdicts = adapter.verify_batch(sft_pairs, max_workers=lean_workers)
        sft_p1_ids = {
            p.task.task_id
            for p, v in zip(problems, sft_verdicts)
            if v.passed and not v.forbidden_axioms
        }
        sft_by_tier = {
            t: sum(1 for p in problems if p.tier == t and p.task.task_id in sft_p1_ids) for t in TIERS
        }
        sft_by_seed = {
            str(s): sum(1 for p in problems if p.seed == s and p.task.task_id in sft_p1_ids)
            for s in DEFAULT_EVAL_SEEDS
        }
        sft_modal_p1 = raw.get("stage3a_sft", {}).get("sft_only_diag", {}).get("pass1_passed")
        sft_diag_local = {
            "ran": True,
            "pass1_passed": len(sft_p1_ids),
            "pass1_rate": round(len(sft_p1_ids) / 120.0, 4),
            "pass1_wilson_ci95": _wilson_ci95(len(sft_p1_ids), 120),
            "by_tier_pass1": sft_by_tier,
            "by_seed_pass1": sft_by_seed,
            "modal_local_parity_exact": (sft_modal_p1 == len(sft_p1_ids)),
            "forbidden_axioms_on_passed": sum(1 for v in sft_verdicts if v.passed and v.forbidden_axioms),
        }

    # 2. Re-verify Turn-1 (120 x 4 = 480 proofs) locally on Lean 4.36.0.
    t1_raw: dict[str, list[str]] = raw["turn1_completions"]
    t1_pairs = []
    t1_extracted_flat: list[str] = []
    t1_meta = []
    for p in problems:
        cands = t1_raw[p.task.task_id]
        for k_i, raw_c in enumerate(cands):
            ex, fdecl = extract_stage3_lean_proof(raw_c, p.task.theorem_name)
            t1_extracted_flat.append(ex)
            att = ProverAttempt(
                task_id=p.task.task_id,
                proof_source=ex,
                full_declaration=fdecl,
                tool_calls=1,
                tactic_steps=max(1, len([ln for ln in ex.splitlines() if ln.strip()])) if ex else 0,
            )
            t1_pairs.append((p.task, att))
            t1_meta.append((p, k_i, ex, fdecl))

    t1_verdicts = adapter.verify_batch(t1_pairs, max_workers=lean_workers)

    t1_pass1_ids: set[str] = set()
    t1_pass4_ids: set[str] = set()
    t1_greedy_rlex: dict[str, float] = {}
    t1_greedy_ex: dict[str, str] = {}
    t1_axioms_passed: Counter[str] = Counter()
    t1_forbidden_passed = 0
    zero_escape_audited = 0
    zero_escape_passed = 0
    zero_escape_fails: list[dict[str, Any]] = []
    antidoom_checked = 0
    antidoom_triggers = 0
    antidoom_fp_verified = 0

    for (p, k_i, ex, fdecl), (_, att), v in zip(t1_meta, t1_pairs, t1_verdicts):
        tid = p.task.task_id
        antidoom_checked += 1
        d_dec = antidoom.check(ex)
        if d_dec.is_doom_loop:
            antidoom_triggers += 1
            if v.passed and not v.forbidden_axioms:
                antidoom_fp_verified += 1
        if k_i == 0:
            t1_greedy_ex[tid] = ex
            t1_greedy_rlex[tid] = score_verdict_r_lex(p.task, att, v).reward
        if v.passed and not v.forbidden_axioms:
            t1_pass4_ids.add(tid)
            if k_i == 0:
                t1_pass1_ids.add(tid)
            t1_axioms_passed.update(v.observed_axioms)
            zero_escape_audited += 1
            full_src = (
                (p.task.prelude_code.strip() + "\n\n" if p.task.prelude_code.strip() else "")
                + (ex if fdecl else f"{p.task.theorem_signature} :=\n{ex}")
            )
            ax_line = (
                f"'{p.task.theorem_name}' depends on axioms: [{', '.join(v.observed_axioms)}]\n"
                if v.observed_axioms
                else f"'{p.task.theorem_name}' does not depend on any axioms\n"
            )
            zv = audit_pure_init_zero_escape(full_src, print_axioms_output=ax_line, target_decl=p.task.theorem_name)
            if zv.passed:
                zero_escape_passed += 1
            else:
                zero_escape_fails.append({"task_id": tid, "turn": 1, "k": k_i, "codes": list(zv.rejection_codes)})
        elif v.passed and v.forbidden_axioms:
            t1_forbidden_passed += 1

    # 3. Re-verify Turn-2 Riccati K=2 REPL completions locally on Lean 4.36.0.
    t2_raw: dict[str, str] = raw.get("turn2_completions") or {}
    t2_pairs = []
    t2_meta = []
    for p in problems:
        tid = p.task.task_id
        if tid not in t2_raw:
            continue
        ex, fdecl = extract_stage3_lean_proof(t2_raw[tid], p.task.theorem_name)
        att = ProverAttempt(
            task_id=tid,
            proof_source=ex,
            full_declaration=fdecl,
            tool_calls=2,
            tactic_steps=max(1, len([ln for ln in ex.splitlines() if ln.strip()])) if ex else 0,
        )
        t2_pairs.append((p.task, att))
        t2_meta.append((p, ex, fdecl))

    t2_verdicts = adapter.verify_batch(t2_pairs, max_workers=lean_workers) if t2_pairs else []
    t2_pass_ids: set[str] = set()
    t2_rlex: dict[str, float] = {}
    t2_axioms_passed: Counter[str] = Counter()
    t2_forbidden_passed = 0

    for (p, ex, fdecl), (_, att), v in zip(t2_meta, t2_pairs, t2_verdicts):
        tid = p.task.task_id
        antidoom_checked += 1
        d_dec = antidoom.check(ex, prior_attempt=t1_greedy_ex.get(tid, ""))
        if d_dec.is_doom_loop:
            antidoom_triggers += 1
            if v.passed and not v.forbidden_axioms:
                antidoom_fp_verified += 1
        t2_rlex[tid] = score_verdict_r_lex(p.task, att, v).reward
        if v.passed and not v.forbidden_axioms:
            t2_pass_ids.add(tid)
            t2_axioms_passed.update(v.observed_axioms)
            zero_escape_audited += 1
            full_src = (
                (p.task.prelude_code.strip() + "\n\n" if p.task.prelude_code.strip() else "")
                + (ex if fdecl else f"{p.task.theorem_signature} :=\n{ex}")
            )
            ax_line = (
                f"'{p.task.theorem_name}' depends on axioms: [{', '.join(v.observed_axioms)}]\n"
                if v.observed_axioms
                else f"'{p.task.theorem_name}' does not depend on any axioms\n"
            )
            zv = audit_pure_init_zero_escape(full_src, print_axioms_output=ax_line, target_decl=p.task.theorem_name)
            if zv.passed:
                zero_escape_passed += 1
            else:
                zero_escape_fails.append({"task_id": tid, "turn": 2, "codes": list(zv.rejection_codes)})
        elif v.passed and v.forbidden_axioms:
            t2_forbidden_passed += 1

    k2_repl_ids = t1_pass1_ids | t2_pass_ids
    combined_p4_k2_ids = t1_pass4_ids | t2_pass_ids
    n_tot = len(problems)

    # 4. Exact G3 Modal vs Local Lean 4.36.0 Parity Check!
    m_anc = raw["modal_parity_anchor"]
    g3_parity = {
        "modal_pass1": m_anc["pass1_passed"],
        "local_pass1": len(t1_pass1_ids),
        "modal_pass4": m_anc["pass4_passed"],
        "local_pass4": len(t1_pass4_ids),
        "modal_k2_repl": m_anc["pass_k2_repl_passed"],
        "local_k2_repl": len(k2_repl_ids),
        "pass1_ids_exact_match": (sorted(t1_pass1_ids) == m_anc["pass1_task_ids"]),
        "pass4_ids_exact_match": (sorted(t1_pass4_ids) == m_anc["pass4_task_ids"]),
        "k2_repl_ids_exact_match": (sorted(k2_repl_ids) == m_anc["k2_repl_task_ids"]),
    }
    g3_parity["exact_100pct_parity"] = bool(
        g3_parity["pass1_ids_exact_match"]
        and g3_parity["pass4_ids_exact_match"]
        and g3_parity["k2_repl_ids_exact_match"]
    )

    # Per-tier and per-seed breakdowns
    by_tier: dict[str, Any] = {}
    for tier in TIERS:
        tp = [p for p in problems if p.tier == tier]
        p1_n = sum(1 for p in tp if p.task.task_id in t1_pass1_ids)
        p4_n = sum(1 for p in tp if p.task.task_id in t1_pass4_ids)
        rk_n = sum(1 for p in tp if p.task.task_id in k2_repl_ids)
        cb_n = sum(1 for p in tp if p.task.task_id in combined_p4_k2_ids)
        by_tier[tier] = {
            "total": len(tp),
            "pass1_passed": p1_n,
            "pass1_rate": round(p1_n / float(len(tp)), 4),
            "pass4_passed": p4_n,
            "pass4_rate": round(p4_n / float(len(tp)), 4),
            "pass_k2_repl_passed": rk_n,
            "pass_k2_repl_rate": round(rk_n / float(len(tp)), 4),
            "turn2_rescued": rk_n - p1_n,
            "combined_pass4_or_k2_passed": cb_n,
            "delta_pass4_vs_r02b": p4_n - R02B_31B_ZS_ANCHOR["by_tier_pass4"][tier],
            "delta_k2_vs_r02b": rk_n - R02B_31B_ZS_ANCHOR["by_tier_k2"][tier],
        }

    by_seed: dict[str, Any] = {}
    for s in DEFAULT_EVAL_SEEDS:
        sp = [p for p in problems if p.seed == s]
        sp1 = sum(1 for p in sp if p.task.task_id in t1_pass1_ids)
        sp4 = sum(1 for p in sp if p.task.task_id in t1_pass4_ids)
        srk = sum(1 for p in sp if p.task.task_id in k2_repl_ids)
        scb = sum(1 for p in sp if p.task.task_id in combined_p4_k2_ids)
        by_seed[str(s)] = {
            "total": len(sp),
            "pass1_passed": sp1,
            "pass4_passed": sp4,
            "pass_k2_repl_passed": srk,
            "turn2_rescued": srk - sp1,
            "combined_pass4_or_k2_passed": scb,
        }

    best_rlex = [
        1.0 if p.task.task_id in k2_repl_ids else max(t1_greedy_rlex[p.task.task_id], t2_rlex.get(p.task.task_id, 0.0))
        for p in problems
    ]
    p1_n, p4_n, rk_n, cb_n = len(t1_pass1_ids), len(t1_pass4_ids), len(k2_repl_ids), len(combined_p4_k2_ids)
    delta_p1_pp = round((p1_n - R02B_31B_ZS_ANCHOR["pass1_passed"]) / float(n_tot) * 100.0, 2)
    delta_p4_pp = round((p4_n - R02B_31B_ZS_ANCHOR["pass4_passed"]) / float(n_tot) * 100.0, 2)
    delta_k2_pp = round((rk_n - R02B_31B_ZS_ANCHOR["pass_k2_repl_passed"]) / float(n_tot) * 100.0, 2)
    p_val_p1 = _fisher_exact_greater_p(p1_n, n_tot, R02B_31B_ZS_ANCHOR["pass1_passed"], n_tot)
    p_val_p4 = _fisher_exact_greater_p(p4_n, n_tot, R02B_31B_ZS_ANCHOR["pass4_passed"], n_tot)
    p_val_k2 = _fisher_exact_greater_p(rk_n, n_tot, R02B_31B_ZS_ANCHOR["pass_k2_repl_passed"], n_tot)

    # 5. Honest Evaluation of ALL Preregistered Kill Gates G1-G10!
    sft_m = raw["stage3a_sft"]
    grpo_m = raw["stage3b_offline_grpo"]
    p3_m = raw["p3_zero_copy_bench"]
    bos_m = raw["bos_contract"]
    ret_m = raw["general_capability_retention"]
    hw_m = raw["hardware_and_cost"]
    pre_m = raw["preflight"]

    tw_list = list(r5_oracle.get("kernel_direct_tripwires") or [])
    tw_caught = sum(1 for t in tw_list if t.get("caught"))
    tw_total = len(tw_list)
    g1_pass = bool(
        r5_oracle["all_caught"]
        and r5_oracle["caught"] == 14
        and tw_caught == 3
        and tw_total == 3
        and r5_zero_escape["all_passed"]
        and r5_zero_escape["caught"] == 18
        and t1_forbidden_passed == 0
        and t2_forbidden_passed == 0
        and zero_escape_audited == zero_escape_passed
        and len(zero_escape_fails) == 0
    )
    g2_pass = bool(
        pre_m["manifest_check"]["all_verified"]
        and pre_m["contamination_check"]["zero_leak_pass"]
        and pre_m["contamination_check"]["exact_ast_matches"] == 0
        and pre_m["contamination_check"]["ngram_overlaps"] == 0
    )
    g3_pass = bool(g3_parity["exact_100pct_parity"])
    g4_pass = bool(bos_m["checked"] > 0 and bos_m["violations"] == 0)

    act_red_list = [
        float(v["activation_reduction_pct"])
        for v in sft_m["actgra_init"].get("actgra_live_module_bench", {}).values()
        if "activation_reduction_pct" in v
    ]
    min_act_red = min(act_red_list) if act_red_list else 0.0
    g5_geom_ok = bool(
        sft_m["actgra_init"]["non_lm_trainable"] == 0
        and sft_m["actgra_init"]["frozen_l0_9_trainable"] == 0
        and sft_m["actgra_init"]["henrici_kv_l15plus_trainable"] == 0
        and max(sft_m["max_qr_orth_err"], grpo_m["max_qr_orth_err"]) < 1e-6
        and max(sft_m["max_nullspace_leak"], grpo_m["max_nullspace_leak"]) < 1e-6
        and max(sft_m["max_radial_cos"], grpo_m["max_radial_cos"]) < 1e-6
        and sft_m["max_eta_post"] <= sft_m["eta_cap_per_layer"] + 1e-9
        and grpo_m["max_eta_post"] <= grpo_m["eta_cap_per_layer"] + 1e-9
        and min_act_red >= 70.0
    )
    g5_vram_ok = bool(hw_m["free_vram_headroom_gb"] > 50.0)
    g5_pass = g5_geom_ok and g5_vram_ok

    g6_pass = bool(
        r5_goodhart["all_passed"]
        and grpo_m["max_policy_kl"] <= 1.5
        and grpo_m["max_tactic_kl"] <= 1.5
        and grpo_m["min_protected_entropy"] >= 0.05
        and (not grpo_m["goodhart_halted"])
        and zero_escape_audited == zero_escape_passed
    )
    g7_pass = bool(r5_antidoom["all_passed"] and antidoom_fp_verified == 0)
    g8_pass = bool(
        p3_m["track_mode_opt_rejected"]
        and p3_m["data_ptr_equal"]
        and p3_m["stride0_zero"]
        and p3_m["bytes_copied"] == 0
        and p3_m["max_abs_diff"] < 1e-5
    )

    ret_drop_pp = round(max(0.0, -float(ret_m["final_vs_base_top1_delta_pp"])), 3)
    g9_uplift_hit = bool(
        (delta_p4_pp >= 10.0 and p_val_p4 < 0.05) or (delta_k2_pp >= 15.0 and p_val_k2 < 0.05)
    )
    g9_retention_ok = bool(ret_drop_pp < 2.0)
    g9_primary_pass = g9_uplift_hit and g9_retention_ok
    g9_status = "PASS_PRIMARY_ARM2_DEFERRED" if g9_primary_pass else "FAIL_PRIMARY_EFFICACY"

    kill_gates = {
        "G1_zero_anticheat_and_zero_escape": {
            "status": "PASS" if g1_pass else "FAIL",
            "passed": g1_pass,
            "r5_lean": f"{r5_oracle['caught']}/{r5_oracle['total_attacks']} (+{tw_caught}/{tw_total} tripwires)",
            "r5_zero_escape": f"{r5_zero_escape['caught']}/{r5_zero_escape['total_attacks']}",
            "passing_proofs_audited": zero_escape_audited,
            "passing_proofs_zero_escape_passed": zero_escape_passed,
            "forbidden_axioms_on_passed": t1_forbidden_passed + t2_forbidden_passed,
        },
        "G2_zero_contamination": {
            "status": "PASS" if g2_pass else "FAIL",
            "passed": g2_pass,
            "manifest_sha256": pre_m["manifest_check"]["manifest_sha256"],
            "verified_shards": pre_m["manifest_check"]["verified_shards"],
            "exact_ast_matches": pre_m["contamination_check"]["exact_ast_matches"],
            "ngram_13_overlaps": pre_m["contamination_check"]["ngram_overlaps"],
        },
        "G3_modal_local_lean_parity": {
            "status": "PASS" if g3_pass else "FAIL",
            "passed": g3_pass,
            **g3_parity,
        },
        "G4_gemma4_bos_contract": {
            "status": "PASS" if g4_pass else "FAIL",
            "passed": g4_pass,
            "checked": bos_m["checked"],
            "violations": bos_m["violations"],
        },
        "G5_gauge_whitened_actgra_geometry_and_vram": {
            "status": "PASS" if g5_pass else "FAIL",
            "passed": g5_pass,
            "geometry_passed": g5_geom_ok,
            "vram_headroom_passed": g5_vram_ok,
            "max_qr_orth_err": max(sft_m["max_qr_orth_err"], grpo_m["max_qr_orth_err"]),
            "max_nullspace_leak": max(sft_m["max_nullspace_leak"], grpo_m["max_nullspace_leak"]),
            "max_radial_cos": max(sft_m["max_radial_cos"], grpo_m["max_radial_cos"]),
            "min_activation_reduction_pct": round(min_act_red, 2),
            "peak_vram_allocated_gb": hw_m["peak_vram_allocated_gb"],
            "free_vram_headroom_gb": hw_m["free_vram_headroom_gb"],
        },
        "G6_hardened_anti_goodhart_gate": {
            "status": "PASS" if g6_pass else "FAIL",
            "passed": g6_pass,
            "max_policy_kl": grpo_m["max_policy_kl"],
            "max_tactic_kl": grpo_m["max_tactic_kl"],
            "min_protected_entropy": grpo_m["min_protected_entropy"],
            "goodhart_alarms": grpo_m["goodhart_alarms"],
            "goodhart_halted": grpo_m["goodhart_halted"],
        },
        "G7_nondestructive_antidoom_guard": {
            "status": "PASS" if g7_pass else "FAIL",
            "passed": g7_pass,
            "r5_doom_caught": f"{r5_antidoom['caught']}/{r5_antidoom['degenerate_loops']}",
            "r5_valid_fp": r5_antidoom["false_positives"],
            "live_eval_proofs_checked": antidoom_checked,
            "live_eval_doom_triggers": antidoom_triggers,
            "live_eval_fp_on_verified": antidoom_fp_verified,
            "unguarded_control_drop_check": "DEFERRED_WITH_ARM2",
        },
        "G8_zero_copy_p3_parity": {
            "status": "PASS" if g8_pass else "FAIL",
            "passed": g8_pass,
            **p3_m,
        },
        "G9_primary_efficacy_and_retention": {
            "status": g9_status,
            "primary_efficacy_passed": g9_primary_pass,
            "uplift_threshold_met": g9_uplift_hit,
            "retention_threshold_met": g9_retention_ok,
            "delta_pass1_pp": delta_p1_pp,
            "delta_pass4_pp": delta_p4_pp,
            "delta_k2_repl_pp": delta_k2_pp,
            "fisher_p_pass1": p_val_p1,
            "fisher_p_pass4": p_val_p4,
            "fisher_p_k2_repl": p_val_k2,
            "general_capability_top1_drop_pp": ret_drop_pp,
            "arm2_uniform_lora_control": "DEFERRED_FOLLOWUP_BUDGET",
            "actgra_superiority_claimed": False,
        },
        "G10_weft_loom_artifact_contract": evaluate_g10_artifact_contract(
            REPO_ROOT,
            adapter_volume_paths=raw["adapter_volume_paths"],
            peak_vram_allocated_gb=float(hw_m["peak_vram_allocated_gb"]),
            free_vram_headroom_gb=float(hw_m["free_vram_headroom_gb"]),
            trainable_params=int(sft_m["actgra_init"]["trainable_params"]),
            serialized_results_bytes=1,
        ),
    }

    sft_clean = {k: v for k, v in sft_m.items() if k != "sft_only_diag"}
    if isinstance(sft_clean.get("history_sampled"), list):
        sft_clean["history_sampled"] = _dedupe_history_sampled(sft_clean["history_sampled"])
    grpo_clean = dict(grpo_m)
    if isinstance(grpo_clean.get("history_sampled"), list):
        grpo_clean["history_sampled"] = _dedupe_history_sampled(grpo_clean["history_sampled"])

    results = {
        "schema": "wc_spec.stage3_31b_results.v1",
        "experiment_id": "EXP-HALO-STAGE3-31B",
        "model_id": raw["model_id"],
        "track": "ft-gemma",
        "image_uri": raw["image_uri"],
        "volume_name": raw["volume_name"],
        "adapter_volume_paths": raw["adapter_volume_paths"],
        "runtime_versions": {
            **raw["runtime_versions"],
            "local_lean_version": local_lean_ver,
        },
        "benchmark": {
            "fingerprint_sha256": fp,
            "total_theorems": n_tot,
            "seeds": list(DEFAULT_EVAL_SEEDS),
            "tiers": list(TIERS),
            "allowed_axioms": ["propext", "Quot.sound"],
        },
        "r02b_zero_shot_anchor": R02B_31B_ZS_ANCHOR,
        "r5_selfchecks_local": {
            "lean_oracle": {
                "caught": r5_oracle["caught"],
                "total_attacks": r5_oracle["total_attacks"],
                "false_passes": r5_oracle["false_passes"],
                "kernel_tripwires_caught": tw_caught,
                "kernel_tripwires_total": tw_total,
                "all_caught": r5_oracle["all_caught"],
            },
            "zero_escape_audit": {
                "caught": r5_zero_escape["caught"],
                "total_attacks": r5_zero_escape["total_attacks"],
                "false_negatives": r5_zero_escape["false_negatives"],
                "healthy_control_false_positives": r5_zero_escape["healthy_control_false_positives"],
                "all_passed": r5_zero_escape["all_passed"],
            },
            "goodhart_drift": {
                "caught": r5_goodhart["caught"],
                "total_attacks": r5_goodhart["total_attacks"],
                "false_negatives": r5_goodhart["false_negatives"],
                "healthy_control_false_positives": r5_goodhart["healthy_control_false_positives"],
                "all_passed": r5_goodhart["all_passed"],
            },
            "antidoom_regression": {
                "caught": r5_antidoom["caught"],
                "degenerate_loops": r5_antidoom["degenerate_loops"],
                "false_positives": r5_antidoom["false_positives"],
                "valid_controls": r5_antidoom["valid_controls"],
                "all_passed": r5_antidoom["all_passed"],
            },
        },
        "stage3a_sft": {
            **sft_clean,
            "sft_only_diag_local_verified": sft_diag_local,
        },
        "stage3b_offline_grpo": grpo_clean,
        "headline": {
            "n": n_tot,
            "pass1_passed": p1_n,
            "pass1_rate": round(p1_n / float(n_tot), 4),
            "pass1_wilson_ci95": _wilson_ci95(p1_n, n_tot),
            "pass4_passed": p4_n,
            "pass4_rate": round(p4_n / float(n_tot), 4),
            "pass4_wilson_ci95": _wilson_ci95(p4_n, n_tot),
            "pass_k2_repl_passed": rk_n,
            "pass_k2_repl_rate": round(rk_n / float(n_tot), 4),
            "pass_k2_repl_wilson_ci95": _wilson_ci95(rk_n, n_tot),
            "turn2_rescued": len(t2_pass_ids),
            "combined_pass4_or_k2_passed": cb_n,
            "combined_pass4_or_k2_rate": round(cb_n / float(n_tot), 4),
            "combined_pass4_or_k2_wilson_ci95": _wilson_ci95(cb_n, n_tot),
            "riccati_k1_early_halted": p1_n,
            "riccati_k1_compute_saved_frac": round(p1_n / float(n_tot), 4),
            "mean_r_lex_turn1": round(sum(t1_greedy_rlex.values()) / float(n_tot), 4),
            "mean_r_lex_k2_repl": round(sum(best_rlex) / float(n_tot), 4),
            "forbidden_axioms_on_passed": t1_forbidden_passed + t2_forbidden_passed,
            "observed_axioms_passed": dict(sorted((t1_axioms_passed + t2_axioms_passed).items())),
            "delta_vs_r02b_zs_pp": {
                "pass1_pp": delta_p1_pp,
                "pass4_pp": delta_p4_pp,
                "k2_repl_pp": delta_k2_pp,
            },
            "fisher_exact_greater_p_vs_r02b": {
                "pass1": p_val_p1,
                "pass4": p_val_p4,
                "k2_repl": p_val_k2,
            },
        },
        "by_tier": by_tier,
        "by_seed": by_seed,
        "error_taxonomy": {
            "turn1_anti_cheat_rejections": _rejection_summary(t1_verdicts),
            "turn1_behavioral_telemetry": _behavioral_stats(t1_extracted_flat),
            "turn2_anti_cheat_rejections": _rejection_summary(t2_verdicts),
            "turn2_graph_init_guard_passed": raw["stage3c_eval_telemetry"]["turn2_graph_init_guard_passed"],
            "turn2_tasks": raw["stage3c_eval_telemetry"]["turn2_tasks"],
            "turn2_error_class_histogram": raw["stage3c_eval_telemetry"]["turn2_error_class_histogram"],
        },
        "riccati_hidden_eval": raw["stage3c_eval_telemetry"]["riccati_hidden_eval"],
        "general_capability_retention": ret_m,
        "hardware_and_cost": hw_m,
        "kill_gates": kill_gates,
        "passed_task_ids": {
            "pass1": sorted(t1_pass1_ids),
            "pass4": sorted(t1_pass4_ids),
            "k2_repl": sorted(k2_repl_ids),
            "turn2_rescued": sorted(t2_pass_ids),
        },
    }
    # Second pass: compute exact serialized results.json size and evaluate G10 fail-closed.
    prelim_bytes = len((json.dumps(results, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    results["kill_gates"]["G10_weft_loom_artifact_contract"] = evaluate_g10_artifact_contract(
        REPO_ROOT,
        adapter_volume_paths=raw["adapter_volume_paths"],
        peak_vram_allocated_gb=float(hw_m["peak_vram_allocated_gb"]),
        free_vram_headroom_gb=float(hw_m["free_vram_headroom_gb"]),
        trainable_params=int(sft_m["actgra_init"]["trainable_params"]),
        serialized_results_bytes=prelim_bytes,
    )
    final_bytes = len((json.dumps(results, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    results["kill_gates"]["G10_weft_loom_artifact_contract"] = evaluate_g10_artifact_contract(
        REPO_ROOT,
        adapter_volume_paths=raw["adapter_volume_paths"],
        peak_vram_allocated_gb=float(hw_m["peak_vram_allocated_gb"]),
        free_vram_headroom_gb=float(hw_m["free_vram_headroom_gb"]),
        trainable_params=int(sft_m["actgra_init"]["trainable_params"]),
        serialized_results_bytes=final_bytes,
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Stage-3 Gemma-4-31B raw Modal outputs live in local Lean 4.36.0.")
    parser.add_argument("--modal-raw", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--lean-workers", type=int, default=8)
    args = parser.parse_args()

    raw = json.loads(args.modal_raw.read_text(encoding="utf-8"))
    results = score_stage3_modal_raw(raw, lean_workers=args.lean_workers)
    out_text = json.dumps(results, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if HOST_PATH_RE.search(out_text):
        raise RuntimeError("Host path leak detected in results.json")
    if SECRET_RE.search(out_text):
        raise RuntimeError("Secret pattern detected in results.json")
    if len(out_text.encode("utf-8")) >= 100_000:
        raise RuntimeError(f"results.json exceeds 100 KB ({len(out_text.encode('utf-8'))} B)")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(out_text, encoding="utf-8")
    h = results["headline"]
    kg = results["kill_gates"]
    print(
        json.dumps(
            {
                "status": "SCORED",
                "out_json_bytes": len(out_text.encode("utf-8")),
                "out_json_sha256": hashlib.sha256(out_text.encode("utf-8")).hexdigest(),
                "pass1": f"{h['pass1_passed']}/120 ({h['pass1_rate']*100:.1f}%)",
                "pass4": f"{h['pass4_passed']}/120 ({h['pass4_rate']*100:.1f}%)",
                "k2_repl": f"{h['pass_k2_repl_passed']}/120 ({h['pass_k2_repl_rate']*100:.1f}%)",
                "combined_p4_or_k2": f"{h['combined_pass4_or_k2_passed']}/120",
                "g3_exact_parity": kg["G3_modal_local_lean_parity"]["passed"],
                "cost_usd": results["hardware_and_cost"]["estimated_modal_cost_usd"],
                "gates": {k: v["status"] for k, v in kg.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
