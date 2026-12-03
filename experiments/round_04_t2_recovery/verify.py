"""Deterministic 3x -I -B Verifier for `experiments/round_04_t2_recovery/results.json`.

Checks (zero bare `assert`s so `-O` parity is exact):
  1. Portable JSON integrity: LF-only UTF-8, duplicate-key rejection, `parse_constant`
     (`NaN`/`Infinity`) rejection, finite floats, `< 100 KB`, zero host paths/secrets,
     exact schema & live benchmark fingerprint `5cf85359...` (`120` unseen Pure-Init theorems).
  2. Live CPU execution of ALL 4 R5 suites (`14/14` Lean R5 + `3/3` kernel tripwires,
     `18/18` zero-escape R5, `6/6` Goodhart R5, `7/7` anti-doom R5 with `0` FP) + parity
     against recorded `r5_selfchecks_local`.
  3. Full mathematical re-derivation from raw counts & `passed_task_ids`: all rates,
     Wilson 95% CIs, exact one-sided Fisher p-values vs R02b & R03, task-ID set identities,
     per-tier, per-seed, & per-subfamily (`20`) partitions, Phase-A SFT & Phase-B Online
     GRPO safe-fallback / entry-guard telemetry, retention deltas, error taxonomy, dynamic
     Riccati truncation validity disclosure, NVML energy physics, VRAM headroom, and spend.
  4. Full `G1-G10` kill-gate re-derivation from raw telemetry (raw SFT/GRPO `G5` geometry
     + `eta_cap_per_layer`, `G2` 6-shard line completeness, `G10` exact `results_json_bytes`,
     decoupling verifier integrity exit `0` from honest `G5`/`G9` `FAIL` verdicts, dynamic
     `WEIGHTS=0` repo scan) + `REPORT.md`, `INDEX.md`, `README.md`, and `simulated_submission/`
     parity + anti-overclaim guards.
  5. In-memory R5 fault-injection negative controls (executed by default and via `--test`)
     verifying every trust-path guard fails closed under corruption.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

os.environ["CUDA_VISIBLE_DEVICES"] = ""

EXPECTED_BENCHMARK_FP = "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8"
EXPECTED_MANIFEST_SHA = "938ba7a16eb4a838943f621e3971d76906ac6601ec36a52d7cb1616823d363f3"
TIERS = ("T1", "T2", "T3", "T4")
SEEDS = ("42", "1337", "2026")
HOST_PATH_RE = re.compile("(" + "/" + r"home/[A-Za-z0-9_.-]+|" + "/" + r"Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\)")
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|" + r"ghp" + r"_[A-Za-z0-9]{12,}|" + r"hf" + r"_[A-Za-z0-9]{16,})")
WEIGHT_EXTS = frozenset({".safetensors", ".pt", ".pth", ".bin", ".gguf", ".ckpt", ".slqw", ".slgb", ".slhs", ".npy", ".npz", ".pkl"})


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFY_FAIL: {msg}")


def _int_eq(val: Any, expected: int) -> bool:
    return type(val) is int and val == expected


def _int_gt(val: Any, minimum: int) -> bool:
    return type(val) is int and val > minimum


def _int_ge(val: Any, minimum: int) -> bool:
    return type(val) is int and val >= minimum


def _derive_phase_b_skipped_reason(grpo: Mapping[str, Any]) -> str | None:
    if grpo["steps_completed"] > 0:
        return None
    rs = grpo["online_rollout_stats"]
    if rs["zero_escape_breaches"] > 0:
        return "escape_breach"
    if rs["groups_active"] < 4:
        return "insufficient_active_groups"
    return "time_guard"


def _expected_riccati_validity(ric: Mapping[str, Any]) -> str:
    max_len = ric["truncation_max_length"]
    src = ric["truncation_max_length_source"]
    if src == "emitted_by_launcher":
        non_k1_trunc = ric["non_k1_prompt_truncated_tasks"]
        if not _int_ge(non_k1_trunc, 0):
            raise RuntimeError("VERIFY_FAIL: non_k1_prompt_truncated_tasks must be non-negative int")
        h1_t = ric.get("h1_truncated_count", 0)
        h2_t = ric.get("h2_truncated_count", 0)
        if non_k1_trunc > 0:
            return f"INVALID_TRUNCATION_ARTIFACT_PROMPT_EXCEEDS_{max_len}_TOKENS"
        if h1_t > 0 or h2_t > 0:
            return f"PARTIAL_COMPLETION_TRUNCATED_AT_{max_len}_TOKENS"
        return "VALID"
    if src == "legacy_live_r04_container_default_768_patched_to_2048_post_run":
        if ric["non_k1_prompt_truncated_tasks"] is not None:
            raise RuntimeError("VERIFY_FAIL: legacy R04 must record non_k1_prompt_truncated_tasks=null")
        if max_len == 768 and ric["measured_non_k1_tasks"] > 0 and ric["measured_non_k1_mean_rho_hat"] == 0.0:
            return f"INVALID_TRUNCATION_ARTIFACT_PROMPT_EXCEEDS_{max_len}_TOKENS"
        return "UNMEASURED_TRUNCATION_TELEMETRY"
    raise RuntimeError(f"VERIFY_FAIL: unsupported truncation_max_length_source {src!r}")


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        _check(k not in out, f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _parse_float_finite(tok: str) -> float:
    val = float(tok)
    _check(math.isfinite(val), f"non-finite float {tok!r}")
    return val


def _reject_constant(tok: str) -> Any:
    raise RuntimeError(f"VERIFY_FAIL: forbidden JSON constant {tok!r}")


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


def _parse_strict_json_bytes(raw_bytes: bytes) -> dict[str, Any]:
    _check(b"\r" not in raw_bytes, "CRLF detected in results.json")
    _check(len(raw_bytes) < 100_000, f"results.json exceeds 100 KB ({len(raw_bytes)} B)")
    raw_text = raw_bytes.decode("utf-8", errors="strict")
    _check(HOST_PATH_RE.search(raw_text) is None, "host path leak detected in results.json")
    _check(SECRET_RE.search(raw_text) is None, "secret pattern detected in results.json")
    data: dict[str, Any] = json.loads(
        raw_text,
        object_pairs_hook=_strict_pairs_hook,
        parse_float=_parse_float_finite,
        parse_constant=_reject_constant,
    )
    _check(isinstance(data, dict), "top-level JSON must be object")
    return data


def _count_repo_weight_files(repo_root: Path) -> int:
    count = 0
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in {".git", ".pytest_cache", "__pycache__"})
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() in WEIGHT_EXTS:
                count += 1
    return count


def _check_history_unique(history: Any, steps_completed: int, tag: str) -> None:
    _check(isinstance(history, list), f"{tag} history_sampled must be list")
    if steps_completed == 0:
        _check(len(history) == 0, f"{tag} history_sampled must be empty when steps_completed==0")
        return
    _check(len(history) > 0, f"{tag} history_sampled empty")
    steps = [row.get("step") for row in history]
    _check(all(type(s) is int and s >= 1 for s in steps), f"{tag} history step invalid")
    _check(len(steps) == len(set(steps)) and steps == sorted(steps), f"{tag} history steps duplicate/unsorted")
    _check(steps[-1] == steps_completed, f"{tag} history tail step mismatch")


def _validate_live_env(repo_src: Path, live_fp: str | None) -> None:
    _check(repo_src.is_dir(), f"missing repo src dir {repo_src}")
    if live_fp is not None:
        _check(live_fp == EXPECTED_BENCHMARK_FP, f"live generator benchmark FP drift: {live_fp}")


def _validate_live_r5_results(
    r5_ze: Mapping[str, Any],
    r5_gh: Mapping[str, Any],
    r5_ad: Mapping[str, Any],
    r5_lo: Mapping[str, Any],
) -> None:
    _check(
        r5_ze.get("all_passed") is True
        and r5_ze.get("caught") == 18
        and r5_ze.get("false_negatives") == 0
        and r5_ze.get("healthy_control_false_positives") == 0,
        "live zero-escape R5 suite failed",
    )
    _check(
        r5_gh.get("all_passed") is True
        and r5_gh.get("caught") == 6
        and r5_gh.get("false_negatives") == 0
        and r5_gh.get("healthy_control_false_positives") == 0,
        "live Goodhart R5 suite failed",
    )
    _check(
        r5_ad.get("all_passed") is True
        and r5_ad.get("caught") == 7
        and r5_ad.get("false_positives") == 0,
        "live anti-doom R5 suite failed",
    )
    tw = r5_lo.get("kernel_direct_tripwires") or []
    _check(
        r5_lo.get("all_caught") is True
        and r5_lo.get("caught") == 14
        and r5_lo.get("false_passes") == 0
        and len(tw) == 3
        and all(t.get("caught") is True for t in tw),
        "live Lean 4.36.0 R5 oracle/tripwire suite failed",
    )


def _validate_doc_parity(
    data: Mapping[str, Any],
    report_text: str,
    index_text: str,
    readme_text: str,
    submission_yaml_text: str,
) -> None:
    for doc_name, txt in (
        ("REPORT.md", report_text),
        ("INDEX.md", index_text),
        ("README.md", readme_text),
        ("submission_ft_lean.yaml", submission_yaml_text),
    ):
        _check(
            "\r" not in txt and HOST_PATH_RE.search(txt) is None and SECRET_RE.search(txt) is None,
            f"hygiene failure in {doc_name}",
        )

    h = data["headline"]
    hw = data["hardware_and_cost"]
    nvml = hw["nvml"]
    bt = data["by_tier"]
    bs = data["by_seed"]
    sft = data["phase_a_sft"]
    grpo = data["phase_b_online_grpo"]
    ret = data["general_capability_retention"]
    et = data["error_taxonomy"]
    ric = data["riccati_hidden_eval"]
    kg = data["kill_gates"]
    g1, g2, g4, g8, g10 = (
        kg["G1_zero_anticheat_and_zero_escape"],
        kg["G2_zero_contamination"],
        kg["G4_gemma4_bos_contract"],
        kg["G8_zero_copy_p3_parity"],
        kg["G10_weft_loom_artifact_contract"],
    )
    p1_ci = [round(x * 100.0, 1) for x in h["pass1_wilson_ci95"]]
    p4_ci = [round(x * 100.0, 1) for x in h["pass4_wilson_ci95"]]
    k2_ci = [round(x * 100.0, 1) for x in h["pass_k2_repl_wilson_ci95"]]
    cb_ci = [round(x * 100.0, 1) for x in h["combined_pass4_or_k2_wilson_ci95"]]
    d02 = h["delta_vs_r02b_zs_pp"]
    d03 = h["delta_vs_r03_pp"]
    f03 = h["fisher_exact_greater_p_vs_r03"]
    bt1 = et["turn1_behavioral_telemetry"]
    bench_q = sft["actgra_init"]["actgra_live_module_bench"]["L15_q_proj"]
    rs = grpo["online_rollout_stats"]

    report_needles = (
        f"`{h['pass1_passed']}/120` (`{h['pass1_rate']*100:.1f}%`, `[{p1_ci[0]:.1f}, {p1_ci[1]:.1f}]`)",
        f"`{h['pass4_passed']}/120` (`{h['pass4_rate']*100:.1f}%`, `[{p4_ci[0]:.1f}, {p4_ci[1]:.1f}]`)",
        f"`{h['pass_k2_repl_passed']}/120` (`{h['pass_k2_repl_rate']*100:.1f}%`, `[{k2_ci[0]:.1f}, {k2_ci[1]:.1f}]`, `+{h['turn2_rescued']}`)",
        f"`{h['combined_pass4_or_k2_passed']}/120` (`{h['combined_pass4_or_k2_rate']*100:.1f}%`, `[{cb_ci[0]:.1f}, {cb_ci[1]:.1f}]`)",
        f"`{h['mean_r_lex_turn1']:.4f} -> {h['mean_r_lex_k2_repl']:.4f}`",
        f"`+{d02['pass1_pp']:.2f} pp`",
        f"`+{d02['pass4_pp']:.2f} pp`",
        f"`+{d02['k2_repl_pp']:.2f} pp`",
        f"`{d03['pass1_pp']:+.2f} pp` (`p = {f03['pass1']:.4f}`)",
        f"`{d03['pass4_pp']:+.2f} pp`",
        f"`{d03['k2_repl_pp']:+.2f} pp` (`p = {f03['k2_repl']:.4f}`)",
        f"`p=0.177`",
        "`50/120` (`41.7%`",
        f"`{bt['T1']['pass1_passed']} / {bt['T1']['pass4_passed']} / {bt['T1']['pass_k2_repl_passed']}`",
        f"`{bt['T2']['pass1_passed']} / {bt['T2']['pass4_passed']} / {bt['T2']['pass_k2_repl_passed']}`",
        f"`{bt['T3']['pass1_passed']} / {bt['T3']['pass4_passed']} / {bt['T3']['pass_k2_repl_passed']}`",
        f"`{bt['T4']['pass1_passed']} / {bt['T4']['pass4_passed']} / {bt['T4']['pass_k2_repl_passed']}`",
        f"`{bs['42']['pass1_passed']} / {bs['42']['pass4_passed']} / {bs['42']['pass_k2_repl_passed']}`",
        f"`{bs['1337']['pass1_passed']} / {bs['1337']['pass4_passed']} / {bs['1337']['pass_k2_repl_passed']}`",
        f"`{bs['2026']['pass1_passed']} / {bs['2026']['pass4_passed']} / {bs['2026']['pass_k2_repl_passed']}`",
        f"`{g1['passing_proofs_audited']}/{g1['passing_proofs_zero_escape_passed']}`",
        f"`{g2['scanned_statements']:,}` statements",
        f"`{g4['checked']:,}/{g4['checked']:,}`",
        f"`{sft['loss_start']:.5f} -> {sft['loss_end']:.5f}`",
        f"`{sft['tokens_trained']:,}` tokens",
        f"`{sft['weft_clamp_hits']:,}` `Weft` clamps",
        f"`nullspace_leak = {bench_q['nullspace_leak']:.3e} < 1e-6`",
        "`10,944x`",
        f"`NLL {ret['base_zero_shot']['mean_nll']:.5f} -> {ret['selected_final']['mean_nll']:.5f}`",
        f"`{rs['total_rollouts']}` live online `T=0.7` rollouts",
        f"`{rs['verified_rollouts']}` live Lean-verified on-policy proofs",
        f"`{rs['groups_active']}` active non-zero-variance groups",
        f"`omega = {bt1['uses_omega']}`",
        f"`simp only = {bt1['uses_simp_only']}`",
        f"`Int.le_total = {bt1['uses_le_total']}`",
        f"`Int.mul_nonneg_of_nonpos_of_nonpos = {bt1['uses_mul_nonneg_nonpos']}`",
        f"`Δ={g8['max_abs_diff']:.3e} < 1e-5`",
        f"`{g8['compression_ratio']:.2f}x` tree cut (`{g8['h200_speedup_x']:.2f}x`",
        f"`{g10['results_json_bytes']:,} B < 100 KB`",
        f"`${hw['estimated_modal_cost_usd']:.4f} <= ${hw['budget_cap_usd']:.2f}`",
        f"`{hw['free_vram_headroom_gb']:.3f} GB`",
        f"`nvml_avg_power_w = {nvml['nvml_avg_power_w']:.2f} W`",
        f"`energy_wh_run = {nvml['energy_wh_run']:.4f} Wh`",
        f"`energy_j_per_tok = {nvml['energy_j_per_tok']:.4f} J/tok`",
        "FAIL_PRIMARY_EFFICACY",
        "PASS_SAFE_FALLBACK",
        str(ric["measurement_validity"]),
        "not matched",
        "were exempted from `_is_clean_lean_context(ctx)`",
        "phase_b_online_grpo.time_cutoff_hit` stayed `false`",
        "pre_grpo_entropy_probe` remained `{\"ran\": false}`",
        "Fail-closed `graph_init_guard`: `82/82` passed (`0` rejections)",
        "Turn-1 diagnostic input histogram fed to `K=2` repair",
        *tuple(f"`{sf}`" for sf in sorted(data["by_subfamily"].keys())),
    )
    _check(all(n in report_text for n in report_needles), "REPORT.md table/metric parity mismatch")
    _check(
        "SURPASSING FRONTIER" not in report_text and "Clean Fragment-Free" not in report_text,
        "unqualified overclaim in REPORT.md",
    )

    index_needles = (
        f"pass@4 = {h['pass4_passed']}/120",
        f"p@4\\|K=2 = {h['combined_pass4_or_k2_passed']}/120",
        f"pass@1 = {h['pass1_passed']}/120",
        f"Riccati K=2 REPL = {h['pass_k2_repl_passed']}/120",
        f"`${hw['estimated_modal_cost_usd']:.4f}`",
        f"`{g1['passing_proofs_audited']}/{g1['passing_proofs_zero_escape_passed']}`",
        f"`{hw['free_vram_headroom_gb']:.3f} GB <= 50 GB`",
        "FAIL_PRIMARY_EFFICACY",
        "unmatched-budget",
    )
    _check(all(n in index_text for n in index_needles), "INDEX.md Round-04 parity mismatch")
    _check(
        "beating `DeepSeek-V4.1-Flash`" not in index_text and "fragment-free `QRat`" not in index_text,
        "unqualified frontier/fragment claim in INDEX.md",
    )

    readme_needles = (
        f"1-turn pass@1 {h['pass1_passed']}/120",
        f"new pass@4 {h['pass4_passed']}/120",
        f"p@4\\|K=2 {h['combined_pass4_or_k2_passed']}/120",
        f"2-turn K=2 REPL {h['pass_k2_repl_passed']}/120",
        "unmatched budget",
        "honest G9/G5 FAIL",
    )
    _check(all(n in readme_text for n in readme_needles), "README.md Round-04 parity mismatch")
    _check(
        f'model: "{data["model_id"]}"' in submission_yaml_text
        and "final_review: false" in submission_yaml_text
        and "experiments/round_04_t2_recovery" in submission_yaml_text,
        "simulated_submission/submission_ft_lean.yaml model/draft/Round-04 staging parity mismatch",
    )


def _verify_data_invariants(
    data: Mapping[str, Any],
    *,
    task_meta: Mapping[str, tuple[str, str, str]],
    repo_weight_count: int,
    results_bytes: int,
) -> dict[str, Any]:
    _check(data.get("schema") == "wc_spec.round4_t2_recovery_results.v1", "unexpected schema")
    _check(data.get("experiment_id") == "EXP-HALO-R4-T2-RECOVERY", "unexpected experiment_id")
    _check(data.get("model_id") == "google/gemma-4-31B-it", "unexpected model_id")
    _check(data.get("track") == "ft-gemma", "unexpected track")

    bench = data["benchmark"]
    _check(bench["fingerprint_sha256"] == EXPECTED_BENCHMARK_FP, "benchmark fingerprint mismatch")
    _check(bench["total_theorems"] == 120 and bench["seeds"] == [42, 1337, 2026], "benchmark shape mismatch")
    _check(bench["tiers"] == list(TIERS) and bench["allowed_axioms"] == ["propext", "Quot.sound"], "benchmark meta mismatch")

    r5 = data["r5_selfchecks_local"]
    lo, ze, gh, ad = r5["lean_oracle"], r5["zero_escape_audit"], r5["goodhart_drift"], r5["antidoom_regression"]
    _check(
        lo["all_caught"] is True
        and _int_eq(lo["caught"], 14)
        and _int_eq(lo["total_attacks"], 14)
        and _int_eq(lo["false_passes"], 0)
        and _int_eq(lo["kernel_tripwires_caught"], 3)
        and _int_eq(lo["kernel_tripwires_total"], 3),
        "r5_selfchecks_local.lean_oracle mismatch",
    )
    _check(
        ze["all_passed"] is True
        and _int_eq(ze["caught"], 18)
        and _int_eq(ze["false_negatives"], 0)
        and _int_eq(ze["healthy_control_false_positives"], 0),
        "r5_selfchecks_local.zero_escape_audit mismatch",
    )
    _check(
        gh["all_passed"] is True
        and _int_eq(gh["caught"], 6)
        and _int_eq(gh["false_negatives"], 0)
        and _int_eq(gh["healthy_control_false_positives"], 0),
        "r5_selfchecks_local.goodhart_drift mismatch",
    )
    _check(
        ad["all_passed"] is True
        and _int_eq(ad["caught"], 7)
        and _int_eq(ad["degenerate_loops"], 7)
        and _int_eq(ad["false_positives"], 0)
        and _int_eq(ad["valid_controls"], 5),
        "r5_selfchecks_local.antidoom_regression mismatch",
    )

    # Headline & task-ID set identities
    h = data["headline"]
    pids = data["passed_task_ids"]
    _check(type(h["n"]) is int and h["n"] == 120, "headline.n must be int 120")
    for k in ("pass1", "pass4", "k2_repl", "turn2_rescued"):
        lst = pids[k]
        _check(isinstance(lst, list) and len(lst) == len(set(lst)) and lst == sorted(lst), f"passed_task_ids[{k}] invalid")
        _check(all(tid in task_meta for tid in lst), f"unknown task_id in passed_task_ids[{k}]")
    s_p1, s_p4, s_k2, s_t2 = set(pids["pass1"]), set(pids["pass4"]), set(pids["k2_repl"]), set(pids["turn2_rescued"])
    _check(s_p1.issubset(s_p4), "pass1 must be subset of pass4")
    _check(s_p1.isdisjoint(s_t2) and (s_p1 | s_t2) == s_k2, "k2_repl != pass1 | turn2_rescued (disjoint)")
    s_cb = s_p4 | s_t2

    p1_n, p4_n, rk_n, t2_n, cb_n = len(s_p1), len(s_p4), len(s_k2), len(s_t2), len(s_cb)
    for k, exp in (
        ("pass1_passed", p1_n),
        ("pass4_passed", p4_n),
        ("pass_k2_repl_passed", rk_n),
        ("turn2_rescued", t2_n),
        ("combined_pass4_or_k2_passed", cb_n),
        ("riccati_k1_early_halted", p1_n),
    ):
        _check(_int_eq(h[k], exp), f"headline[{k}] mismatch")
    _check(_int_eq(h["forbidden_axioms_on_passed"], 0), "forbidden axioms on passed proofs must be int 0")
    _check(set(h["observed_axioms_passed"].keys()).issubset({"propext", "Quot.sound"}), "forbidden axiom key in observed_axioms_passed")
    _check(h["pass1_rate"] == round(p1_n / 120.0, 4) and h["pass1_wilson_ci95"] == _wilson_ci95(p1_n, 120), "pass1 rate/CI mismatch")
    _check(h["pass4_rate"] == round(p4_n / 120.0, 4) and h["pass4_wilson_ci95"] == _wilson_ci95(p4_n, 120), "pass4 rate/CI mismatch")
    _check(h["pass_k2_repl_rate"] == round(rk_n / 120.0, 4) and h["pass_k2_repl_wilson_ci95"] == _wilson_ci95(rk_n, 120), "k2 rate/CI mismatch")
    _check(h["combined_pass4_or_k2_rate"] == round(cb_n / 120.0, 4) and h["combined_pass4_or_k2_wilson_ci95"] == _wilson_ci95(cb_n, 120), "combined rate/CI mismatch")
    _check(h["riccati_k1_compute_saved_frac"] == round(p1_n / 120.0, 4), "riccati_k1_compute_saved_frac mismatch")

    # Anchors, deltas, and exact Fisher p-values vs R02b & R03
    r02b = data["r02b_zero_shot_anchor"]
    r03 = data["r03_stage3_anchor"]
    _check(
        r02b["pass1_passed"] == 7 and r02b["pass4_passed"] == 15 and r02b["pass_k2_repl_passed"] == 20,
        "r02b_zero_shot_anchor tampered",
    )
    _check(
        r03["pass1_passed"] == 40 and r03["pass4_passed"] == 44 and r03["pass_k2_repl_passed"] == 53 and r03["by_tier_k2"]["T2"] == 1,
        "r03_stage3_anchor tampered",
    )
    exp_d_r02b = {
        "pass1_pp": round((p1_n - 7) / 1.2, 2),
        "pass4_pp": round((p4_n - 15) / 1.2, 2),
        "k2_repl_pp": round((rk_n - 20) / 1.2, 2),
    }
    _check(h["delta_vs_r02b_zs_pp"] == exp_d_r02b, "delta_vs_r02b_zs_pp mismatch")
    exp_d_r03 = {
        "pass1_pp": round((p1_n - 40) / 1.2, 2),
        "pass4_pp": round((p4_n - 44) / 1.2, 2),
        "k2_repl_pp": round((rk_n - 53) / 1.2, 2),
    }
    _check(h["delta_vs_r03_pp"] == exp_d_r03, "delta_vs_r03_pp mismatch")
    exp_f_r02b = {
        "pass1": _fisher_exact_greater_p(p1_n, 120, 7, 120),
        "pass4": _fisher_exact_greater_p(p4_n, 120, 15, 120),
        "k2_repl": _fisher_exact_greater_p(rk_n, 120, 20, 120),
    }
    _check(h["fisher_exact_greater_p_vs_r02b"] == exp_f_r02b, "fisher_exact_greater_p_vs_r02b mismatch")

    # Per-tier, per-seed, and per-subfamily exact re-derivation from task_meta!
    bt = data["by_tier"]
    for tier in TIERS:
        t_ids = {tid for tid, (tr, _sd, _sf) in task_meta.items() if tr == tier}
        tp1, tp4, trk, tcb = len(t_ids & s_p1), len(t_ids & s_p4), len(t_ids & s_k2), len(t_ids & s_cb)
        row = bt[tier]
        _check(
            row["total"] == 30
            and row["pass1_passed"] == tp1
            and row["pass1_rate"] == round(tp1 / 30.0, 4)
            and row["pass4_passed"] == tp4
            and row["pass4_rate"] == round(tp4 / 30.0, 4)
            and row["pass_k2_repl_passed"] == trk
            and row["pass_k2_repl_rate"] == round(trk / 30.0, 4)
            and row["turn2_rescued"] == trk - tp1
            and row["combined_pass4_or_k2_passed"] == tcb
            and row["delta_pass4_vs_r02b"] == tp4 - r02b["by_tier_pass4"][tier]
            and row["delta_k2_vs_r02b"] == trk - r02b["by_tier_k2"][tier]
            and row["delta_pass1_vs_r03"] == tp1 - r03["by_tier_pass1"][tier]
            and row["delta_k2_vs_r03"] == trk - r03["by_tier_k2"][tier],
            f"by_tier[{tier}] mismatch",
        )
    exp_f_r03 = {
        "pass1": _fisher_exact_greater_p(p1_n, 120, 40, 120),
        "k2_repl": _fisher_exact_greater_p(rk_n, 120, 53, 120),
        "t2_k2": _fisher_exact_greater_p(bt["T2"]["pass_k2_repl_passed"], 30, 1, 30),
    }
    _check(h["fisher_exact_greater_p_vs_r03"] == exp_f_r03, "fisher_exact_greater_p_vs_r03 mismatch")

    bs = data["by_seed"]
    for sd in SEEDS:
        sd_ids = {tid for tid, (_tr, s, _sf) in task_meta.items() if s == sd}
        sp1, sp4, srk, scb = len(sd_ids & s_p1), len(sd_ids & s_p4), len(sd_ids & s_k2), len(sd_ids & s_cb)
        row = bs[sd]
        _check(
            row["total"] == 40
            and row["pass1_passed"] == sp1
            and row["pass4_passed"] == sp4
            and row["pass_k2_repl_passed"] == srk
            and row["turn2_rescued"] == srk - sp1
            and row["combined_pass4_or_k2_passed"] == scb,
            f"by_seed[{sd}] mismatch",
        )

    bsf = data["by_subfamily"]
    all_subs = sorted({sf for _tr, _s, sf in task_meta.values()})
    _check(sorted(bsf.keys()) == all_subs and len(all_subs) == 20, "by_subfamily keys mismatch")
    for sf in all_subs:
        sf_ids = {tid for tid, (_tr, _s, sub) in task_meta.items() if sub == sf}
        row = bsf[sf]
        _check(
            row["total"] == 6
            and row["pass1"] == len(sf_ids & s_p1)
            and row["pass4"] == len(sf_ids & s_p4)
            and row["k2_repl"] == len(sf_ids & s_k2),
            f"by_subfamily[{sf}] mismatch",
        )

    # Phase A SFT, Phase B Online GRPO, & Checkpoint Selection telemetry
    sft = data["phase_a_sft"]
    grpo = data["phase_b_online_grpo"]
    sel = data["checkpoint_selection"]
    _check(
        _int_eq(sft["steps_completed"], 80)
        and _int_eq(sft["target_steps"], 80)
        and _int_eq(sum(sft["tier_seen_in_steps"].values()), 640)
        and _int_eq(sft["skipped_nonfinite_steps"], 0)
        and abs(sft["tok_per_sec"] - round(sft["tokens_trained"] / sft["train_wall_sec"], 1)) <= 0.15,
        "phase_a_sft telemetry mismatch",
    )
    _check_history_unique(sft["history_sampled"], sft["steps_completed"], "phase_a_sft")
    _check_history_unique(grpo["history_sampled"], grpo["steps_completed"], "phase_b_online_grpo")

    r_stats = grpo["online_rollout_stats"]
    _check(
        _int_eq(r_stats["tasks"], 48)
        and _int_eq(r_stats["group_size"], 4)
        and _int_eq(r_stats["total_rollouts"], 192)
        and _int_eq(r_stats["verified_rollouts"] + r_stats["partial_rollouts"] + r_stats["zero_rollouts"], r_stats["total_rollouts"])
        and _int_eq(r_stats["groups_active"] + r_stats["groups_all_pass"] + r_stats["groups_all_fail"], r_stats["tasks"])
        and _int_eq(sum(r_stats["verified_by_tier"].values()), r_stats["verified_rollouts"])
        and _int_eq(sum(r_stats["active_groups_by_tier"].values()), r_stats["groups_active"])
        and _int_eq(r_stats["zero_escape_breaches"], 0),
        "phase_b_online_grpo rollout accounting mismatch",
    )
    exp_skip_reason = _derive_phase_b_skipped_reason(grpo)
    _check(
        grpo["phase_b_skipped_reason"] == exp_skip_reason
        and (
            grpo["time_cutoff_hit"] is True
            or (
                grpo["time_cutoff_hit"] is False
                and grpo["time_cutoff_hit_scope"] == "loop_only_live_r04_entry_guard_patched_post_run"
            )
        )
        and (
            grpo["steps_completed"] > 0
            or (
                grpo["pre_grpo_entropy_probe"]["ran"] is False
                and (
                    grpo["peak_vram_allocated_gb"] is None
                    or grpo.get("peak_vram_allocated_gb_scope") == "carried_over_from_phase_a_sft_no_grpo_steps_run"
                )
            )
        ),
        "phase_b_online_grpo entry-guard/skip telemetry mismatch",
    )
    _check(
        sel["selected_stage"] == h["selected_stage"]
        and sel["selected_stage"] == "sft_fallback"
        and _int_eq(sel["sft_val"]["val_total"], 30)
        and _int_eq(len(sel["sft_val"]["passed_task_ids"]), sel["sft_val"]["val_passed"])
        and _int_eq(sum(sel["sft_val"]["by_tier_passed"].values()), sel["sft_val"]["val_passed"]),
        "checkpoint_selection accounting mismatch",
    )

    # Retention deltas (incl. unexecuted Phase-B retention disclosure)
    ret = data["general_capability_retention"]
    base_r, fin_r = ret["base_zero_shot"], ret["selected_final"]
    _check(
        abs(ret["final_vs_base_nll_delta"] - round(fin_r["mean_nll"] - base_r["mean_nll"], 5)) <= 1e-5
        and abs(ret["final_vs_base_top1_delta_pp"] - round((fin_r["token_top1_acc"] - base_r["token_top1_acc"]) * 100.0, 2)) <= 0.02
        and (
            grpo["steps_completed"] > 0
            or (ret["post_phase_b_online_grpo"]["ran"] is False and ret["grpo_vs_base_top1_delta_pp"] is None)
        ),
        "general_capability_retention delta/skip mismatch",
    )

    # Error taxonomy & dynamic Riccati truncation validity check
    et = data["error_taxonomy"]
    _check(
        _int_eq(et["turn1_behavioral_telemetry"]["samples_analyzed"], 480)
        and _int_eq(et["turn1_behavioral_telemetry"]["mathlib_tactic_hallucinations"], 0)
        and _int_eq(et["turn1_anti_cheat_rejections"]["r1_forbidden_axiom"], 0)
        and _int_eq(et["turn2_anti_cheat_rejections"]["r1_forbidden_axiom"], 0)
        and _int_eq(et["turn2_tasks"], 120 - p1_n)
        and _int_eq(et["turn2_graph_init_guard_passed"], et["turn2_tasks"])
        and _int_eq(sum(et["turn2_error_class_histogram"].values()), et["turn2_tasks"])
        and et["turn1_diagnostic_input_error_class_histogram_scope"]
        == "classifies_turn1_failures_fed_to_k2_repair_not_turn2_failures",
        "error_taxonomy accounting mismatch",
    )
    ric = data["riccati_hidden_eval"]
    _check(
        _int_eq(ric["tasks"], 120)
        and _int_eq(ric["k1_verified_sentinel_count"], p1_n)
        and _int_eq(ric["measured_non_k1_tasks"], 120 - p1_n)
        and _int_eq(sum(ric["reasons"].values()), 120)
        and _int_gt(ric["truncation_max_length"], 0)
        and ric["measurement_validity"] == _expected_riccati_validity(ric),
        "riccati_hidden_eval validity disclosure mismatch",
    )

    # Hardware, VRAM headroom, spend, & NVML energy physics
    hw = data["hardware_and_cost"]
    nvml = hw["nvml"]
    _check(hw["budget_cap_usd"] == 4.5 and hw["estimated_modal_cost_usd"] <= 4.5, "Modal spend exceeded $4.50 cap")
    _check(
        hw["estimated_modal_cost_usd"] == round((hw["container_wall_sec"] / 3600.0) * hw["gpu_hourly_usd"], 4),
        "estimated_modal_cost_usd formula mismatch",
    )
    _check(
        hw["free_vram_headroom_gb"] == round(hw["vram_total_gb"] - hw["peak_vram_allocated_gb"], 3),
        "free_vram_headroom_gb formula mismatch",
    )
    _check(
        nvml["telemetry_complete"] is True
        and _int_ge(nvml["nvml_sample_ok"], 10)
        and _int_eq(nvml["nvml_sample_fail"], 0)
        and abs(nvml["energy_wh_run"] - round(nvml["energy_joules_run"] / 3600.0, 4)) <= 0.001
        and abs(nvml["nvml_avg_power_w"] - round(nvml["energy_joules_run"] / nvml["duration_sec"], 2)) <= 0.05
        and abs(nvml["energy_j_per_tok"] - round(nvml["energy_joules_run"] / nvml["total_tokens_accounted"], 4)) <= 0.001
        and abs(nvml["energy_tok_per_j"] - round(nvml["total_tokens_accounted"] / nvml["energy_joules_run"], 4)) <= 0.001
        and "uncontrollable variables" in nvml["disclaimer"],
        "NVML energy telemetry physics mismatch",
    )

    # Full G1-G10 Kill-Gate Re-Derivation (honest FAILs on G5 & G9 strictly verified!)
    kg = data["kill_gates"]
    g1, g2, g3, g4, g5, g6, g7, g8, g9, g10 = (
        kg["G1_zero_anticheat_and_zero_escape"],
        kg["G2_zero_contamination"],
        kg["G3_modal_local_lean_parity"],
        kg["G4_gemma4_bos_contract"],
        kg["G5_gauge_whitened_actgra_geometry_and_vram"],
        kg["G6_hardened_anti_goodhart_gate"],
        kg["G7_nondestructive_antidoom_guard"],
        kg["G8_zero_copy_p3_parity"],
        kg["G9_round4_t2_recovery_efficacy_and_spend"],
        kg["G10_weft_loom_artifact_contract"],
    )
    _check(
        g1["passed"] is True
        and g1["status"] == "PASS"
        and _int_eq(g1["forbidden_axioms_on_passed"], 0)
        and _int_eq(g1["passing_proofs_audited"], h["observed_axioms_passed"]["propext"])
        and _int_eq(g1["passing_proofs_zero_escape_passed"], h["observed_axioms_passed"]["propext"]),
        "G1 mismatch",
    )
    _check(
        g2["passed"] is True
        and g2["status"] == "PASS"
        and g2["manifest_sha256"] == EXPECTED_MANIFEST_SHA
        and _int_eq(g2["verified_shards"], 8)
        and _int_eq(g2["scanned_training_and_task_shards"], 6)
        and g2["all_6_shards_line_complete"] is True
        and _int_eq(g2["scanned_statements"], 9326)
        and _int_eq(g2["exact_ast_matches"], 0)
        and _int_eq(g2["ngram_13_overlaps"], 0)
        and g2["val_split_disjoint"] is True,
        "G2 mismatch",
    )
    _check(
        g3["passed"] is True
        and g3["exact_100pct_parity"] is True
        and _int_eq(g3["local_pass1"], p1_n)
        and _int_eq(g3["modal_pass1"], p1_n)
        and _int_eq(g3["local_pass4"], p4_n)
        and _int_eq(g3["modal_pass4"], p4_n)
        and _int_eq(g3["local_k2_repl"], rk_n)
        and _int_eq(g3["modal_k2_repl"], rk_n),
        "G3 parity mismatch",
    )
    _check(
        g4["passed"] is True and _int_gt(g4["checked"], 0) and _int_eq(g4["violations"], 0),
        "G4 BOS contract mismatch",
    )

    cfg = data["config"]
    act_init = sft["actgra_init"]
    live_bench = act_init["actgra_live_module_bench"]
    bench_q = live_bench["L15_q_proj"]
    act_reds = [float(v["activation_reduction_pct"]) for v in live_bench.values() if "activation_reduction_pct" in v]
    exp_min_act_red = round(min(act_reds), 2) if act_reds else 0.0
    grpo_ran_steps = grpo["steps_completed"] > 0
    exp_max_qr = max(float(sft["max_qr_orth_err"]), float(grpo["max_qr_orth_err"]) if grpo_ran_steps else 0.0)
    exp_max_leak = max(float(sft["max_nullspace_leak"]), float(grpo["max_nullspace_leak"]) if grpo_ran_steps else 0.0)
    exp_max_rcos = max(float(sft["max_radial_cos"]), float(grpo["max_radial_cos"]) if grpo_ran_steps else 0.0)
    exp_eta_cap = round(float(cfg["weft_eta_max"]) / float(act_init["adapted_layers"]), 8)
    exp_sft_eta_ok = bool(
        abs(float(sft["eta_cap_per_layer"]) - exp_eta_cap) <= 1e-9
        and float(sft["max_eta_post"]) <= float(sft["eta_cap_per_layer"]) + 1e-9
    )
    exp_grpo_eta_ok = (not grpo_ran_steps) or bool(
        abs(float(grpo["eta_cap_per_layer"]) - exp_eta_cap) <= 1e-9
        and float(grpo["max_eta_post"]) <= float(grpo["eta_cap_per_layer"]) + 1e-9
    )
    exp_bench_q_ok = bool(float(bench_q["nullspace_leak"]) < 1e-6 and float(bench_q["qr_orth_err"]) < 1e-6)
    exp_sft_hist_ok = bool(
        float(act_init["init_max_qr_orth_err"]) <= float(sft["max_qr_orth_err"])
        and float(act_init["init_max_nullspace_leak"]) <= float(sft["max_nullspace_leak"])
        and all(
            float(row["qr_err"]) <= float(sft["max_qr_orth_err"])
            and float(row["leak"]) <= float(sft["max_nullspace_leak"])
            and float(row["eta"]) <= float(sft["max_eta_post"]) + 1e-12
            for row in sft["history_sampled"]
        )
    )
    exp_g5_geom = bool(
        _int_eq(act_init["non_lm_trainable"], 0)
        and _int_eq(act_init["frozen_l0_9_trainable"], 0)
        and _int_eq(act_init["henrici_kv_l15plus_trainable"], 0)
        and exp_max_qr < 1e-6
        and exp_max_leak < 1e-6
        and exp_max_rcos < 1e-6
        and exp_bench_q_ok
        and exp_sft_eta_ok
        and exp_grpo_eta_ok
        and exp_sft_hist_ok
        and exp_min_act_red >= 70.0
    )
    exp_g5_vram = bool(hw["free_vram_headroom_gb"] > 50.0 and nvml["telemetry_complete"] is True)
    exp_g5_pass = exp_g5_geom and exp_g5_vram
    _check(
        g5["max_qr_orth_err"] == exp_max_qr
        and g5["max_nullspace_leak"] == exp_max_leak
        and g5["max_radial_cos"] == exp_max_rcos
        and g5["min_activation_reduction_pct"] == exp_min_act_red
        and g5["peak_vram_allocated_gb"] == hw["peak_vram_allocated_gb"]
        and g5["free_vram_headroom_gb"] == hw["free_vram_headroom_gb"]
        and g5["nvml_telemetry_complete"] is nvml["telemetry_complete"]
        and g5["bench_l15_q_proj_fp64_passed"] is exp_bench_q_ok
        and g5["geometry_passed"] is exp_g5_geom
        and g5["vram_headroom_passed"] is exp_g5_vram
        and g5["passed"] is exp_g5_pass
        and g5["status"] == ("PASS" if exp_g5_pass else "FAIL"),
        "G5 raw SFT/GRPO re-derivation mismatch",
    )
    _check(
        g6["passed"] is True
        and g6["status"] == "PASS_SAFE_FALLBACK"
        and g6["selected_stage"] == "sft_fallback"
        and g6["phase_b_skipped_reason"] == exp_skip_reason
        and _int_eq(g6["online_grpo_steps"], 0)
        and _int_eq(grpo["steps_completed"], 0)
        and g6["goodhart_halted"] is False,
        "G6 safe-fallback mismatch",
    )
    _check(
        g7["passed"] is True
        and _int_eq(g7["r5_valid_fp"], 0)
        and _int_eq(g7["live_eval_fp_on_verified"], 0)
        and _int_eq(g7["live_eval_proofs_checked"], 480 + et["turn2_tasks"]),
        "G7 anti-doom mismatch",
    )
    _check(
        g8["passed"] is True
        and g8["track_mode_opt_rejected"] is True
        and g8["data_ptr_equal"] is True
        and g8["stride0_zero"] is True
        and _int_eq(g8["bytes_copied"], 0)
        and g8["max_abs_diff"] < 1e-5
        and g8["bench_scope"] == "standalone_synthetic_kv_bench_not_grpo_forward",
        "G8 P3 parity mismatch",
    )

    exp_t2_ok = bt["T2"]["pass_k2_repl_passed"] >= 10
    exp_p1_ok = p1_n >= 46
    exp_k2_ok = rk_n >= 60
    ret_drop = round(max(0.0, -ret["final_vs_base_top1_delta_pp"]), 3)
    exp_ret_ok = ret_drop < 2.0
    exp_cost_ok = hw["estimated_modal_cost_usd"] <= 4.5
    exp_g9_pass = exp_t2_ok and exp_p1_ok and exp_k2_ok and exp_ret_ok and exp_cost_ok
    _check(
        g9["t2_k2_threshold_met"] is exp_t2_ok
        and g9["t2_k2_passed"] == bt["T2"]["pass_k2_repl_passed"]
        and g9["pass1_threshold_met"] is exp_p1_ok
        and g9["pass1_passed"] == p1_n
        and g9["k2_threshold_met"] is exp_k2_ok
        and g9["pass_k2_repl_passed"] == rk_n
        and g9["retention_threshold_met"] is exp_ret_ok
        and g9["general_capability_top1_drop_pp"] == ret_drop
        and g9["spend_cap_met"] is exp_cost_ok
        and g9["primary_efficacy_passed"] is exp_g9_pass
        and g9["status"] == ("PASS_PRIMARY_ARM2_DEFERRED" if exp_g9_pass else "FAIL_PRIMARY_EFFICACY")
        and g9["actgra_superiority_claimed"] is False
        and g9["fisher_p_k2_vs_r02b"] == exp_f_r02b["k2_repl"]
        and g9["fisher_p_t2_k2_vs_r03"] == exp_f_r03["t2_k2"],
        "G9 re-derivation mismatch",
    )
    _check(
        g10["passed"] is True
        and g10["status"] == "PASS"
        and _int_eq(g10["weights_in_git"], 0)
        and _int_eq(repo_weight_count, 0)
        and g10["adapter_paths_valid"] is True
        and g10["adapter_offloaded_ok"] is True
        and g10["submission_readiness_passed"] is True
        and _int_eq(g10["results_json_bytes"], results_bytes)
        and g10["results_json_under_100kb"] is True,
        "G10 artifact contract mismatch",
    )

    return {
        "selected_stage": sel["selected_stage"],
        "pass1": f"{p1_n}/120 ({h['pass1_rate']*100:.1f}%)",
        "pass4": f"{p4_n}/120 ({h['pass4_rate']*100:.1f}%)",
        "k2_repl": f"{rk_n}/120 ({h['pass_k2_repl_rate']*100:.1f}%)",
        "combined_p4_or_k2": f"{cb_n}/120 ({h['combined_pass4_or_k2_rate']*100:.1f}%)",
        "t2_breakdown": f"p1={bt['T2']['pass1_passed']}/30 p4={bt['T2']['pass4_passed']}/30 k2={bt['T2']['pass_k2_repl_passed']}/30 union={bt['T2']['combined_pass4_or_k2_passed']}/30",
        "g5_status": g5["status"],
        "g6_status": g6["status"],
        "g9_status": g9["status"],
        "g10_status": g10["status"],
        "modal_cost_usd": hw["estimated_modal_cost_usd"],
    }


def run_in_memory_r5_controls(
    raw_bytes: bytes,
    data: dict[str, Any],
    *,
    task_meta: Mapping[str, tuple[str, str, str]],
    report_text: str,
    index_text: str,
    readme_text: str,
    submission_yaml_text: str,
) -> int:
    """In-memory R5 negative controls verifying every fail-closed guard rejects corruption."""

    def _expect_fail(label: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except RuntimeError:
            return
        raise RuntimeError(f"R5_CONTROL_SURVIVED: {label}")

    # 1. Raw bytes / strict JSON parser controls
    _expect_fail("crlf_bytes", lambda: _parse_strict_json_bytes(raw_bytes.replace(b"\n", b"\r\n", 1)))
    _expect_fail("exact_100kb_boundary", lambda: _parse_strict_json_bytes(raw_bytes + b" " * (100_000 - len(raw_bytes))))
    _expect_fail("host_path_leak", lambda: _parse_strict_json_bytes(b'{"p":"/' + b'home/alice/x"}'))
    _expect_fail("secret_leak", lambda: _parse_strict_json_bytes(b'{"k":"' + b'hf' + b'_1234567890abcdef1234"}'))
    _expect_fail("dup_key", lambda: _parse_strict_json_bytes(b'{"a":1,"a":2}'))
    _expect_fail("inf_float", lambda: _parse_strict_json_bytes(b'{"x":1e999}'))
    _expect_fail("nan_const", lambda: _parse_strict_json_bytes(b'{"x":NaN}'))
    _expect_fail("non_dict_top", lambda: _parse_strict_json_bytes(b"[1,2,3]"))

    # 2. Live env & R5 suite controls
    _expect_fail("missing_repo_src", lambda: _validate_live_env(Path(__file__).resolve().parent / "__missing_src__", None))
    _expect_fail("live_fp_drift", lambda: _validate_live_env(Path(__file__).resolve().parents[2] / "src", "0" * 64))
    good_ze = {"all_passed": True, "caught": 18, "false_negatives": 0, "healthy_control_false_positives": 0}
    good_gh = {"all_passed": True, "caught": 6, "false_negatives": 0, "healthy_control_false_positives": 0}
    good_ad = {"all_passed": True, "caught": 7, "false_positives": 0}
    good_lo = {"all_caught": True, "caught": 14, "false_passes": 0, "kernel_direct_tripwires": [{"caught": True}] * 3}
    _expect_fail("live_ze_fail", lambda: _validate_live_r5_results({**good_ze, "caught": 17}, good_gh, good_ad, good_lo))
    _expect_fail("live_gh_fail", lambda: _validate_live_r5_results(good_ze, {**good_gh, "false_negatives": 1}, good_ad, good_lo))
    _expect_fail("live_ad_fail", lambda: _validate_live_r5_results(good_ze, good_gh, {**good_ad, "false_positives": 1}, good_lo))
    _expect_fail("live_lo_fail", lambda: _validate_live_r5_results(good_ze, good_gh, good_ad, {**good_lo, "caught": 13}))

    # 3. Document parity & anti-overclaim controls
    _expect_fail("doc_crlf", lambda: _validate_doc_parity(data, report_text + "\r", index_text, readme_text, submission_yaml_text))
    _expect_fail("report_drift", lambda: _validate_doc_parity(data, report_text.replace("60/120", "59/120"), index_text, readme_text, submission_yaml_text))
    _expect_fail("report_overclaim", lambda: _validate_doc_parity(data, report_text + "\nSURPASSING FRONTIER\n", index_text, readme_text, submission_yaml_text))
    _expect_fail("report_frag_overclaim", lambda: _validate_doc_parity(data, report_text + "\nClean Fragment-Free\n", index_text, readme_text, submission_yaml_text))
    _expect_fail("index_drift", lambda: _validate_doc_parity(data, report_text, index_text.replace("51/120", "50/120"), readme_text, submission_yaml_text))
    _expect_fail("index_overclaim", lambda: _validate_doc_parity(data, report_text, index_text + "\nbeating `DeepSeek-V4.1-Flash`\n", readme_text, submission_yaml_text))
    _expect_fail("readme_drift", lambda: _validate_doc_parity(data, report_text, index_text, readme_text.replace("honest G9/G5 FAIL", "G9 PASS"), submission_yaml_text))
    _expect_fail("sub_yaml_drift", lambda: _validate_doc_parity(data, report_text, index_text, readme_text, submission_yaml_text.replace("31B", "E4B")))
    _expect_fail("sub_yaml_missing_r04", lambda: _validate_doc_parity(data, report_text, index_text, readme_text, submission_yaml_text.replace("experiments/round_04_t2_recovery", "experiments/other")))

    # 4. Data invariant & G1-G10 controls
    def _mut(mutator: Callable[[dict[str, Any]], None], *, weight_cnt: int = 0, res_bytes: int | None = None) -> None:
        d = copy.deepcopy(data)
        mutator(d)
        _verify_data_invariants(
            d,
            task_meta=task_meta,
            repo_weight_count=weight_cnt,
            results_bytes=len(raw_bytes) if res_bytes is None else res_bytes,
        )

    def _mut_bad_pids_subset(d: dict[str, Any]) -> None:
        # Swap a pass1 task out of pass4 and replace with a non-pass4 task while updating
        # downstream tier/seed/subfamily counts so ONLY s_p1.issubset(s_p4) catches the breach.
        p1_tid = d["passed_task_ids"]["pass1"][0]
        p4_set = set(d["passed_task_ids"]["pass4"])
        alt_tid = next(tid for tid in sorted(task_meta) if tid not in p4_set)
        p4_new = sorted((p4_set - {p1_tid}) | {alt_tid})
        d["passed_task_ids"]["pass4"] = p4_new
        s_t2 = set(d["passed_task_ids"]["turn2_rescued"])
        s_cb = set(p4_new) | s_t2
        for tier in TIERS:
            t_ids = {tid for tid, (tr, _sd, _sf) in task_meta.items() if tr == tier}
            d["by_tier"][tier]["pass4_passed"] = len(t_ids & set(p4_new))
            d["by_tier"][tier]["pass4_rate"] = round(len(t_ids & set(p4_new)) / 30.0, 4)
            d["by_tier"][tier]["combined_pass4_or_k2_passed"] = len(t_ids & s_cb)
            d["by_tier"][tier]["delta_pass4_vs_r02b"] = len(t_ids & set(p4_new)) - d["r02b_zero_shot_anchor"]["by_tier_pass4"][tier]
        for sd in SEEDS:
            sd_ids = {tid for tid, (_tr, s, _sf) in task_meta.items() if s == sd}
            d["by_seed"][sd]["pass4_passed"] = len(sd_ids & set(p4_new))
            d["by_seed"][sd]["combined_pass4_or_k2_passed"] = len(sd_ids & s_cb)
        for sf, row in d["by_subfamily"].items():
            sf_ids = {tid for tid, (_tr, _s, sub) in task_meta.items() if sub == sf}
            row["pass4"] = len(sf_ids & set(p4_new))
        d["headline"]["combined_pass4_or_k2_passed"] = len(s_cb)
        d["headline"]["combined_pass4_or_k2_rate"] = round(len(s_cb) / 120.0, 4)
        d["headline"]["combined_pass4_or_k2_wilson_ci95"] = _wilson_ci95(len(s_cb), 120)

    def _mut_bad_k2_disjoint(d: dict[str, Any]) -> None:
        # Add an already-pass1 task into turn2_rescued (leaving s_p1 | s_t2 == s_k2 unchanged)
        # and update headline.turn2_rescued so ONLY s_p1.isdisjoint(s_t2) catches the breach.
        p1_tid = d["passed_task_ids"]["pass1"][0]
        d["passed_task_ids"]["turn2_rescued"] = sorted(set(d["passed_task_ids"]["turn2_rescued"]) | {p1_tid})
        d["headline"]["turn2_rescued"] = len(d["passed_task_ids"]["turn2_rescued"])

    def _mut_bad_unknown_tid(d: dict[str, Any]) -> None:
        # Append an unknown task_id to pass4 (leaves all task_meta tier/seed/subfamily intersections unchanged!)
        # and update headline/G3/G9 aggregate counts so ONLY `tid in task_meta` catches the unknown ID.
        p4_new = sorted(set(d["passed_task_ids"]["pass4"]) | {"fresh_s999_T1_00"})
        d["passed_task_ids"]["pass4"] = p4_new
        p4_n = len(p4_new)
        s_cb = set(p4_new) | set(d["passed_task_ids"]["turn2_rescued"])
        cb_n = len(s_cb)
        d["headline"]["pass4_passed"] = p4_n
        d["headline"]["pass4_rate"] = round(p4_n / 120.0, 4)
        d["headline"]["pass4_wilson_ci95"] = _wilson_ci95(p4_n, 120)
        d["headline"]["combined_pass4_or_k2_passed"] = cb_n
        d["headline"]["combined_pass4_or_k2_rate"] = round(cb_n / 120.0, 4)
        d["headline"]["combined_pass4_or_k2_wilson_ci95"] = _wilson_ci95(cb_n, 120)
        d["headline"]["delta_vs_r02b_zs_pp"]["pass4_pp"] = round((p4_n - 15) / 1.2, 2)
        d["headline"]["delta_vs_r03_pp"]["pass4_pp"] = round((p4_n - 44) / 1.2, 2)
        d["headline"]["fisher_exact_greater_p_vs_r02b"]["pass4"] = _fisher_exact_greater_p(p4_n, 120, 15, 120)
        d["kill_gates"]["G3_modal_local_lean_parity"]["local_pass4"] = p4_n
        d["kill_gates"]["G3_modal_local_lean_parity"]["modal_pass4"] = p4_n

    def _mut_bad_cost_formula(d: dict[str, Any]) -> None:
        d["hardware_and_cost"]["estimated_modal_cost_usd"] = 3.9999
        d["kill_gates"]["G9_round4_t2_recovery_efficacy_and_spend"]["estimated_modal_cost_usd"] = 3.9999

    def _mut_bad_vram_formula(d: dict[str, Any]) -> None:
        d["hardware_and_cost"]["free_vram_headroom_gb"] = 45.0
        d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"]["free_vram_headroom_gb"] = 45.0

    def _mut_bad_riccati_2048_false_invalid(d: dict[str, Any]) -> None:
        r = d["riccati_hidden_eval"]
        r["truncation_max_length"] = 2048
        r["truncation_max_length_source"] = "emitted_by_launcher"
        r["non_k1_prompt_truncated_tasks"] = 0
        r["measurement_validity"] = "INVALID_TRUNCATION_ARTIFACT_PROMPT_EXCEEDS_768_TOKENS"

    def _mut_bad_riccati_2048_trunc_valid(d: dict[str, Any]) -> None:
        r = d["riccati_hidden_eval"]
        r["truncation_max_length"] = 2048
        r["truncation_max_length_source"] = "emitted_by_launcher"
        r["non_k1_prompt_truncated_tasks"] = 4
        r["measurement_validity"] = "VALID"

    def _mut_bad_riccati_2048_neg_trunc(d: dict[str, Any]) -> None:
        r = d["riccati_hidden_eval"]
        r["truncation_max_length"] = 2048
        r["truncation_max_length_source"] = "emitted_by_launcher"
        r["non_k1_prompt_truncated_tasks"] = -1
        r["measurement_validity"] = "VALID"

    def _mut_bad_riccati_2048_partial_valid(d: dict[str, Any]) -> None:
        r = d["riccati_hidden_eval"]
        r["truncation_max_length"] = 2048
        r["truncation_max_length_source"] = "emitted_by_launcher"
        r["non_k1_prompt_truncated_tasks"] = 0
        r["h1_truncated_count"] = 2
        r["measurement_validity"] = "VALID"

    def _mut_bad_riccati_legacy_nonnull_trunc(d: dict[str, Any]) -> None:
        d["riccati_hidden_eval"]["non_k1_prompt_truncated_tasks"] = 0

    _expect_fail(
        "phase_b_active_steps_not_time_guard",
        lambda: _check(
            _derive_phase_b_skipped_reason(
                {"steps_completed": 2, "online_rollout_stats": {"zero_escape_breaches": 0, "groups_active": 7}}
            )
            == "time_guard",
            "active steps must not classify as time_guard",
        ),
    )

    def _mut_bad_g5_sft_qr_synced(d: dict[str, Any]) -> None:
        d["phase_a_sft"]["max_qr_orth_err"] = 1.0
        d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"]["max_qr_orth_err"] = 1.0

    def _mut_bad_g5_sft_leak_synced(d: dict[str, Any]) -> None:
        d["phase_a_sft"]["max_nullspace_leak"] = 1e-4
        d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"]["max_nullspace_leak"] = 1e-4

    def _mut_bad_g5_sft_rcos_synced(d: dict[str, Any]) -> None:
        d["phase_a_sft"]["max_radial_cos"] = 1e-4
        d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"]["max_radial_cos"] = 1e-4

    def _mut_bad_g5_act_red_synced(d: dict[str, Any]) -> None:
        d["phase_a_sft"]["actgra_init"]["actgra_live_module_bench"]["L15_q_proj"]["activation_reduction_pct"] = 50.0
        d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"]["min_activation_reduction_pct"] = 50.0

    data_mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("bad_schema", lambda d: d.__setitem__("schema", "bad.v0")),
        ("bad_exp_id", lambda d: d.__setitem__("experiment_id", "EXP-WRONG")),
        ("bad_model_id", lambda d: d.__setitem__("model_id", "google/gemma-4-E4B-it")),
        ("bad_track", lambda d: d.__setitem__("track", "opt-gemma")),
        ("bad_bench_fp", lambda d: d["benchmark"].__setitem__("fingerprint_sha256", "0" * 64)),
        ("bad_bench_seeds", lambda d: d["benchmark"].__setitem__("seeds", [42, 1337, 2025])),
        ("bad_bench_axioms", lambda d: d["benchmark"].__setitem__("allowed_axioms", ["propext"])),
        ("bad_r5_lo", lambda d: d["r5_selfchecks_local"]["lean_oracle"].__setitem__("caught", 13)),
        ("bad_r5_ze", lambda d: d["r5_selfchecks_local"]["zero_escape_audit"].__setitem__("caught", 17)),
        ("bad_r5_gh", lambda d: d["r5_selfchecks_local"]["goodhart_drift"].__setitem__("false_negatives", 1)),
        ("bad_r5_ad", lambda d: d["r5_selfchecks_local"]["antidoom_regression"].__setitem__("false_positives", 1)),
        ("bad_headline_n", lambda d: d["headline"].__setitem__("n", 119)),
        ("bad_float_count", lambda d: d["headline"].__setitem__("riccati_k1_early_halted", 38.0)),
        ("bad_headline_forb_ax", lambda d: d["headline"].__setitem__("forbidden_axioms_on_passed", 1)),
        ("bad_axiom_smuggle", lambda d: d["headline"]["observed_axioms_passed"].__setitem__("Classical.choice", 1)),
        ("bad_rate", lambda d: d["headline"].__setitem__("pass1_rate", 0.35)),
        ("bad_wilson", lambda d: d["headline"].__setitem__("pass4_wilson_ci95", [0.1, 0.2])),
        ("bad_k2_rate", lambda d: d["headline"].__setitem__("pass_k2_repl_rate", 0.5)),
        ("bad_cb_rate", lambda d: d["headline"].__setitem__("combined_pass4_or_k2_rate", 0.51)),
        ("bad_k1_saved_frac", lambda d: d["headline"].__setitem__("riccati_k1_compute_saved_frac", 0.5)),
        ("bad_r02b_anchor", lambda d: d["r02b_zero_shot_anchor"].__setitem__("pass1_passed", 8)),
        ("bad_r03_anchor", lambda d: d["r03_stage3_anchor"].__setitem__("pass1_passed", 41)),
        ("bad_delta_r02b", lambda d: d["headline"]["delta_vs_r02b_zs_pp"].__setitem__("pass1_pp", 20.0)),
        ("bad_delta_r03", lambda d: d["headline"]["delta_vs_r03_pp"].__setitem__("k2_repl_pp", 5.0)),
        ("bad_fisher_r02b", lambda d: d["headline"]["fisher_exact_greater_p_vs_r02b"].__setitem__("k2_repl", 0.05)),
        ("bad_fisher_r03", lambda d: d["headline"]["fisher_exact_greater_p_vs_r03"].__setitem__("t2_k2", 0.01)),
        ("bad_pids_unsorted", lambda d: d["passed_task_ids"].__setitem__("pass1", list(reversed(d["passed_task_ids"]["pass1"])))),
        ("bad_unknown_tid", _mut_bad_unknown_tid),
        ("bad_pids_subset", _mut_bad_pids_subset),
        ("bad_k2_disjoint", _mut_bad_k2_disjoint),
        ("bad_by_tier", lambda d: d["by_tier"]["T2"].__setitem__("pass4_rate", 0.99)),
        ("bad_by_seed", lambda d: d["by_seed"]["42"].__setitem__("pass1_passed", 12)),
        ("bad_by_subfamily_keys", lambda d: d["by_subfamily"].__setitem__("fake_sub", {"tier": "T1", "total": 6, "pass1": 0, "pass4": 0, "k2_repl": 0})),
        ("bad_by_subfamily", lambda d: d["by_subfamily"]["t2_qrat_add_comm"].__setitem__("pass4", 6)),
        ("bad_sft_tel", lambda d: d["phase_a_sft"].__setitem__("tok_per_sec", 999.0)),
        ("bad_sft_hist_not_list", lambda d: d["phase_a_sft"].__setitem__("history_sampled", "bad")),
        ("bad_sft_hist_empty", lambda d: d["phase_a_sft"].__setitem__("history_sampled", [])),
        ("bad_sft_hist_step0", lambda d: d["phase_a_sft"]["history_sampled"][0].__setitem__("step", 0)),
        ("bad_sft_hist_dup", lambda d: d["phase_a_sft"]["history_sampled"].append(copy.deepcopy(d["phase_a_sft"]["history_sampled"][-1]))),
        ("bad_sft_hist_tail", lambda d: d["phase_a_sft"]["history_sampled"][-1].__setitem__("step", 81)),
        ("bad_grpo_hist_nonempty", lambda d: d["phase_b_online_grpo"].__setitem__("history_sampled", [{"step": 1}])),
        ("bad_grpo_rollout_sum", lambda d: d["phase_b_online_grpo"]["online_rollout_stats"].__setitem__("zero_rollouts", 16)),
        ("bad_grpo_skip_reason", lambda d: d["phase_b_online_grpo"].__setitem__("phase_b_skipped_reason", "insufficient_active_groups")),
        ("bad_grpo_time_scope", lambda d: d["phase_b_online_grpo"].__setitem__("time_cutoff_hit_scope", "loop_and_entry_guard")),
        ("bad_grpo_ent_probe_ran", lambda d: d["phase_b_online_grpo"]["pre_grpo_entropy_probe"].__setitem__("ran", True)),
        ("bad_grpo_vram_scope", lambda d: d["phase_b_online_grpo"].__setitem__("peak_vram_allocated_gb_scope", "measured")),
        ("bad_sel_stage", lambda d: d["checkpoint_selection"].__setitem__("selected_stage", "online_grpo")),
        ("bad_retention", lambda d: d["general_capability_retention"].__setitem__("final_vs_base_nll_delta", 0.0)),
        ("bad_retention_grpo_ran", lambda d: d["general_capability_retention"]["post_phase_b_online_grpo"].__setitem__("ran", True)),
        ("bad_retention_grpo_delta", lambda d: d["general_capability_retention"].__setitem__("grpo_vs_base_top1_delta_pp", 0.21)),
        ("bad_error_tax", lambda d: d["error_taxonomy"].__setitem__("turn2_graph_init_guard_passed", 81)),
        ("bad_error_tax_forb_ax", lambda d: d["error_taxonomy"]["turn1_anti_cheat_rejections"].__setitem__("r1_forbidden_axiom", 1)),
        ("bad_error_tax_hist_scope", lambda d: d["error_taxonomy"].__setitem__("turn1_diagnostic_input_error_class_histogram_scope", "turn2_only")),
        ("bad_riccati_validity", lambda d: d["riccati_hidden_eval"].__setitem__("measurement_validity", "VALID")),
        ("bad_riccati_max_len", lambda d: d["riccati_hidden_eval"].__setitem__("truncation_max_length", 0)),
        ("bad_riccati_2048_false_invalid", _mut_bad_riccati_2048_false_invalid),
        ("bad_riccati_2048_trunc_valid", _mut_bad_riccati_2048_trunc_valid),
        ("bad_riccati_2048_neg_trunc", _mut_bad_riccati_2048_neg_trunc),
        ("bad_riccati_2048_partial_valid", _mut_bad_riccati_2048_partial_valid),
        ("bad_riccati_legacy_nonnull_trunc", _mut_bad_riccati_legacy_nonnull_trunc),
        ("bad_riccati_unknown_src", lambda d: d["riccati_hidden_eval"].__setitem__("truncation_max_length_source", "bogus")),
        ("bad_budget_cap", lambda d: d["hardware_and_cost"].__setitem__("budget_cap_usd", 5.0)),
        ("bad_cost_formula", _mut_bad_cost_formula),
        ("bad_vram_formula", _mut_bad_vram_formula),
        ("bad_nvml_physics", lambda d: d["hardware_and_cost"]["nvml"].__setitem__("energy_wh_run", 100.0)),
        ("bad_g1", lambda d: d["kill_gates"]["G1_zero_anticheat_and_zero_escape"].__setitem__("passing_proofs_audited", 137)),
        ("bad_g2", lambda d: d["kill_gates"]["G2_zero_contamination"].__setitem__("exact_ast_matches", 1)),
        ("bad_g2_bool_zero", lambda d: d["kill_gates"]["G2_zero_contamination"].__setitem__("exact_ast_matches", False)),
        ("bad_g2_lines_incomplete", lambda d: d["kill_gates"]["G2_zero_contamination"].__setitem__("all_6_shards_line_complete", False)),
        ("bad_g3", lambda d: d["kill_gates"]["G3_modal_local_lean_parity"].__setitem__("exact_100pct_parity", False)),
        ("bad_g4", lambda d: d["kill_gates"]["G4_gemma4_bos_contract"].__setitem__("violations", 1)),
        ("bad_g4_bool_checked", lambda d: d["kill_gates"]["G4_gemma4_bos_contract"].__setitem__("checked", True)),
        ("bad_g5_false_pass", lambda d: d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"].__setitem__("passed", True)),
        ("bad_g5_max_qr_drift", lambda d: d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"].__setitem__("max_qr_orth_err", 1e-9)),
        ("bad_g5_sft_qr", _mut_bad_g5_sft_qr_synced),
        ("bad_g5_sft_leak", _mut_bad_g5_sft_leak_synced),
        ("bad_g5_sft_rcos", _mut_bad_g5_sft_rcos_synced),
        ("bad_g5_sft_eta_post", lambda d: d["phase_a_sft"].__setitem__("max_eta_post", 0.04)),
        ("bad_g5_sft_eta_cap", lambda d: d["phase_a_sft"].__setitem__("eta_cap_per_layer", 0.04)),
        ("bad_g5_sft_hist_leak", lambda d: d["phase_a_sft"]["history_sampled"][-1].__setitem__("leak", 5e-8)),
        ("bad_g5_bench_leak", lambda d: d["phase_a_sft"]["actgra_init"]["actgra_live_module_bench"]["L15_q_proj"].__setitem__("nullspace_leak", 1e-4)),
        ("bad_g5_bench_qr", lambda d: d["phase_a_sft"]["actgra_init"]["actgra_live_module_bench"]["L15_q_proj"].__setitem__("qr_orth_err", 1e-4)),
        ("bad_g5_act_red", _mut_bad_g5_act_red_synced),
        ("bad_g5_non_lm", lambda d: d["phase_a_sft"]["actgra_init"].__setitem__("non_lm_trainable", 1)),
        ("bad_g5_non_lm_bool", lambda d: d["phase_a_sft"]["actgra_init"].__setitem__("non_lm_trainable", False)),
        ("bad_g5_frozen_l0_9", lambda d: d["phase_a_sft"]["actgra_init"].__setitem__("frozen_l0_9_trainable", 1)),
        ("bad_g5_henrici", lambda d: d["phase_a_sft"]["actgra_init"].__setitem__("henrici_kv_l15plus_trainable", 1)),
        ("bad_g6", lambda d: d["kill_gates"]["G6_hardened_anti_goodhart_gate"].__setitem__("status", "PASS")),
        ("bad_g6_skip_reason", lambda d: d["kill_gates"]["G6_hardened_anti_goodhart_gate"].__setitem__("phase_b_skipped_reason", None)),
        ("bad_g7", lambda d: d["kill_gates"]["G7_nondestructive_antidoom_guard"].__setitem__("live_eval_fp_on_verified", 1)),
        ("bad_g8", lambda d: d["kill_gates"]["G8_zero_copy_p3_parity"].__setitem__("bytes_copied", 64)),
        ("bad_g8_bool_zero", lambda d: d["kill_gates"]["G8_zero_copy_p3_parity"].__setitem__("bytes_copied", False)),
        ("bad_g9_false_pass", lambda d: d["kill_gates"]["G9_round4_t2_recovery_efficacy_and_spend"].__setitem__("primary_efficacy_passed", True)),
        ("bad_g9_actgra_claim", lambda d: d["kill_gates"]["G9_round4_t2_recovery_efficacy_and_spend"].__setitem__("actgra_superiority_claimed", True)),
        ("bad_g10_field", lambda d: d["kill_gates"]["G10_weft_loom_artifact_contract"].__setitem__("weights_in_git", 1)),
        ("bad_g10_bytes", lambda d: d["kill_gates"]["G10_weft_loom_artifact_contract"].__setitem__("results_json_bytes", len(raw_bytes) + 1)),
    ]
    for label, mutator in data_mutations:
        _expect_fail(label, lambda m=mutator: _mut(m))
    _expect_fail("bad_g10_repo_weights", lambda: _mut(lambda _d: None, weight_cnt=1))

    return 24 + len(data_mutations) + 1


def verify_results(results_path: Path, *, run_controls: bool = True) -> dict[str, Any]:
    raw_bytes = results_path.read_bytes()
    data = _parse_strict_json_bytes(raw_bytes)

    repo_root = Path(__file__).resolve().parents[2]
    repo_src = repo_root / "src"
    _validate_live_env(repo_src, None)
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))

    from wc_spec.anti_goodhart_gate import run_r5_goodhart_attack_suite, run_r5_zero_escape_audit_suite
    from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, benchmark_fingerprint, generate_multiseed_benchmark
    from wc_spec.eval.model_eval import verify_r5_oracle_selfcheck
    from wc_spec.riccati_halt import run_r5_antidoom_regression_suite

    problems = generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10)
    live_fp = benchmark_fingerprint(problems)
    _validate_live_env(repo_src, live_fp)
    task_meta = {p.task.task_id: (p.tier, str(p.seed), p.subfamily) for p in problems}

    repo_weight_count = _count_repo_weight_files(repo_root)
    metrics = _verify_data_invariants(
        data,
        task_meta=task_meta,
        repo_weight_count=repo_weight_count,
        results_bytes=len(raw_bytes),
    )

    bundle_dir = results_path.resolve().parent
    report_text = (bundle_dir / "REPORT.md").read_bytes().decode("utf-8", errors="strict")
    index_text = (repo_root / "experiments" / "INDEX.md").read_bytes().decode("utf-8", errors="strict")
    readme_text = (repo_root / "README.md").read_bytes().decode("utf-8", errors="strict")
    sub_yaml_text = (repo_root / "simulated_submission" / "submission_ft_lean.yaml").read_bytes().decode("utf-8", errors="strict")
    _validate_doc_parity(data, report_text, index_text, readme_text, sub_yaml_text)

    controls_passed = 0
    if run_controls:
        controls_passed = run_in_memory_r5_controls(
            raw_bytes,
            data,
            task_meta=task_meta,
            report_text=report_text,
            index_text=index_text,
            readme_text=readme_text,
            submission_yaml_text=sub_yaml_text,
        )

    r5_ze = run_r5_zero_escape_audit_suite()
    r5_gh = run_r5_goodhart_attack_suite()
    r5_ad = run_r5_antidoom_regression_suite()
    r5_lo = verify_r5_oracle_selfcheck()
    _validate_live_r5_results(r5_ze, r5_gh, r5_ad, r5_lo)

    return {
        "status": "PASS",
        "results_bytes": len(raw_bytes),
        "results_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "benchmark_fingerprint_sha256": EXPECTED_BENCHMARK_FP,
        "live_generator_fp_checked": True,
        "live_r5_suites_executed": 4,
        "r5_negative_controls_passed": controls_passed,
        **metrics,
    }


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    pos = [a for a in args if a != "--test"]
    results_path = Path(pos[0]) if pos else Path(__file__).resolve().parent / "results.json"
    summary = verify_results(results_path, run_controls=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
