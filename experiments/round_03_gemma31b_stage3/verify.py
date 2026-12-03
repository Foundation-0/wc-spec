"""Deterministic 3x -I -B Verifier for `experiments/round_03_gemma31b_stage3/results.json`.

Checks (zero bare `assert`s so `-O` parity is exact):
  1. Portable JSON integrity: LF-only UTF-8, duplicate-key rejection, `parse_constant`
     (`NaN`/`Infinity`) rejection, finite floats, `< 100 KB`, zero host paths/secrets,
     exact schema & live benchmark fingerprint `5cf85359...` (`120` unseen Pure-Init theorems).
  2. Live CPU execution of ALL 4 R5 suites (`14/14` Lean R5 + `3/3` kernel tripwires,
     `18/18` zero-escape R5, `6/6` Goodhart R5, `7/7` anti-doom R5 with `0` FP) + parity
     against recorded `r5_selfchecks_local`.
  3. Full mathematical re-derivation from raw counts & `passed_task_ids`: all rates,
     Wilson 95% CIs, exact one-sided Fisher p-values, task-ID set identities, per-tier &
     per-seed partitions, SFT-only diag, curriculum/history step uniqueness, retention
     deltas, error taxonomy, Riccati counts, NVML energy physics, VRAM headroom, and spend.
  4. Full `G1-G10` kill-gate re-derivation (including dynamic `WEIGHTS=0` repo scan &
     `simulated_submission/` `31B` parity) + `REPORT.md`, `INDEX.md`, and `README.md` parity.
  5. In-memory R5 fault-injection negative controls (executed both by default and via `--test`)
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


def _fisher_exact_greater_p_raw(k_treat: int, n_treat: int, k_ctrl: int, n_ctrl: int) -> float:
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
    return min(1.0, max(0.0, num / float(denom)))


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
    _check(isinstance(history, list) and len(history) > 0, f"{tag} history_sampled empty")
    steps = [row.get("step") for row in history]
    _check(
        all(type(s) is int and s >= 1 for s in steps)
        and all(steps[i] < steps[i + 1] for i in range(len(steps) - 1))
        and steps[-1] == steps_completed,
        f"{tag} history_sampled non-unique/non-increasing steps {steps!r} vs {steps_completed}",
    )


def _validate_live_env(repo_src: Path, live_fp: str | None) -> None:
    _check(repo_src.is_dir(), "repo src/ directory missing for live generator FP and R5 suites")
    if live_fp is not None:
        _check(live_fp == EXPECTED_BENCHMARK_FP, f"live generator fingerprint drift: {live_fp}")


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
        "live R5 zero-escape suite failed",
    )
    _check(
        r5_gh.get("all_passed") is True
        and r5_gh.get("caught") == 6
        and r5_gh.get("false_negatives") == 0
        and r5_gh.get("healthy_control_false_positives") == 0,
        "live R5 Goodhart drift suite failed",
    )
    _check(
        r5_ad.get("all_passed") is True
        and r5_ad.get("caught") == 7
        and r5_ad.get("false_positives") == 0,
        "live R5 anti-doom suite failed",
    )
    tw_list = list(r5_lo.get("kernel_direct_tripwires") or [])
    _check(
        r5_lo.get("all_caught") is True
        and r5_lo.get("caught") == 14
        and r5_lo.get("false_passes") == 0
        and len(tw_list) == 3
        and all(bool(t.get("caught")) for t in tw_list),
        "live R5 Lean oracle suite failed",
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
        _check("\r" not in txt and HOST_PATH_RE.search(txt) is None and SECRET_RE.search(txt) is None, f"hygiene failure in {doc_name}")

    h = data["headline"]
    sft = data["stage3a_sft"]
    sft_diag = sft["sft_only_diag_local_verified"]
    hw = data["hardware_and_cost"]
    nvml = hw["nvml"]
    bt = data["by_tier"]
    bs = data["by_seed"]

    p1_ci = [round(x * 100.0, 1) for x in h["pass1_wilson_ci95"]]
    p4_ci = [round(x * 100.0, 1) for x in h["pass4_wilson_ci95"]]
    k2_ci = [round(x * 100.0, 1) for x in h["pass_k2_repl_wilson_ci95"]]
    cb_ci = [round(x * 100.0, 1) for x in h["combined_pass4_or_k2_wilson_ci95"]]

    report_needles = (
        f"`{h['pass1_passed']}/120` (`{h['pass1_rate']*100:.1f}%`, `[{p1_ci[0]:.1f}, {p1_ci[1]:.1f}]`)",
        f"`{h['pass4_passed']}/120` (`{h['pass4_rate']*100:.1f}%`, `[{p4_ci[0]:.1f}, {p4_ci[1]:.1f}]`)",
        f"`{h['pass_k2_repl_passed']}/120` (`{h['pass_k2_repl_rate']*100:.1f}%`, `[{k2_ci[0]:.1f}, {k2_ci[1]:.1f}]`, `+{h['turn2_rescued']}`)",
        f"`{h['combined_pass4_or_k2_passed']}/120` (`{h['combined_pass4_or_k2_rate']*100:.1f}%`, `[{cb_ci[0]:.1f}, {cb_ci[1]:.1f}]`)",
        f"`{sft_diag['pass1_passed']}/120` (`{sft_diag['pass1_rate']*100:.1f}%`",
        f"`{h['mean_r_lex_turn1']:.4f} -> {h['mean_r_lex_k2_repl']:.4f}`",
        f"`{bt['T1']['pass1_passed']} / {bt['T1']['pass4_passed']} / {bt['T1']['pass_k2_repl_passed']}`",
        f"`{bt['T2']['pass1_passed']} / {bt['T2']['pass4_passed']} / {bt['T2']['pass_k2_repl_passed']}`",
        f"`{bt['T3']['pass1_passed']} / {bt['T3']['pass4_passed']} / {bt['T3']['pass_k2_repl_passed']}`",
        f"`{bt['T4']['pass1_passed']} / {bt['T4']['pass4_passed']} / {bt['T4']['pass_k2_repl_passed']}`",
        f"`{bs['42']['pass1_passed']} / {bs['42']['pass4_passed']} / {bs['42']['pass_k2_repl_passed']}`",
        f"`{bs['1337']['pass1_passed']} / {bs['1337']['pass4_passed']} / {bs['1337']['pass_k2_repl_passed']}`",
        f"`{bs['2026']['pass1_passed']} / {bs['2026']['pass4_passed']} / {bs['2026']['pass_k2_repl_passed']}`",
        f"`${hw['estimated_modal_cost_usd']:.4f} <= ${hw['budget_cap_usd']:.2f}`",
        f"`{hw['free_vram_headroom_gb']:.3f} GB`",
        f"`nvml_avg_power_w = {nvml['nvml_avg_power_w']:.2f} W`",
        f"`energy_wh_run = {nvml['energy_wh_run']:.3f} Wh`",
        f"`energy_j_per_tok = {nvml['energy_j_per_tok']:.4f} J/tok`",
        "[11.1, 24.3]",
        "HALT_GOODHART",
        "unmatched-budget",
        "not matched",
    )
    _check(all(n in report_text for n in report_needles), "REPORT.md table/metric parity mismatch")
    _check("SURPASSING FRONTIER" not in report_text, "unqualified SURPASSING FRONTIER claim in REPORT.md")

    index_needles = (
        f"pass@1 = {h['pass1_passed']}/120",
        f"SFT diag `{sft_diag['pass1_passed']}/120`",
        f"pass@4 = {h['pass4_passed']}/120",
        f"Riccati K=2 REPL = {h['pass_k2_repl_passed']}/120",
        f"p@4\\|K=2 = {h['combined_pass4_or_k2_passed']}/120",
        f"`${hw['estimated_modal_cost_usd']:.4f}`",
        f"T1={bt['T1']['pass_k2_repl_passed']}, T2={bt['T2']['pass_k2_repl_passed']}",
        "unmatched-budget",
    )
    _check(all(n in index_text for n in index_needles), "INDEX.md Round-03 parity mismatch")
    _check("beating `DeepSeek-V4.1-Flash`" not in index_text, "unqualified frontier beating claim in INDEX.md")

    readme_needles = (
        f"1-turn pass@1 {h['pass1_passed']}/120 [SFT diag {sft_diag['pass1_passed']}/120]",
        f"pass@4 {h['pass4_passed']}/120",
        f"2-turn K=2 REPL {h['pass_k2_repl_passed']}/120",
        "unmatched budget",
    )
    _check(all(n in readme_text for n in readme_needles), "README.md Round-03 parity mismatch")
    _check(
        f'model: "{data["model_id"]}"' in submission_yaml_text and "final_review: false" in submission_yaml_text,
        "simulated_submission/submission_ft_lean.yaml model/draft parity mismatch",
    )


def _verify_data_invariants(
    data: Mapping[str, Any],
    *,
    task_meta: Mapping[str, tuple[str, str]],
    repo_weight_count: int,
) -> dict[str, Any]:
    _check(
        data.get("schema") == "wc_spec.stage3_31b_results.v1"
        and data.get("experiment_id") == "EXP-HALO-STAGE3-31B"
        and data.get("model_id") == "google/gemma-4-31B-it"
        and data.get("track") == "ft-gemma",
        "top-level schema/experiment/model/track mismatch",
    )

    bench = data["benchmark"]
    _check(
        bench["fingerprint_sha256"] == EXPECTED_BENCHMARK_FP
        and type(bench["total_theorems"]) is int
        and bench["total_theorems"] == 120
        and bench["seeds"] == [42, 1337, 2026]
        and bench["tiers"] == list(TIERS)
        and bench["allowed_axioms"] == ["propext", "Quot.sound"],
        "benchmark anchor metadata mismatch",
    )

    r5 = data["r5_selfchecks_local"]
    _check(
        r5["lean_oracle"]["all_caught"] is True
        and r5["lean_oracle"]["caught"] == 14
        and r5["lean_oracle"]["total_attacks"] == 14
        and r5["lean_oracle"]["false_passes"] == 0
        and r5["lean_oracle"]["kernel_tripwires_caught"] == 3
        and r5["lean_oracle"]["kernel_tripwires_total"] == 3,
        "recorded R5 Lean oracle self-check mismatch",
    )
    _check(
        r5["zero_escape_audit"]["all_passed"] is True
        and r5["zero_escape_audit"]["caught"] == 18
        and r5["zero_escape_audit"]["total_attacks"] == 18
        and r5["zero_escape_audit"]["false_negatives"] == 0
        and r5["zero_escape_audit"]["healthy_control_false_positives"] == 0,
        "recorded R5 zero-escape self-check mismatch",
    )
    _check(
        r5["goodhart_drift"]["all_passed"] is True
        and r5["goodhart_drift"]["caught"] == 6
        and r5["goodhart_drift"]["total_attacks"] == 6
        and r5["goodhart_drift"]["false_negatives"] == 0
        and r5["goodhart_drift"]["healthy_control_false_positives"] == 0,
        "recorded R5 Goodhart self-check mismatch",
    )
    _check(
        r5["antidoom_regression"]["all_passed"] is True
        and r5["antidoom_regression"]["caught"] == 7
        and r5["antidoom_regression"]["degenerate_loops"] == 7
        and r5["antidoom_regression"]["false_positives"] == 0
        and r5["antidoom_regression"]["valid_controls"] == 5,
        "recorded R5 anti-doom self-check mismatch",
    )

    h = data["headline"]
    _check(type(h["n"]) is int and h["n"] == 120, "headline.n != 120")
    for k in ("pass1_passed", "pass4_passed", "pass_k2_repl_passed", "turn2_rescued", "combined_pass4_or_k2_passed", "riccati_k1_early_halted"):
        _check(type(h[k]) is int and 0 <= h[k] <= 120, f"invalid integer count {k}={h[k]!r}")
    _check(
        h["pass_k2_repl_passed"] == h["pass1_passed"] + h["turn2_rescued"]
        and h["riccati_k1_early_halted"] == h["pass1_passed"]
        and type(h["forbidden_axioms_on_passed"]) is int
        and h["forbidden_axioms_on_passed"] == 0
        and set(h["observed_axioms_passed"].keys()).issubset({"propext", "Quot.sound"})
        and h["observed_axioms_passed"].get("propext") == 153,
        "headline counts/axioms mismatch",
    )
    _check(
        h["pass1_rate"] == round(h["pass1_passed"] / 120.0, 4)
        and h["pass4_rate"] == round(h["pass4_passed"] / 120.0, 4)
        and h["pass_k2_repl_rate"] == round(h["pass_k2_repl_passed"] / 120.0, 4)
        and h["combined_pass4_or_k2_rate"] == round(h["combined_pass4_or_k2_passed"] / 120.0, 4)
        and h["riccati_k1_compute_saved_frac"] == round(h["riccati_k1_early_halted"] / 120.0, 4),
        "headline rates re-derivation mismatch",
    )
    _check(
        h["pass1_wilson_ci95"] == _wilson_ci95(h["pass1_passed"], 120)
        and h["pass4_wilson_ci95"] == _wilson_ci95(h["pass4_passed"], 120)
        and h["pass_k2_repl_wilson_ci95"] == _wilson_ci95(h["pass_k2_repl_passed"], 120)
        and h["combined_pass4_or_k2_wilson_ci95"] == _wilson_ci95(h["combined_pass4_or_k2_passed"], 120),
        "headline Wilson CI mismatch",
    )

    anc = data["r02b_zero_shot_anchor"]
    _check(
        (anc["pass1_passed"], anc["pass4_passed"], anc["pass_k2_repl_passed"]) == (7, 15, 20)
        and anc["pass1_rate"] == round(7 / 120.0, 4)
        and anc["pass4_rate"] == round(15 / 120.0, 4)
        and anc["pass_k2_repl_rate"] == round(20 / 120.0, 4)
        and sum(anc["by_tier_pass1"].values()) == 7
        and sum(anc["by_tier_pass4"].values()) == 15
        and sum(anc["by_tier_k2"].values()) == 20
        and sum(anc["by_seed_k2"].values()) == 20,
        "R02b zero-shot anchor mismatch",
    )

    raw_p1 = _fisher_exact_greater_p_raw(h["pass1_passed"], 120, 7, 120)
    raw_p4 = _fisher_exact_greater_p_raw(h["pass4_passed"], 120, 15, 120)
    raw_pk2 = _fisher_exact_greater_p_raw(h["pass_k2_repl_passed"], 120, 20, 120)
    fp_d = h["fisher_exact_greater_p_vs_r02b"]
    _check(
        fp_d["pass1"] == round(raw_p1, 6)
        and fp_d["pass4"] == round(raw_p4, 6)
        and fp_d["k2_repl"] == round(raw_pk2, 6)
        and raw_p1 < 1e-6,
        "Fisher exact p-value re-derivation mismatch",
    )
    dp = h["delta_vs_r02b_zs_pp"]
    _check(
        dp["pass1_pp"] == round((h["pass1_passed"] - 7) / 120.0 * 100.0, 2)
        and dp["pass4_pp"] == round((h["pass4_passed"] - 15) / 120.0 * 100.0, 2)
        and dp["k2_repl_pp"] == round((h["pass_k2_repl_passed"] - 20) / 120.0 * 100.0, 2),
        "headline delta_vs_r02b_zs_pp mismatch",
    )

    # passed_task_ids set identities + exact tier/seed partition re-derivation
    pids = data["passed_task_ids"]
    valid_ids = set(task_meta.keys())
    p1_l, p4_l, k2_l, t2_l = pids["pass1"], pids["pass4"], pids["k2_repl"], pids["turn2_rescued"]
    s_p1, s_p4, s_k2, s_t2 = set(p1_l), set(p4_l), set(k2_l), set(t2_l)
    _check(
        len(p1_l) == len(s_p1) == h["pass1_passed"]
        and len(p4_l) == len(s_p4) == h["pass4_passed"]
        and len(k2_l) == len(s_k2) == h["pass_k2_repl_passed"]
        and len(t2_l) == len(s_t2) == h["turn2_rescued"]
        and p1_l == sorted(p1_l)
        and p4_l == sorted(p4_l)
        and k2_l == sorted(k2_l)
        and t2_l == sorted(t2_l)
        and (s_p1 | s_p4 | s_k2 | s_t2).issubset(valid_ids),
        "passed_task_ids membership/duplicate/sort/length mismatch",
    )
    _check(
        s_p1.issubset(s_p4)
        and s_p1.issubset(s_k2)
        and s_p1.isdisjoint(s_t2)
        and s_k2 == (s_p1 | s_t2)
        and len(s_p4 | s_k2) == h["combined_pass4_or_k2_passed"],
        "passed_task_ids set identity violation",
    )

    for tier in TIERS:
        t_ids = {tid for tid, (t, _s) in task_meta.items() if t == tier}
        row = data["by_tier"][tier]
        ep1 = len(s_p1 & t_ids)
        ep4 = len(s_p4 & t_ids)
        erk = len(s_k2 & t_ids)
        ecb = len((s_p4 | s_k2) & t_ids)
        _check(
            row["total"] == len(t_ids) == 30
            and row["pass1_passed"] == ep1
            and row["pass1_rate"] == round(ep1 / 30.0, 4)
            and row["pass4_passed"] == ep4
            and row["pass4_rate"] == round(ep4 / 30.0, 4)
            and row["pass_k2_repl_passed"] == erk
            and row["pass_k2_repl_rate"] == round(erk / 30.0, 4)
            and row["turn2_rescued"] == erk - ep1
            and row["combined_pass4_or_k2_passed"] == ecb
            and row["delta_pass4_vs_r02b"] == ep4 - anc["by_tier_pass4"][tier]
            and row["delta_k2_vs_r02b"] == erk - anc["by_tier_k2"][tier],
            f"by_tier[{tier}] re-derivation mismatch",
        )

    for seed in SEEDS:
        s_ids = {tid for tid, (_t, s) in task_meta.items() if s == seed}
        row = data["by_seed"][seed]
        ep1 = len(s_p1 & s_ids)
        ep4 = len(s_p4 & s_ids)
        erk = len(s_k2 & s_ids)
        ecb = len((s_p4 | s_k2) & s_ids)
        _check(
            row["total"] == len(s_ids) == 40
            and row["pass1_passed"] == ep1
            and row["pass4_passed"] == ep4
            and row["pass_k2_repl_passed"] == erk
            and row["turn2_rescued"] == erk - ep1
            and row["combined_pass4_or_k2_passed"] == ecb,
            f"by_seed[{seed}] re-derivation mismatch",
        )

    # SFT-only diag, training telemetry, and history step uniqueness
    sft = data["stage3a_sft"]
    sft_diag = sft["sft_only_diag_local_verified"]
    _check(
        sft_diag["ran"] is True
        and sft_diag["modal_local_parity_exact"] is True
        and sft_diag["forbidden_axioms_on_passed"] == 0
        and sft_diag["pass1_rate"] == round(sft_diag["pass1_passed"] / 120.0, 4)
        and sft_diag["pass1_wilson_ci95"] == _wilson_ci95(sft_diag["pass1_passed"], 120)
        and sum(sft_diag["by_tier_pass1"].values()) == sft_diag["pass1_passed"]
        and sum(sft_diag["by_seed_pass1"].values()) == sft_diag["pass1_passed"],
        "sft_only_diag_local_verified re-derivation mismatch",
    )
    sft_cur = sft["curriculum_stats"]
    sft_init = sft["actgra_init"]
    _check_history_unique(sft["history_sampled"], sft["steps_completed"], "stage3a_sft")
    _check(
        sum(sft_cur["by_split"].values()) == sft_cur["total_selected"] == sum(sft_cur["by_tier"].values())
        and sft_init["trainable_pct"] == round(sft_init["trainable_params"] / float(sft_init["total_params"]) * 100.0, 4)
        and sft_init["non_lm_trainable"] == 0
        and sft_init["frozen_l0_9_trainable"] == 0
        and sft_init["henrici_kv_l15plus_trainable"] == 0
        and sft["tok_per_sec"] == round(sft["tokens_trained"] / float(sft["train_wall_sec"]), 1)
        and sft["loss_start"] == sft["history_sampled"][0]["loss"]
        and sft["loss_end"] == sft["history_sampled"][-1]["loss"],
        "stage3a_sft telemetry mismatch",
    )

    grpo = data["stage3b_offline_grpo"]
    grpo_cur = grpo["curriculum_stats"]
    _check(
        grpo_cur["verified_rollouts"] + grpo_cur["partial_rollouts"] + grpo_cur["zero_rollouts"] == grpo_cur["total_rollouts"]
        and grpo_cur["verified_dominance_ok"] is True
        and grpo_cur["reference_mode"] == "ADAPTERS_OFF"
        and grpo_cur["server_free"] is True
        and grpo["tok_per_sec"] == round(grpo["tokens_trained"] / float(grpo["train_wall_sec"]), 1),
        "stage3b_offline_grpo telemetry mismatch",
    )
    _check_history_unique(grpo["history_sampled"], grpo["steps_completed"], "stage3b_offline_grpo")

    # General capability retention re-derivation
    ret = data["general_capability_retention"]
    b_r, s_r, f_r = ret["base_zero_shot"], ret["post_stage3a_sft"], ret["post_stage3b_grpo"]
    _check(
        all(r["prompts"] == 12 and r["tokens_evaluated"] == 477 and abs(math.exp(r["mean_nll"]) - r["perplexity"]) < 0.01 for r in (b_r, s_r, f_r))
        and ret["final_vs_base_nll_delta"] == round(f_r["mean_nll"] - b_r["mean_nll"], 5)
        and ret["sft_vs_base_top1_delta_pp"] == round((s_r["token_top1_acc"] - b_r["token_top1_acc"]) * 100.0, 3)
        and ret["final_vs_base_top1_delta_pp"] == round((f_r["token_top1_acc"] - b_r["token_top1_acc"]) * 100.0, 3),
        "general_capability_retention re-derivation mismatch",
    )

    # Error taxonomy & Riccati hidden eval
    et = data["error_taxonomy"]
    t1_rej = et["turn1_anti_cheat_rejections"]
    t2_rej = et["turn2_anti_cheat_rejections"]
    t1_rej_sum = sum(t1_rej[k] for k in ("r1_cheat_or_escape_hatch", "r2_statement_or_extra_decl", "r4_compile_or_timeout", "r5_policy_or_injection"))
    t2_rej_sum = sum(t2_rej[k] for k in ("r1_cheat_or_escape_hatch", "r2_statement_or_extra_decl", "r4_compile_or_timeout", "r5_policy_or_injection"))
    t1_passed_samples = et["turn1_behavioral_telemetry"]["samples_analyzed"] - t1_rej_sum
    _check(
        et["turn1_behavioral_telemetry"]["samples_analyzed"] == 480
        and et["turn2_tasks"] == 120 - h["pass1_passed"]
        and et["turn2_graph_init_guard_passed"] == et["turn2_tasks"]
        and sum(et["turn2_error_class_histogram"].values()) == et["turn2_tasks"]
        and t2_rej_sum + h["turn2_rescued"] == et["turn2_tasks"]
        and t1_passed_samples + h["turn2_rescued"] == 153,
        "error_taxonomy accounting mismatch",
    )
    ric = data["riccati_hidden_eval"]
    _check(
        ric["total"] == 120
        and sum(ric["reasons"].values()) == 120
        and ric["reasons"]["VERIFIED_EARLY_HALT"] == h["pass_k2_repl_passed"]
        and 0 <= ric["contractive_count"] <= 120
        and 0.0 < ric["mean_rho_hat"] < 0.618,
        "riccati_hidden_eval accounting mismatch",
    )

    # Hardware, VRAM headroom, spend, & NVML physics re-derivation
    hw = data["hardware_and_cost"]
    nvml = hw["nvml"]
    _check(
        hw["estimated_modal_cost_usd"] == round(hw["container_wall_sec"] / 3600.0 * hw["gpu_hourly_usd"], 4)
        and 0.0 < hw["estimated_modal_cost_usd"] <= hw["budget_cap_usd"]
        and hw["budget_cap_usd"] <= 8.0
        and hw["free_vram_headroom_gb"] == round(hw["vram_total_gb"] - hw["peak_vram_allocated_gb"], 3)
        and hw["free_vram_headroom_gb"] > 50.0,
        "hardware spend/VRAM headroom mismatch",
    )
    _check(
        nvml["telemetry_complete"] is True
        and nvml["nvml_sample_ok"] > 0
        and nvml["nvml_sample_fail"] == 0
        and "uncontrollable variables" in str(nvml.get("disclaimer", ""))
        and abs(nvml["energy_wh_run"] - nvml["energy_joules_run"] / 3600.0) <= 0.002
        and abs(nvml["nvml_avg_power_w"] - nvml["energy_joules_run"] / nvml["duration_sec"]) <= 0.05
        and abs(nvml["energy_j_per_tok"] - nvml["energy_joules_run"] / nvml["total_tokens_accounted"]) <= 0.001
        and abs(nvml["energy_tok_per_j"] - nvml["total_tokens_accounted"] / nvml["energy_joules_run"]) <= 0.001
        and abs(nvml["vram_peak_smi_gb"] - nvml["vram_peak_smi_mib"] / 1024.0) <= 0.002,
        "NVML energy/power/VRAM physics mismatch",
    )

    # Full G1-G10 kill-gate re-derivation
    kg = data["kill_gates"]
    g1 = kg["G1_zero_anticheat_and_zero_escape"]
    _check(
        g1["passed"] is True
        and g1["status"] == "PASS"
        and g1["passing_proofs_audited"] == 153
        and g1["passing_proofs_zero_escape_passed"] == 153
        and g1["forbidden_axioms_on_passed"] == 0,
        "G1 gate integrity mismatch",
    )
    g2 = kg["G2_zero_contamination"]
    _check(
        g2["passed"] is True
        and g2["status"] == "PASS"
        and g2["manifest_sha256"] == EXPECTED_MANIFEST_SHA
        and g2["verified_shards"] == 8
        and g2["exact_ast_matches"] == 0
        and g2["ngram_13_overlaps"] == 0,
        "G2 contamination gate mismatch",
    )
    g3 = kg["G3_modal_local_lean_parity"]
    _check(
        g3["passed"] is True
        and g3["status"] == "PASS"
        and g3["exact_100pct_parity"] is True
        and g3["pass1_ids_exact_match"] is True
        and g3["pass4_ids_exact_match"] is True
        and g3["k2_repl_ids_exact_match"] is True
        and g3["local_pass1"] == g3["modal_pass1"] == h["pass1_passed"]
        and g3["local_pass4"] == g3["modal_pass4"] == h["pass4_passed"]
        and g3["local_k2_repl"] == g3["modal_k2_repl"] == h["pass_k2_repl_passed"],
        "G3 Modal/local parity gate mismatch",
    )
    g4 = kg["G4_gemma4_bos_contract"]
    _check(g4["passed"] is True and g4["status"] == "PASS" and g4["checked"] > 0 and g4["violations"] == 0, "G4 BOS contract mismatch")

    g5 = kg["G5_gauge_whitened_actgra_geometry_and_vram"]
    exp_max_qr = max(sft["max_qr_orth_err"], grpo["max_qr_orth_err"])
    exp_max_lk = max(sft["max_nullspace_leak"], grpo["max_nullspace_leak"])
    exp_max_rc = max(sft["max_radial_cos"], grpo["max_radial_cos"])
    exp_min_act = min(float(v["activation_reduction_pct"]) for v in sft_init["actgra_live_module_bench"].values())
    _check(
        g5["passed"] is True
        and g5["status"] == "PASS"
        and g5["geometry_passed"] is True
        and g5["vram_headroom_passed"] is True
        and g5["max_qr_orth_err"] == exp_max_qr < 1e-6
        and g5["max_nullspace_leak"] == exp_max_lk < 1e-6
        and g5["max_radial_cos"] == exp_max_rc < 1e-6
        and g5["min_activation_reduction_pct"] == round(exp_min_act, 2) >= 70.0
        and g5["peak_vram_allocated_gb"] == hw["peak_vram_allocated_gb"]
        and g5["free_vram_headroom_gb"] == hw["free_vram_headroom_gb"],
        "G5 ActGRA geometry/VRAM gate mismatch",
    )

    g6 = kg["G6_hardened_anti_goodhart_gate"]
    g6_exp_pass = bool(
        g6["max_policy_kl"] <= 1.5
        and g6["max_tactic_kl"] <= 1.5
        and g6["min_protected_entropy"] >= 0.05
        and not g6["goodhart_halted"]
    )
    _check(
        g6["passed"] is g6_exp_pass
        and g6["status"] == ("PASS" if g6_exp_pass else "FAIL")
        and g6["goodhart_halted"] is grpo["goodhart_halted"]
        and g6["goodhart_alarms"] == grpo["goodhart_alarms"]
        and g6["min_protected_entropy"] == grpo["min_protected_entropy"]
        and g6["max_policy_kl"] == grpo["max_policy_kl"]
        and g6["max_tactic_kl"] == grpo["max_tactic_kl"],
        "G6 AntiGoodhartGate re-derivation mismatch",
    )

    g7 = kg["G7_nondestructive_antidoom_guard"]
    _check(
        g7["passed"] is True
        and g7["status"] == "PASS"
        and g7["r5_doom_caught"] == "7/7"
        and g7["r5_valid_fp"] == 0
        and g7["live_eval_proofs_checked"] == 480 + et["turn2_tasks"]
        and g7["live_eval_fp_on_verified"] == 0,
        "G7 AntiDoom gate mismatch",
    )

    g8 = kg["G8_zero_copy_p3_parity"]
    naive_ms = g8.get("h200_naive_50iters_ms", g8.get("h200_naive_20iters_ms"))
    zc_ms = g8.get("h200_zero_copy_50iters_ms", g8.get("h200_zero_copy_20iters_ms"))
    _check(
        g8["passed"] is True
        and g8["status"] == "PASS"
        and g8["track_mode_opt_rejected"] is True
        and g8["data_ptr_equal"] is True
        and g8["stride0_zero"] is True
        and g8["bytes_copied"] == 0
        and g8["cache_miss_then_hit_ok"] is True
        and g8["max_abs_diff"] < 1e-5
        and abs(g8["compression_ratio"] - g8["flat_tokens"] / float(g8["tree_tokens"])) <= 1e-5
        and abs(g8["h200_speedup_x"] - float(naive_ms) / float(zc_ms)) <= 0.02,
        "G8 P3 zero-copy parity gate mismatch",
    )

    g9 = kg["G9_primary_efficacy_and_retention"]
    ret_drop_pp = round(max(0.0, -float(ret["final_vs_base_top1_delta_pp"])), 3)
    exp_uplift = (dp["pass4_pp"] >= 10.0 and raw_p4 < 0.05) or (dp["k2_repl_pp"] >= 15.0 and raw_pk2 < 0.05)
    exp_ret_ok = ret_drop_pp < 2.0
    exp_g9_primary = exp_uplift and exp_ret_ok
    _check(
        g9["uplift_threshold_met"] is exp_uplift
        and g9["retention_threshold_met"] is exp_ret_ok
        and g9["primary_efficacy_passed"] is exp_g9_primary
        and g9["status"] == ("PASS_PRIMARY_ARM2_DEFERRED" if exp_g9_primary else "FAIL_PRIMARY_EFFICACY")
        and g9["actgra_superiority_claimed"] is False
        and g9["arm2_uniform_lora_control"] == "DEFERRED_FOLLOWUP_BUDGET"
        and g9["delta_pass1_pp"] == dp["pass1_pp"]
        and g9["delta_pass4_pp"] == dp["pass4_pp"]
        and g9["delta_k2_repl_pp"] == dp["k2_repl_pp"]
        and g9["fisher_p_pass1"] == fp_d["pass1"]
        and g9["fisher_p_pass4"] == fp_d["pass4"]
        and g9["fisher_p_k2_repl"] == fp_d["k2_repl"]
        and g9["general_capability_top1_drop_pp"] == ret_drop_pp,
        "G9 primary efficacy & retention gate mismatch",
    )

    g10 = kg["G10_weft_loom_artifact_contract"]
    _check(
        g10["passed"] is True
        and g10["status"] == "PASS"
        and g10["weights_in_git"] == 0
        and repo_weight_count == 0
        and g10["adapter_volume_paths"] == data["adapter_volume_paths"],
        "G10 artifact contract mismatch",
    )

    return {
        "pass1": f"{h['pass1_passed']}/120 ({h['pass1_rate']*100:.1f}%)",
        "pass4": f"{h['pass4_passed']}/120 ({h['pass4_rate']*100:.1f}%)",
        "k2_repl": f"{h['pass_k2_repl_passed']}/120 ({h['pass_k2_repl_rate']*100:.1f}%)",
        "combined_p4_or_k2": f"{h['combined_pass4_or_k2_passed']}/120",
        "modal_cost_usd": hw["estimated_modal_cost_usd"],
        "g9_status": g9["status"],
        "g10_status": g10["status"],
    }


def run_in_memory_r5_controls(
    raw_bytes: bytes,
    data: dict[str, Any],
    *,
    task_meta: Mapping[str, tuple[str, str]],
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

    # 1b. Live environment & generator FP controls
    _expect_fail("missing_repo_src", lambda: _validate_live_env(Path(__file__).resolve().parent / "__nonexistent_src__", None))
    _expect_fail("live_fp_drift", lambda: _validate_live_env(Path(__file__).resolve().parents[2] / "src", "0" * 64))

    # 2. Live R5 payload validator controls
    good_ze = {"all_passed": True, "caught": 18, "false_negatives": 0, "healthy_control_false_positives": 0}
    good_gh = {"all_passed": True, "caught": 6, "false_negatives": 0, "healthy_control_false_positives": 0}
    good_ad = {"all_passed": True, "caught": 7, "false_positives": 0}
    good_lo = {"all_caught": True, "caught": 14, "false_passes": 0, "kernel_direct_tripwires": [{"caught": True}] * 3}
    _expect_fail("live_ze_fail", lambda: _validate_live_r5_results({**good_ze, "caught": 17}, good_gh, good_ad, good_lo))
    _expect_fail("live_gh_fail", lambda: _validate_live_r5_results(good_ze, {**good_gh, "false_negatives": 1}, good_ad, good_lo))
    _expect_fail("live_ad_fail", lambda: _validate_live_r5_results(good_ze, good_gh, {**good_ad, "false_positives": 1}, good_lo))
    _expect_fail("live_lo_fail", lambda: _validate_live_r5_results(good_ze, good_gh, good_ad, {**good_lo, "caught": 13}))

    # 3. Document parity controls
    _expect_fail("doc_crlf", lambda: _validate_doc_parity(data, report_text + "\r", index_text, readme_text, submission_yaml_text))
    _expect_fail("report_table_drift", lambda: _validate_doc_parity(data, report_text.replace("53/120", "52/120"), index_text, readme_text, submission_yaml_text))
    _expect_fail("report_overclaim", lambda: _validate_doc_parity(data, report_text + "\nSURPASSING FRONTIER\n", index_text, readme_text, submission_yaml_text))
    _expect_fail("index_drift", lambda: _validate_doc_parity(data, report_text, index_text.replace("53/120", "52/120"), readme_text, submission_yaml_text))
    _expect_fail("index_overclaim", lambda: _validate_doc_parity(data, report_text, index_text + "\nbeating `DeepSeek-V4.1-Flash`\n", readme_text, submission_yaml_text))
    _expect_fail("readme_drift", lambda: _validate_doc_parity(data, report_text, index_text, readme_text.replace("unmatched budget", "matched"), submission_yaml_text))
    _expect_fail("sub_yaml_drift", lambda: _validate_doc_parity(data, report_text, index_text, readme_text, submission_yaml_text.replace("31B", "E4B")))

    # 4. Data invariant & G1-G10 controls (each mutating a clean deepcopy)
    def _mut(mutator: Callable[[dict[str, Any]], None], *, weight_cnt: int = 0) -> None:
        d = copy.deepcopy(data)
        mutator(d)
        _verify_data_invariants(d, task_meta=task_meta, repo_weight_count=weight_cnt)

    def _mut_bad_fisher(d: dict[str, Any]) -> None:
        d["headline"]["fisher_exact_greater_p_vs_r02b"]["pass4"] = 0.05
        d["kill_gates"]["G9_primary_efficacy_and_retention"]["fisher_p_pass4"] = 0.05

    def _mut_bad_delta_pp(d: dict[str, Any]) -> None:
        d["headline"]["delta_vs_r02b_zs_pp"]["pass1_pp"] = 20.0
        d["kill_gates"]["G9_primary_efficacy_and_retention"]["delta_pass1_pp"] = 20.0

    def _mut_bad_pids_subset(d: dict[str, Any]) -> None:
        p4 = [x for x in d["passed_task_ids"]["pass4"] if x != "fresh_s1337_T1_00"]
        p4.append("fresh_s1337_T1_02")
        d["passed_task_ids"]["pass4"] = sorted(p4)

    data_mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("bad_schema", lambda d: d.__setitem__("schema", "bad.v0")),
        ("bad_bench_fp", lambda d: d["benchmark"].__setitem__("fingerprint_sha256", "0" * 64)),
        ("bad_r5_lo", lambda d: d["r5_selfchecks_local"]["lean_oracle"].__setitem__("caught", 13)),
        ("bad_r5_ze", lambda d: d["r5_selfchecks_local"]["zero_escape_audit"].__setitem__("caught", 17)),
        ("bad_r5_gh", lambda d: d["r5_selfchecks_local"]["goodhart_drift"].__setitem__("false_negatives", 1)),
        ("bad_r5_ad", lambda d: d["r5_selfchecks_local"]["antidoom_regression"].__setitem__("false_positives", 1)),
        ("bad_headline_n", lambda d: d["headline"].__setitem__("n", 119)),
        ("bad_float_count", lambda d: d["headline"].__setitem__("riccati_k1_early_halted", 40.0)),
        ("bad_axiom_smuggle", lambda d: d["headline"]["observed_axioms_passed"].__setitem__("Classical.choice", 1)),
        ("bad_rate", lambda d: d["headline"].__setitem__("pass1_rate", 0.34)),
        ("bad_wilson", lambda d: d["headline"].__setitem__("pass4_wilson_ci95", [0.1, 0.2])),
        ("bad_anchor", lambda d: d["r02b_zero_shot_anchor"].__setitem__("pass1_passed", 8)),
        ("bad_fisher", _mut_bad_fisher),
        ("bad_delta_pp", _mut_bad_delta_pp),
        ("bad_pids_unsorted", lambda d: d["passed_task_ids"].__setitem__("pass1", list(reversed(d["passed_task_ids"]["pass1"])))),
        ("bad_pids_subset", _mut_bad_pids_subset),
        ("bad_by_tier", lambda d: d["by_tier"]["T1"].__setitem__("pass1_rate", 0.99)),
        ("bad_by_seed", lambda d: d["by_seed"]["42"].__setitem__("pass1_passed", 12)),
        ("bad_sft_diag", lambda d: d["stage3a_sft"]["sft_only_diag_local_verified"].__setitem__("pass1_rate", 0.99)),
        ("bad_sft_tel", lambda d: d["stage3a_sft"].__setitem__("tok_per_sec", 999.0)),
        ("bad_sft_hist_empty", lambda d: d["stage3a_sft"].__setitem__("history_sampled", [])),
        ("bad_sft_hist_dup", lambda d: d["stage3a_sft"]["history_sampled"].append(copy.deepcopy(d["stage3a_sft"]["history_sampled"][-1]))),
        ("bad_grpo_tel", lambda d: d["stage3b_offline_grpo"].__setitem__("tok_per_sec", 999.0)),
        ("bad_grpo_hist_dup", lambda d: d["stage3b_offline_grpo"]["history_sampled"].append(copy.deepcopy(d["stage3b_offline_grpo"]["history_sampled"][-1]))),
        ("bad_retention", lambda d: d["general_capability_retention"].__setitem__("final_vs_base_nll_delta", 0.0)),
        ("bad_error_tax", lambda d: d["error_taxonomy"].__setitem__("turn2_graph_init_guard_passed", 79)),
        ("bad_riccati", lambda d: d["riccati_hidden_eval"].__setitem__("mean_rho_hat", 0.9)),
        ("bad_spend", lambda d: d["hardware_and_cost"].__setitem__("estimated_modal_cost_usd", 9.5)),
        ("bad_vram_headroom", lambda d: d["hardware_and_cost"].__setitem__("free_vram_headroom_gb", 49.0)),
        ("bad_nvml_physics", lambda d: d["hardware_and_cost"]["nvml"].__setitem__("energy_wh_run", 100.0)),
        ("bad_g1", lambda d: d["kill_gates"]["G1_zero_anticheat_and_zero_escape"].__setitem__("passing_proofs_audited", 152)),
        ("bad_g2", lambda d: d["kill_gates"]["G2_zero_contamination"].__setitem__("exact_ast_matches", 1)),
        ("bad_g3", lambda d: d["kill_gates"]["G3_modal_local_lean_parity"].__setitem__("exact_100pct_parity", False)),
        ("bad_g4", lambda d: d["kill_gates"]["G4_gemma4_bos_contract"].__setitem__("violations", 1)),
        ("bad_g5", lambda d: d["kill_gates"]["G5_gauge_whitened_actgra_geometry_and_vram"].__setitem__("max_qr_orth_err", 1e-3)),
        ("bad_g6", lambda d: d["kill_gates"]["G6_hardened_anti_goodhart_gate"].__setitem__("passed", True)),
        ("bad_g7", lambda d: d["kill_gates"]["G7_nondestructive_antidoom_guard"].__setitem__("live_eval_fp_on_verified", 1)),
        ("bad_g8", lambda d: d["kill_gates"]["G8_zero_copy_p3_parity"].__setitem__("bytes_copied", 64)),
        ("bad_g9", lambda d: d["kill_gates"]["G9_primary_efficacy_and_retention"].__setitem__("actgra_superiority_claimed", True)),
        ("bad_g10_field", lambda d: d["kill_gates"]["G10_weft_loom_artifact_contract"].__setitem__("weights_in_git", 1)),
    ]
    for label, mutator in data_mutations:
        _expect_fail(label, lambda m=mutator: _mut(m))
    _expect_fail("bad_g10_repo_weights", lambda: _mut(lambda _d: None, weight_cnt=1))

    return 21 + len(data_mutations) + 1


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
    task_meta = {p.task.task_id: (p.tier, str(p.seed)) for p in problems}

    repo_weight_count = _count_repo_weight_files(repo_root)
    metrics = _verify_data_invariants(data, task_meta=task_meta, repo_weight_count=repo_weight_count)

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

    # Execute all 4 live R5 suites CPU-only (pure-Python + live Lean 4.36.0 oracle/tripwires).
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
