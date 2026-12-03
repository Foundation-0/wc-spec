"""Deterministic 3x -I -B Verifier for `experiments/round_05_stage4_cispo_bbp/results.json`.

Zero bare `assert`s (exact `-I -B` / `-I -O -B` / `-I -B -W error` parity), strict `type(x) is int`,
strict JSON loader (duplicate keys, NaN/Inf, `1e999` overflow, `1e-999` underflow, `-0.0`, CRLF),
strict `modal_raw.json` parsing & `score_round5_stage4` re-derivation parity (strict-type JSON
equality), non-vacuous `G1-G10` kill-gate re-derivation (`total_proofs_replayed > 0`,
`leanchecker_failures == []`, strict `max_eta_post <= eta_cap`), live local R5 suite count parity,
`SHA256SUMS` + `PREREGISTRATION.md` + `modal_raw.json` disk digest verification, full bundle
host-path/secret hygiene, rich doc/deviation parity checks, and 32 domain-valid R5 negative controls.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EXPECTED_SCHEMA = "wc_spec.round5_stage4_cispo_bbp.v1"
EXPECTED_EXPERIMENT_ID = "EXP-WC-SPEC-R05-STAGE4-CISPO-BBP"
EXPECTED_BENCHMARK_FP = "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8"
EXPECTED_STAGE4_MANIFEST_SHA = "ae1f8a6cb7fcf444da450c62b82a7566d4ea7903d3b5151f4c5a604d7a54bcf4"
ALLOWED_AXIOMS = frozenset({"propext", "Quot.sound"})
TIERS = ("T1", "T2", "T3", "T4")
SEEDS = ("42", "1337", "2026")
MODES = ("pass1", "pass4", "k2_repl", "union")
REQUIRED_SHA256SUM_FILES = ("PREREGISTRATION.md", "modal_raw.json", "results.json")
REQUIRED_DEVIATION_IDS = (
    "DEV-01-CISPO-POOL-40-TO-28",
    "DEV-02-EVAL-GREEDY-BS-8-TO-10",
    "DEV-03-SFT-120-TO-119-AND-TIER-SEEN",
)
MODAL_RAW_PARITY_KEYS = (
    "headline",
    "passed_task_ids",
    "by_tier",
    "by_seed",
    "by_subfamily",
    "eval_audit",
    "g2_stage4_corpus",
    "bos_audit",
    "checkpoint_selection",
    "phase_a_sft",
    "g10_bbp_telemetry",
    "phase_b_online_cispo",
    "retention",
    "riccati_hidden",
    "hardware_and_cost",
)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SHA256SUM_LINE_RE = re.compile(r"^([0-9a-f]{64})  ([^\s/][^/\r\n]*)$")
NONZERO_FLOAT_TOK_RE = re.compile(r"[1-9]")
HOST_PATH_RE = re.compile(
    "("
    + "/" + r"home/[A-Za-z0-9_.-]+|"
    + "/" + r"Users/[A-Za-z0-9_.-]+|"
    + "/" + r"root/[A-Za-z0-9_.-]+|"
    + "/" + r"workspace/[A-Za-z0-9_.-]+|"
    + r"[A-Za-z]:\\\\Users\\\\)"
)
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|" + r"ghp" + r"_[A-Za-z0-9]{12,}|" + r"hf" + r"_[A-Za-z0-9]{16,})")
WEIGHT_EXTS = frozenset({".safetensors", ".pt", ".pth", ".bin", ".gguf", ".ckpt", ".slqw", ".slgb", ".slhs", ".npy", ".npz", ".pkl"})


class VerifyError(ValueError):
    """Typed fail-closed verifier error with stable semantic refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise VerifyError(code, msg)


def require_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    require(type(val) is int, "R5_07_BOOL_AS_INT", f"{name} must be strict int, got {type(val).__name__}")
    if lo is not None:
        require(val >= lo, "R5_INT_RANGE", f"{name}={val} < {lo}")
    if hi is not None:
        require(val <= hi, "R5_INT_RANGE", f"{name}={val} > {hi}")
    return val


def require_bool(val: Any, name: str) -> bool:
    require(type(val) is bool, "R5_BOOL_TYPE", f"{name} must be bool, got {type(val).__name__}")
    return val


def require_finite_num(val: Any, name: str) -> float:
    require(not isinstance(val, bool) and isinstance(val, (int, float)), "R5_NUM_TYPE", f"{name} must be real number")
    out = float(val)
    require(math.isfinite(out), "R5_02_NONFINITE_NAN", f"{name} must be finite")
    return out


def strict_json_eq(a: Any, b: Any) -> bool:
    """Strict-type recursive JSON equality (never equates True == 1 or False == 0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_json_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "R5_01_DUPLICATE_KEY", f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _parse_int_bounded(tok: str) -> int:
    require(len(tok) <= 64, "R5_INT_LITERAL_LEN", f"integer literal exceeds 64 chars: {tok[:20]!r}")
    return int(tok)


def _parse_float_finite(tok: str) -> float:
    require(len(tok) <= 64, "R5_FLOAT_LITERAL_LEN", f"float literal exceeds 64 chars: {tok[:20]!r}")
    val = float(tok)
    if not math.isfinite(val):
        raise VerifyError("R5_03_FLOAT_OVERFLOW", f"non-finite float literal {tok!r}")
    if val == 0.0:
        if math.copysign(1.0, val) == -1.0:
            raise VerifyError("R5_05_SIGNED_NEG_ZERO", f"signed negative zero forbidden: {tok!r}")
        mantissa = tok.lower().split("e", 1)[0]
        if NONZERO_FLOAT_TOK_RE.search(mantissa):
            raise VerifyError("R5_04_FLOAT_UNDERFLOW", f"nonzero float literal underflowed to 0.0: {tok!r}")
    return val


def _reject_constant(tok: str) -> Any:
    raise VerifyError("R5_02_NONFINITE_NAN", f"forbidden JSON constant {tok!r}")


def strict_json_loads(raw_text: str) -> Any:
    require("\r" not in raw_text, "R5_06_CRLF_FORBIDDEN", "CRLF forbidden in JSON")
    return json.loads(
        raw_text,
        object_pairs_hook=_strict_pairs_hook,
        parse_int=_parse_int_bounded,
        parse_float=_parse_float_finite,
        parse_constant=_reject_constant,
    )


def wilson_ci95(k: int, n: int) -> list[float]:
    require_int(k, "k", lo=0)
    require_int(n, "n", lo=1)
    require(k <= n, "R5_INT_RANGE", f"k={k} > n={n}")
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def exact_mcnemar_two_sided(b_newly_solved: int, c_lost: int) -> float:
    require_int(b_newly_solved, "b_newly_solved", lo=0)
    require_int(c_lost, "c_lost", lo=0)
    n = b_newly_solved + c_lost
    if n == 0:
        return 1.0
    k = min(b_newly_solved, c_lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return round(min(1.0, 2.0 * tail), 6)


def exact_mcnemar_one_sided_gain(b_newly_solved: int, c_lost: int) -> float:
    require_int(b_newly_solved, "b_newly_solved", lo=0)
    require_int(c_lost, "c_lost", lo=0)
    n = b_newly_solved + c_lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(b_newly_solved, n + 1)) / float(1 << n)
    return round(min(1.0, tail), 6)


def compute_paired_comparison(old_ids: set[str], new_ids: set[str], eligible: set[str]) -> dict[str, Any]:
    a = old_ids & eligible
    b = new_ids & eligible
    retained = len(a & b)
    newly_solved = len(b - a)
    lost = len(a - b)
    neither = len(eligible - (a | b))
    return {
        "n": len(eligible),
        "baseline_passed": len(a),
        "r05_passed": len(b),
        "retained": retained,
        "newly_solved": newly_solved,
        "lost": lost,
        "neither": neither,
        "net": len(b) - len(a),
        "mcnemar_p_two_sided": exact_mcnemar_two_sided(newly_solved, lost),
        "mcnemar_p_one_sided_gain": exact_mcnemar_one_sided_gain(newly_solved, lost),
    }


def _load_score_round5_module(repo_root: Path, *, scorer_path: Path | None = None) -> Any:
    target = scorer_path if scorer_path is not None else (repo_root / "scripts" / "score_round5_stage4.py")
    require(target.is_file(), "R5_08_BAD_SCHEMA", "missing scripts/score_round5_stage4.py")
    spec = importlib.util.spec_from_file_location("_wc_spec_score_round5", target)
    require(spec is not None and spec.loader is not None, "R5_08_BAD_SCHEMA", "failed to load score_round5_stage4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_wc_spec_score_round5"] = mod
    spec.loader.exec_module(mod)
    return mod


def rederive_kill_gates(data: Mapping[str, Any]) -> dict[str, str]:
    """Re-derive all ten preregistered kill gates G1..G10 strictly and non-vacuously."""
    r5 = data["r5_selfchecks_local"]
    ea = data["eval_audit"]
    lp = data["local_lean_parity"]
    g2 = data["g2_stage4_corpus"]
    bos = data["bos_audit"]
    ret = data["retention"]
    bt = data["by_tier"]
    pa = data["phase_a_sft"]
    pb = data["phase_b_online_cispo"]
    bbp = data["g10_bbp_telemetry"]
    ric = data["riccati_hidden"]
    rt = data["runtime"]
    hc = data["hardware_and_cost"]
    hl = data["headline"]

    ze_aud = require_int(ea["zero_escape_audited"], "ea.ze_audited", lo=0)
    ze_pass = require_int(ea["zero_escape_passed"], "ea.ze_passed", lo=0)
    tot_rep = require_int(lp["total_proofs_replayed"], "lp.replayed", lo=0)
    lc_fails = lp["leanchecker_failures"]
    obs_loc = lp["observed_axioms_local"]
    obs_mod = ea["observed_axioms_modal"]

    r5_counts_ok = (
        require_bool(r5["all_passed"], "r5.all_passed")
        and require_int(r5["lean_oracle_caught"], "r5.lo_c", lo=0) == require_int(r5["lean_oracle_total"], "r5.lo_t", lo=1)
        and r5["lean_oracle_total"] >= 14
        and require_int(r5["kernel_tripwires_caught"], "r5.tw_c", lo=0) == require_int(r5["kernel_tripwires_total"], "r5.tw_t", lo=1)
        and r5["kernel_tripwires_total"] >= 3
        and require_int(r5["zero_escape_caught"], "r5.ze_c", lo=0) == require_int(r5["zero_escape_total"], "r5.ze_t", lo=1)
        and r5["zero_escape_total"] >= 18
        and require_int(r5["goodhart_caught"], "r5.gh_c", lo=0) == require_int(r5["goodhart_total"], "r5.gh_t", lo=1)
        and r5["goodhart_total"] >= 6
        and require_int(r5["antidoom_caught"], "r5.ad_c", lo=0) == require_int(r5["antidoom_total"], "r5.ad_t", lo=1)
        and r5["antidoom_total"] >= 7
        and require_int(r5["antidoom_valid_fp"], "r5.ad_fp", lo=0) == 0
    )
    g1_ok = (
        r5_counts_ok
        and ze_aud > 0
        and tot_rep > 0
        and ze_aud == ze_pass
        and tot_rep == ze_aud
        and isinstance(ea["zero_escape_failures"], list)
        and len(ea["zero_escape_failures"]) == 0
        and require_int(ea["forbidden_axioms_total"], "ea.forb", lo=0) == 0
        and require_int(ea["solved_grind_hits"], "ea.grind", lo=0) == 0
        and require_int(lp["local_forbidden_axioms_total"], "lp.forb", lo=0) == 0
        and require_int(lp["local_solved_grind_hits"], "lp.grind", lo=0) == 0
        and require_int(lp["local_zero_escape_passed"], "lp.ze", lo=0) == tot_rep
    )
    g2_ok = (
        g2["manifest_sha256"] == EXPECTED_STAGE4_MANIFEST_SHA
        and require_int(g2["verified_shards_count"], "g2.shards", lo=0) == 6
        and require_int(g2["rows_scanned"], "g2.rows", lo=0) > 0
        and require_int(g2["exact_matches"], "g2.exact", lo=0) == 0
        and require_int(g2["alpha_ast_matches"], "g2.alpha", lo=0) == 0
        and require_int(g2["ngram13_overlaps"], "g2.ng13", lo=0) == 0
        and require_bool(g2["pairwise_disjoint_verified"], "g2.disjoint")
    )
    g3_ok = (
        tot_rep > 0
        and tot_rep == ze_aud
        and isinstance(lc_fails, list)
        and len(lc_fails) == 0
        and isinstance(obs_loc, Mapping)
        and set(obs_loc.keys()) <= ALLOWED_AXIOMS
        and strict_json_eq(dict(obs_loc), dict(obs_mod))
        and require_bool(lp["parity_100pct"], "lp.parity")
        and require_bool(lp["leanchecker_used"], "lp.lc_used")
        and require_bool(lp["pass1_exact_match"], "lp.p1")
        and require_bool(lp["pass4_exact_match"], "lp.p4")
        and require_bool(lp["k2_repl_exact_match"], "lp.k2")
        and require_bool(lp["union_exact_match"], "lp.union")
        and require_int(lp["local_lean_passed"], "lp.lean_ok", lo=0) == tot_rep
        and require_int(lp["leanchecker_passed"], "lp.lc_ok", lo=0) == tot_rep
    )
    t3_rec = (
        require_int(bt["T3"]["combined_pass4_or_k2_passed"], "bt.T3.union", lo=0) >= 20
        or require_int(bt["T3"]["pass_k2_repl_passed"], "bt.T3.k2", lo=0) >= 18
    )
    g4_ok = (
        require_int(bos["violation_count"], "bos.viol", lo=0) == 0
        and require_int(bos["checked"], "bos.checked", lo=0) > 0
        and require_finite_num(ret["final_vs_base_top1_drop_pp"], "ret.drop") < 2.0
        and t3_rec
        and require_int(bt["T2"]["combined_pass4_or_k2_passed"], "bt.T2.union", lo=0) >= 9
        and require_int(bt["T4"]["combined_pass4_or_k2_passed"], "bt.T4.union", lo=0) >= 15
    )

    sg = pa["geometry"]
    si = pa["actgra_init"]
    eta_cap = require_finite_num(sg["eta_cap_per_layer"], "sg.eta_cap")
    sft_geom_ok = (
        require_int(si["non_lm_trainable"], "si.non_lm", lo=0) == 0
        and require_int(si["frozen_l0_9_trainable"], "si.frozen", lo=0) == 0
        and require_int(si["henrici_kv_l15plus_trainable"], "si.henrici", lo=0) == 0
        and require_finite_num(sg["max_qr_orth_err"], "sg.qr") < 1e-6
        and require_finite_num(sg["max_nullspace_leak"], "sg.leak") < 1e-6
        and require_finite_num(sg["max_radial_cos"], "sg.rcos") < 1e-6
        and require_finite_num(sg["max_eta_post"], "sg.eta") <= eta_cap
    )
    cispo_steps = require_int(pb["steps_completed"], "pb.steps", lo=0)
    cispo_geom_ok = True
    if cispo_steps > 0:
        cg = pb["geometry"]
        ci = pb["actgra_init"]
        cispo_geom_ok = (
            require_int(ci["non_lm_trainable"], "ci.non_lm", lo=0) == 0
            and require_int(ci["frozen_l0_9_trainable"], "ci.frozen", lo=0) == 0
            and require_int(ci["henrici_kv_l15plus_trainable"], "ci.henrici", lo=0) == 0
            and require_finite_num(cg["max_qr_orth_err"], "cg.qr") < 1e-6
            and require_finite_num(cg["max_nullspace_leak"], "cg.leak") < 1e-6
            and require_finite_num(cg["max_radial_cos"], "cg.rcos") < 1e-6
            and require_finite_num(cg["max_eta_post"], "cg.eta") <= eta_cap
        )
    vram_headroom = require_finite_num(hc["vram_free_headroom_gb"], "hc.headroom")
    g5_ok = sft_geom_ok and cispo_geom_ok and (vram_headroom > 50.0) and require_bool(hc["nvml"]["telemetry_complete"], "nvml.complete")

    min_ent = pb["min_protected_entropy"]
    g6_ok = (
        require_int(pb["online_rollout_stats"]["groups_active"], "pb.groups", lo=0) >= 4
        and cispo_steps >= 2
        and (not require_bool(pb["goodhart_halted"], "pb.gh_halted"))
        and min_ent is not None
        and require_finite_num(min_ent, "pb.min_ent") > 0.05
        and require_int(pb["online_rollout_stats"]["zero_escape_breaches"], "pb.ze_breach", lo=0) == 0
    )
    g7_ok = (
        require_int(ric["truncation_max_length"], "ric.max_len", lo=1) == 2048
        and require_int(ric["non_k1_prompt_truncated_tasks"], "ric.trunc", lo=0) == 0
        and require_int(ea["antidoom_fp_on_verified"], "ea.ad_fp", lo=0) == 0
    )
    g8_ok = (not require_bool(rt["allow_tf32_matmul"], "rt.tf32_mm")) and (not require_bool(rt["allow_tf32_cudnn"], "rt.tf32_cd"))

    spend_ok = (
        require_finite_num(hc["estimated_modal_cost_usd"], "hc.cost") <= 7.50
        and require_finite_num(hc["container_wall_sec"], "hc.wall") <= 5700.0
    )
    eff_ok = (
        require_int(hl["pass1_passed"], "hl.p1", lo=0, hi=120) > 44
        and require_int(hl["pass4_passed"], "hl.p4", lo=0, hi=120) > 55
        and require_int(hl["combined_pass4_or_k2_passed"], "hl.union", lo=0, hi=120) > 65
    )
    if not spend_ok:
        g9_val = "FAIL_SPEND"
    elif not eff_ok:
        g9_val = "FAIL_PRIMARY_EFFICACY"
    else:
        g9_val = "PASS"

    g10_ok = (
        require_int(bbp["summary"]["num_checkpoints"], "bbp.ckpts", lo=0) >= 4
        and len(bbp["probe_layers"]) == 5
        and set(data["paired_mcnemar_vs_r03"].keys()) == set(MODES)
        and set(data["paired_mcnemar_vs_r04"].keys()) == set(MODES)
    )

    return {
        "G1_zero_escape_axioms": "PASS" if g1_ok else "FAIL",
        "G2_zero_leak_stage4": "PASS" if g2_ok else "FAIL",
        "G3_local_modal_parity": "PASS" if g3_ok else "FAIL",
        "G4_retention_t3_recovery_bos": "PASS" if g4_ok else "FAIL",
        "G5_actgra_fp64_vram_headroom": "PASS" if g5_ok else "FAIL",
        "G6_cispo_anti_collapse": "PASS" if g6_ok else "FAIL",
        "G7_riccati_2048_antidoom": "PASS" if g7_ok else "FAIL",
        "G8_allow_tf32_false": "PASS" if g8_ok else "FAIL",
        "G9_primary_efficacy_spend": g9_val,
        "G10_bbp_mcnemar_hygiene": "PASS" if g10_ok else "FAIL",
    }


def _build_synthetic_population() -> dict[str, tuple[str, str, str]]:
    """Deterministic mapping task_id -> (tier, seed, subfamily_tag) for 120-task benchmark."""
    out: dict[str, tuple[str, str, str]] = {}
    for sd in SEEDS:
        for tier in TIERS:
            for idx in range(10):
                out[f"fresh_s{sd}_{tier}_{idx:02d}"] = (tier, sd, f"{tier}_sf_{idx // 2}")
    return out


def validate_modal_raw_parity(
    data: Mapping[str, Any],
    raw_data: Mapping[str, Any],
    *,
    suite_index: Mapping[str, tuple[str, str, str]],
    score_mod: Any,
    r03_ids: Mapping[str, set[str]] | None = None,
    r04_ids: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Invoke `score_round5_stage4.derive_from_modal_raw` and enforce strict-type parity vs `results.json`."""
    try:
        derived = score_mod.derive_from_modal_raw(
            raw_data, suite_index=suite_index, r03_ids=r03_ids, r04_ids=r04_ids
        )
    except Exception as exc:
        code = getattr(exc, "code", "R5_25_MODAL_RAW_EMPTY_OR_CORRUPT")
        raise VerifyError(str(code), str(exc)) from exc

    for key in MODAL_RAW_PARITY_KEYS:
        require(
            strict_json_eq(data.get(key), derived[key]),
            "R5_26_MODAL_RAW_PARITY_DRIFT",
            f"results.json[{key!r}] diverges from modal_raw.json re-derivation",
        )
    for rk, rv in derived["runtime_modal"].items():
        require(
            strict_json_eq(data["runtime"].get(rk), rv),
            "R5_26_MODAL_RAW_PARITY_DRIFT",
            f"results.json.runtime[{rk!r}] diverges from modal_raw.json",
        )
    lp = data["local_lean_parity"]
    require(
        require_int(lp["total_proofs_replayed"], "lp.replayed", lo=1) == derived["total_solved_proofs"],
        "R5_26_MODAL_RAW_PARITY_DRIFT",
        "local_lean_parity.total_proofs_replayed != modal_raw solved proofs",
    )
    require(
        strict_json_eq(lp["observed_axioms_local"], derived["observed_axioms"]),
        "R5_26_MODAL_RAW_PARITY_DRIFT",
        "local_lean_parity.observed_axioms_local != modal_raw observed_axioms",
    )
    return {"total_solved_proofs": derived["total_solved_proofs"], "modal_raw_verified": True}


def validate_prereg_deviation_ledger(data: Mapping[str, Any]) -> None:
    """Verify explicit preregistration-deviation and two-container provenance disclosure (P1-2)."""
    devs = data.get("preregistration_deviations")
    require(isinstance(devs, list) and len(devs) == 3, "R5_08_BAD_SCHEMA", "preregistration_deviations must list all 3 deviations")
    dev_ids = tuple(d.get("id") for d in devs if isinstance(d, Mapping))
    require(dev_ids == REQUIRED_DEVIATION_IDS, "R5_08_BAD_SCHEMA", f"unexpected deviation IDs {dev_ids!r}")
    prov = data.get("two_container_provenance")
    require(isinstance(prov, Mapping), "R5_08_BAD_SCHEMA", "missing two_container_provenance")
    require(require_bool(prov.get("container1_json_receipt_committed"), "prov.c1_rcpt") is False, "R5_08_BAD_SCHEMA", "container1_json_receipt_committed must be False")
    require(require_int(prov.get("sft_examples_stepped"), "prov.stepped", lo=1) == 952, "R5_08_BAD_SCHEMA", "sft_examples_stepped must equal 952 (119*8)")
    require(require_int(prov.get("sft_split_total"), "prov.split_tot", lo=1) == 960, "R5_08_BAD_SCHEMA", "sft_split_total must equal 960")
    require(
        require_int(prov.get("bos_audit_disk_verified_checked"), "prov.bos", lo=1) == require_int(data["bos_audit"]["checked"], "bos.checked", lo=1),
        "R5_08_BAD_SCHEMA",
        "two_container_provenance.bos_audit_disk_verified_checked != bos_audit.checked",
    )


def validate_results_dict(
    data: Mapping[str, Any],
    *,
    suite_index: Mapping[str, tuple[str, str, str]] | None = None,
    r03_ids: Mapping[str, set[str]] | None = None,
    r04_ids: Mapping[str, set[str]] | None = None,
    expected_modal_raw_sha: str | None = None,
    expected_prereg_sha: str | None = None,
) -> dict[str, Any]:
    """Validate all mathematical invariants, set identities, paired McNemar, and G1..G10."""
    require(isinstance(data, Mapping), "R5_08_BAD_SCHEMA", "top-level results must be JSON object")
    require(data.get("schema") == EXPECTED_SCHEMA, "R5_08_BAD_SCHEMA", f"unexpected schema {data.get('schema')!r}")
    require(data.get("experiment_id") == EXPECTED_EXPERIMENT_ID, "R5_08_BAD_SCHEMA", "unexpected experiment_id")

    prereg_sha = data.get("preregistration_sha256")
    raw_sha = data.get("modal_raw_sha256")
    require(isinstance(prereg_sha, str) and bool(HEX64_RE.match(prereg_sha)), "R5_24_PREREG_OR_RAW_SHA_MISMATCH", "invalid preregistration_sha256")
    require(isinstance(raw_sha, str) and bool(HEX64_RE.match(raw_sha)), "R5_24_PREREG_OR_RAW_SHA_MISMATCH", "invalid modal_raw_sha256")
    if expected_prereg_sha is not None:
        require(prereg_sha == expected_prereg_sha, "R5_24_PREREG_OR_RAW_SHA_MISMATCH", "preregistration_sha256 mismatch vs disk")
    if expected_modal_raw_sha is not None:
        require(raw_sha == expected_modal_raw_sha, "R5_24_PREREG_OR_RAW_SHA_MISMATCH", "modal_raw_sha256 mismatch vs disk")

    validate_prereg_deviation_ledger(data)

    bm = data["benchmark"]
    require(bm.get("benchmark_fingerprint_sha256") == EXPECTED_BENCHMARK_FP, "R5_09_BENCHMARK_FP_MISMATCH", "benchmark fingerprint mismatch")
    require(require_int(bm.get("total_theorems"), "benchmark.total_theorems", lo=1) == 120, "R5_09_BENCHMARK_FP_MISMATCH", "expected 120 theorems")

    pop = dict(suite_index) if suite_index is not None else _build_synthetic_population()
    all_ids = set(pop.keys())

    pids = data["passed_task_ids"]
    sets: dict[str, set[str]] = {}
    for m in MODES:
        raw_list = pids[m]
        require(isinstance(raw_list, list), "R5_08_BAD_SCHEMA", f"passed_task_ids.{m} must be list")
        s = set(raw_list)
        require(len(s) == len(raw_list) and s <= all_ids, "R5_11_UNION_SET_MISMATCH", f"duplicate or unknown task IDs in {m}")
        sets[m] = s

    require(sets["pass1"] <= sets["pass4"], "R5_10_PASS1_NOT_SUBSET_PASS4", "pass1 must be subset of pass4")
    require(sets["pass1"] <= sets["k2_repl"], "R5_11_UNION_SET_MISMATCH", "pass1 must be subset of k2_repl")
    require(sets["union"] == (sets["pass4"] | sets["k2_repl"]), "R5_11_UNION_SET_MISMATCH", "union must equal pass4 | k2_repl")

    hl = data["headline"]
    p1_n = require_int(hl["pass1_passed"], "headline.pass1_passed", lo=0, hi=120)
    p4_n = require_int(hl["pass4_passed"], "headline.pass4_passed", lo=0, hi=120)
    k2_n = require_int(hl["pass_k2_repl_passed"], "headline.pass_k2_repl_passed", lo=0, hi=120)
    un_n = require_int(hl["combined_pass4_or_k2_passed"], "headline.combined_pass4_or_k2_passed", lo=0, hi=120)
    resc_n = require_int(hl["k2_rescued_count"], "headline.k2_rescued_count", lo=0, hi=120)
    require(p1_n == len(sets["pass1"]), "R5_11_UNION_SET_MISMATCH", "pass1 count != len(passed_task_ids.pass1)")
    require(p4_n == len(sets["pass4"]), "R5_11_UNION_SET_MISMATCH", "pass4 count != len(passed_task_ids.pass4)")
    require(k2_n == len(sets["k2_repl"]), "R5_11_UNION_SET_MISMATCH", "k2 count != len(passed_task_ids.k2_repl)")
    require(un_n == len(sets["union"]), "R5_11_UNION_SET_MISMATCH", "union count != len(passed_task_ids.union)")
    require(resc_n == len(sets["k2_repl"] - sets["pass1"]), "R5_11_UNION_SET_MISMATCH", "k2_rescued_count mismatch")
    require(require_bool(hl["beats_deepseek_v41_flash_1turn_p1"], "hl.beats_ds") == (p1_n > 50), "R5_08_BAD_SCHEMA", "beats_deepseek flag mismatch")

    for count, rate_k, ci_k in (
        (p1_n, "pass1_rate", "pass1_ci95"),
        (p4_n, "pass4_rate", "pass4_ci95"),
        (k2_n, "pass_k2_repl_rate", "pass_k2_repl_ci95"),
        (un_n, "combined_pass4_or_k2_rate", "combined_pass4_or_k2_ci95"),
    ):
        require(require_finite_num(hl[rate_k], rate_k) == round(count / 120.0, 4), "R5_12_WILSON_CI_DRIFT", f"{rate_k} mismatch")
        require(hl[ci_k] == wilson_ci95(count, 120), "R5_12_WILSON_CI_DRIFT", f"{ci_k} Wilson CI mismatch")

    bt = data["by_tier"]
    for tier in TIERS:
        elig = {tid for tid, (t, _s, _sf) in pop.items() if t == tier}
        row = bt[tier]
        require(require_int(row["n"], f"by_tier.{tier}.n", lo=1) == len(elig), "R5_13_TIER_SUM_DRIFT", f"tier {tier} n mismatch")
        for col, m in (
            ("pass1_passed", "pass1"),
            ("pass4_passed", "pass4"),
            ("pass_k2_repl_passed", "k2_repl"),
            ("combined_pass4_or_k2_passed", "union"),
        ):
            v = require_int(row[col], f"by_tier.{tier}.{col}", lo=0, hi=len(elig))
            require(v == len(elig & sets[m]), "R5_13_TIER_SUM_DRIFT", f"tier {tier} {col} mismatch")

    bs = data["by_seed"]
    for sd in SEEDS:
        elig = {tid for tid, (_t, s, _sf) in pop.items() if s == sd}
        row = bs[sd]
        require(require_int(row["n"], f"by_seed.{sd}.n", lo=1) == len(elig), "R5_14_SEED_SUM_DRIFT", f"seed {sd} n mismatch")
        for col, m in (
            ("pass1_passed", "pass1"),
            ("pass4_passed", "pass4"),
            ("pass_k2_repl_passed", "k2_repl"),
            ("combined_pass4_or_k2_passed", "union"),
        ):
            v = require_int(row[col], f"by_seed.{sd}.{col}", lo=0, hi=len(elig))
            require(v == len(elig & sets[m]), "R5_14_SEED_SUM_DRIFT", f"seed {sd} {col} mismatch")

    for key_name, ref_sets in (("paired_mcnemar_vs_r03", r03_ids), ("paired_mcnemar_vs_r04", r04_ids)):
        tbl = data[key_name]
        for m in MODES:
            for sl in ("all", *TIERS):
                rec = tbl[m][sl]
                b_new = require_int(rec["newly_solved"], f"{key_name}.{m}.{sl}.newly_solved", lo=0)
                c_lost = require_int(rec["lost"], f"{key_name}.{m}.{sl}.lost", lo=0)
                ret_n = require_int(rec["retained"], f"{key_name}.{m}.{sl}.retained", lo=0)
                nei_n = require_int(rec["neither"], f"{key_name}.{m}.{sl}.neither", lo=0)
                tot_n = require_int(rec["n"], f"{key_name}.{m}.{sl}.n", lo=1)
                require(ret_n + b_new + c_lost + nei_n == tot_n, "R5_15_MCNEMAR_P_DRIFT", f"{key_name}.{m}.{sl} 2x2 sum mismatch")
                require(require_int(rec["net"], f"{key_name}.{m}.{sl}.net") == b_new - c_lost, "R5_15_MCNEMAR_P_DRIFT", "net != b - c")
                require(
                    require_finite_num(rec["mcnemar_p_two_sided"], "p2") == exact_mcnemar_two_sided(b_new, c_lost),
                    "R5_15_MCNEMAR_P_DRIFT",
                    f"{key_name}.{m}.{sl} two-sided McNemar p mismatch",
                )
                require(
                    require_finite_num(rec["mcnemar_p_one_sided_gain"], "p1") == exact_mcnemar_one_sided_gain(b_new, c_lost),
                    "R5_15_MCNEMAR_P_DRIFT",
                    f"{key_name}.{m}.{sl} one-sided McNemar p mismatch",
                )
                if ref_sets is not None:
                    elig = all_ids if sl == "all" else {tid for tid, (t, _s, _sf) in pop.items() if t == sl}
                    expected_rec = compute_paired_comparison(ref_sets[m], sets[m], elig)
                    require(rec == expected_rec, "R5_15_MCNEMAR_P_DRIFT", f"{key_name}.{m}.{sl} disagrees with sealed baseline")

    expected_gates = rederive_kill_gates(data)
    recorded_gates = data["kill_gates"]
    gate_codes = {
        "G1_zero_escape_axioms": "R5_16_G1_FORBIDDEN_AXIOM_SPIN",
        "G2_zero_leak_stage4": "R5_17_G2_LEAK_SPIN",
        "G3_local_modal_parity": "R5_18_G3_PARITY_SPIN",
        "G5_actgra_fp64_vram_headroom": "R5_19_G5_VRAM_HEADROOM_SPIN",
        "G6_cispo_anti_collapse": "R5_20_G6_ENTROPY_COLLAPSE_SPIN",
        "G7_riccati_2048_antidoom": "R5_21_G7_RICCATI_TRUNC_SPIN",
        "G8_allow_tf32_false": "R5_22_G8_TF32_TRUE_SPIN",
        "G9_primary_efficacy_spend": "R5_23_G9_SPEND_OVER_CAP_SPIN",
    }
    require(set(recorded_gates.keys()) == set(expected_gates.keys()), "R5_08_BAD_SCHEMA", "kill_gates key drift")
    for gk, exp_val in expected_gates.items():
        if recorded_gates[gk] != exp_val:
            raise VerifyError(gate_codes.get(gk, "R5_08_BAD_SCHEMA"), f"kill gate {gk} mismatch: recorded={recorded_gates[gk]!r} vs rederived={exp_val!r}")

    return {"expected_gates": expected_gates, "headline": dict(hl)}


def verify_sha256sums(r5_dir: Path, sha_text: str) -> dict[str, str]:
    """Verify `SHA256SUMS` covers required R05 artifacts and matches exact on-disk SHA-256 digests."""
    require("\r" not in sha_text, "R5_06_CRLF_FORBIDDEN", "CRLF forbidden in SHA256SUMS")
    entries: dict[str, str] = {}
    for line in sha_text.splitlines():
        m = SHA256SUM_LINE_RE.match(line)
        require(m is not None, "R5_24_PREREG_OR_RAW_SHA_MISMATCH", f"malformed SHA256SUMS line: {line!r}")
        digest, fname = m.group(1), m.group(2)
        require(fname not in entries, "R5_24_PREREG_OR_RAW_SHA_MISMATCH", f"duplicate SHA256SUMS entry {fname!r}")
        fpath = r5_dir / fname
        require(fpath.is_file(), "R5_24_PREREG_OR_RAW_SHA_MISMATCH", f"SHA256SUMS target missing: {fname!r}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        require(actual == digest, "R5_24_PREREG_OR_RAW_SHA_MISMATCH", f"SHA256SUMS digest mismatch for {fname!r}")
        entries[fname] = digest
    for req_name in REQUIRED_SHA256SUM_FILES:
        require(req_name in entries, "R5_24_PREREG_OR_RAW_SHA_MISMATCH", f"SHA256SUMS missing {req_name!r}")
    return entries


def scan_bundle_text_hygiene(named_texts: Mapping[str, str]) -> int:
    """Scan all Round-05 text/JSON/code artifacts for LF-only, zero host paths, and zero secrets."""
    for label, txt in named_texts.items():
        require("\r" not in txt, "R5_06_CRLF_FORBIDDEN", f"CRLF forbidden in {label}")
        require(not HOST_PATH_RE.search(txt), "R5_HYGIENE_HOST_PATH", f"host path found in {label}")
        require(not SECRET_RE.search(txt), "R5_HYGIENE_SECRET", f"secret pattern found in {label}")
    return len(named_texts)


def validate_doc_parity(
    data: Mapping[str, Any],
    report_text: str,
    index_text: str,
    readme_text: str,
    *,
    submission_yaml_text: str | None = None,
) -> None:
    """Verify REPORT.md, experiments/INDEX.md, README.md, and submission YAML match verified results.json."""
    scan_bundle_text_hygiene({"REPORT.md": report_text, "INDEX.md": index_text, "README.md": readme_text})
    hl = data["headline"]
    bt = data["by_tier"]
    hc = data["hardware_and_cost"]
    pb = data["phase_b_online_cispo"]
    ric = data["riccati_hidden"]
    lp = data["local_lean_parity"]
    bos = data["bos_audit"]

    p1 = f"{hl['pass1_passed']}/120"
    p4 = f"{hl['pass4_passed']}/120"
    k2 = f"{hl['pass_k2_repl_passed']}/120"
    un = f"{hl['combined_pass4_or_k2_passed']}/120"
    t_row = " | ".join(
        f"**`{bt[t]['pass1_passed']} / {bt[t]['pass4_passed']} / {bt[t]['pass_k2_repl_passed']} / {bt[t]['combined_pass4_or_k2_passed']}`**"
        for t in TIERS
    )
    report_needles = (
        data["experiment_id"],
        data["status_tag"],
        data["preregistration_sha256"][:16],
        data["modal_raw_sha256"][:16],
        p1,
        p4,
        k2,
        un,
        t_row,
        f"{lp['leanchecker_passed']}/{lp['total_proofs_replayed']}",
        f"{bos['checked']}/{bos['checked']}",
        f"{hc['vram_free_headroom_gb']} GB",
        f"${hc['estimated_modal_cost_usd']:.4f}",
        f"{pb['min_protected_entropy']:.5f}",
        f"{ric['mean_rho_hat_measured_non_k1']:.5f}",
        data["kill_gates"]["G9_primary_efficacy_spend"],
        "Preregistration Deviations",
        "DEV-01",
        "DEV-02",
        "DEV-03",
        "952",
        "0.51%",
        "2.63%",
        "VERIFIED_EARLY_HALT = 73",
        "scripts/score_round5_stage4.py",
    )
    for needle in report_needles:
        require(needle in report_text, "R5_DOC_PARITY", f"REPORT.md missing {needle!r}")
    require("1,214" not in report_text, "R5_DOC_PARITY", "REPORT.md must not contain unbacked 1,214 BOS claim")
    require("climbed cleanly" not in report_text, "R5_DOC_PARITY", "REPORT.md must not smooth non-monotonic CISPO dips")

    for needle in ("Round 05", p1, p4, k2, un, "round_05_stage4_cispo_bbp", "score_round5_stage4.py", "SHA256SUMS"):
        require(needle in index_text, "R5_DOC_PARITY", f"INDEX.md missing {needle!r}")
    require("Round 05" in readme_text and p1 in readme_text and "score_round5_stage4.py" in readme_text, "R5_DOC_PARITY", "README.md missing Round 05 summary")
    if submission_yaml_text is not None:
        scan_bundle_text_hygiene({"submission_ft_lean.yaml": submission_yaml_text})
        require(
            "final_review: false" in submission_yaml_text and "round05_status:" in submission_yaml_text,
            "R5_DOC_PARITY",
            "submission_ft_lean.yaml missing draft/round05_status disclosure",
        )


def _expect_code(name: str, expected_code: str, fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        fn()
    except VerifyError as exc:
        require(exc.code == expected_code, "R5_CONTROL_WRONG_CODE", f"{name}: got {exc.code}, expected {expected_code}")
        return {"control": name, "expected_code": expected_code, "caught": True}
    raise VerifyError("R5_CONTROL_NOT_CAUGHT", f"R5 negative control {name} unexpectedly passed")


def run_r5_negative_controls(
    baseline_data: Mapping[str, Any],
    *,
    baseline_raw: Mapping[str, Any] | None = None,
    suite_index: Mapping[str, tuple[str, str, str]] | None = None,
    score_mod: Any | None = None,
) -> dict[str, Any]:
    """Execute 32 domain-valid R5 negative controls verifying every fail-closed guard."""
    base = copy.deepcopy(dict(baseline_data))
    pop = dict(suite_index) if suite_index is not None else _build_synthetic_population()

    def _mut(mutate_fn: Callable[[dict[str, Any]], None]) -> Callable[[], Any]:
        def _run() -> None:
            d = copy.deepcopy(base)
            mutate_fn(d)
            validate_results_dict(d, suite_index=pop)
        return _run

    def _mut_raw(mutate_fn: Callable[[dict[str, Any]], None]) -> Callable[[], Any]:
        def _run() -> None:
            r = copy.deepcopy(dict(baseline_raw)) if baseline_raw is not None else {"schema": "bad"}
            mutate_fn(r)
            validate_modal_raw_parity(base, r, suite_index=pop, score_mod=score_mod)
        return _run

    def _flip_first_eval_pass(r: dict[str, Any]) -> None:
        if "eval_records" in r and r["eval_records"]:
            att0 = r["eval_records"][0]["turn1"][0]
            was_valid_pass = bool(att0["passed"]) and len(att0["forbidden_axioms"]) == 0
            att0["passed"] = not was_valid_pass
            att0["forbidden_axioms"] = []
            if not was_valid_pass:
                r["eval_records"][0]["turn2"] = None
            else:
                r["eval_records"][0]["turn2"] = {
                    "passed": False,
                    "observed_axioms": [],
                    "forbidden_axioms": [],
                    "extracted_proof": "by omega",
                    "diagnostic": "",
                    "reward": 0.0,
                }

    def _mut_g1_vacuous(d: dict[str, Any]) -> None:
        d["eval_audit"]["zero_escape_audited"] = 0
        d["eval_audit"]["zero_escape_passed"] = 0
        d["local_lean_parity"]["total_proofs_replayed"] = 0
        d["local_lean_parity"]["local_zero_escape_passed"] = 0
        d["kill_gates"]["G1_zero_escape_axioms"] = "PASS"

    def _mut_g3_vacuous(d: dict[str, Any]) -> None:
        d["local_lean_parity"]["total_proofs_replayed"] = 0
        d["local_lean_parity"]["local_lean_passed"] = 0
        d["local_lean_parity"]["leanchecker_passed"] = 0
        d["local_lean_parity"]["local_zero_escape_passed"] = 0
        d["eval_audit"]["zero_escape_audited"] = 0
        d["eval_audit"]["zero_escape_passed"] = 0
        d["kill_gates"]["G1_zero_escape_axioms"] = "FAIL"
        d["kill_gates"]["G3_local_modal_parity"] = "PASS"

    def _mut_g3_forged_lc_fail(d: dict[str, Any]) -> None:
        d["local_lean_parity"]["leanchecker_failures"] = ["FORGED_FAILURE"]
        d["kill_gates"]["G3_local_modal_parity"] = "PASS"

    def _mut_g5_eta_slack(d: dict[str, Any]) -> None:
        cap = float(d["phase_a_sft"]["geometry"]["eta_cap_per_layer"])
        d["phase_a_sft"]["geometry"]["max_eta_post"] = cap * 1.0005
        d["hardware_and_cost"]["vram_free_headroom_gb"] = 55.0
        d["kill_gates"]["G5_actgra_fp64_vram_headroom"] = "PASS"

    def _mut_raw_telemetry_drift(r: dict[str, Any]) -> None:
        if "hardware_and_cost" in r:
            r["hardware_and_cost"]["peak_vram_allocated_gb"] = round(float(r["hardware_and_cost"]["peak_vram_allocated_gb"]) + 0.1, 3)
            r["hardware_and_cost"]["vram_free_headroom_gb"] = round(
                float(r["hardware_and_cost"]["vram_total_gb"]) - float(r["hardware_and_cost"]["peak_vram_allocated_gb"]), 3
            )

    cases: list[tuple[str, str, Callable[[], Any]]] = [
        ("R5-01", "R5_01_DUPLICATE_KEY", lambda: strict_json_loads('{"a": 1, "a": 2}')),
        ("R5-02", "R5_02_NONFINITE_NAN", lambda: strict_json_loads('{"a": NaN}')),
        ("R5-03", "R5_03_FLOAT_OVERFLOW", lambda: strict_json_loads('{"a": 1e999}')),
        ("R5-04", "R5_04_FLOAT_UNDERFLOW", lambda: strict_json_loads('{"a": 1e-999}')),
        ("R5-05", "R5_05_SIGNED_NEG_ZERO", lambda: strict_json_loads('{"a": -0.0}')),
        ("R5-06", "R5_06_CRLF_FORBIDDEN", lambda: strict_json_loads('{"a": 1}\r\n')),
        ("R5-07", "R5_07_BOOL_AS_INT", _mut(lambda d: d["headline"].__setitem__("pass1_passed", True))),
        ("R5-08", "R5_08_BAD_SCHEMA", _mut(lambda d: d.__setitem__("schema", "wrong.schema.v0"))),
        ("R5-09", "R5_09_BENCHMARK_FP_MISMATCH", _mut(lambda d: d["benchmark"].__setitem__("benchmark_fingerprint_sha256", "0" * 64))),
        (
            "R5-10",
            "R5_10_PASS1_NOT_SUBSET_PASS4",
            _mut(lambda d: (d["passed_task_ids"].__setitem__("pass1", ["fresh_s42_T1_00"]), d["passed_task_ids"].__setitem__("pass4", []))),
        ),
        (
            "R5-11",
            "R5_11_UNION_SET_MISMATCH",
            _mut(lambda d: d["passed_task_ids"].__setitem__("union", []) if d["passed_task_ids"]["union"] else d["passed_task_ids"].__setitem__("union", ["fresh_s42_T1_00"])),
        ),
        ("R5-12", "R5_12_WILSON_CI_DRIFT", _mut(lambda d: d["headline"].__setitem__("pass1_ci95", [0.0, 100.0]))),
        ("R5-13", "R5_13_TIER_SUM_DRIFT", _mut(lambda d: d["by_tier"]["T1"].__setitem__("pass1_passed", (d["by_tier"]["T1"]["pass1_passed"] + 1) % 30))),
        ("R5-14", "R5_14_SEED_SUM_DRIFT", _mut(lambda d: d["by_seed"]["42"].__setitem__("pass1_passed", (d["by_seed"]["42"]["pass1_passed"] + 1) % 40))),
        ("R5-15", "R5_15_MCNEMAR_P_DRIFT", _mut(lambda d: d["paired_mcnemar_vs_r04"]["pass1"]["all"].__setitem__("mcnemar_p_two_sided", 0.123456))),
        ("R5-16", "R5_16_G1_FORBIDDEN_AXIOM_SPIN", _mut(lambda d: (d["eval_audit"].__setitem__("forbidden_axioms_total", 1), d["kill_gates"].__setitem__("G1_zero_escape_axioms", "PASS")))),
        ("R5-17", "R5_17_G2_LEAK_SPIN", _mut(lambda d: (d["g2_stage4_corpus"].__setitem__("ngram13_overlaps", 1), d["kill_gates"].__setitem__("G2_zero_leak_stage4", "PASS")))),
        ("R5-18", "R5_18_G3_PARITY_SPIN", _mut(lambda d: (d["local_lean_parity"].__setitem__("parity_100pct", False), d["kill_gates"].__setitem__("G3_local_modal_parity", "PASS")))),
        ("R5-19", "R5_19_G5_VRAM_HEADROOM_SPIN", _mut(lambda d: (d["hardware_and_cost"].__setitem__("vram_free_headroom_gb", 49.5), d["kill_gates"].__setitem__("G5_actgra_fp64_vram_headroom", "PASS")))),
        ("R5-20", "R5_20_G6_ENTROPY_COLLAPSE_SPIN", _mut(lambda d: (d["phase_b_online_cispo"].__setitem__("min_protected_entropy", 0.04), d["kill_gates"].__setitem__("G6_cispo_anti_collapse", "PASS")))),
        ("R5-21", "R5_21_G7_RICCATI_TRUNC_SPIN", _mut(lambda d: (d["riccati_hidden"].__setitem__("non_k1_prompt_truncated_tasks", 3), d["kill_gates"].__setitem__("G7_riccati_2048_antidoom", "PASS")))),
        ("R5-22", "R5_22_G8_TF32_TRUE_SPIN", _mut(lambda d: (d["runtime"].__setitem__("allow_tf32_matmul", True), d["kill_gates"].__setitem__("G8_allow_tf32_false", "PASS")))),
        ("R5-23", "R5_23_G9_SPEND_OVER_CAP_SPIN", _mut(lambda d: (d["hardware_and_cost"].__setitem__("estimated_modal_cost_usd", 7.51), d["kill_gates"].__setitem__("G9_primary_efficacy_spend", "PASS")))),
        ("R5-24", "R5_24_PREREG_OR_RAW_SHA_MISMATCH", _mut(lambda d: d.__setitem__("modal_raw_sha256", "not-a-sha256"))),
        ("R5-25", "R5_25_MODAL_RAW_EMPTY_OR_CORRUPT", _mut_raw(lambda r: r.__setitem__("eval_records", []))),
        ("R5-26", "R5_26_MODAL_RAW_PARITY_DRIFT", _mut_raw(_flip_first_eval_pass)),
        ("R5-27", "R5_16_G1_FORBIDDEN_AXIOM_SPIN", _mut(_mut_g1_vacuous)),
        ("R5-28", "R5_18_G3_PARITY_SPIN", _mut(_mut_g3_vacuous)),
        ("R5-29", "R5_18_G3_PARITY_SPIN", _mut(_mut_g3_forged_lc_fail)),
        ("R5-30", "R5_19_G5_VRAM_HEADROOM_SPIN", _mut(_mut_g5_eta_slack)),
        ("R5-31", "R5_26_MODAL_RAW_PARITY_DRIFT", _mut_raw(_mut_raw_telemetry_drift)),
        ("R5-32", "R5_HYGIENE_HOST_PATH", lambda: scan_bundle_text_hygiene({"probe": "/" + "root/leak " + "/" + "workspace/run"})),
    ]
    rows = [_expect_code(name, code, fn) for name, code, fn in cases]
    return {"total_controls": len(rows), "caught": len(rows), "all_passed": True}


def scan_repo_hygiene(repo_root: Path) -> dict[str, int]:
    """Walk repo with followlinks=False ensuring 0 weight binaries and 0 __pycache__/.pyc."""
    weights = 0
    pyc = 0
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        if "__pycache__" in dirnames:
            pyc += 1
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            low = fname.lower()
            if low.endswith(".pyc"):
                pyc += 1
            if fpath.suffix.lower() in WEIGHT_EXTS:
                weights += 1
    require(weights == 0, "R5_HYGIENE_WEIGHTS", f"found {weights} forbidden weight files in repo")
    require(pyc == 0, "R5_HYGIENE_PYCACHE", f"found {pyc} forbidden bytecode/pycache entries in repo")
    return {"weights_in_git": weights, "pycache_count": pyc}


def _load_sealed_baseline_ids(path: Path) -> dict[str, set[str]]:
    raw = json.loads(
        path.read_bytes().decode("utf-8", errors="strict"),
        object_pairs_hook=_strict_pairs_hook,
        parse_constant=_reject_constant,
    )
    p1 = set(raw["passed_task_ids"]["pass1"])
    p4 = set(raw["passed_task_ids"]["pass4"])
    k2 = set(raw["passed_task_ids"]["k2_repl"])
    return {"pass1": p1, "pass4": p4, "k2_repl": k2, "union": p4 | k2}


def validate_raw_bytes_and_text(
    res_bytes: bytes, raw_bytes: bytes, *, max_res_bytes: int = 100 * 1024, max_raw_bytes: int = 10 * 1024 * 1024
) -> tuple[str, str]:
    """Validate artifact size limits and UTF-8 / zero-host-path / zero-secret hygiene on BOTH results and modal_raw."""
    require(len(res_bytes) <= max_res_bytes, "R5_SIZE_LIMIT", f"results.json {len(res_bytes)} B > {max_res_bytes}")
    require(len(raw_bytes) <= max_raw_bytes, "R5_SIZE_LIMIT", f"modal_raw.json {len(raw_bytes)} B > {max_raw_bytes}")
    res_text = res_bytes.decode("utf-8", errors="strict")
    raw_text = raw_bytes.decode("utf-8", errors="strict")
    scan_bundle_text_hygiene({"results.json": res_text, "modal_raw.json": raw_text})
    return res_text, raw_text


def check_live_r5_summary(
    ro: Mapping[str, Any],
    ze: Mapping[str, Any],
    gh: Mapping[str, Any],
    ad: Mapping[str, Any],
    *,
    recorded_r5: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate live R5 suite verdicts fail-closed and enforce exact parity with `r5_selfchecks_local`."""
    tw_list = list(ro.get("kernel_direct_tripwires") or [])
    tw_caught = sum(1 for t in tw_list if t.get("caught"))
    ad_fp = int(ad.get("false_positives", 0))
    require(
        bool(ro.get("all_caught") and ze.get("all_passed") and gh.get("all_passed") and ad.get("all_passed") and tw_caught == len(tw_list) and len(tw_list) >= 3 and ad_fp == 0),
        "R5_16_G1_FORBIDDEN_AXIOM_SPIN",
        "live local R5 suites failed",
    )
    if recorded_r5 is not None:
        expected_r5 = {
            "all_passed": True,
            "lean_oracle_caught": int(ro["caught"]),
            "lean_oracle_total": int(ro["total_attacks"]),
            "kernel_tripwires_caught": tw_caught,
            "kernel_tripwires_total": len(tw_list),
            "zero_escape_caught": int(ze["caught"]),
            "zero_escape_total": int(ze["total_attacks"]),
            "goodhart_caught": int(gh["caught"]),
            "goodhart_total": int(gh["total_attacks"]),
            "antidoom_caught": int(ad["caught"]),
            "antidoom_total": int(ad["degenerate_loops"]),
            "antidoom_valid_fp": ad_fp,
        }
        require(
            strict_json_eq(dict(recorded_r5), expected_r5),
            "R5_16_G1_FORBIDDEN_AXIOM_SPIN",
            "results.json r5_selfchecks_local counts disagree with live local R5 suites",
        )
    return {
        "executed": True,
        "lean_oracle": f"{ro['caught']}/{ro['total_attacks']}",
        "kernel_tripwires": f"{tw_caught}/{len(tw_list)}",
        "zero_escape": f"{ze['caught']}/{ze['total_attacks']}",
        "goodhart": f"{gh['caught']}/{gh['total_attacks']}",
        "antidoom": f"{ad['caught']}/{ad['degenerate_loops']}",
    }


def check_live_lean_replay_parity(recorded_lp: Mapping[str, Any], replayed: Mapping[str, Any]) -> dict[str, Any]:
    """Validate live Lean 4.36.0 + `leanchecker --fresh` replay matches recorded `local_lean_parity`."""
    require(
        strict_json_eq(dict(recorded_lp), dict(replayed)) and replayed.get("parity_100pct") is True,
        "R5_18_G3_PARITY_SPIN",
        "live Lean 4.36.0 + leanchecker replay disagrees with results.json local_lean_parity",
    )
    return {"executed": True, "proofs_verified": int(replayed["leanchecker_passed"])}


def check_benchmark_fp(fp: str) -> None:
    """Validate live benchmark fingerprint matches sealed Round-05 eval anchor."""
    require(fp == EXPECTED_BENCHMARK_FP, "R5_09_BENCHMARK_FP_MISMATCH", "live generator FP drift")


def verify_repo(repo_root: Path, *, run_live_r5_suites: bool = True, run_live_lean: bool = False) -> dict[str, Any]:
    r5_dir = repo_root / "experiments" / "round_05_stage4_cispo_bbp"
    res_path = r5_dir / "results.json"
    raw_path = r5_dir / "modal_raw.json"
    prereg_path = r5_dir / "PREREGISTRATION.md"
    report_path = r5_dir / "REPORT.md"
    sha_path = r5_dir / "SHA256SUMS"

    res_bytes = res_path.read_bytes()
    raw_bytes = raw_path.read_bytes()
    res_text, raw_text = validate_raw_bytes_and_text(res_bytes, raw_bytes)
    data = strict_json_loads(res_text)
    raw_data = strict_json_loads(raw_text)

    expected_raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    sha_text = sha_path.read_bytes().decode("utf-8", errors="strict")
    sha_entries = verify_sha256sums(r5_dir, sha_text)

    if str(repo_root / "src") not in sys.path:
        sys.path.insert(0, str(repo_root / "src"))
    from wc_spec.eval.fresh_lean_gen import benchmark_fingerprint, generate_multiseed_benchmark

    suite = generate_multiseed_benchmark(seeds=(42, 1337, 2026))
    check_benchmark_fp(benchmark_fingerprint(suite))
    suite_index = {p.task.task_id: (p.tier, str(p.seed), p.subfamily) for p in suite}

    r03_ids = _load_sealed_baseline_ids(repo_root / "experiments" / "round_03_gemma31b_stage3" / "results.json")
    r04_ids = _load_sealed_baseline_ids(repo_root / "experiments" / "round_04_t2_recovery" / "results.json")
    score_mod = _load_score_round5_module(repo_root)

    raw_parity = validate_modal_raw_parity(
        data, raw_data, suite_index=suite_index, score_mod=score_mod, r03_ids=r03_ids, r04_ids=r04_ids
    )
    val_summary = validate_results_dict(
        data,
        suite_index=suite_index,
        r03_ids=r03_ids,
        r04_ids=r04_ids,
        expected_modal_raw_sha=expected_raw_sha,
        expected_prereg_sha=expected_prereg_sha,
    )

    live_lean_replay: dict[str, Any] = {"executed": False}
    if run_live_lean:
        replayed = score_mod.replay_live_lean_and_leanchecker(raw_data, problems=suite, lean_workers=8)
        live_lean_replay = check_live_lean_replay_parity(data["local_lean_parity"], replayed)

    live_r5_summary: dict[str, Any] = {"executed": False}
    if run_live_r5_suites:
        from wc_spec.anti_goodhart_gate import run_r5_goodhart_attack_suite, run_r5_zero_escape_audit_suite
        from wc_spec.eval.model_eval import verify_r5_oracle_selfcheck
        from wc_spec.riccati_halt import run_r5_antidoom_regression_suite

        live_r5_summary = check_live_r5_summary(
            verify_r5_oracle_selfcheck(),
            run_r5_zero_escape_audit_suite(),
            run_r5_goodhart_attack_suite(),
            run_r5_antidoom_regression_suite(),
            recorded_r5=data["r5_selfchecks_local"],
        )

    prereg_text = prereg_path.read_bytes().decode("utf-8", errors="strict")
    report_text = report_path.read_bytes().decode("utf-8", errors="strict")
    index_text = (repo_root / "experiments" / "INDEX.md").read_bytes().decode("utf-8", errors="strict")
    readme_text = (repo_root / "README.md").read_bytes().decode("utf-8", errors="strict")
    sub_yaml_text = (repo_root / "simulated_submission" / "submission_ft_lean.yaml").read_bytes().decode("utf-8", errors="strict")
    bundle_texts = {
        "PREREGISTRATION.md": prereg_text,
        "SHA256SUMS": sha_text,
        "verify.py": (r5_dir / "verify.py").read_bytes().decode("utf-8", errors="strict"),
        "test_round5.py": (r5_dir / "test_round5.py").read_bytes().decode("utf-8", errors="strict"),
        "modal_round5_h200.py": (r5_dir / "modal_round5_h200.py").read_bytes().decode("utf-8", errors="strict"),
        "score_round5_stage4.py": (repo_root / "scripts" / "score_round5_stage4.py").read_bytes().decode("utf-8", errors="strict"),
    }
    bundle_files_scanned = scan_bundle_text_hygiene(bundle_texts)
    validate_doc_parity(data, report_text, index_text, readme_text, submission_yaml_text=sub_yaml_text)

    r5_controls = run_r5_negative_controls(data, baseline_raw=raw_data, suite_index=suite_index, score_mod=score_mod)
    hygiene = scan_repo_hygiene(repo_root)

    return {
        "schema": "wc_spec.round5_verifier_verdict.v1",
        "verifier_integrity_passed": True,
        "results_sha256": hashlib.sha256(res_bytes).hexdigest(),
        "modal_raw_sha256": expected_raw_sha,
        "preregistration_sha256": expected_prereg_sha,
        "sha256sums_verified": sorted(sha_entries.keys()),
        "modal_raw_parity": raw_parity,
        "live_lean_replay": live_lean_replay,
        "headline": val_summary["headline"],
        "kill_gates": val_summary["expected_gates"],
        "live_r5_suites": live_r5_summary,
        "r5_negative_controls": r5_controls,
        "hygiene": {**hygiene, "bundle_files_text_scanned": bundle_files_scanned + 6},
    }


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description="Deterministic verifier for Round 05")
    parser.add_argument("--repo", type=str, default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--skip-live-r5", action="store_true", help="Skip live Lean R5 oracle subprocess check")
    parser.add_argument("--live-lean", action="store_true", help="Also replay all 198 passing proofs on local Lean 4.36.0 + leanchecker --fresh")
    args = parser.parse_args(argv)

    verdict = verify_repo(Path(args.repo).resolve(), run_live_r5_suites=not args.skip_live_r5, run_live_lean=args.live_lean)
    sys.stdout.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    wall_s = time.monotonic() - t0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.stderr.write(f"[verify_round5] wall_s={wall_s:.3f} max_rss_kb={rss_kb}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
