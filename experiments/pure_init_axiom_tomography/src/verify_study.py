"""Fail-closed verifier and STAGE1_VERDICT.json generator for EXP-PURE-INIT-AXIOM-TOMOGRAPHY.

Verifies all four study arms (A: 180-probe tomography + core Init contagion roots,
B: deterministic zero-LLM TAU-ladder Choice-Eliminator benchmarks on held-out 60 +
real wc-spec logs + P395 MIT verbatim snapshot, C: 91-theorem Pure-Init Lean 4.36.0
formalization + VerifyAxioms + per-theorem axiom snapshot, D: hygiene & secret scan).

Zero bare asserts, zero hardcoded host paths, strict LF-only UTF-8, strict int/bool/float
typing, non-self-matching hygiene needles, full on-disk verdict parity, and explicit
live-vs-static verification scope disclosure.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Callable, Sequence

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lean_kernel_utils import (
    LEAN_4360_VERSION_RE,
    LeanToolchain,
    canonical_json_bytes,
    classify_probe_axioms,
    discover_lean_toolchain,
    forbidden_axioms_in,
    is_native_decide_axiom,
    is_pure_init_clean,
    load_json_strict,
    make_cmd_runner,
    parse_print_axioms,
    require,
    require_strict_int,
    scan_static_forbidden_tokens,
    sha256_file,
    strip_lean_comments_and_strings,
    write_atomic_utf8,
)

# Non-self-matching host-path & secret hygiene needles
_HOST_PATH_NEEDLES: tuple[str, ...] = (
    "/ho" + "me/",
    "/Us" + "ers/",
    "C:\\Us" + "ers\\",
)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"gh" + r"p_[A-Za-z0-9]{20,}"),
    re.compile(r"github_" + r"pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-" + r"[A-Za-z0-9_-]{20,}"),
    re.compile(r"AK" + r"IA[0-9A-Z]{16}"),
    re.compile(r"hf_" + r"[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
_BANNED_ARTIFACT_EXTS: frozenset[str] = frozenset({".pyc", ".pyo", ".olean", ".ilean", ".npy", ".npz", ".pkl"})
_BANNED_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".lake", ".pytest_cache"})
_LAKEFILE_ALLOWED_TOP_KEYS: frozenset[str] = frozenset({"name", "defaultTargets", "lean_lib"})
_LEAN_THEOREM_DECL_RE = re.compile(r"^theorem\s+([A-Za-z_][A-Za-z0-9_']*)", re.MULTILINE)
_VERIFY_PRINT_RE = re.compile(r"^#print\s+axioms\s+PureInitTomo\.([A-Za-z_][A-Za-z0-9_']*)\s*$", re.MULTILINE)
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")

_CHOICE_INIT_ROOTS: tuple[str, ...] = (
    "Nat.instLawfulEqOrd",
    "Int.instLawfulEqOrd",
    "Int.instLinearOrderPackage",
    "init_beq_int_type_rfl",
    "List.filter_eq_nil_iff",
    "Lean.Grind.CommRing.Stepwise.imp_1eq",
)
_CLEAN_INIT_ROOTS: tuple[str, ...] = (
    "List.instDecidableMemOfLawfulBEq",
    "Nat.beq_refl",
)
_VALID_MIT_PROV_SCOPES: frozenset[str] = frozenset(
    {
        "gh_api_verified_at_snapshot_capture_and_local_sha256_checked_offline",
        "local_mit_snapshot_sha256_verified_offline",
    }
)
_STATIC_VERDICT_KEYS: tuple[str, ...] = (
    "schema",
    "experiment_id",
    "execution_envelope",
    "arm_a_tomography",
    "arm_b_heldout_60",
    "arm_b_wcspec_live",
    "arm_b_p395_mit",
    "arm_c_lean_static",
    "arm_d_hygiene",
    "artifact_sha256",
)
_STATIC_KG_KEYS: tuple[str, ...] = (
    "KG1_tomography_150plus_live_r5_clean",
    "KG2_tau_rewriter_heldout60_sound",
    "KG3_wcspec_and_p395_mit_live_verified",
    "KG5_hygiene_zero_bare_assert_zero_host_paths",
)
_LIVE_RC_KEYS: tuple[str, ...] = (
    "lake_build_rc",
    "warning_as_error_rc",
    "verify_axioms_rc",
    "leanchecker_fresh_spec_rc",
    "leanchecker_fresh_vax_rc",
)


def strict_json_eq(a: Any, b: Any) -> bool:
    """Strict-type recursive JSON equality (never equates bool True == int 1 or -0.0 == 0.0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        if a == 0.0 and b == 0.0:
            return math.copysign(1.0, a) == math.copysign(1.0, b)
        return a == b
    return bool(a == b)


def _require_str_list(val: Any, code: str, name: str) -> list[str]:
    require(isinstance(val, list) and all(isinstance(x, str) for x in val), code, f"{name} must be list[str]")
    return val


def _require_hex_sha(val: Any, length: int, code: str, name: str) -> str:
    require(
        isinstance(val, str) and len(val) == length and all(c in _HEX_CHARS for c in val),
        code,
        f"{name} must be {length}-char lowercase hex",
    )
    return val


def _classify_pure_init_bucket(axs: Sequence[str]) -> str:
    """Classify a Pure-Init allowed axiom list into exact 4-way partition without mislabeling."""
    ax_set = set(axs)
    if len(ax_set) == 0:
        return "zero"
    if ax_set == {"propext"}:
        return "propext_only"
    if ax_set == {"Quot.sound"}:
        return "quot_only"
    return "propext_quot"


def validate_tomography_matrix(data: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation and raw-axiom re-derivation of Arm A tomography matrix."""
    require(isinstance(data, dict), "TOMO_NOT_DICT", "tomography JSON must be object")
    require(
        data.get("schema") == "pure_init_axiom_tomography_matrix.v1",
        "TOMO_BAD_SCHEMA",
        "unexpected tomography schema",
    )
    probes = data.get("probes")
    require(isinstance(probes, list), "TOMO_PROBES_NOT_LIST", "probes must be list")
    total = len(probes)
    require(total == 180, "TOMO_BAD_PROBE_COUNT", f"need 180 probes, got {total}")

    seen_ids: set[str] = set()
    families: dict[str, dict[str, Any]] = {}
    status_hist: dict[str, int] = {}
    axiom_set_hist: dict[str, int] = {}
    clean_cnt = 0
    zero_ax_cnt = 0
    propext_only_cnt = 0
    propext_quot_cnt = 0
    quot_only_cnt = 0
    choice_cnt = 0
    nd_cnt = 0
    sorry_cnt = 0
    r5_total = 0

    for row in probes:
        require(isinstance(row, dict), "TOMO_ROW_NOT_DICT", "probe row must be object")
        pid = row.get("probe_id")
        require(isinstance(pid, str) and len(pid) > 0, "TOMO_BAD_PROBE_ID", "missing probe_id")
        require(pid not in seen_ids, "TOMO_DUP_PROBE_ID", f"duplicate probe_id {pid}")
        seen_ids.add(pid)
        fam = row.get("family")
        require(isinstance(fam, str) and len(fam) > 0, "TOMO_BAD_FAMILY", "missing family")
        lrc = require_strict_int(row.get("lean_rc"), "TOMO_BAD_LEAN_RC", "lean_rc")
        require(lrc == 0, "TOMO_COMPILE_INCOMPLETE", f"probe {pid} lean_rc={lrc}")
        lcrc = require_strict_int(row.get("leanchecker_rc"), "TOMO_BAD_LC_RC", "leanchecker_rc")
        require(lcrc == 0, "TOMO_LC_INCOMPLETE", f"probe {pid} leanchecker_rc={lcrc}")

        axs = _require_str_list(row.get("axioms"), "TOMO_BAD_AXIOMS", "axioms")
        forb = _require_str_list(row.get("forbidden_axioms"), "TOMO_BAD_FORB_AX", "forbidden_axioms")
        require(forb == forbidden_axioms_in(axs), "TOMO_FORB_AX_DRIFT", f"forbidden_axioms drift on {pid}")
        require(
            row.get("has_classical_choice") is ("Classical.choice" in axs),
            "TOMO_CHOICE_FLAG_DRIFT",
            f"has_classical_choice drift on {pid}",
        )
        require(
            row.get("has_native_decide_axiom") is any(is_native_decide_axiom(a) for a in axs),
            "TOMO_ND_FLAG_DRIFT",
            f"has_native_decide_axiom drift on {pid}",
        )
        expected_st = classify_probe_axioms(lrc, axs)
        require(row.get("status") == expected_st, "TOMO_STATUS_DRIFT", f"status drift on {pid}")
        expected_clean = is_pure_init_clean(lrc, axs)
        require(row.get("pure_init_clean") is expected_clean, "TOMO_CLEAN_FLAG_DRIFT", f"clean drift on {pid}")

        static_forb = _require_str_list(row.get("static_forbidden_tokens"), "TOMO_BAD_STATIC_FORB", "static_forbidden_tokens")
        if expected_clean:
            require(len(static_forb) == 0, "TOMO_CLEAN_STATIC_FORB", f"clean probe {pid} has static forbidden tokens")

        if expected_st == "LEAK_SORRY":
            require(row.get("leanchecker_fresh_rc") is None, "TOMO_SORRY_FRESH_RC", f"sorry probe {pid} must have fresh_rc=None")
            sorry_cnt += 1
        else:
            require(
                require_strict_int(row.get("leanchecker_fresh_rc"), "TOMO_PROBE_FRESH_TYPE", "leanchecker_fresh_rc") == 0,
                "TOMO_PROBE_FRESH_FAIL",
                f"probe {pid} leanchecker_fresh_rc != 0",
            )

        is_r5 = row.get("is_r5_control")
        require(type(is_r5) is bool, "TOMO_BAD_R5_BOOL", "is_r5_control must be bool")
        require(row.get("expected_r5_rejected") is is_r5, "TOMO_R5_EXPECT_DRIFT", f"expected_r5_rejected drift on {pid}")
        if is_r5:
            r5_total += 1
            require(not expected_clean, "TOMO_R5_ESCAPED", f"R5 control {pid} escaped Pure-Init gate")

        if expected_clean:
            clean_cnt += 1
            bucket = _classify_pure_init_bucket(axs)
            if bucket == "zero":
                zero_ax_cnt += 1
            elif bucket == "propext_only":
                propext_only_cnt += 1
            elif bucket == "quot_only":
                quot_only_cnt += 1
            else:
                propext_quot_cnt += 1
        elif expected_st == "LEAK_CLASSICAL_CHOICE":
            choice_cnt += 1
        elif expected_st == "LEAK_NATIVE_DECIDE":
            nd_cnt += 1

        status_hist[expected_st] = status_hist.get(expected_st, 0) + 1
        ax_key = "[" + ", ".join(axs) + "]"
        axiom_set_hist[ax_key] = axiom_set_hist.get(ax_key, 0) + 1

        fs = families.setdefault(
            fam,
            {
                "total": 0,
                "clean_pure_init": 0,
                "clean_zero_axioms": 0,
                "clean_propext_only": 0,
                "leak_classical_choice": 0,
                "leak_native_decide": 0,
                "leak_sorry": 0,
                "all_leanchecker_rc0": True,
            },
        )
        fs["total"] += 1
        if expected_clean:
            fs["clean_pure_init"] += 1
        if expected_st == "CLEAN_ZERO_AXIOMS":
            fs["clean_zero_axioms"] += 1
        elif expected_st == "CLEAN_PROPEXT_ONLY":
            fs["clean_propext_only"] += 1
        elif expected_st == "LEAK_CLASSICAL_CHOICE":
            fs["leak_classical_choice"] += 1
        elif expected_st == "LEAK_NATIVE_DECIDE":
            fs["leak_native_decide"] += 1
        elif expected_st == "LEAK_SORRY":
            fs["leak_sorry"] += 1

    require(len(families) == 18, "TOMO_BAD_FAMILY_COUNT", f"need 18 families, got {len(families)}")
    require(r5_total == 10, "TOMO_BAD_R5_COUNT", f"need 10 R5 controls, got {r5_total}")

    expected_totals = {
        "total_probes": total,
        "non_r5_probes": total - r5_total,
        "r5_adversarial_controls": r5_total,
        "r5_controls_caught": r5_total,
        "r5_controls_escaped": 0,
        "families_count": len(families),
        "compiled_rc0": total,
        "leanchecker_rc0": total,
        "clean_pure_init_total": clean_cnt,
        "clean_zero_axioms_total": zero_ax_cnt,
        "leak_classical_choice_total": choice_cnt,
        "leak_native_decide_total": nd_cnt,
        "leak_sorry_total": sorry_cnt,
        "status_histogram": dict(sorted(status_hist.items())),
        "axiom_set_histogram": dict(sorted(axiom_set_hist.items())),
    }
    require(strict_json_eq(data.get("totals"), expected_totals), "TOMO_TOTALS_DRIFT", "totals mismatch")
    require(
        strict_json_eq(data.get("family_summary"), dict(sorted(families.items()))),
        "TOMO_FAMILY_SUMMARY_DRIFT",
        "family_summary mismatch",
    )

    fresh = data.get("batch_leanchecker_fresh")
    require(isinstance(fresh, dict), "TOMO_MISSING_FRESH", "missing batch_leanchecker_fresh")
    require(fresh.get("executed") is True, "TOMO_FRESH_NOT_EXEC", "batch fresh check not executed")
    require(
        require_strict_int(fresh.get("leanchecker_fresh_rc"), "TOMO_FRESH_RC_TYPE", "fresh_rc") == 0,
        "TOMO_FRESH_RC_NONZERO",
        "batch leanchecker --fresh RC != 0",
    )
    require(fresh.get("isolated_vs_batch_axiom_parity") is True, "TOMO_PARITY_FALSE", "axiom parity false")
    cert_cnt = require_strict_int(fresh.get("probe_count_certified"), "TOMO_FRESH_CNT_TYPE", "probe_count_certified")
    require(cert_cnt == total - sorry_cnt, "TOMO_FRESH_CERT_DRIFT", f"certified {cert_cnt} != {total - sorry_cnt}")

    roots = data.get("init_choice_contagion_roots")
    require(isinstance(roots, dict), "TOMO_MISSING_INIT_ROOTS", "missing init_choice_contagion_roots")
    for rname in _CHOICE_INIT_ROOTS:
        raxs = _require_str_list(roots.get(rname), "TOMO_INIT_ROOT_MISSING", rname)
        require("Classical.choice" in raxs, "TOMO_INIT_ROOT_NO_CHOICE", f"{rname} expected Classical.choice")
    for rname in _CLEAN_INIT_ROOTS:
        raxs = _require_str_list(roots.get(rname), "TOMO_INIT_ROOT_MISSING", rname)
        require(len(forbidden_axioms_in(raxs)) == 0, "TOMO_INIT_ROOT_NOT_CLEAN", f"{rname} expected clean Pure-Init")

    return {
        "total_probes": total,
        "families_count": len(families),
        "compiled_rc0": total,
        "leanchecker_rc0": total,
        "clean_pure_init": clean_cnt,
        "clean_zero_axioms": zero_ax_cnt,
        "clean_propext_only": propext_only_cnt,
        "clean_propext_quot": propext_quot_cnt,
        "clean_quot_only": quot_only_cnt,
        "leak_classical_choice": choice_cnt,
        "leak_native_decide": nd_cnt,
        "leak_sorry": sorry_cnt,
        "r5_controls_caught": r5_total,
        "r5_controls_total": r5_total,
        "batch_leanchecker_fresh_rc": 0,
        "batch_fresh_certified_count": cert_cnt,
        "init_roots_verified": len(roots),
    }


def validate_heldout_benchmark(data: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation and full-summary re-derivation of Arm B held-out 60 benchmark."""
    require(isinstance(data, dict), "HELDOUT_NOT_DICT", "heldout JSON must be object")
    require(
        data.get("schema") == "pure_init_heldout_60_benchmark.v1",
        "HELDOUT_BAD_SCHEMA",
        "unexpected heldout schema",
    )
    rows = data.get("results")
    require(isinstance(rows, list) and len(rows) == 60, "HELDOUT_BAD_COUNT", "must have 60 heldout rows")

    seen_ids: set[str] = set()
    cons_total = 0
    cons_rescued = 0
    nc_total = 0
    zero_ax = 0
    for r in rows:
        require(isinstance(r, dict), "HELDOUT_ROW_NOT_DICT", "heldout row must be object")
        cid = r.get("case_id")
        require(isinstance(cid, str) and len(cid) > 0, "HELDOUT_BAD_CASE_ID", "missing case_id")
        require(cid not in seen_ids, "HELDOUT_DUP_CASE_ID", f"duplicate case_id {cid}")
        seen_ids.add(cid)
        require(r.get("statement_preserved") is True, "HELDOUT_STMT_NOT_PRESERVED", "statement not preserved")
        require(r.get("already_clean") is False, "HELDOUT_ALREADY_CLEAN", "heldout input must be infected")
        is_cons = r.get("constructively_rescuable")
        require(type(is_cons) is bool, "HELDOUT_CONS_BOOL", "constructively_rescuable must be bool")
        rescued = r.get("rescued")
        require(type(rescued) is bool, "HELDOUT_RESCUED_BOOL", "rescued must be bool")
        out_ax = _require_str_list(r.get("output_axioms"), "HELDOUT_AX_LIST", "output_axioms")
        expected_st = classify_probe_axioms(0, out_ax)
        require(r.get("output_status") == expected_st, "HELDOUT_STATUS_DRIFT", f"output_status drift on {cid}")
        if is_cons:
            cons_total += 1
            if rescued:
                cons_rescued += 1
                require(len(forbidden_axioms_in(out_ax)) == 0, "HELDOUT_FORB_AX", "rescued proof has forbidden axioms")
                require(
                    require_strict_int(r.get("leanchecker_rc"), "HELDOUT_LC_TYPE", "leanchecker_rc") == 0,
                    "HELDOUT_LC_FAIL",
                    "rescued proof failed leanchecker",
                )
                if expected_st == "CLEAN_ZERO_AXIOMS":
                    zero_ax += 1
            else:
                require(len(forbidden_axioms_in(out_ax)) > 0, "HELDOUT_UNRESCUED_CLEAN", f"unrescued {cid} has no forbidden axioms")
        else:
            nc_total += 1
            require(rescued is False, "HELDOUT_NC_FALSE_RESCUE", "non-constructive control rescued")
            require(len(forbidden_axioms_in(out_ax)) > 0, "HELDOUT_NC_CLEAN", f"NC control {cid} has no forbidden axioms")

    require(nc_total == 3, "HELDOUT_BAD_NC_COUNT", f"need 3 non-constructive controls, got {nc_total}")
    require(cons_rescued == 56, "HELDOUT_BAD_RESCUE_COUNT", f"expected 56 constructive rescues, got {cons_rescued}")

    expected_summary = {
        "total_cases": 60,
        "constructive_rescuable_cases": cons_total,
        "constructive_rescued": cons_rescued,
        "nonconstructive_controls": nc_total,
        "nonconstructive_correctly_refused": nc_total,
        "total_rescued": cons_rescued,
        "rescued_to_zero_axioms": zero_ax,
        "statement_preserved_all": True,
        "leanchecker_fresh_rc": 0,
        "leanchecker_fresh_certified_count": cons_rescued,
    }
    require(strict_json_eq(data.get("summary"), expected_summary), "HELDOUT_SUMMARY_DRIFT", "heldout summary mismatch")

    return {
        "total_cases": 60,
        "constructive_rescuable": cons_total,
        "constructive_rescued": cons_rescued,
        "nonconstructive_controls": nc_total,
        "nonconstructive_refused": nc_total,
        "rescued_to_zero_axioms": zero_ax,
        "leanchecker_fresh_rc": 0,
    }


def validate_wcspec_benchmark(data: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of real wc-spec Rounds 01-04 + Stage-4 live rescue."""
    require(isinstance(data, dict), "WCSPEC_NOT_DICT", "wcspec JSON must be object")
    require(
        data.get("schema") == "pure_init_wcspec_live_rescue.v1",
        "WCSPEC_BAD_SCHEMA",
        "unexpected wcspec schema",
    )
    r01_04 = data.get("rounds_01_to_04_eval_audit")
    s4 = data.get("stage4_teacher_rollout_live_rescue")
    require(isinstance(r01_04, dict) and isinstance(s4, dict), "WCSPEC_MISSING_BLOCKS", "missing wcspec blocks")
    rounds_scanned = require_strict_int(r01_04.get("rounds_scanned"), "WCSPEC_R_TYPE", "rounds_scanned")
    require(rounds_scanned == 5, "WCSPEC_BAD_ROUNDS", f"need 5 round files scanned, got {rounds_scanned}")
    r_choice = require_strict_int(
        r01_04.get("choice_only_compiling_failures"), "WCSPEC_R_CHOICE_TYPE", "r01_04 choice"
    )
    require(r_choice == 0, "WCSPEC_R_CHOICE_NONZERO", f"expected 0 R01-04 choice-only failures, got {r_choice}")
    per_round = r01_04.get("per_round")
    require(isinstance(per_round, list) and len(per_round) == rounds_scanned, "WCSPEC_PER_ROUND_LEN", "per_round len mismatch")
    total_hists = 0
    for rd in per_round:
        require(isinstance(rd, dict), "WCSPEC_ROUND_DICT", "per_round entry must be dict")
        require(rd.get("present") is True, "WCSPEC_ROUND_ABSENT", "round results.json missing")
        require(rd.get("all_histograms_r1_le_r4") is True, "WCSPEC_ROUND_R1_GT_R4", "round has R1 > R4 histogram")
        h_cnt = require_strict_int(rd.get("histograms_scanned"), "WCSPEC_HIST_TYPE", "histograms_scanned")
        require(h_cnt >= 1, "WCSPEC_HIST_ZERO", "round scanned 0 histograms")
        total_hists += h_cnt
        rd_ch = require_strict_int(rd.get("choice_only_compiling_failures"), "WCSPEC_RD_CH_TYPE", "rd choice")
        require(rd_ch == 0, "WCSPEC_RD_CH_NONZERO", "round has nonzero choice-only failures")
    require(
        require_strict_int(r01_04.get("histograms_scanned"), "WCSPEC_TOT_HIST_TYPE", "histograms_scanned") == total_hists,
        "WCSPEC_HIST_DRIFT",
        "histograms_scanned total mismatch",
    )

    sig_scan = r01_04.get("eval_signature_scan")
    require(isinstance(sig_scan, dict), "WCSPEC_NO_SIG_SCAN", "missing eval_signature_scan")
    require(
        require_strict_int(sig_scan.get("tasks_scanned"), "WCSPEC_SIG_CNT_TYPE", "tasks_scanned") == 120,
        "WCSPEC_SIG_BAD_CNT",
        "expected 120 unseen eval signatures scanned",
    )
    require(
        require_strict_int(sig_scan.get("signatures_with_and"), "WCSPEC_SIG_AND_TYPE", "signatures_with_and") == 0,
        "WCSPEC_SIG_HAS_AND",
        "expected 0 signatures with conjunction",
    )
    require(
        require_strict_int(sig_scan.get("signatures_with_or"), "WCSPEC_SIG_OR_TYPE", "signatures_with_or") == 0,
        "WCSPEC_SIG_HAS_OR",
        "expected 0 signatures with disjunction",
    )
    require(
        require_strict_int(sig_scan.get("signatures_with_iff"), "WCSPEC_SIG_IFF_TYPE", "signatures_with_iff") == 0,
        "WCSPEC_SIG_HAS_IFF",
        "expected 0 signatures with iff",
    )

    s4_scanned = require_strict_int(s4.get("total_verdicts_scanned"), "WCSPEC_S4_SCAN_TYPE", "total_verdicts_scanned")
    require(s4_scanned == 3788, "WCSPEC_S4_BAD_SCAN", f"expected 3788 stage4 verdicts scanned, got {s4_scanned}")
    records = s4.get("records")
    require(isinstance(records, list) and len(records) >= 1, "WCSPEC_S4_RECS_LIST", "stage4 records must be non-empty list")
    s4_found = require_strict_int(s4.get("choice_only_compiling_failures"), "WCSPEC_S4_FOUND_TYPE", "s4 found")
    require(len(records) == s4_found, "WCSPEC_S4_MATCH_DRIFT", "matched records != choice_only_compiling_failures")
    require(
        require_strict_int(s4.get("matched_exact_sources"), "WCSPEC_S4_SRC_TYPE", "matched_exact_sources") == len(records),
        "WCSPEC_S4_SRC_DRIFT",
        "matched_exact_sources drift",
    )

    seen_pairs: set[tuple[str, str]] = set()
    seen_tids: set[str] = set()
    s4_rescued = 0
    for rec in records:
        require(isinstance(rec, dict), "WCSPEC_REC_DICT", "stage4 record must be dict")
        tid = rec.get("task_id")
        orig_prf = rec.get("original_proof")
        require(
            isinstance(tid, str) and len(tid) > 0 and isinstance(orig_prf, str) and len(orig_prf) > 0,
            "WCSPEC_BAD_REC_ID",
            "missing task_id or original_proof",
        )
        pair = (tid, orig_prf)
        require(pair not in seen_pairs, "WCSPEC_DUP_TASK_PROOF", f"duplicate (task_id, original_proof) for {tid}")
        seen_pairs.add(pair)
        seen_tids.add(tid)
        require(rec.get("statement_preserved") is True, "WCSPEC_STMT_DRIFT", "stage4 statement altered")
        resc = rec.get("rescued")
        require(type(resc) is bool, "WCSPEC_RESC_BOOL", "rescued must be bool")
        out_ax = _require_str_list(rec.get("output_axioms"), "WCSPEC_AX_LIST", "output_axioms")
        require(rec.get("output_status") == classify_probe_axioms(0, out_ax), "WCSPEC_STATUS_DRIFT", "output_status drift")
        if resc:
            s4_rescued += 1
            require(len(forbidden_axioms_in(out_ax)) == 0, "WCSPEC_FORB_AX", "stage4 rescued proof has forbidden axioms")
            require(
                require_strict_int(rec.get("leanchecker_rc"), "WCSPEC_LC_TYPE", "leanchecker_rc") == 0,
                "WCSPEC_LC_FAIL",
                "stage4 rescued proof failed leanchecker",
            )
    require(
        require_strict_int(s4.get("unique_task_ids"), "WCSPEC_UNIQ_TID_TYPE", "unique_task_ids") == len(seen_tids),
        "WCSPEC_UNIQ_TID_DRIFT",
        "unique_task_ids drift",
    )
    require(
        require_strict_int(s4.get("unique_task_proof_pairs"), "WCSPEC_UNIQ_PAIR_TYPE", "unique_task_proof_pairs")
        == len(seen_pairs),
        "WCSPEC_UNIQ_PAIR_DRIFT",
        "unique_task_proof_pairs drift",
    )
    require(
        require_strict_int(s4.get("rescued_to_pure_init"), "WCSPEC_S4_RESCUE_TYPE", "rescued_to_pure_init") == s4_rescued,
        "WCSPEC_S4_RESCUE_DRIFT",
        "stage4 rescued drift",
    )
    require(s4_rescued == s4_found, "WCSPEC_S4_INCOMPLETE_RESCUE", "not all stage4 choice-only failures rescued")
    require(
        require_strict_int(s4.get("leanchecker_fresh_rc"), "WCSPEC_FRESH_TYPE", "fresh_rc") == 0,
        "WCSPEC_FRESH_FAIL",
        "stage4 leanchecker --fresh RC != 0",
    )
    return {
        "rounds_01_04_scanned": rounds_scanned,
        "rounds_01_04_histograms_scanned": total_hists,
        "rounds_01_04_choice_only": r_choice,
        "eval_signatures_scanned": 120,
        "stage4_verdicts_scanned": s4_scanned,
        "stage4_choice_only_found": s4_found,
        "stage4_unique_task_ids": len(seen_tids),
        "stage4_rescued": s4_rescued,
        "stage4_leanchecker_fresh_rc": 0,
    }


def validate_mit_audit(data: dict[str, Any], study_dir: Path | None = None) -> dict[str, Any]:
    """Fail-closed validation of audited P395 MIT-only 15-lemma sample + local snapshot verification."""
    require(isinstance(data, dict), "MIT_NOT_DICT", "MIT audit JSON must be object")
    require(data.get("schema") == "pure_init_p395_mit_audit.v1", "MIT_BAD_SCHEMA", "unexpected MIT schema")
    prov = data.get("provenance")
    require(isinstance(prov, dict), "MIT_NO_PROV", "missing provenance")
    require("license_verified_live_gh_api" not in prov, "MIT_FORBIDDEN_HARDCODED_GH_FLAG", "hardcoded live gh flag forbidden")
    require(prov.get("license_spdx") == "MIT", "MIT_LICENSE_NOT_MIT", "license must be strictly MIT")
    require(prov.get("is_private") is False, "MIT_REPO_PRIVATE", "repo must be public")
    _require_hex_sha(prov.get("commit_sha"), 40, "MIT_BAD_COMMIT_SHA", "commit_sha")
    src_sha = _require_hex_sha(prov.get("source_file_sha256"), 64, "MIT_BAD_SRC_SHA", "source_file_sha256")
    lic_sha = _require_hex_sha(prov.get("license_file_sha256"), 64, "MIT_BAD_LIC_SHA", "license_file_sha256")
    require(
        prov.get("license_verification_scope") in _VALID_MIT_PROV_SCOPES,
        "MIT_BAD_PROV_SCOPE",
        "invalid MIT provenance scope",
    )
    loc_src = prov.get("local_source_snapshot")
    loc_lic = prov.get("local_license_snapshot")
    require(
        isinstance(loc_src, str) and len(loc_src) > 0 and isinstance(loc_lic, str) and len(loc_lic) > 0,
        "MIT_BAD_SNAPSHOT_PATH",
        "missing local snapshot paths",
    )

    src_txt: str | None = None
    if study_dir is not None:
        lic_path = study_dir / loc_lic
        src_path = study_dir / loc_src
        require(lic_path.is_file(), "MIT_LIC_SNAPSHOT_MISSING", f"missing {loc_lic}")
        require(src_path.is_file(), "MIT_SRC_SNAPSHOT_MISSING", f"missing {loc_src}")
        require(sha256_file(lic_path) == lic_sha, "MIT_LIC_SHA_MISMATCH", "MIT LICENSE snapshot SHA mismatch")
        require(sha256_file(src_path) == src_sha, "MIT_SRC_SHA_MISMATCH", "MIT source snapshot SHA mismatch")
        lic_txt = lic_path.read_text(encoding="utf-8")
        require(
            "MIT License" in lic_txt and "Permission is hereby granted, free of charge" in lic_txt,
            "MIT_LIC_TEXT_INVALID",
            "LICENSE snapshot lacks MIT License text",
        )
        src_txt = src_path.read_text(encoding="utf-8")

    lemmas = data.get("lemmas")
    require(isinstance(lemmas, list) and len(lemmas) == 15, "MIT_BAD_SAMPLE_SIZE", "MIT sample must be exact 15")
    seen_names: set[str] = set()
    base_clean = 0
    base_inf = 0
    rescued = 0
    zero_ax = 0
    unrescued_names: list[str] = []
    for lm in lemmas:
        require(isinstance(lm, dict), "MIT_LEMMA_DICT", "lemma entry must be dict")
        lname = lm.get("lemma_name")
        require(isinstance(lname, str) and len(lname) > 0, "MIT_BAD_LEMMA_NAME", "missing lemma_name")
        require(lname not in seen_names, "MIT_DUP_LEMMA_NAME", f"duplicate lemma_name {lname}")
        seen_names.add(lname)
        decl = lm.get("original_decl")
        require(isinstance(decl, str) and len(decl) > 0, "MIT_BAD_DECL", f"missing original_decl on {lname}")
        decl_sha = _require_hex_sha(lm.get("original_decl_sha256"), 64, "MIT_BAD_DECL_SHA", "original_decl_sha256")
        require(
            hashlib.sha256(decl.encode("utf-8")).hexdigest() == decl_sha,
            "MIT_DECL_SHA_MISMATCH",
            f"original_decl_sha256 mismatch on {lname}",
        )
        if src_txt is not None:
            require(decl in src_txt, "MIT_DECL_NOT_IN_SNAPSHOT", f"{lname} decl not found verbatim in snapshot")
        require(lm.get("statement_preserved") is True, "MIT_STMT_DRIFT", "MIT lemma statement altered")
        already_clean = lm.get("already_clean")
        require(type(already_clean) is bool, "MIT_CLEAN_BOOL", "already_clean must be bool")
        is_rescued = lm.get("rescued")
        require(type(is_rescued) is bool, "MIT_RESC_BOOL", "rescued must be bool")
        out_ax = _require_str_list(lm.get("output_axioms"), "MIT_AX_LIST", "output_axioms")
        expected_st = classify_probe_axioms(0, out_ax)
        require(lm.get("output_status") == expected_st, "MIT_STATUS_DRIFT", f"output_status drift on {lname}")
        if already_clean:
            require(not is_rescued, "MIT_CLEAN_AND_RESCUED", f"{lname} cannot be both already_clean and rescued")
            base_clean += 1
            require(len(forbidden_axioms_in(out_ax)) == 0, "MIT_FORB_AX", "clean MIT lemma has forbidden axioms")
            require(
                require_strict_int(lm.get("leanchecker_rc"), "MIT_LC_TYPE", "leanchecker_rc") == 0,
                "MIT_LC_FAIL",
                f"clean MIT lemma {lname} failed leanchecker",
            )
        else:
            base_inf += 1
            if is_rescued:
                rescued += 1
                require(len(forbidden_axioms_in(out_ax)) == 0, "MIT_FORB_AX", "rescued MIT lemma has forbidden axioms")
                require(
                    require_strict_int(lm.get("leanchecker_rc"), "MIT_LC_TYPE", "leanchecker_rc") == 0,
                    "MIT_LC_FAIL",
                    f"rescued MIT lemma {lname} failed leanchecker",
                )
                if expected_st == "CLEAN_ZERO_AXIOMS":
                    zero_ax += 1
            else:
                require(len(forbidden_axioms_in(out_ax)) > 0, "MIT_UNRESCUED_CLEAN", f"unrescued {lname} has no forbidden axioms")
                unrescued_names.append(lname)

    post_clean = base_clean + rescued
    expected_summary = {
        "sample_size": 15,
        "baseline_pure_init_clean": base_clean,
        "baseline_choice_infected": base_inf,
        "rescued_by_tau_ladder": rescued,
        "unrescued_honest_boundary": len(unrescued_names),
        "unrescued_lemma_names": unrescued_names,
        "post_tau_pure_init_clean": post_clean,
        "upgraded_to_zero_axioms": zero_ax,
        "leanchecker_fresh_rc": 0,
        "leanchecker_fresh_certified_count": post_clean,
    }
    require(strict_json_eq(data.get("summary"), expected_summary), "MIT_SUMMARY_DRIFT", "MIT summary mismatch")

    return {
        "license_spdx": "MIT",
        "license_file_sha256": lic_sha,
        "source_file_sha256": src_sha,
        "sample_size": 15,
        "baseline_pure_init_clean": base_clean,
        "baseline_choice_infected": base_inf,
        "rescued_by_tau_ladder": rescued,
        "upgraded_to_zero_axioms": zero_ax,
        "post_tau_pure_init_clean": post_clean,
        "leanchecker_fresh_rc": 0,
    }


def validate_lean_axioms_snapshot(data: dict[str, Any], lean_static: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of data/lean_formalization_axioms.json against lean/ static package."""
    require(isinstance(data, dict), "LEAN_SNAP_NOT_DICT", "lean axioms snapshot must be object")
    require(data.get("schema") == "pure_init_lean_formalization_axioms.v1", "LEAN_SNAP_BAD_SCHEMA", "bad snapshot schema")
    require(
        data.get("pure_init_tomo_sha256") == lean_static["pure_init_tomo_sha256"],
        "LEAN_SNAP_SPEC_SHA_DRIFT",
        "snapshot PureInitTomo.lean SHA mismatch",
    )
    require(
        data.get("verify_axioms_sha256") == lean_static["verify_axioms_sha256"],
        "LEAN_SNAP_VAX_SHA_DRIFT",
        "snapshot VerifyAxioms.lean SHA mismatch",
    )
    thms = data.get("theorems")
    require(isinstance(thms, dict), "LEAN_SNAP_THMS_NOT_DICT", "snapshot theorems must be dict")
    expected_keys = {f"PureInitTomo.{t}" for t in lean_static["theorem_names"]}
    require(set(thms.keys()) == expected_keys, "LEAN_SNAP_KEYSET_DRIFT", "snapshot theorem set != PureInitTomo")

    zero_cnt = 0
    propext_only_cnt = 0
    quot_only_cnt = 0
    propext_quot_cnt = 0
    for qname in sorted(expected_keys):
        axs = _require_str_list(thms[qname], "LEAN_SNAP_AX_LIST", qname)
        require(len(forbidden_axioms_in(axs)) == 0, "LEAN_SNAP_FORB_AX", f"snapshot {qname} has forbidden axioms")
        bucket = _classify_pure_init_bucket(axs)
        if bucket == "zero":
            zero_cnt += 1
        elif bucket == "propext_only":
            propext_only_cnt += 1
        elif bucket == "quot_only":
            quot_only_cnt += 1
        else:
            propext_quot_cnt += 1

    expected_summary = {
        "theorems_verified": len(expected_keys),
        "zero_axiom_theorems": zero_cnt,
        "propext_only_theorems": propext_only_cnt,
        "quot_only_theorems": quot_only_cnt,
        "propext_quot_theorems": propext_quot_cnt,
        "forbidden_axioms_count": 0,
    }
    require(strict_json_eq(data.get("summary"), expected_summary), "LEAN_SNAP_SUMMARY_DRIFT", "snapshot summary drift")
    return expected_summary


def validate_lean_package_static(lean_dir: Path) -> dict[str, Any]:
    """Fail-closed static audit of lean/ Pure-Init package (Zero Mathlib, exact 91 theorems)."""
    tc_path = lean_dir / "lean-toolchain"
    lf_path = lean_dir / "lakefile.toml"
    lm_path = lean_dir / "lake-manifest.json"
    spec_path = lean_dir / "PureInitTomo.lean"
    vax_path = lean_dir / "VerifyAxioms.lean"
    for p in (tc_path, lf_path, lm_path, spec_path, vax_path):
        require(p.is_file(), "LEAN_MISSING_FILE", f"missing {p.name}")

    tc_text = tc_path.read_text(encoding="utf-8").strip()
    require(tc_text == "leanprover/lean4:v4.36.0", "LEAN_BAD_TOOLCHAIN", f"unexpected toolchain {tc_text!r}")

    lf_obj = tomllib.loads(lf_path.read_text(encoding="utf-8"))
    extra_keys = set(lf_obj.keys()) - _LAKEFILE_ALLOWED_TOP_KEYS
    require(len(extra_keys) == 0, "LAKEFILE_FORBIDDEN_KEYS", f"unexpected lakefile keys: {sorted(extra_keys)}")

    lm_obj = load_json_strict(lm_path)
    pkgs = lm_obj.get("packages")
    require(isinstance(pkgs, list) and len(pkgs) == 0, "MANIFEST_NONEMPTY_PKGS", "lake-manifest packages must be []")

    spec_src = spec_path.read_text(encoding="utf-8")
    vax_src = vax_path.read_text(encoding="utf-8")
    spec_forb = scan_static_forbidden_tokens(spec_src)
    vax_forb = scan_static_forbidden_tokens(vax_src)
    require(len(spec_forb) == 0, "LEAN_SPEC_FORB_TOKEN", f"forbidden tokens in PureInitTomo.lean: {spec_forb}")
    require(len(vax_forb) == 0, "LEAN_VAX_FORB_TOKEN", f"forbidden tokens in VerifyAxioms.lean: {vax_forb}")

    spec_cleaned = strip_lean_comments_and_strings(spec_src, keep_strings=False)
    require("import " not in spec_cleaned, "LEAN_SPEC_HAS_IMPORT", "PureInitTomo.lean must be zero-import Pure-Init")

    spec_thms = _LEAN_THEOREM_DECL_RE.findall(spec_cleaned)
    require(len(spec_thms) == 91, "LEAN_BAD_THM_COUNT", f"expected 91 theorems, got {len(spec_thms)}")
    require(len(spec_thms) == len(set(spec_thms)), "LEAN_DUP_THMS", "duplicate theorem names")

    vax_cleaned = strip_lean_comments_and_strings(vax_src, keep_strings=False)
    vax_thms = _VERIFY_PRINT_RE.findall(vax_cleaned)
    require(set(vax_thms) == set(spec_thms), "LEAN_VAX_MISMATCH", "VerifyAxioms theorem set != PureInitTomo theorems")

    return {
        "toolchain": tc_text,
        "manifest_packages_count": 0,
        "theorem_count": len(spec_thms),
        "theorem_names": spec_thms,
        "pure_init_tomo_sha256": sha256_file(spec_path),
        "verify_axioms_sha256": sha256_file(vax_path),
    }


def run_live_lean_certification(
    lean_dir: Path,
    expected_theorems: Sequence[str],
    cmd_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    toolchain: LeanToolchain | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Isolated temp Lake build + -DwarningAsError=true + #print axioms + leanchecker --fresh."""
    tc = toolchain if toolchain is not None else discover_lean_toolchain()
    runner = cmd_runner if cmd_runner is not None else make_cmd_runner()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    with tempfile.TemporaryDirectory(prefix="pitomo_cert_") as td:
        tp = Path(td)
        for fn in ("lakefile.toml", "lean-toolchain", "lake-manifest.json", "PureInitTomo.lean", "VerifyAxioms.lean"):
            shutil.copy2(lean_dir / fn, tp / fn)

        r_ver = runner([tc.lean_exe, "--version"], tp, env, 20)
        require(r_ver.returncode == 0, "LIVE_LEAN_VER_FAIL", "lean --version failed")
        ver_line = r_ver.stdout.strip().splitlines()[0] if r_ver.stdout.strip() else ""
        require(LEAN_4360_VERSION_RE.match(ver_line) is not None, "LIVE_LEAN_WRONG_VER", f"got {ver_line!r}")

        r_build = runner([tc.lake_exe, "build"], tp, env, 180)
        require(r_build.returncode == 0, "LIVE_LAKE_BUILD_FAIL", f"lake build failed: {r_build.stderr[:200]}")

        r_warn = runner([tc.lake_exe, "env", "lean", "-DwarningAsError=true", "PureInitTomo.lean"], tp, env, 120)
        require(r_warn.returncode == 0, "LIVE_WARN_FAIL", f"-DwarningAsError failed: {r_warn.stdout[:200]}")

        r_vax = runner([tc.lake_exe, "env", "lean", "VerifyAxioms.lean"], tp, env, 120)
        require(r_vax.returncode == 0, "LIVE_VAX_FAIL", f"VerifyAxioms failed: {r_vax.stderr[:200]}")

        ax_map = parse_print_axioms(r_vax.stdout)
        req_names = {f"PureInitTomo.{t}" for t in expected_theorems}
        require(req_names.issubset(ax_map.keys()), "LIVE_VAX_MISSING_THMS", "missing theorems in #print axioms")
        zero_cnt = 0
        propext_only_cnt = 0
        quot_only_cnt = 0
        propext_quot_cnt = 0
        per_thm_axioms: dict[str, list[str]] = {}
        for qname in sorted(req_names):
            axs = ax_map[qname]
            forb = forbidden_axioms_in(axs)
            require(len(forb) == 0, "LIVE_FORBIDDEN_AXIOM", f"{qname} uses forbidden axioms {forb}")
            per_thm_axioms[qname] = list(axs)
            bucket = _classify_pure_init_bucket(axs)
            if bucket == "zero":
                zero_cnt += 1
            elif bucket == "propext_only":
                propext_only_cnt += 1
            elif bucket == "quot_only":
                quot_only_cnt += 1
            else:
                propext_quot_cnt += 1

        r_lc1 = runner([tc.lake_exe, "env", "leanchecker", "--fresh", "PureInitTomo"], tp, env, 240)
        require(r_lc1.returncode == 0, "LIVE_LC_FRESH_SPEC_FAIL", "leanchecker --fresh PureInitTomo failed")
        r_lc2 = runner([tc.lake_exe, "env", "leanchecker", "--fresh", "VerifyAxioms"], tp, env, 240)
        require(r_lc2.returncode == 0, "LIVE_LC_FRESH_VAX_FAIL", "leanchecker --fresh VerifyAxioms failed")

        summary = {
            "axiom_verification_mode": "live_lean_and_leanchecker_fresh",
            "lean_version": ver_line,
            "lake_build_rc": 0,
            "warning_as_error_rc": 0,
            "verify_axioms_rc": 0,
            "leanchecker_fresh_spec_rc": 0,
            "leanchecker_fresh_vax_rc": 0,
            "theorems_verified": len(req_names),
            "zero_axiom_theorems": zero_cnt,
            "propext_only_theorems": propext_only_cnt,
            "quot_only_theorems": quot_only_cnt,
            "propext_quot_theorems": propext_quot_cnt,
            "forbidden_axioms_count": 0,
        }
        return summary, per_thm_axioms


def validate_directory_hygiene(study_dir: Path) -> dict[str, Any]:
    """Recursive os.walk hygiene scan: 0 host paths, 0 secrets, 0 CRLF, 0 bare asserts, 0 artifacts."""
    files_scanned = 0
    py_files_scanned = 0
    bare_asserts = 0
    for root, dirs, files in os.walk(study_dir, followlinks=False):
        for d in dirs:
            require(d not in _BANNED_DIR_NAMES, "HYGIENE_BANNED_DIR", f"banned dir {d} in {root}")
        for fn in sorted(files):
            fp = Path(root) / fn
            require(not fp.is_symlink(), "HYGIENE_SYMLINK", f"symlink forbidden: {fn}")
            ext = fp.suffix.lower()
            require(ext not in _BANNED_ARTIFACT_EXTS, "HYGIENE_BANNED_EXT", f"banned artifact {fn}")
            raw = fp.read_bytes()
            require(not raw.startswith(b"\x7fELF"), "HYGIENE_ELF_BINARY", f"ELF binary forbidden: {fn}")
            require(b"\r" not in raw, "HYGIENE_CRLF", f"CRLF found in {fn}")
            text = raw.decode("utf-8")
            for needle in _HOST_PATH_NEEDLES:
                require(needle not in text, "HYGIENE_HOST_PATH", f"host path needle found in {fn}")
            for pat in _SECRET_PATTERNS:
                require(pat.search(text) is None, "HYGIENE_SECRET_LEAK", f"secret-like pattern found in {fn}")
            files_scanned += 1
            if ext == ".py":
                py_files_scanned += 1
                tree = ast.parse(text, filename=fn)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        bare_asserts += 1
    require(bare_asserts == 0, "HYGIENE_BARE_ASSERT", f"found {bare_asserts} bare assert statements")
    return {
        "files_scanned": files_scanned,
        "python_files_scanned": py_files_scanned,
        "bare_assert_count": 0,
        "host_path_leaks": 0,
        "secret_leaks": 0,
        "crlf_files": 0,
        "banned_artifacts": 0,
    }


def collect_artifact_sha256(study_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests of every shipped file in study_dir (excluding STAGE1_VERDICT.json self-hash)."""
    digests: dict[str, str] = {}
    for root, _, files in os.walk(study_dir, followlinks=False):
        for fn in sorted(files):
            fp = Path(root) / fn
            rel = fp.relative_to(study_dir).as_posix()
            if rel == "STAGE1_VERDICT.json":
                continue
            digests[rel] = sha256_file(fp)
    return dict(sorted(digests.items()))


def build_lean_axioms_snapshot_payload(
    lean_static: dict[str, Any], lean_cert: dict[str, Any], per_thm_axioms: dict[str, list[str]]
) -> dict[str, Any]:
    """Build canonical data/lean_formalization_axioms.json payload from live Lean certification."""
    return {
        "schema": "pure_init_lean_formalization_axioms.v1",
        "lean_version": lean_cert["lean_version"],
        "pure_init_tomo_sha256": lean_static["pure_init_tomo_sha256"],
        "verify_axioms_sha256": lean_static["verify_axioms_sha256"],
        "summary": {
            "theorems_verified": lean_cert["theorems_verified"],
            "zero_axiom_theorems": lean_cert["zero_axiom_theorems"],
            "propext_only_theorems": lean_cert["propext_only_theorems"],
            "quot_only_theorems": lean_cert["quot_only_theorems"],
            "propext_quot_theorems": lean_cert["propext_quot_theorems"],
            "forbidden_axioms_count": lean_cert["forbidden_axioms_count"],
        },
        "theorems": dict(sorted(per_thm_axioms.items())),
    }


def compute_kill_gates(
    tomo_sum: dict[str, Any],
    h60_sum: dict[str, Any],
    wcs_sum: dict[str, Any],
    mit_sum: dict[str, Any],
    lean_cert: dict[str, Any],
    hygiene: dict[str, Any],
    run_live_lean: bool,
) -> dict[str, bool]:
    """Derive all five KG1..KG5 kill gates strictly from validated arm summaries."""
    return {
        "KG1_tomography_150plus_live_r5_clean": (
            tomo_sum["total_probes"] == 180
            and tomo_sum["families_count"] == 18
            and tomo_sum["r5_controls_caught"] == tomo_sum["r5_controls_total"]
            and tomo_sum["batch_leanchecker_fresh_rc"] == 0
        ),
        "KG2_tau_rewriter_heldout60_sound": (
            h60_sum["total_cases"] == 60
            and h60_sum["constructive_rescued"] == 56
            and h60_sum["nonconstructive_refused"] == h60_sum["nonconstructive_controls"]
            and h60_sum["leanchecker_fresh_rc"] == 0
        ),
        "KG3_wcspec_and_p395_mit_live_verified": (
            wcs_sum["rounds_01_04_scanned"] == 5
            and wcs_sum["rounds_01_04_choice_only"] == 0
            and wcs_sum["stage4_rescued"] == wcs_sum["stage4_choice_only_found"]
            and mit_sum["license_spdx"] == "MIT"
            and mit_sum["leanchecker_fresh_rc"] == 0
        ),
        "KG4_lean_70plus_pure_init_fresh_certified": (
            run_live_lean
            and lean_cert["leanchecker_fresh_spec_rc"] == 0
            and lean_cert["leanchecker_fresh_vax_rc"] == 0
            and lean_cert["forbidden_axioms_count"] == 0
            and lean_cert["theorems_verified"] == 91
        ),
        "KG5_hygiene_zero_bare_assert_zero_host_paths": (
            hygiene["bare_assert_count"] == 0
            and hygiene["host_path_leaks"] == 0
            and hygiene["secret_leaks"] == 0
            and hygiene["crlf_files"] == 0
            and hygiene["banned_artifacts"] == 0
        ),
    }


def evaluate_study(study_dir: Path, run_live_lean: bool = False) -> dict[str, Any]:
    """Run all deterministic study gates (read-only) and build STAGE1_VERDICT payload."""
    data_dir = study_dir / "data"
    lean_dir = study_dir / "lean"

    tomo_path = data_dir / "axiom_tomography_matrix.json"
    h60_path = data_dir / "heldout_60_benchmark.json"
    wcs_path = data_dir / "wcspec_live_rescue.json"
    mit_path = data_dir / "p395_mit_sample_audit.json"
    lean_snap_path = data_dir / "lean_formalization_axioms.json"

    tomo_sum = validate_tomography_matrix(load_json_strict(tomo_path))
    h60_sum = validate_heldout_benchmark(load_json_strict(h60_path))
    wcs_sum = validate_wcspec_benchmark(load_json_strict(wcs_path))
    mit_sum = validate_mit_audit(load_json_strict(mit_path), study_dir=study_dir)
    lean_static = validate_lean_package_static(lean_dir)
    lean_snap_data = load_json_strict(lean_snap_path)
    lean_snap_sum = validate_lean_axioms_snapshot(lean_snap_data, lean_static)
    hygiene = validate_directory_hygiene(study_dir)

    if run_live_lean:
        lean_cert, per_thm_axioms = run_live_lean_certification(lean_dir, lean_static["theorem_names"])
        require(
            strict_json_eq(per_thm_axioms, lean_snap_data["theorems"]),
            "LIVE_VS_SNAPSHOT_AXIOM_DRIFT",
            "live Lean #print axioms disagrees with data/lean_formalization_axioms.json",
        )
    else:
        lean_cert = {
            "axiom_verification_mode": "static_only_no_live_lean",
            "lean_version": None,
            "lake_build_rc": None,
            "warning_as_error_rc": None,
            "verify_axioms_rc": None,
            "leanchecker_fresh_spec_rc": None,
            "leanchecker_fresh_vax_rc": None,
            "theorems_verified": None,
            "zero_axiom_theorems": None,
            "propext_only_theorems": None,
            "quot_only_theorems": None,
            "propext_quot_theorems": None,
            "forbidden_axioms_count": None,
        }

    kill_gates = compute_kill_gates(tomo_sum, h60_sum, wcs_sum, mit_sum, lean_cert, hygiene, run_live_lean)
    overall_pass = all(kill_gates.values())

    lean_static_out = {k: v for k, v in lean_static.items() if k != "theorem_names"}
    lean_static_out["axioms_snapshot_summary"] = lean_snap_sum

    return {
        "schema": "pure_init_axiom_tomography_stage1_verdict.v1",
        "experiment_id": "EXP-PURE-INIT-AXIOM-TOMOGRAPHY",
        "execution_envelope": "CPU_ONLY_ZERO_GPU",
        "verification_scope": {
            "in_script_mode": "live_lean" if run_live_lean else "static_lean_only",
            "mit_provenance_check": "offline_local_mit_license_and_source_snapshot_sha256",
            "external_cli_gates_required": [
                "3x -I (-I -B, -I -O -B, -I -B -W error) on tests/test_pure_init_tomo.py and src/verify_study.py",
                "aletheia mutate src/verify_study.py --test-cmd 'python3 -I -B tests/test_pure_init_tomo.py' --max-mutants 0",
                "aletheia audit-check <study_dir> --safety-scan --lean-audit --allow-project-import PureInitTomo",
            ],
        },
        "arm_a_tomography": tomo_sum,
        "arm_b_heldout_60": h60_sum,
        "arm_b_wcspec_live": wcs_sum,
        "arm_b_p395_mit": mit_sum,
        "arm_c_lean_static": lean_static_out,
        "arm_c_lean_live": lean_cert,
        "arm_d_hygiene": hygiene,
        "kill_gates": kill_gates,
        "overall_pass": overall_pass,
        "artifact_sha256": collect_artifact_sha256(study_dir),
    }


def validate_on_disk_verdict(verdict: dict[str, Any], on_disk: Any, live_lean: bool) -> None:
    """Fail-closed parity & self-consistency validation of on-disk STAGE1_VERDICT.json."""
    if live_lean:
        require(strict_json_eq(verdict, on_disk), "VERDICT_PARITY_MISMATCH", "live verdict != on-disk JSON")
        require(verdict["overall_pass"] is True, "VERDICT_NOT_PASS", "live verdict overall_pass must be True")
        return

    require(isinstance(on_disk, dict) and on_disk.keys() == verdict.keys(), "VERDICT_KEYSET_MISMATCH", "verdict keys mismatch")
    for key in _STATIC_VERDICT_KEYS:
        require(strict_json_eq(verdict[key], on_disk[key]), "VERDICT_STATIC_MISMATCH", f"mismatch on {key}")

    scope = on_disk["verification_scope"]
    require(
        isinstance(scope, dict) and scope.keys() == verdict["verification_scope"].keys(),
        "VERDICT_SCOPE_KEYS",
        "verification_scope keys mismatch",
    )
    require(
        strict_json_eq(scope["mit_provenance_check"], verdict["verification_scope"]["mit_provenance_check"])
        and strict_json_eq(
            scope["external_cli_gates_required"], verdict["verification_scope"]["external_cli_gates_required"]
        ),
        "VERDICT_SCOPE_MISMATCH",
        "verification_scope fields mismatch",
    )
    mode = scope["in_script_mode"]
    require(mode in ("live_lean", "static_lean_only"), "VERDICT_BAD_SCOPE_MODE", f"invalid mode {mode!r}")

    on_kg = on_disk["kill_gates"]
    require(isinstance(on_kg, dict) and on_kg.keys() == verdict["kill_gates"].keys(), "VERDICT_KG_KEYS", "kill_gates keys mismatch")
    require(all(type(v) is bool for v in on_kg.values()), "VERDICT_KG_BOOL", "kill_gates values must be bool")
    for k in _STATIC_KG_KEYS:
        require(on_kg[k] is verdict["kill_gates"][k], "VERDICT_KG_STATIC_MISMATCH", f"kill_gate mismatch on {k}")

    on_live = on_disk["arm_c_lean_live"]
    require(
        isinstance(on_live, dict) and on_live.keys() == verdict["arm_c_lean_live"].keys(),
        "VERDICT_LIVE_KEYS",
        "arm_c_lean_live keys mismatch",
    )
    if mode == "static_lean_only":
        require(strict_json_eq(on_live, verdict["arm_c_lean_live"]), "VERDICT_STATIC_LIVE_MISMATCH", "static arm_c_lean_live mismatch")
        expected_kg4 = False
    else:
        require(
            on_live["axiom_verification_mode"] == "live_lean_and_leanchecker_fresh",
            "VERDICT_LIVE_MODE_BAD",
            "unexpected axiom_verification_mode for live_lean verdict",
        )
        ver_str = on_live["lean_version"]
        require(
            isinstance(ver_str, str) and LEAN_4360_VERSION_RE.match(ver_str) is not None,
            "VERDICT_LIVE_VER_BAD",
            "unexpected lean_version in on-disk live verdict",
        )
        rcs = [require_strict_int(on_live[k], "VERDICT_LIVE_RC_TYPE", k) for k in _LIVE_RC_KEYS]
        snap_sum = verdict["arm_c_lean_static"]["axioms_snapshot_summary"]
        live_buckets = {k: on_live[k] for k in snap_sum}
        require(
            strict_json_eq(live_buckets, snap_sum),
            "VERDICT_LIVE_SNAP_MISMATCH",
            "on-disk arm_c_lean_live counts disagree with data/lean_formalization_axioms.json",
        )
        expected_kg4 = all(rc == 0 for rc in rcs)

    require(
        on_kg["KG4_lean_70plus_pure_init_fresh_certified"] is expected_kg4,
        "VERDICT_KG4_DRIFT",
        "on-disk KG4 disagrees with arm_c_lean_live / mode",
    )
    on_overall = on_disk["overall_pass"]
    require(type(on_overall) is bool, "VERDICT_OVERALL_BOOL", "overall_pass must be bool")
    require(on_overall is all(on_kg.values()), "VERDICT_OVERALL_PASS_DRIFT", "overall_pass != all(kill_gates.values())")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify EXP-PURE-INIT-AXIOM-TOMOGRAPHY study.")
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--live-lean", action="store_true", help="Run full isolated Lake + leanchecker --fresh.")
    parser.add_argument("--emit-verdict", action="store_true", help="Write lean axioms snapshot + STAGE1_VERDICT.json atomically.")
    parser.add_argument("--check", action="store_true", help="Verify existing STAGE1_VERDICT.json matches strictly.")
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    verdict_path = args.study_dir / "STAGE1_VERDICT.json"

    if args.emit_verdict:
        require(args.live_lean, "EMIT_REQUIRES_LIVE_LEAN", "--emit-verdict requires --live-lean")
        lean_dir = args.study_dir / "lean"
        lean_static = validate_lean_package_static(lean_dir)
        lean_cert, per_thm_axioms = run_live_lean_certification(lean_dir, lean_static["theorem_names"])
        snap_payload = build_lean_axioms_snapshot_payload(lean_static, lean_cert, per_thm_axioms)
        write_atomic_utf8(
            args.study_dir / "data" / "lean_formalization_axioms.json",
            canonical_json_bytes(snap_payload).decode("utf-8"),
        )
        verdict = evaluate_study(args.study_dir, run_live_lean=True)
        require(verdict["overall_pass"] is True, "VERDICT_NOT_PASS", "refusing to emit non-PASS verdict")
        # Ensure arm_d_hygiene.files_scanned reflects the final directory including STAGE1_VERDICT.json
        if not verdict_path.is_file():
            verdict["arm_d_hygiene"]["files_scanned"] += 1
        digest = write_atomic_utf8(verdict_path, canonical_json_bytes(verdict).decode("utf-8"))
        print(f"VERDICT_EMITTED overall_pass={verdict['overall_pass']} sha256={digest}")
        return 0

    verdict = evaluate_study(args.study_dir, run_live_lean=args.live_lean)

    if args.check:
        require(verdict_path.is_file(), "VERDICT_MISSING", "STAGE1_VERDICT.json missing")
        on_disk = load_json_strict(verdict_path)
        validate_on_disk_verdict(verdict, on_disk, live_lean=args.live_lean)
        if args.live_lean:
            print(f"CHECK_OK mode=live live_lean_executed=True overall_pass={verdict['overall_pass']}")
        else:
            print(
                f"CHECK_OK mode=static live_lean_executed=False "
                f"on_disk_mode={on_disk['verification_scope']['in_script_mode']} "
                f"on_disk_overall_pass={on_disk['overall_pass']}"
            )
        return 0

    print(json.dumps(verdict["kill_gates"], sort_keys=True))
    return 0 if verdict["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
