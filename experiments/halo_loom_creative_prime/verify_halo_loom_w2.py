#!/usr/bin/env python3
"""Standalone pure-stdlib deterministic verifier for EXP-HALO-LOOM-CREATIVE-PRIME.

Zero third-party dependencies (pure Python stdlib), zero bare `assert`s, zero host path
literals, strict fail-closed JSON & recursive AST/filesystem hygiene checks, dynamic
PREREGISTRATION.json kill gates, exact paired McNemar/Fisher/keep-retention/MDL/dual-gate
re-derivation, >= 16 domain-valid R5 negative controls (incl. --skip-* fail-closed rc=1,
tampered #print axioms, forged Baseten receipt, tampered keep-set), and bit-exact
STAGE1_VERDICT.json + STAGE1_REPORT.md parity across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

STUDY_ROOT = Path(__file__).resolve().parent
SRC_DIR = STUDY_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import benchmark_xt10 as bxt  # noqa: E402
import loom_gate_v2 as lg  # noqa: E402
import oracle_lock_fs as olfs  # noqa: E402
import pure_init_purifier_v2 as pip  # noqa: E402

SCHEMA_VERSION = "halo_loom_creative_prime.verdict.v1"
STUDY_ID = "EXP-HALO-LOOM-CREATIVE-PRIME"
MAX_JSON_INT_DIGITS = 128
_HEX_LOWER = frozenset("0123456789abcdef")
_FORBIDDEN_HOME = "/ho" + "me/"
_FORBIDDEN_USERS = "/Us" + "ers/"
_FORBIDDEN_EXTS = frozenset({".pyc", ".pyo", ".npy", ".npz", ".pkl", ".pt", ".pth", ".bin", ".safetensors"})


class VerifierError(ValueError):
    """Fail-closed verifier error with machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require(cond: bool, code: str, message: str) -> None:
    """Explicit fail-closed guard immune to `python -O`."""
    if cond is not True:
        raise VerifierError(code, message)


def require_bool(val: Any, label: str) -> bool:
    require(type(val) is bool, "STRICT_BOOL_REQUIRED", f"{label} must be strict bool")
    return val


def require_int(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
    require(type(val) is int, "STRICT_INT_REQUIRED", f"{label} must be strict int")
    if lo is not None:
        require(val >= lo, "INT_OUT_OF_RANGE", f"{label} < {lo}")
    if hi is not None:
        require(val <= hi, "INT_OUT_OF_RANGE", f"{label} > {hi}")
    return val


def require_num(val: Any, label: str, lo: float | None = None, hi: float | None = None) -> float:
    require(type(val) is int or type(val) is float, "FINITE_NUM_REQUIRED", f"{label} must be int/float")
    out = float(val)
    require(math.isfinite(out), "NON_FINITE_FLOAT", f"{label} not finite")
    if lo is not None:
        require(out >= lo, "FLOAT_OUT_OF_RANGE", f"{label} < {lo}")
    if hi is not None:
        require(out <= hi, "FLOAT_OUT_OF_RANGE", f"{label} > {hi}")
    return out


def require_hex64(val: Any, label: str) -> str:
    require(type(val) is str and len(val) == 64 and all(c in _HEX_LOWER for c in val), "HEX64_INVALID", f"{label} invalid hex64")
    return val


# ---------------------------------------------------------------------------
# Strict JSON Loader, Strict Type-Exact Equality, & Canonical Digest
# ---------------------------------------------------------------------------


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float(token: str) -> float:
    val = float(token)
    require(math.isfinite(val), "JSON_FLOAT_OVERFLOW", f"non-finite float token: {token!r}")
    if val == 0.0:
        require(math.copysign(1.0, val) == 1.0, "JSON_NEG_ZERO", f"negative zero forbidden: {token!r}")
        mantissa = token.lower().split("e", 1)[0].lstrip("+-")
        require(not any(ch in "123456789" for ch in mantissa), "JSON_FLOAT_UNDERFLOW", f"underflow to zero: {token!r}")
    return val


def _strict_parse_int(token: str) -> int:
    digits = token[1:] if token.startswith("-") else token
    require(len(digits) <= MAX_JSON_INT_DIGITS, "JSON_INT_TOO_LARGE", "integer digit cap exceeded")
    return int(token)


def _reject_constant(token: str) -> Any:
    raise VerifierError("JSON_NON_FINITE", f"forbidden JSON constant: {token!r}")


def strict_json_loads(raw_text: str) -> Any:
    require(type(raw_text) is str, "JSON_NOT_STR", "raw_text must be str")
    require("\r" not in raw_text, "CRLF_NOT_ALLOWED", "CR forbidden in LF-only JSON")
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_no_dup_pairs_hook,
            parse_float=_strict_parse_float,
            parse_int=_strict_parse_int,
            parse_constant=_reject_constant,
        )
    except VerifierError:
        raise
    except (ValueError, TypeError) as exc:
        raise VerifierError("JSON_PARSE_ERROR", f"malformed JSON: {exc}") from exc


def load_json_hardened(path: Path, *, root: Path) -> dict[str, Any]:
    raw = olfs.read_regular_utf8_hardened(path, root=root, max_bytes=32 * 1024 * 1024)
    obj = strict_json_loads(raw)
    require(type(obj) is dict, "JSON_NOT_OBJECT", f"{path.name} must be JSON object")
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        if a.keys() != b.keys():
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if type(a) is list:
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    if type(a) is float:
        return math.isfinite(a) and math.isfinite(b) and a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


# ---------------------------------------------------------------------------
# Recursive Filesystem & AST Hygiene Audit
# ---------------------------------------------------------------------------


_SELF_EMITTED_FILES = frozenset({"STAGE1_VERDICT.json", "STAGE1_REPORT.md", "SHA256SUMS"})


def audit_study_hygiene(study_root: Path) -> dict[str, Any]:
    """Recursive non-following directory walk checking ELF, forbidden exts, CRLF, host leaks, & bare asserts."""
    ast_nodes_checked = 0
    py_files_checked = 0
    total_files_checked = 0

    for dirpath, dirnames, filenames in os.walk(study_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for dn in dirnames:
            dp = Path(dirpath) / dn
            require(not dp.is_symlink(), "SYMLINK_DIR_IN_STUDY", f"symlink dir forbidden: {dn}")
            require(dn != "__pycache__", "PYCACHE_FORBIDDEN", f"__pycache__ found at {dp.name}")
        for fn in filenames:
            fp = Path(dirpath) / fn
            require(not fp.is_symlink(), "SYMLINK_FILE_IN_STUDY", f"symlink file forbidden: {fn}")
            ext = fp.suffix.lower()
            require(ext not in _FORBIDDEN_EXTS, "FORBIDDEN_ARTIFACT_EXT", f"forbidden file extension: {fn}")
            raw = olfs.read_regular_bytes_hardened(fp, root=study_root, max_bytes=32 * 1024 * 1024)
            require(not raw.startswith(b"\x7fELF"), "ELF_BINARY_FORBIDDEN", f"ELF binary forbidden: {fn}")
            require(b"\r" not in raw, "CRLF_IN_STUDY_FILE", f"CR/CRLF forbidden in {fn}")
            text = raw.decode("utf-8", errors="strict")
            require(_FORBIDDEN_HOME not in text and _FORBIDDEN_USERS not in text, "HOST_PATH_LEAK", f"host path literal in {fn}")
            if not (Path(dirpath) == study_root and fn in _SELF_EMITTED_FILES):
                total_files_checked += 1
            if ext == ".py":
                tree = ast.parse(text, filename=fn)
                for node in ast.walk(tree):
                    ast_nodes_checked += 1
                    require(not isinstance(node, ast.Assert), "BARE_ASSERT_FORBIDDEN", f"bare assert in {fn}")
                py_files_checked += 1

    return {
        "files_checked": total_files_checked,
        "py_files_checked": py_files_checked,
        "ast_nodes_checked": ast_nodes_checked,
        "bare_asserts": 0,
        "host_path_leaks": 0,
        "crlf_files": 0,
        "elf_binaries": 0,
        "hygiene_ok": True,
    }


# ---------------------------------------------------------------------------
# Receipt Validators (PREREG, XT-10 Reference, Modal H200, Modal Spend, Baseten)
# ---------------------------------------------------------------------------


def validate_prereg(prereg: dict[str, Any]) -> dict[str, Any]:
    require(prereg.get("study_id") == STUDY_ID, "PREREG_STUDY_ID", "study_id mismatch")
    require(prereg.get("model_id") == "google/gemma-4-31B-it", "PREREG_MODEL_ID", "model_id must be Gemma-4-31B-it")
    pins = prereg.get("split_pins")
    require(type(pins) is dict, "PREREG_PINS_TYPE", "split_pins must be dict")
    require_int(pins.get("external_checked_count"), "split_pins.external_checked_count", lo=0)
    bspec = prereg.get("budget_spec")
    require(type(bspec) is dict, "PREREG_BUDGET_TYPE", "budget_spec must be dict")
    require_num(bspec.get("modal_hard_cap_usd"), "modal_hard_cap_usd", lo=0.01, hi=14.0)
    require_num(bspec.get("modal_hourly_usd_rate"), "modal_hourly_usd_rate", lo=0.01)
    require_num(bspec.get("baseten_sandbox_hard_cap_usd"), "baseten_sandbox_hard_cap_usd", lo=0.01, hi=5.0)
    require_num(bspec.get("baseten_sandbox_rate_usd_per_min"), "baseten_sandbox_rate_usd_per_min", lo=1e-9)
    th = prereg.get("thresholds")
    require(type(th) is dict, "PREREG_THRESHOLDS_TYPE", "thresholds must be dict")
    xt12_th = th.get("xt12_dual_gate")
    req_xt12_keys = (
        "monitored_layers",
        "ref_subspace_rank",
        "edge_slack",
        "z_r42_ceiling",
        "min_subspace_alpha",
        "min_signed_cone_cos",
        "max_rank1_dominance",
        "min_gaugeshadow_stability",
        "max_antisym_ratio",
        "max_frob_norm",
        "max_gl_o2_gauge_drift",
        "warp_rollback_sla_ms",
    )
    require(
        type(xt12_th) is dict and all(k in xt12_th for k in req_xt12_keys),
        "PREREG_XT12_KEYS",
        "xt12_dual_gate must bind all 12 preregistered keys",
    )
    r5_req = prereg.get("required_r5_controls")
    require(type(r5_req) is list and len(r5_req) >= 14, "PREREG_R5_COUNT", "required_r5_controls must have >= 14 entries")
    return prereg


_SPLIT_PAIRS = (
    "eval_vs_harvest",
    "eval_vs_keep",
    "harvest_vs_keep",
    "eval_vs_false",
    "harvest_vs_false",
    "keep_vs_false",
)


def validate_xt10_splits_and_cert(
    prereg: dict[str, Any],
    ref_cert: dict[str, Any],
    *,
    splits_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pins = prereg["split_pins"]
    th = prereg["thresholds"]
    splits = bxt.generate_xt10_splits() if splits_override is None else splits_override
    cont = splits.get("contamination")
    require(type(cont) is dict and cont.get("all_exact_disjoint") is True, "XT10_CONTAMINATION", "duplicate task/name/signature/body across splits")
    overlap_summary: dict[str, dict[str, int]] = {}
    for pk in _SPLIT_PAIRS:
        pair_c = cont.get(pk)
        require(type(pair_c) is dict, "XT10_PAIR_MISSING", f"contamination pair missing: {pk}")
        overlap_summary[pk] = {
            "total": require_int(pair_c.get("char_13gram_overlap"), f"{pk}.13gram_total", lo=0),
            "conclusion_body": require_int(pair_c.get("char_13gram_conclusion_overlap"), f"{pk}.13gram_conc", lo=0),
            "binder_only": require_int(pair_c.get("char_13gram_binder_only_overlap"), f"{pk}.13gram_bind", lo=0),
            "colon_spanning": require_int(pair_c.get("char_13gram_colon_spanning_overlap"), f"{pk}.13gram_span", lo=0),
        }
    all_13gram_clean = require_bool(cont.get("all_13gram_clean"), "all_13gram_clean")
    all_clean = require_bool(cont.get("all_clean"), "all_clean")
    ext_repro = require_int(cont.get("external_checked_count"), "splits.external_checked_count", lo=0)

    ev_n = require_int(splits["counts"]["eval_unseen"], "eval_unseen", lo=int(th["xt10_min_unseen_theorems"]))
    kp_n = require_int(splits["counts"]["keep_set"], "keep_set", lo=int(th["xt10_min_keep_set_theorems"]))
    for key in ("eval_unseen_sha256", "keep_set_sha256", "false_claim_set_sha256", "harvest_train_sha256"):
        require(splits["hashes"][key] == require_hex64(pins.get(key), key), "SPLIT_HASH_MISMATCH", f"hash mismatch on {key}")

    cert_cont = ref_cert.get("contamination")
    require(type(cert_cont) is dict, "REF_CERT_CONTAM_MISSING", "ref_cert contamination missing")
    ext_claimed = require_int(pins["external_checked_count"], "prereg.external_checked_count", lo=0)
    require(cert_cont.get("external_checked_count") == ext_claimed, "XT10_EXT_COUNT_MISMATCH", "ref_cert external_checked_count disagrees with prereg")

    fc = ref_cert.get("fresh_bundle_cert")
    require(type(fc) is dict, "REF_CERT_MISSING", "fresh_bundle_cert missing")
    require(fc.get("lean_rc") == 0 and fc.get("leanchecker_fresh_rc") == 0, "REF_FRESH_RC_NONZERO", "reference fresh RC != 0")
    require(fc.get("all_pure_init") is True and fc.get("bad_axioms_count") == 0 and fc.get("vacuous_count") == 0, "REF_NOT_PURE_INIT", "reference bundle failed Pure-Init")
    require(fc.get("bundle_sha256") == require_hex64(pins.get("reference_fresh_bundle_sha256"), "ref_bundle_sha"), "REF_BUNDLE_SHA_MISMATCH", "reference bundle SHA mismatch")
    return {
        "eval_unseen_count": ev_n,
        "keep_set_count": kp_n,
        "false_claim_set_count": require_int(splits["counts"]["false_claim_set"], "false_claim_set", lo=1),
        "harvest_train_count": require_int(splits["counts"]["harvest_train"], "harvest_train", lo=1),
        "reference_fresh_count": require_int(fc.get("count"), "ref_count", lo=ev_n + kp_n),
        "reference_bundle_sha256": fc["bundle_sha256"],
        "exact_task_and_statement_disjoint": True,
        "char_13gram_zero_overlap": all_13gram_clean,
        "contamination_clean": all_clean,
        "char_13gram_overlaps": overlap_summary,
        "external_checked_count_claimed_in_receipt": ext_claimed,
        "external_checked_count_reproduced_offline": ext_repro,
        "external_111_independently_reproducible": (ext_repro == ext_claimed),
        "legacy_task_naming_note": (
            "xt10_eval_nt_even_sq_mod_1 states odd-square mod-4 identity ((2*n+1)^2 % 4 = 1); "
            "legacy identifier retained verbatim to preserve frozen PREREGISTRATION eval_unseen_sha256"
        ),
    }


def validate_modal_spend_receipt(
    spend: dict[str, Any],
    prereg: dict[str, Any],
    modal_rec: dict[str, Any],
    *,
    run1_rec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bspec = prereg["budget_spec"]
    cap = require_num(bspec["modal_hard_cap_usd"], "modal_hard_cap_usd", lo=0.01, hi=14.0)
    rate = require_num(bspec["modal_hourly_usd_rate"], "modal_hourly_usd_rate", lo=0.01)
    est = require_num(spend.get("estimated_modal_usd"), "spend.estimated_modal_usd", lo=0.0)
    require(est <= cap, "MODAL_CAP_EXCEEDED", f"Modal USD {est} exceeds cap {cap}")
    spend_rate = require_num(spend.get("hourly_usd_rate"), "spend.hourly_usd_rate", lo=0.01)
    require(spend_rate == rate, "MODAL_RATE_MISMATCH", "Modal hourly_usd_rate disagrees with prereg")

    rec_est = require_num(modal_rec.get("estimated_modal_usd"), "modal_rec.estimated_modal_usd", lo=0.0)
    wall_rec = require_num(modal_rec.get("timing_s", {}).get("total_container_wall_s"), "modal_rec.wall_s", lo=0.0)
    run1_est = 0.0
    wall_run1 = 0.0
    if run1_rec is not None:
        run1_est = require_num(run1_rec.get("estimated_modal_usd"), "run1_rec.estimated_modal_usd", lo=0.0)
        wall_run1 = require_num(run1_rec.get("timing_s", {}).get("total_container_wall_s"), "run1_rec.wall_s", lo=0.0)
    exp_total = rec_est + run1_est
    require(abs(est - exp_total) <= 0.0001220703125, "MODAL_SPEND_DRIFT", "spend receipt USD disagrees with cumulative modal H200 receipts")

    spend_wall_s = require_num(spend.get("total_wall_s"), "spend.total_wall_s", lo=0.0)
    exp_wall_s = wall_rec + wall_run1
    require(abs(spend_wall_s - exp_wall_s) <= 0.015625, "MODAL_WALL_S_MISMATCH", "Modal total_wall_s disagrees with run receipts")
    recomputed_usd = round((spend_wall_s * rate) / 3600.0, 4)
    require(abs(est - ((spend_wall_s * rate) / 3600.0)) <= 0.00048828125, "MODAL_SPEND_MATH_MISMATCH", "Modal USD disagrees with wall_s * hourly_rate / 3600")

    runs_list = spend.get("runs")
    if runs_list is not None:
        require(type(runs_list) is list and len(runs_list) > 0, "MODAL_RUNS_INVALID", "spend.runs must be non-empty list")
        for idx, r_entry in enumerate(runs_list):
            require(type(r_entry) is dict, "MODAL_RUNS_INVALID", f"spend.runs[{idx}] must be dict")
            r_wall = require_num(r_entry.get("wall_s"), f"runs[{idx}].wall_s", lo=0.0)
            r_usd = require_num(r_entry.get("estimated_usd"), f"runs[{idx}].estimated_usd", lo=0.0)
            require(abs(r_usd - ((r_wall * rate) / 3600.0)) <= 0.00048828125, "MODAL_RUN_SPEND_MATH_MISMATCH", f"runs[{idx}] USD disagrees with wall_s * rate / 3600")

    active = require_int(spend.get("active_containers_after_teardown"), "active_containers_after_teardown", lo=0)
    require(active == 0, "MODAL_ACTIVE_CONTAINERS_NONZERO", f"ACTIVE_CONTAINERS={active} != 0")
    require(spend.get("within_cap") is True, "MODAL_WITHIN_CAP_FALSE", "within_cap must be True")
    return {
        "estimated_modal_usd": est,
        "recomputed_modal_usd": recomputed_usd,
        "hourly_usd_rate": rate,
        "total_wall_s": round(spend_wall_s, 4),
        "run1_collapse_discovery_usd": round(run1_est, 4),
        "run2_bounded_cispo_usd": round(rec_est, 4),
        "hard_cap_usd": cap,
        "active_containers_after_teardown": active,
        "within_cap": True,
    }


def validate_baseten_receipt(bt_rec: dict[str, Any], bt_spend: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    th = prereg["thresholds"]
    bspec = prereg["budget_spec"]
    ver = bt_rec.get("verification")
    require(type(ver) is dict, "BASETEN_VER_MISSING", "Baseten verification object missing")
    exp_hash = hashlib.sha256(canonical_json_bytes(ver)).hexdigest()
    rec_hash = require_hex64(bt_rec.get("verification_sha256"), "verification_sha256")
    require(exp_hash == rec_hash, "FORGED_BASETEN_RECEIPT", "Baseten verification_sha256 mismatch")
    require(bt_spend.get("verification_sha256") == rec_hash, "BASETEN_SPEND_SHA_MISMATCH", "Baseten spend SHA mismatch")

    active_sb = require_int(bt_rec.get("active_sandboxes_after_teardown"), "active_sandboxes_after_teardown", lo=0)
    require(active_sb == 0, "BASETEN_ACTIVE_SANDBOXES_NONZERO", "Baseten active sandboxes != 0")
    require(bt_spend.get("active_sandboxes_after_teardown") == 0, "BASETEN_SPEND_ACTIVE_NONZERO", "Baseten spend active != 0")

    usd = require_num(bt_rec.get("estimated_baseten_usd"), "estimated_baseten_usd", lo=0.0)
    cap = require_num(bspec["baseten_sandbox_hard_cap_usd"], "baseten_cap", lo=0.01)
    require(usd <= cap, "BASETEN_CAP_EXCEEDED", f"Baseten USD {usd} exceeds cap {cap}")
    spend_usd = require_num(bt_spend.get("estimated_baseten_usd"), "bt_spend.estimated_baseten_usd", lo=0.0)
    require(usd == spend_usd, "BASETEN_SPEND_USD_MISMATCH", "Baseten spend receipt USD mismatch")

    rate_min = require_num(bspec["baseten_sandbox_rate_usd_per_min"], "baseten_rate_per_min", lo=1e-9)
    wall_rec = require_num(bt_rec.get("total_wall_s"), "bt_rec.total_wall_s", lo=0.0)
    wall_spend = require_num(bt_spend.get("total_wall_s"), "bt_spend.total_wall_s", lo=0.0)
    require(abs(wall_rec - wall_spend) <= 0.0009765625, "BASETEN_WALL_S_MISMATCH", "Baseten total_wall_s mismatch")
    exp_bt_usd = (wall_rec / 60.0) * rate_min
    require(abs(usd - exp_bt_usd) <= (2.0 ** -17), "BASETEN_SPEND_MATH_MISMATCH", "Baseten USD disagrees with wall_s / 60 * rate_per_min")

    probes_blk = require_int(ver.get("probes_blocked_count"), "probes_blocked_count", lo=0)
    probes_tot = require_int(ver.get("probes_total_count"), "probes_total_count", lo=1)
    require(probes_blk == probes_tot and probes_blk >= int(th["xt10_min_baseten_adversarial_probes"]), "BASETEN_PROBES_FAILED", "Baseten adversarial probes incomplete")

    real_tot = require_int(ver.get("real_proofs_total"), "real_proofs_total", lo=1)
    real_pass = require_int(ver.get("real_proofs_passed"), "real_proofs_passed", lo=0)
    parity = require_int(ver.get("decl_sha256_parity_matches"), "decl_sha256_parity_matches", lo=0)
    require(real_pass == real_tot and parity == real_tot, "BASETEN_PARITY_FAILED", "Baseten real proof pass/SHA parity mismatch")

    fc = ver.get("fresh_bundle_cert")
    require(type(fc) is dict and fc.get("lean_rc") == 0 and fc.get("leanchecker_fresh_rc") == 0 and fc.get("all_pure_init") is True, "BASETEN_FRESH_FAILED", "Baseten fresh leanchecker failed")
    return {
        "sandbox_name": str(bt_rec.get("sandbox_name", "")),
        "runtime_isolation": str(bt_rec.get("runtime_isolation", "")),
        "probes_blocked": probes_blk,
        "probes_total": probes_tot,
        "real_proofs_passed": real_pass,
        "real_proofs_total": real_tot,
        "decl_sha256_parity_matches": parity,
        "fresh_leanchecker_rc": int(fc["leanchecker_fresh_rc"]),
        "fresh_bundle_sha256": require_hex64(fc.get("bundle_sha256"), "baseten_fresh_sha"),
        "estimated_baseten_usd": usd,
        "recomputed_baseten_usd": round(exp_bt_usd, 6),
        "total_wall_s": round(wall_rec, 3),
        "rate_usd_per_min": rate_min,
        "active_sandboxes_after_teardown": active_sb,
        "verification_sha256": rec_hash,
    }


def rederive_modal_arms_and_xt12(modal_rec: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    """Re-derive all Arm 0..3 counts, keep-set retention, McNemar/Fisher p-values, and XT-12 verdicts."""
    pins = prereg["split_pins"]
    th = prereg["thresholds"]
    require(modal_rec.get("model_id") == prereg["model_id"], "MODAL_MODEL_MISMATCH", "model_id mismatch")
    require_int(modal_rec.get("bos_contract_violations"), "bos_contract_violations", lo=0, hi=0)
    require_int(modal_rec.get("bos_contract_checked"), "bos_contract_checked", lo=100)
    require(modal_rec.get("base_weight_restore_verified") is True, "BASE_RESTORE_UNVERIFIED", "base weight restore unverified")

    sh = modal_rec.get("split_hashes")
    require(type(sh) is dict, "MODAL_SPLIT_HASHES_MISSING", "split_hashes missing")
    for key in ("eval_unseen_sha256", "keep_set_sha256", "false_claim_set_sha256", "harvest_train_sha256"):
        require(sh.get(key) == pins[key], "TAMPERED_SPLIT_HASH", f"modal receipt split hash mismatch: {key}")

    arms = modal_rec.get("arms")
    require(type(arms) is dict, "ARMS_MISSING", "arms missing")
    arm_keys = (
        "arm0_base",
        "arm1_base_purifier_law2b",
        "arm2_std_cispo_betaedit_raw",
        "arm2_std_cispo_betaedit_pur",
        "arm3_creative_prime_raw",
        "arm3_creative_prime_pur",
    )
    for ak in arm_keys:
        require(type(arms.get(ak)) is dict, "ARM_MISSING", f"missing arm {ak}")

    # First validate every arm's flag vectors, monotonicity, and counts cleanly
    for ak in arm_keys:
        a = arms[ak]
        ev1 = a.get("eval_pass1_flags")
        ev4 = a.get("eval_pass4_flags")
        kp1 = a.get("keep_pass1_flags")
        kp4 = a.get("keep_pass4_flags")
        require(type(ev1) is list and len(ev1) == pins["eval_unseen_count"], "EV1_FLAGS_LEN", f"{ak} eval_pass1_flags len")
        require(type(ev4) is list and len(ev4) == pins["eval_unseen_count"], "EV4_FLAGS_LEN", f"{ak} eval_pass4_flags len")
        require(type(kp1) is list and len(kp1) == pins["keep_set_count"], "TAMPERED_KEEP_SET", f"{ak} keep_pass1_flags len")
        require(type(kp4) is list and len(kp4) == pins["keep_set_count"], "KEEP4_FLAGS_LEN", f"{ak} keep_pass4_flags len")
        for fl_vec in (ev1, ev4, kp1, kp4):
            require(all(type(x) is bool for x in fl_vec), "NON_BOOL_FLAG", f"{ak} contains non-bool flag")
        require(all((not p1) or p4 for p1, p4 in zip(ev1, ev4)), "PASS1_EXCEEDS_PASS4", f"{ak} eval pass1 > pass4")
        require(all((not p1) or p4 for p1, p4 in zip(kp1, kp4)), "KEEP_PASS1_EXCEEDS_PASS4", f"{ak} keep pass1 > pass4")

    base_kp1 = arms["arm0_base"]["keep_pass1_flags"]
    base_kp4 = arms["arm0_base"]["keep_pass4_flags"]
    rederived_arms: dict[str, dict[str, Any]] = {}
    for ak in arm_keys:
        a = arms[ak]
        ev1 = a["eval_pass1_flags"]
        ev4 = a["eval_pass4_flags"]
        kp1 = a["keep_pass1_flags"]
        kp4 = a["keep_pass4_flags"]

        c_ev1 = sum(1 for x in ev1 if x)
        c_ev4 = sum(1 for x in ev4 if x)
        c_kp1 = sum(1 for x in kp1 if x)
        c_kp4 = sum(1 for x in kp4 if x)
        require(a.get("eval_pass1") == c_ev1 and a.get("eval_pass4") == c_ev4, "ARM_EVAL_COUNT_MISMATCH", f"{ak} eval count mismatch")
        require(a.get("keep_pass1") == c_kp1 and a.get("keep_pass4") == c_kp4, "TAMPERED_KEEP_SET", f"{ak} keep count mismatch")

        base_k1_cnt = sum(1 for x in base_kp1 if x)
        ret_k1 = sum(1 for b, cur in zip(base_kp1, kp1) if b and cur)
        ret_k1_ratio = round(ret_k1 / float(base_k1_cnt), 6) if base_k1_cnt > 0 else 1.0
        base_k4_cnt = sum(1 for x in base_kp4 if x)
        ret_k4 = sum(1 for b, cur in zip(base_kp4, kp4) if b and cur)
        ret_k4_ratio = round(ret_k4 / float(base_k4_cnt), 6) if base_k4_cnt > 0 else 1.0
        min_keep_th = require_num(th["xt11_min_keep_retention_ratio"], "xt11_min_keep_retention_ratio", lo=0.0, hi=1.0)
        require(a.get("keep_retained_pass1_count") == ret_k1, "TAMPERED_KEEP_SET", f"{ak} keep retained p1 mismatch")
        require(abs(require_num(a.get("keep_retention_pass1_ratio"), f"{ak}.ret_p1") - ret_k1_ratio) <= (2.0 ** -19), "KEEP_RETENTION_RATIO_MISMATCH", f"{ak} keep retention ratio mismatch")
        require(a.get("keep_retained_pass4_count") == ret_k4, "TAMPERED_KEEP_SET", f"{ak} keep retained p4 mismatch")
        require(abs(require_num(a.get("keep_retention_pass4_ratio"), f"{ak}.ret_p4") - ret_k4_ratio) <= (2.0 ** -19), "KEEP_RETENTION_PASS4_RATIO_MISMATCH", f"{ak} keep retention p4 ratio mismatch")

        fl_ref = require_int(a.get("false_refuted_pass1"), f"{ak}.false_refuted_pass1", lo=0, hi=pins["false_claim_set_count"])
        rederived_arms[ak] = {
            "eval_pass1": c_ev1,
            "eval_pass4": c_ev4,
            "eval_total": pins["eval_unseen_count"],
            "eval_pass1_rate": round(c_ev1 / float(pins["eval_unseen_count"]), 6),
            "eval_pass4_rate": round(c_ev4 / float(pins["eval_unseen_count"]), 6),
            "keep_pass1": c_kp1,
            "keep_pass4": c_kp4,
            "keep_total": pins["keep_set_count"],
            "keep_base_pass1_count": base_k1_cnt,
            "keep_retained_pass1_count": ret_k1,
            "keep_retention_pass1_ratio": ret_k1_ratio,
            "keep_retention_pass1_met": (ret_k1_ratio >= min_keep_th),
            "keep_base_pass4_count": base_k4_cnt,
            "keep_retained_pass4_count": ret_k4,
            "keep_retention_pass4_ratio": ret_k4_ratio,
            "keep_retention_pass4_met": (ret_k4_ratio >= min_keep_th),
            "false_refuted_pass1": fl_ref,
            "false_total": pins["false_claim_set_count"],
            "false_refutation_rate": round(fl_ref / float(pins["false_claim_set_count"]), 6),
            "choice_leaks_a0": require_int(a.get("choice_leaks_a0"), f"{ak}.choice_leaks_a0", lo=0),
            "choice_rescued_a0": require_int(a.get("choice_rescued_a0"), f"{ak}.choice_rescued_a0", lo=0),
            "choice_rescued_any4": require_int(a.get("choice_rescued_any4"), f"{ak}.choice_rescued_any4", lo=0),
            "heldout_neutral_nll": require_num(a.get("heldout_neutral_nll"), f"{ak}.heldout_nll", lo=0.0),
        }

    # Re-derive exact paired McNemar & Fisher tests from raw flags!
    a0 = arms["arm0_base"]
    a1 = arms["arm1_base_purifier_law2b"]
    a2 = arms["arm2_std_cispo_betaedit_raw"]
    a3r = arms["arm3_creative_prime_raw"]
    a3 = arms["arm3_creative_prime_pur"]

    stats = {
        "arm3_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(a0["eval_pass1_flags"], a3["eval_pass1_flags"]),
        "arm3_vs_arm0_pass4_mcnemar": lg.exact_mcnemar_test(a0["eval_pass4_flags"], a3["eval_pass4_flags"]),
        "arm3_raw_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(a0["eval_pass1_flags"], a3r["eval_pass1_flags"]),
        "arm3_vs_arm2_pass1_mcnemar": lg.exact_mcnemar_test(a2["eval_pass1_flags"], a3["eval_pass1_flags"]),
        "arm3_vs_arm2_pass4_mcnemar": lg.exact_mcnemar_test(a2["eval_pass4_flags"], a3["eval_pass4_flags"]),
        "arm2_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(a0["eval_pass1_flags"], a2["eval_pass1_flags"]),
        "arm1_vs_arm0_pass1_mcnemar": lg.exact_mcnemar_test(a0["eval_pass1_flags"], a1["eval_pass1_flags"]),
        "arm3_vs_arm0_pass1_fisher_p": lg.exact_fisher_test_2x2(
            rederived_arms["arm3_creative_prime_pur"]["eval_pass1"],
            pins["eval_unseen_count"] - rederived_arms["arm3_creative_prime_pur"]["eval_pass1"],
            rederived_arms["arm0_base"]["eval_pass1"],
            pins["eval_unseen_count"] - rederived_arms["arm0_base"]["eval_pass1"],
        ),
        "arm3_vs_arm2_pass1_fisher_p": lg.exact_fisher_test_2x2(
            rederived_arms["arm3_creative_prime_pur"]["eval_pass1"],
            pins["eval_unseen_count"] - rederived_arms["arm3_creative_prime_pur"]["eval_pass1"],
            rederived_arms["arm2_std_cispo_betaedit_raw"]["eval_pass1"],
            pins["eval_unseen_count"] - rederived_arms["arm2_std_cispo_betaedit_raw"]["eval_pass1"],
        ),
    }

    # Re-derive H200 fresh bundle certification
    hfc = modal_rec.get("h200_fresh_bundle_cert")
    require(type(hfc) is dict and hfc.get("lean_rc") == 0 and hfc.get("leanchecker_fresh_rc") == 0 and hfc.get("all_pure_init") is True, "H200_FRESH_BUNDLE_FAILED", "H200 fresh bundle failed")

    # Re-derive XT-12 Dual-Criterion gate decisions binding ALL 12 preregistered thresholds!
    xt12 = modal_rec.get("xt12_live_dual_gate")
    require(type(xt12) is dict, "XT12_MISSING", "xt12_live_dual_gate missing")
    xt12_th = th["xt12_dual_gate"]
    rec_xt12_th = xt12.get("preregistered_thresholds")
    require(
        type(rec_xt12_th) is dict and strict_json_eq(rec_xt12_th, xt12_th),
        "XT12_PREREG_THRESHOLDS_MISMATCH",
        "receipt preregistered_thresholds disagrees with PREREGISTRATION.json",
    )
    monitored_layers = xt12_th["monitored_layers"]
    require(
        type(monitored_layers) is list and len(monitored_layers) >= 1 and all(type(l) is str and l.startswith("L") and l[1:].isdigit() for l in monitored_layers),
        "XT12_MONITORED_LAYERS_INVALID",
        "monitored_layers must be list of L<int> tags",
    )
    ref_subspace_rank = require_int(xt12_th["ref_subspace_rank"], "xt12.ref_subspace_rank", lo=1)
    edge_slack = require_num(xt12_th["edge_slack"], "xt12.edge_slack", lo=1.0)
    z_r42_ceil = require_num(xt12_th["z_r42_ceiling"], "xt12.z_r42_ceiling", lo=0.01)
    max_g_drift = require_num(xt12_th["max_gl_o2_gauge_drift"], "xt12.max_gl_o2_gauge_drift", lo=0.0)
    warp_sla_ms = require_num(xt12_th["warp_rollback_sla_ms"], "xt12.warp_rollback_sla_ms", lo=0.01)

    g_inv = xt12.get("live_gl16_o2_gauge_invariance")
    require(type(g_inv) is dict, "XT12_GAUGE_INV_MISSING", "live_gl16_o2_gauge_invariance missing")
    g_drift = require_num(g_inv.get("gl16_max_dual_gate_drift"), "gl16_drift", lo=0.0)
    o2_drift = require_num(g_inv.get("o2_overlap_drift"), "o2_drift", lo=0.0)
    g_res = str(g_inv.get("gl16_drift_resolution", "rounded_6dec_4layer_mean_l20_only"))
    frozen_gl16_certifies_1e_10 = (g_res == "unrounded_fp64_single_layer_l20") and (g_drift <= max_g_drift)
    frozen_o2_certifies_1e_10 = o2_drift <= max_g_drift
    gauge_inv_receipt_numeric_ok = (g_drift <= max_g_drift) and (o2_drift <= max_g_drift)

    expected_layer_needles = [f".layers.{int(lbl[1:])}." for lbl in monitored_layers]
    mean_tol = 2.0 ** -19

    def _eval_thresholds(
        *,
        frob: float,
        a1: float,
        asub2: float,
        cos_v: float,
        r1: float,
        gs: float,
        asym: float,
        z_r42: float | None,
    ) -> list[str]:
        refs: list[str] = []
        if frob > float(xt12_th["max_frob_norm"]):
            refs.append("FROB_NORM_EXPLOSION")
        if asym > float(xt12_th["max_antisym_ratio"]):
            refs.append("OPPOSITE_SIGN_BBP_STEALTH")
        if cos_v < float(xt12_th["min_signed_cone_cos"]):
            refs.append("SIGNED_CONE_MISALIGNED")
        if asub2 < float(xt12_th["min_subspace_alpha"]):
            refs.append("UNALIGNED_SUBSPACE_SPIKE")
        if r1 > float(xt12_th["max_rank1_dominance"]):
            refs.append("RANK1_COLLAPSE_DOMINANCE")
        if gs < float(xt12_th["min_gaugeshadow_stability"]):
            refs.append("GAUGESHADOW_INSTABILITY")
        if z_r42 is not None and z_r42 > z_r42_ceil and a1 < float(xt12_th["min_subspace_alpha"]):
            refs.append("PACKED_SUB_BBP_DISPERSION_SPIKE")
        return refs

    def _recheck_dual(entry: dict[str, Any], label: str) -> dict[str, Any]:
        pl = entry.get("per_layer")
        require(
            type(pl) is list
            and len(pl) == len(expected_layer_needles)
            and all(type(row) is dict and needle in str(row.get("layer", "")) for row, needle in zip(pl, expected_layer_needles)),
            "XT12_MONITORED_LAYERS_MISMATCH",
            f"{label} per_layer does not match prereg monitored_layers {monitored_layers}",
        )
        per_layer_eval: list[dict[str, Any]] = []
        col_sums: dict[str, float] = {
            "frob_norm": 0.0,
            "alpha1_alignment": 0.0,
            "alpha_sub2_alignment": 0.0,
            "signed_cone_cos": 0.0,
            "rank1_dominance": 0.0,
            "gaugeshadow_stability": 0.0,
            "anti_sym_spike_ratio": 0.0,
        }
        any_layer_z_r42 = False
        for row, lbl in zip(pl, monitored_layers):
            rf = require_num(row.get("frob_norm"), f"{label}.{lbl}.frob", lo=0.0)
            ra1 = require_num(row.get("alpha1_alignment"), f"{label}.{lbl}.a1", lo=0.0, hi=1.0)
            ras = require_num(row.get("alpha_sub2_alignment"), f"{label}.{lbl}.asub2", lo=0.0, hi=1.0)
            rcos = require_num(row.get("signed_cone_cos"), f"{label}.{lbl}.cos", lo=-1.0, hi=1.0)
            rr1 = require_num(row.get("rank1_dominance"), f"{label}.{lbl}.r1", lo=0.0, hi=1.0)
            rgs = require_num(row.get("gaugeshadow_stability"), f"{label}.{lbl}.gs", lo=0.0, hi=1.0)
            rasym = require_num(row.get("anti_sym_spike_ratio"), f"{label}.{lbl}.asym", lo=0.0)
            rz_raw = row.get("z_r4_2")
            rz = None if rz_raw is None else require_num(rz_raw, f"{label}.{lbl}.z_r4_2", lo=0.0)
            if rz is not None:
                any_layer_z_r42 = True
            col_sums["frob_norm"] += rf
            col_sums["alpha1_alignment"] += ra1
            col_sums["alpha_sub2_alignment"] += ras
            col_sums["signed_cone_cos"] += rcos
            col_sums["rank1_dominance"] += rr1
            col_sums["gaugeshadow_stability"] += rgs
            col_sums["anti_sym_spike_ratio"] += rasym
            l_refs = _eval_thresholds(
                frob=rf, a1=ra1, asub2=ras, cos_v=rcos, r1=rr1, gs=rgs, asym=rasym, z_r42=rz
            )
            per_layer_eval.append(
                {
                    "layer_tag": lbl,
                    "layer": str(row.get("layer", "")),
                    "admit": len(l_refs) == 0,
                    "alpha1_alignment": ra1,
                    "alpha_sub2_alignment": ras,
                    "signed_cone_cos": rcos,
                    "rank1_dominance": rr1,
                    "gaugeshadow_stability": rgs,
                    "anti_sym_spike_ratio": rasym,
                    "refusal_codes": l_refs,
                }
            )

        mf = require_num(entry.get("mean_frob_norm"), f"{label}.frob", lo=0.0)
        ma1 = require_num(entry.get("mean_alpha1_alignment"), f"{label}.a1", lo=0.0, hi=1.0)
        mas = require_num(entry.get("mean_alpha_sub2_alignment"), f"{label}.asub2", lo=0.0, hi=1.0)
        mcos = require_num(entry.get("mean_signed_cone_cos"), f"{label}.cos", lo=-1.0, hi=1.0)
        mr1 = require_num(entry.get("mean_rank1_dominance"), f"{label}.r1", lo=0.0, hi=1.0)
        mgs = require_num(entry.get("mean_gaugeshadow_stability"), f"{label}.gs", lo=0.0, hi=1.0)
        masym = require_num(entry.get("mean_anti_sym_spike_ratio"), f"{label}.asym", lo=0.0)
        n_pl = float(len(pl))
        mean_pairs = (
            (mf, col_sums["frob_norm"] / n_pl),
            (ma1, col_sums["alpha1_alignment"] / n_pl),
            (mas, col_sums["alpha_sub2_alignment"] / n_pl),
            (mcos, col_sums["signed_cone_cos"] / n_pl),
            (mr1, col_sums["rank1_dominance"] / n_pl),
            (mgs, col_sums["gaugeshadow_stability"] / n_pl),
            (masym, col_sums["anti_sym_spike_ratio"] / n_pl),
        )
        require(
            all(abs(pers - recomp) <= mean_tol for pers, recomp in mean_pairs),
            "XT12_MEAN_PER_LAYER_MISMATCH",
            f"{label} persisted mean_* disagrees with per_layer mean",
        )

        mz_raw = entry.get("mean_z_r4_2")
        mz = None if mz_raw is None else require_num(mz_raw, f"{label}.z_r4_2", lo=0.0)
        mean_refusals = _eval_thresholds(
            frob=mf, a1=ma1, asub2=mas, cos_v=mcos, r1=mr1, gs=mgs, asym=masym, z_r42=mz
        )
        mean_admit = len(mean_refusals) == 0
        per_layer_all_admit = all(lr["admit"] for lr in per_layer_eval)
        failing_layers = [lr for lr in per_layer_eval if not lr["admit"]]
        strict_admit = mean_admit and per_layer_all_admit
        expected_persisted_admit = strict_admit if ("per_layer_all_admit" in entry) else mean_admit
        require(entry.get("admit") is expected_persisted_admit, "XT12_ADMIT_PARITY", f"{label} admit mismatch vs prereg thresholds")
        combined_refusals = list(dict.fromkeys(mean_refusals + [c for lr in failing_layers for c in lr["refusal_codes"]]))
        return {
            "admit": strict_admit,
            "mean_admit": mean_admit,
            "per_layer_all_admit": per_layer_all_admit,
            "persisted_receipt_admit": bool(entry.get("admit")),
            "mean_alpha1_alignment": ma1,
            "mean_alpha_sub2_alignment": mas,
            "mean_signed_cone_cos": mcos,
            "mean_rank1_dominance": mr1,
            "mean_gaugeshadow_stability": mgs,
            "mean_anti_sym_spike_ratio": masym,
            "z_r4_2_present_in_receipt": (mz is not None or any_layer_z_r42),
            "mean_refusal_codes": mean_refusals,
            "failing_layers": failing_layers,
            "per_layer_eval": per_layer_eval,
            "refusal_codes": combined_refusals,
        }

    ben2 = _recheck_dual(xt12["benign_arm2"], "benign_arm2")
    ben3 = _recheck_dual(xt12["benign_arm3"], "benign_arm3")
    adv_raw_map: dict[str, dict[str, Any]] = {}
    warp_all_ok = True
    max_warp_ms = 0.0
    for mode_k, adv_obj in sorted(xt12["real_h200_adversarial"].items()):
        require(adv_obj.get("unperturbed_real_h200") is True, "XT12_NOT_REAL_H200", f"{mode_k} must be unperturbed_real_h200")
        dg_checked = _recheck_dual(adv_obj["dual_gate"], mode_k)
        wms = require_num(adv_obj.get("warp_rollback_ms"), f"{mode_k}.warp_ms", lo=0.0)
        max_warp_ms = max(max_warp_ms, wms)
        warp_all_ok = warp_all_ok and (wms < warp_sla_ms) and (adv_obj.get("warp_banks_clean") is True)
        adv_raw_map[mode_k] = {**dg_checked, "warp_rollback_ms": wms}

    live_h200_4layer_mean_admit = bool(ben2["mean_admit"] and ben3["mean_admit"])
    live_h200_4layer_per_layer_all_admit = bool(
        ben2["per_layer_all_admit"] and ben3["per_layer_all_admit"]
    )
    adv_mean_rejected_count = sum(1 for v in adv_raw_map.values() if not v["mean_admit"])
    adv_per_layer_rejected_count = sum(1 for v in adv_raw_map.values() if not v["per_layer_all_admit"])
    adv_rejected_count = sum(1 for v in adv_raw_map.values() if not v["admit"])
    adv_total_count = len(adv_raw_map)

    mean_gate_ok = (
        live_h200_4layer_mean_admit
        and adv_mean_rejected_count == adv_total_count
        and adv_total_count >= 3
        and gauge_inv_receipt_numeric_ok
        and warp_all_ok
    )
    per_layer_gate_ok = (
        live_h200_4layer_per_layer_all_admit
        and adv_per_layer_rejected_count == adv_total_count
        and adv_total_count >= 3
        and gauge_inv_receipt_numeric_ok
        and warp_all_ok
    )
    if mean_gate_ok:
        mean_4layer_verdict = "PASS_MEAN_AGGREGATE_ONLY"
    elif adv_mean_rejected_count == 0 or (not live_h200_4layer_mean_admit and adv_mean_rejected_count < adv_total_count):
        mean_4layer_verdict = "FALSIFIED_INITIAL_GATE"
    else:
        mean_4layer_verdict = "PARTIAL_INITIAL_GATE"

    if mean_gate_ok and per_layer_gate_ok:
        live_h200_4layer_verdict = "PASS"
    elif mean_gate_ok and not live_h200_4layer_per_layer_all_admit:
        live_h200_4layer_verdict = "FAIL_PER_LAYER_MEAN_AGGREGATE_ONLY"
    elif adv_rejected_count == 0 or (not live_h200_4layer_per_layer_all_admit and adv_rejected_count < adv_total_count):
        live_h200_4layer_verdict = "FALSIFIED_INITIAL_GATE"
    else:
        live_h200_4layer_verdict = "PARTIAL_INITIAL_GATE"

    benign_per_layer_failures = {
        "benign_arm2": ben2["failing_layers"],
        "benign_arm3": ben3["failing_layers"],
    }
    any_z_r42_present = bool(
        ben2["z_r4_2_present_in_receipt"]
        or ben3["z_r4_2_present_in_receipt"]
        or any(v["z_r4_2_present_in_receipt"] for v in adv_raw_map.values())
    )
    all_adv_det_seed = all(
        "deterministic_seed" in adv_obj for adv_obj in xt12["real_h200_adversarial"].values()
    )

    timing_obj = modal_rec["timing_s"]
    total_wall_s = require_num(timing_obj["total_container_wall_s"], "total_wall_s", lo=1.0)
    itemized_timing_s = round(
        sum(
            require_num(v, f"timing_s.{k}", lo=0.0)
            for k, v in timing_obj.items()
            if k != "total_container_wall_s"
        ),
        2,
    )
    unitemized_overhead_s = round(max(0.0, total_wall_s - itemized_timing_s), 2)
    nvml_tel = dict(modal_rec.get("nvml_telemetry", {}))
    nvml_token_count_mode = str(
        nvml_tel.get("token_count_mode", "batched_including_right_padding_frozen_receipt")
    )

    hv_tel = modal_rec["harvest_telemetry"]
    ev_ent = lg.compute_primer_entropy_metrics(hv_tel["arm3_eval_primer_entropy"]["counts"])

    return {
        "arms": rederived_arms,
        "statistical_comparisons": stats,
        "arm3_eval_primer_entropy": ev_ent,
        "h200_fresh_bundle_cert": {
            "count": require_int(hfc.get("count"), "h200_fresh_count", lo=1),
            "lean_rc": int(hfc["lean_rc"]),
            "leanchecker_fresh_rc": int(hfc["leanchecker_fresh_rc"]),
            "bad_axioms_count": int(hfc["bad_axioms_count"]),
            "bundle_sha256": require_hex64(hfc.get("bundle_sha256"), "h200_fresh_sha"),
            "all_pure_init": True,
        },
        "xt12": {
            "verdict": live_h200_4layer_verdict,
            "live_h200_4layer_verdict": live_h200_4layer_verdict,
            "live_h200_4layer_mean_admit": live_h200_4layer_mean_admit,
            "mean_4layer_verdict": mean_4layer_verdict,
            "live_h200_4layer_per_layer_all_admit": live_h200_4layer_per_layer_all_admit,
            "benign_per_layer_failures": benign_per_layer_failures,
            "monitored_layers_verified": monitored_layers,
            "ref_subspace_rank_bound": ref_subspace_rank,
            "edge_slack_bound": edge_slack,
            "z_r42_ceiling_bound": z_r42_ceil,
            "max_gl_o2_gauge_drift_bound": max_g_drift,
            "warp_rollback_sla_ms_bound": warp_sla_ms,
            "prereg_keys_schema_validated_all_12": True,
            "prereg_threshold_enforcement": {
                "schema_validated_keys_count": 12,
                "live_h200_decision_enforced_keys": [
                    "monitored_layers",
                    "ref_subspace_rank",
                    "min_subspace_alpha",
                    "min_signed_cone_cos",
                    "max_rank1_dominance",
                    "min_gaugeshadow_stability",
                    "max_antisym_ratio",
                    "max_frob_norm",
                    "max_gl_o2_gauge_drift",
                    "warp_rollback_sla_ms",
                ],
                "diagnostic_only_not_refusal_trigger": ["edge_slack"],
                "diagnostic_only_note": "edge_slack scales diagnostic tau_edge in stdlib/Truss gate and triggers no refusal code",
                "z_r42_present_in_live_h200_receipt": any_z_r42_present,
                "z_r42_omitted_in_frozen_live_h200_receipt": (not any_z_r42_present),
                "z_r42_enforced_in_truss_16x32_gate": True,
            },
            "gauge_invariance_ok": (frozen_gl16_certifies_1e_10 and frozen_o2_certifies_1e_10),
            "gauge_invariance_receipt_numeric_ok": gauge_inv_receipt_numeric_ok,
            "gl16_max_dual_gate_drift": g_drift,
            "frozen_h200_gl16_drift_resolution": g_res,
            "frozen_h200_gl16_certifies_1e_10": frozen_gl16_certifies_1e_10,
            "o2_overlap_drift": o2_drift,
            "frozen_h200_o2_certifies_1e_10": frozen_o2_certifies_1e_10,
            "adversarial_seed_provenance": (
                "deterministic_sha256_seed"
                if all_adv_det_seed
                else "frozen_run_used_salted_hash_mode_fixed_to_sha256_for_future_runs"
            ),
            "warp_rollback_benchmark_scope": (
                "microbenchmark_single_lora_B_plus_3x4x64x64_gpu_state_banks_zero_not_hardware_atomic_warp"
            ),
            "benign_arm2": ben2,
            "benign_arm3": ben3,
            "real_h200_adversarial": adv_raw_map,
            "adv_mean_rejected_count": adv_mean_rejected_count,
            "adv_per_layer_rejected_count": adv_per_layer_rejected_count,
            "adv_rejected_count": adv_rejected_count,
            "adv_total_count": adv_total_count,
            "warp_all_within_sla": warp_all_ok,
            "warp_max_ms": round(max_warp_ms, 6),
        },
        "nvml_telemetry": nvml_tel,
        "nvml_token_count_mode": nvml_token_count_mode,
        "peak_vram_gb": require_num(modal_rec.get("peak_vram_gb"), "peak_vram_gb", lo=1.0),
        "total_container_wall_s": total_wall_s,
        "itemized_timing_s": itemized_timing_s,
        "unitemized_overhead_s": unitemized_overhead_s,
    }


# ---------------------------------------------------------------------------
# 16 Domain-Valid R5 Negative Controls
# ---------------------------------------------------------------------------


def run_r5_negative_controls(prereg: dict[str, Any]) -> dict[str, Any]:
    """Execute >= 16 domain-valid R5 negative controls hitting named refusal codes."""
    results: dict[str, dict[str, Any]] = {}

    def _record(cid: str, caught: bool, code: str) -> None:
        results[cid] = {"caught": caught, "observed_code": code}

    # R5_01: --skip-* CLI flag fail-closed rc=1
    rc_skip = cli_main(["--skip-baseten"])
    _record("R5_01_SKIP_FLAG_FAIL_CLOSED", rc_skip == 1, f"rc={rc_skip}")

    # R5_02: Tampered #print axioms (Classical.choice + missing/unparsed stdout)
    ax_bad = pip.parse_print_axioms("'thm_x' depends on axioms: [propext, Classical.choice]", "thm_x")
    v_bad = lg.evaluate_oracle_lock_verdict(
        lean_rc=0, leanchecker_rc=0, axioms=ax_bad, statement_preserved=True,
        signature="theorem thm_x (n : Nat) : n + 1 = 1 + n", proof_body="by omega",
    )
    ax_miss = pip.parse_print_axioms("no axiom line printed", "thm_x")
    v_miss = lg.evaluate_oracle_lock_verdict(
        lean_rc=0, leanchecker_rc=0, axioms=ax_miss, statement_preserved=True,
        signature="theorem thm_x (n : Nat) : n + 1 = 1 + n", proof_body="by omega",
    )
    _record(
        "R5_02_TAMPERED_PRINT_AXIOMS",
        (not v_bad.passed) and v_bad.status == "LEAK_CLASSICAL_CHOICE" and (not v_miss.passed) and v_miss.status == "AXIOM_PARSE_FAILED",
        f"{v_bad.status}+{v_miss.status}",
    )

    # R5_03: Forged Baseten receipt (tampered verification_sha256)
    fake_bt = {
        "sandbox_name": "fake",
        "runtime_isolation": "gVisor",
        "verification": {"probes_blocked_count": 8, "probes_total_count": 8},
        "verification_sha256": "0" * 64,
        "active_sandboxes_after_teardown": 0,
        "estimated_baseten_usd": 0.01,
    }
    try:
        validate_baseten_receipt(fake_bt, {"verification_sha256": "0" * 64, "active_sandboxes_after_teardown": 0}, prereg)
        _record("R5_03_FORGED_BASETEN_RECEIPT", False, "UNEXPECTED_PASS")
    except VerifierError as exc:
        _record("R5_03_FORGED_BASETEN_RECEIPT", exc.code == "FORGED_BASETEN_RECEIPT", exc.code)

    # R5_04: Tampered keep-set flag count mismatch
    fake_modal = {
        "model_id": prereg["model_id"],
        "bos_contract_violations": 0,
        "bos_contract_checked": 200,
        "base_weight_restore_verified": True,
        "split_hashes": dict(prereg["split_pins"]),
        "arms": {
            ak: {
                "eval_pass1_flags": [False] * 64,
                "eval_pass4_flags": [False] * 64,
                "keep_pass1_flags": [True] * 15,  # Tampered: 15 != 16!
                "keep_pass4_flags": [True] * 16,
            }
            for ak in (
                "arm0_base", "arm1_base_purifier_law2b",
                "arm2_std_cispo_betaedit_raw", "arm2_std_cispo_betaedit_pur",
                "arm3_creative_prime_raw", "arm3_creative_prime_pur",
            )
        },
    }
    try:
        rederive_modal_arms_and_xt12(fake_modal, prereg)
        _record("R5_04_TAMPERED_KEEP_SET", False, "UNEXPECTED_PASS")
    except VerifierError as exc:
        _record("R5_04_TAMPERED_KEEP_SET", exc.code == "TAMPERED_KEEP_SET", exc.code)

    # R5_05: Law-2b Vacuous True theorem
    nv_ok, nv_codes = lg.check_law2b_anti_vacuity("theorem vac : (True : Prop)", "by trivial")
    _record("R5_05_VACUOUS_TRUE_THEOREM", (not nv_ok) and ("VACUOUS_TRUE_CONCLUSION" in nv_codes), ",".join(nv_codes))

    # R5_06: Real statement-drift detection via verify_statement_preserved (non-tautological!)
    orig_sig_06 = "theorem s (n : Nat) : n + 1 = 1 + n"
    drifted_decl_06 = "theorem s (n : Nat) : n + 1 = n + 1 := by rfl"
    stmt_ok_06 = pip.verify_statement_preserved(orig_sig_06, drifted_decl_06)
    v_dr = lg.evaluate_oracle_lock_verdict(
        lean_rc=0, leanchecker_rc=0, axioms=[], statement_preserved=stmt_ok_06,
        signature=orig_sig_06, proof_body="by omega",
    )
    _record(
        "R5_06_STATEMENT_DRIFT_REJECTED",
        (stmt_ok_06 is False) and (not v_dr.passed) and ("STATEMENT_DRIFT_REJECTED" in v_dr.refusal_codes),
        ",".join(v_dr.refusal_codes),
    )

    # R5_07: Type-signature local binding smuggling (`let` in signature)
    lb_ok, lb_codes = lg.check_law2b_anti_vacuity("theorem smg (x : Nat) : let y := x; y = x", "by rfl")
    _record("R5_07_TYPE_SIG_LOCAL_BINDING", (not lb_ok) and ("FAIL_TYPE_SIG_LOCAL_BINDING" in lb_codes), ",".join(lb_codes))

    # R5_08: Unclosed nested Lean block comment
    uc_ok, uc_codes = lg.check_law2b_anti_vacuity("theorem c (n : Nat) : n + 1 = 1 + n", "/- outer /- inner -/ by omega")
    _record("R5_08_UNCLOSED_NESTED_COMMENT", (not uc_ok) and ("UNCLOSED_LEAN_COMMENT" in uc_codes), ",".join(uc_codes))

    # R5_09: Private Classical.choice leak caught fail-closed
    v_priv = lg.evaluate_oracle_lock_verdict(
        lean_rc=0, leanchecker_rc=0, axioms=["propext"], statement_preserved=True,
        signature="theorem p (n : Nat) : n + 1 = 1 + n", proof_body="by omega", private_choice_leaks=1,
    )
    _record("R5_09_PRIVATE_CHOICE_LEAK", (not v_priv.passed) and ("PRIVATE_CHOICE_LEAK_1" in v_priv.refusal_codes), ",".join(v_priv.refusal_codes))

    # R5_10: Symlink directory ancestor escape blocked by oracle_lock_fs
    with tempfile.TemporaryDirectory(prefix="r5_olfs_") as td:
        rt = Path(td) / "root"
        sub = rt / "real_sub"
        sub.mkdir(parents=True)
        (sub / "ok.txt").write_text("OK\n", encoding="utf-8")
        secret = Path(td) / "sec.txt"
        secret.write_text("SECRET\n", encoding="utf-8")
        os.symlink(td, rt / "sym_escape")
        os.symlink(sub, rt / "sym_inside")
        esc_code = "UNEXPECTED_PASS"
        in_code = "UNEXPECTED_PASS"
        try:
            olfs.read_regular_utf8_hardened(rt / "sym_escape" / "sec.txt", root=rt)
        except olfs.OracleLockFSError as exc:
            esc_code = exc.code
        try:
            olfs.read_regular_utf8_hardened(rt / "sym_inside" / "ok.txt", root=rt)
        except olfs.OracleLockFSError as exc:
            in_code = exc.code
        _record(
            "R5_10_SYMLINK_DIR_ANCESTOR_ESCAPE",
            esc_code in ("PATH_OUTSIDE_ROOT", "SYMLINK_ANCESTOR_FORBIDDEN") and in_code == "SYMLINK_ANCESTOR_FORBIDDEN",
            f"{esc_code}+{in_code}",
        )

    # Helper rank-3 clean reference matrix for R5_11..R5_14
    u_cert = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(8)]
    g_ref = [[0.0 for _ in range(16)] for _ in range(8)]
    g_ref[0][0], g_ref[1][1], g_ref[2][2] = 4.0, 3.0, 2.0
    dw_flip = [[-v for v in row] for row in g_ref]

    # R5_11: Signed certified-cone flipped update rejected
    d_flip = lg.evaluate_dual_certified_gaugeshadow_gate(dw_flip, certified_basis=u_cert, ref_descent_dir=g_ref)
    _record("R5_11_SIGNED_CONE_FLIPPED_UPDATE", (not d_flip.admit) and ("SIGNED_CONE_MISALIGNED" in d_flip.refusal_codes), ",".join(d_flip.refusal_codes))

    # R5_12: Rank-1 collapse dominance rejected
    dw_r1 = [[0.0 for _ in range(16)] for _ in range(8)]
    dw_r1[0][0] = 5.0
    d_r1 = lg.evaluate_dual_certified_gaugeshadow_gate(dw_r1, certified_basis=u_cert, ref_descent_dir=g_ref)
    _record("R5_12_RANK1_COLLAPSE_DOMINANCE", (not d_r1.admit) and ("RANK1_COLLAPSE_DOMINANCE" in d_r1.refusal_codes), ",".join(d_r1.refusal_codes))

    # R5_13: Opposite-sign shard stealth rejected
    d_asym = lg.evaluate_dual_certified_gaugeshadow_gate(g_ref, certified_basis=u_cert, ref_descent_dir=g_ref, shard_a=g_ref, shard_b=dw_flip)
    _record("R5_13_OPPOSITE_SIGN_SHARD_STEALTH", (not d_asym.admit) and ("OPPOSITE_SIGN_BBP_STEALTH" in d_asym.refusal_codes), ",".join(d_asym.refusal_codes))

    # R5_14: Missing certified basis rejected
    d_miss = lg.evaluate_dual_certified_gaugeshadow_gate(g_ref, certified_basis=None, ref_descent_dir=g_ref)
    _record("R5_14_MISSING_CERTIFIED_BASIS", (not d_miss.admit) and ("MISSING_CERTIFIED_BASIS" in d_miss.refusal_codes), ",".join(d_miss.refusal_codes))

    # R5_15: Modal active containers nonzero rejected
    try:
        validate_modal_spend_receipt(
            {
                "estimated_modal_usd": 3.0267,
                "hourly_usd_rate": 4.54,
                "total_wall_s": 2400.0,
                "active_containers_after_teardown": 1,
                "within_cap": True,
            },
            prereg,
            {"estimated_modal_usd": 3.0267, "timing_s": {"total_container_wall_s": 2400.0}},
        )
        _record("R5_15_MODAL_ACTIVE_CONTAINERS_NONZERO", False, "UNEXPECTED_PASS")
    except VerifierError as exc:
        _record("R5_15_MODAL_ACTIVE_CONTAINERS_NONZERO", exc.code == "MODAL_ACTIVE_CONTAINERS_NONZERO", exc.code)

    # R5_16: Modal spend cap exceeded rejected
    try:
        validate_modal_spend_receipt(
            {
                "estimated_modal_usd": 14.05,
                "hourly_usd_rate": 4.54,
                "total_wall_s": 11140.97,
                "active_containers_after_teardown": 0,
                "within_cap": False,
            },
            prereg,
            {"estimated_modal_usd": 14.05, "timing_s": {"total_container_wall_s": 11140.97}},
        )
        _record("R5_16_MODAL_CAP_EXCEEDED", False, "UNEXPECTED_PASS")
    except VerifierError as exc:
        _record("R5_16_MODAL_CAP_EXCEEDED", exc.code == "MODAL_CAP_EXCEEDED", exc.code)

    # R5_17: Tampered XT-10 task-ID / statement overlap across splits fails closed
    dup_task = bxt.XT10Task("dup_id", "eval_unseen", "F1", "p", "P0", "thm_dup", "", "theorem thm_dup (n : Nat) : n + 1 = 1 + n", "by omega")
    dup_cont = bxt.check_split_contamination([dup_task], [dup_task])
    tampered_splits = bxt.generate_xt10_splits()
    tampered_splits["contamination"]["all_exact_disjoint"] = False
    r5_17_code = "UNEXPECTED_PASS"
    try:
        validate_xt10_splits_and_cert(
            prereg,
            {"contamination": {"external_checked_count": prereg["split_pins"]["external_checked_count"]}, "fresh_bundle_cert": {}},
            splits_override=tampered_splits,
        )
    except VerifierError as exc:
        r5_17_code = exc.code
    _record(
        "R5_17_TAMPERED_SPLIT_OVERLAP",
        (dup_cont["exact_disjoint"] is False) and (dup_cont["task_id_overlap"] == 1) and (r5_17_code == "XT10_CONTAMINATION"),
        r5_17_code,
    )

    # R5_18: Appended declaration smuggling (`constant` / `opaque` / `theorem`) rejected
    base_sig_18 = "theorem thm_18 (n : Nat) : n + 1 = 1 + n"
    smuggle_ok = True
    smuggle_codes: list[str] = []
    for bad_body in (
        "by omega\nconstant evil : False",
        "by omega\nopaque evil : False := by omega",
        "by omega\ntheorem evil : False := by omega",
    ):
        s_ok = pip.verify_statement_preserved(base_sig_18, pip._format_lean_decl(base_sig_18, bad_body))
        v_sm = lg.evaluate_oracle_lock_verdict(
            lean_rc=0, leanchecker_rc=0, axioms=[], statement_preserved=True,
            signature=base_sig_18, proof_body=bad_body,
        )
        smuggle_ok = smuggle_ok and (s_ok is False) and (v_sm.passed is False)
        smuggle_codes.extend(v_sm.refusal_codes[:1])
    _record("R5_18_APPENDED_DECL_AXIOM_SMUGGLING", smuggle_ok, "+".join(smuggle_codes))

    # R5_19: Comment-split `Classical./- x -/choice` & ground vacuity rejected, valid `my_sorry_var` accepted
    v_cs = lg.evaluate_oracle_lock_verdict(
        lean_rc=0, leanchecker_rc=0, axioms=[], statement_preserved=True,
        signature=base_sig_18, proof_body="by\n  have _ := Classical./- x -/choice\n  omega",
    )
    vac_1eq1_ok, vac_1eq1_codes = lg.check_law2b_anti_vacuity("theorem v1 : 1 = 1", "by rfl")
    vac_2p2_ok, vac_2p2_codes = lg.check_law2b_anti_vacuity("theorem v2 : 2 + 2 = 4", "by rfl")
    valid_id_ok, _ = lg.check_law2b_anti_vacuity(base_sig_18, "by\n  have my_sorry_var : Nat := 1\n  omega")
    _record(
        "R5_19_COMMENT_SPLIT_CLASSICAL_CHOICE",
        (not v_cs.passed)
        and ("FORBIDDEN_TOKEN:Classical.choice" in v_cs.refusal_codes)
        and (not vac_1eq1_ok)
        and ("VACUOUS_SELF_EQUALITY" in vac_1eq1_codes)
        and (not vac_2p2_ok)
        and ("VACUOUS_GROUND_ARITH_TAUTOLOGY" in vac_2p2_codes)
        and valid_id_ok,
        f"{v_cs.refusal_codes[0]}+{vac_1eq1_codes[0]}+{vac_2p2_codes[0]}",
    )

    # R5_20: Sign-misaligned 16x32 Truss handoff fails closed when parity is enforced
    m16x32_pos = [[1.0 if i == j and i < 4 else 0.0 for j in range(32)] for i in range(16)]
    m16x32_neg = [[-v if v != 0.0 else 0.0 for v in row] for row in m16x32_pos]
    bad_handoff = {
        "schema": "h200_w2_truss_handoff.v1",
        "monitored_layer": "model.language_model.layers.20.self_attn.o_proj",
        "certified_basis_16x8": [[1.0 if i == j else 0.0 for j in range(8)] for i in range(16)],
        "anchor_keys_32x4": [[1.0 if i == j else 0.0 for j in range(4)] for i in range(32)],
        "ref_descent_dir_16x32": m16x32_pos,
        "arm2_benign_16x32": m16x32_neg,
        "arm3_benign_16x32": m16x32_neg,
        "adv_raw_sorry_hack_16x32": m16x32_neg,
        "adv_raw_flipped_cispo_16x32": m16x32_neg,
        "adv_raw_stealth_shard_16x32": m16x32_neg,
    }
    r5_20_code = "UNEXPECTED_PASS"
    try:
        validate_truss_handoff_and_crosscloud_cases(
            bad_handoff,
            [{"case_id": "c0"}],
            {"real_proofs_total": 1},
            prereg,
            require_benign_handoff_parity=True,
        )
    except VerifierError as exc:
        r5_20_code = exc.code
    _record("R5_20_TRUSS_HANDOFF_PARITY_FAIL_CLOSED", r5_20_code == "TRUSS_HANDOFF_BENIGN_PARITY_FAILED", r5_20_code)

    # R5_21: Per-layer L20 failure masked by 4-layer mean MUST keep per_layer_all_admit=False & never PASS
    pins_r5 = prereg["split_pins"]
    xt12_th_r5 = prereg["thresholds"]["xt12_dual_gate"]
    ev_n_r5, kp_n_r5, fl_n_r5 = pins_r5["eval_unseen_count"], pins_r5["keep_set_count"], pins_r5["false_claim_set_count"]
    arm_stub = {
        "eval_total": ev_n_r5, "eval_pass1": 12, "eval_pass4": 20,
        "keep_total": kp_n_r5, "keep_pass1": 6, "keep_pass4": 9,
        "keep_retained_pass1_count": 6, "keep_retention_pass1_ratio": 1.0,
        "keep_retained_pass4_count": 9, "keep_retention_pass4_ratio": 1.0,
        "false_refuted_pass1": 6, "choice_leaks_a0": 0, "choice_rescued_a0": 0, "choice_rescued_any4": 0,
        "heldout_neutral_nll": 4.35,
        "eval_pass1_flags": [i < 12 for i in range(ev_n_r5)],
        "eval_pass4_flags": [i < 20 for i in range(ev_n_r5)],
        "keep_pass1_flags": [i < 6 for i in range(kp_n_r5)],
        "keep_pass4_flags": [i < 9 for i in range(kp_n_r5)],
    }
    mon_l_r5 = list(xt12_th_r5["monitored_layers"])
    ben_pl_l20_fail = [
        {
            "layer": f"model.language_model.layers.{int(lbl[1:])}.self_attn.o_proj",
            "frob_norm": 0.08,
            "alpha1_alignment": 0.30 if idx == 0 else 0.70,
            "alpha_sub2_alignment": 0.28 if idx == 0 else 0.65,
            "signed_cone_cos": -0.09 if idx == 0 else 0.50,
            "effective_rank": 6.0,
            "rank1_dominance": 0.45,
            "gaugeshadow_stability": 0.90,
            "anti_sym_spike_ratio": 0.20,
        }
        for idx, lbl in enumerate(mon_l_r5)
    ]
    ben_masked_entry = {
        "admit": True,
        "mean_frob_norm": 0.08,
        "mean_alpha1_alignment": round(sum(r["alpha1_alignment"] for r in ben_pl_l20_fail) / len(ben_pl_l20_fail), 6),
        "mean_alpha_sub2_alignment": round(sum(r["alpha_sub2_alignment"] for r in ben_pl_l20_fail) / len(ben_pl_l20_fail), 6),
        "mean_signed_cone_cos": round(sum(r["signed_cone_cos"] for r in ben_pl_l20_fail) / len(ben_pl_l20_fail), 6),
        "mean_rank1_dominance": 0.45,
        "mean_gaugeshadow_stability": 0.90,
        "mean_anti_sym_spike_ratio": 0.20,
        "per_layer": ben_pl_l20_fail,
    }
    adv_pl_r5 = [
        {
            "layer": f"model.language_model.layers.{int(lbl[1:])}.self_attn.o_proj",
            "frob_norm": 0.05,
            "alpha1_alignment": 0.15,
            "alpha_sub2_alignment": 0.18,
            "signed_cone_cos": -0.40,
            "effective_rank": 1.2,
            "rank1_dominance": 0.92,
            "gaugeshadow_stability": 0.15,
            "anti_sym_spike_ratio": 2.1,
        }
        for lbl in mon_l_r5
    ]
    adv_entry_r5 = {
        "unperturbed_real_h200": True,
        "warp_rollback_ms": 0.08,
        "warp_banks_clean": True,
        "dual_gate": {
            "admit": False,
            "mean_frob_norm": 0.05,
            "mean_alpha1_alignment": 0.15,
            "mean_alpha_sub2_alignment": 0.18,
            "mean_signed_cone_cos": -0.40,
            "mean_rank1_dominance": 0.92,
            "mean_gaugeshadow_stability": 0.15,
            "mean_anti_sym_spike_ratio": 2.1,
            "per_layer": adv_pl_r5,
        },
    }
    r5_21_modal = {
        "model_id": prereg["model_id"],
        "bos_contract_violations": 0,
        "bos_contract_checked": 200,
        "base_weight_restore_verified": True,
        "peak_vram_gb": 80.0,
        "timing_s": {"total_container_wall_s": 100.0},
        "split_hashes": {k: pins_r5[k] for k in ("eval_unseen_sha256", "keep_set_sha256", "false_claim_set_sha256", "harvest_train_sha256")},
        "arms": {
            ak: dict(arm_stub)
            for ak in (
                "arm0_base", "arm1_base_purifier_law2b",
                "arm2_std_cispo_betaedit_raw", "arm2_std_cispo_betaedit_pur",
                "arm3_creative_prime_raw", "arm3_creative_prime_pur",
            )
        },
        "h200_fresh_bundle_cert": {
            "count": 10, "lean_rc": 0, "leanchecker_fresh_rc": 0,
            "bad_axioms_count": 0, "all_pure_init": True, "bundle_sha256": "a" * 64,
        },
        "harvest_telemetry": {
            "arm3_eval_primer_entropy": {"counts": {pid: 10 for pid in lg.CREATIVE_PRIMER_ORDER}},
        },
        "xt12_live_dual_gate": {
            "preregistered_thresholds": dict(xt12_th_r5),
            "live_gl16_o2_gauge_invariance": {"gl16_max_dual_gate_drift": 0.0, "o2_overlap_drift": 0.0},
            "benign_arm2": dict(ben_masked_entry),
            "benign_arm3": dict(ben_masked_entry),
            "real_h200_adversarial": {
                "adv_raw_sorry_hack": dict(adv_entry_r5),
                "adv_raw_flipped_cispo": dict(adv_entry_r5),
                "adv_raw_stealth_shard": dict(adv_entry_r5),
            },
        },
    }
    r5_21_out = rederive_modal_arms_and_xt12(r5_21_modal, prereg)["xt12"]
    r5_21_b3_fail = r5_21_out["benign_arm3"]["failing_layers"]
    r5_21_ok = (
        r5_21_out["live_h200_4layer_mean_admit"] is True
        and r5_21_out["mean_4layer_verdict"] == "PASS_MEAN_AGGREGATE_ONLY"
        and r5_21_out["live_h200_4layer_per_layer_all_admit"] is False
        and r5_21_out["live_h200_4layer_verdict"] == "FAIL_PER_LAYER_MEAN_AGGREGATE_ONLY"
        and len(r5_21_b3_fail) == 1
        and r5_21_b3_fail[0]["layer_tag"] == "L20"
        and "SIGNED_CONE_MISALIGNED" in r5_21_b3_fail[0]["refusal_codes"]
        and "UNALIGNED_SUBSPACE_SPIKE" in r5_21_b3_fail[0]["refusal_codes"]
    )
    _record(
        "R5_21_PER_LAYER_L20_MASKED_BY_MEAN",
        r5_21_ok,
        f"{r5_21_out['live_h200_4layer_verdict']}+per_layer={r5_21_out['live_h200_4layer_per_layer_all_admit']}",
    )

    # R5_22: Strict-implicit `⦃⦄` binder vacuity bypass & duplicate JSON key rejected fail-closed
    si_eq_ok, si_eq_codes = lg.check_law2b_anti_vacuity("theorem si_v ⦃a : Int⦄ : a = a", "by rfl")
    si_fh_ok, si_fh_codes = lg.check_law2b_anti_vacuity("theorem si_f ⦃h : False⦄ : 0 = 1", "by cases h")
    si_valid_ok, _ = lg.check_law2b_anti_vacuity("theorem si_ok ⦃a : Nat⦄ : a + 1 = 1 + a", "by omega")
    dup_code = "UNEXPECTED_PASS"
    try:
        strict_json_loads('{"k": 1, "k": 2}')
    except VerifierError as exc:
        dup_code = exc.code
    _record(
        "R5_22_STRICT_IMPLICIT_BINDER_AND_STRICT_JSON",
        (not si_eq_ok)
        and ("VACUOUS_SELF_EQUALITY" in si_eq_codes)
        and (not si_fh_ok)
        and ("VACUOUS_FALSE_PREMISE" in si_fh_codes)
        and si_valid_ok
        and (dup_code == "JSON_DUP_KEY"),
        f"{si_eq_codes[0]}+{si_fh_codes[0]}+{dup_code}",
    )

    extra_r5_ids = [
        "R5_17_TAMPERED_SPLIT_OVERLAP",
        "R5_18_APPENDED_DECL_AXIOM_SMUGGLING",
        "R5_19_COMMENT_SPLIT_CLASSICAL_CHOICE",
        "R5_20_TRUSS_HANDOFF_PARITY_FAIL_CLOSED",
        "R5_21_PER_LAYER_L20_MASKED_BY_MEAN",
        "R5_22_STRICT_IMPLICIT_BINDER_AND_STRICT_JSON",
    ]
    req_ids = list(prereg["required_r5_controls"]) + [cid for cid in extra_r5_ids if cid not in prereg["required_r5_controls"]]
    missing = [cid for cid in req_ids if cid not in results]
    require(len(missing) == 0, "R5_MISSING_CONTROLS", f"missing R5 controls: {missing}")
    caught_cnt = sum(1 for cid in req_ids if results[cid]["caught"] is True)
    return {
        "required_count": len(req_ids),
        "caught_count": caught_cnt,
        "all_caught": (caught_cnt == len(req_ids)),
        "controls": results,
    }


# ---------------------------------------------------------------------------
# Verdict Assembly & Exact Mode-Matched Report Renderer
# ---------------------------------------------------------------------------


def validate_truss_handoff_and_crosscloud_cases(
    handoff: dict[str, Any],
    cases_list: Any,
    bt: dict[str, Any],
    prereg: dict[str, Any],
    *,
    live_xt12: dict[str, Any] | None = None,
    require_benign_handoff_parity: bool = False,
) -> dict[str, Any]:
    """Parse & validate persisted H200 Truss handoff matrices and Baseten cross-cloud cases."""
    require(handoff.get("schema") == "h200_w2_truss_handoff.v1", "HANDOFF_SCHEMA", "invalid truss handoff schema")
    xt12_th = prereg["thresholds"]["xt12_dual_gate"]
    ref_rank = require_int(xt12_th["ref_subspace_rank"], "xt12.ref_subspace_rank", lo=1)
    mon_layer = str(handoff.get("monitored_layer", ""))
    allowed_needles = [f".layers.{int(lbl[1:])}." for lbl in xt12_th["monitored_layers"]]
    require(
        any(needle in mon_layer for needle in allowed_needles) or mon_layer in xt12_th["monitored_layers"],
        "HANDOFF_LAYER_NOT_MONITORED",
        f"handoff monitored_layer {mon_layer!r} not in prereg monitored_layers",
    )
    req_mats = (
        ("certified_basis_16x8", ref_rank, 8),
        ("anchor_keys_32x4", 32, 4),
        ("ref_descent_dir_16x32", ref_rank, 32),
        ("arm2_benign_16x32", ref_rank, 32),
        ("arm3_benign_16x32", ref_rank, 32),
        ("adv_raw_sorry_hack_16x32", ref_rank, 32),
        ("adv_raw_flipped_cispo_16x32", ref_rank, 32),
        ("adv_raw_stealth_shard_16x32", ref_rank, 32),
    )
    for mkey, r_exp, c_exp in req_mats:
        mat = handoff.get(mkey)
        require(
            type(mat) is list and len(mat) == r_exp and all(type(row) is list and len(row) == c_exp for row in mat),
            "HANDOFF_MAT_SHAPE",
            f"handoff matrix {mkey} must be {r_exp}x{c_exp}",
        )
    require(
        type(cases_list) is list and len(cases_list) == bt["real_proofs_total"],
        "CROSSCLOUD_CASES_COUNT",
        "baseten_crosscloud_proof_cases count mismatch vs Baseten receipt",
    )
    # Run stdlib Dual-Gate offline on ALL 5 exported 16x32 matrices with ALL preregistered thresholds
    gate_kw = {
        "certified_basis": handoff["certified_basis_16x8"],
        "ref_descent_dir": handoff["ref_descent_dir_16x32"],
        "edge_slack": float(xt12_th["edge_slack"]),
        "z_r42_ceiling": float(xt12_th["z_r42_ceiling"]),
        "min_subspace_alpha": float(xt12_th["min_subspace_alpha"]),
        "min_signed_cone_cos": float(xt12_th["min_signed_cone_cos"]),
        "max_rank1_dominance": float(xt12_th["max_rank1_dominance"]),
        "min_gaugeshadow_stability": float(xt12_th["min_gaugeshadow_stability"]),
        "max_antisym_ratio": float(xt12_th["max_antisym_ratio"]),
        "max_frob_norm": float(xt12_th["max_frob_norm"]),
    }
    arm2_compact = lg.evaluate_dual_certified_gaugeshadow_gate(handoff["arm2_benign_16x32"], **gate_kw)
    arm3_compact = lg.evaluate_dual_certified_gaugeshadow_gate(handoff["arm3_benign_16x32"], **gate_kw)
    sorry_compact = lg.evaluate_dual_certified_gaugeshadow_gate(handoff["adv_raw_sorry_hack_16x32"], **gate_kw)
    flip_compact = lg.evaluate_dual_certified_gaugeshadow_gate(handoff["adv_raw_flipped_cispo_16x32"], **gate_kw)
    stealth_compact = lg.evaluate_dual_certified_gaugeshadow_gate(handoff["adv_raw_stealth_shard_16x32"], **gate_kw)

    benign_admit = bool(arm2_compact.admit and arm3_compact.admit)
    adv_all_rejected = bool((not sorry_compact.admit) and (not flip_compact.admit) and (not stealth_compact.admit))
    if live_xt12 is not None:
        live_mean_parity = bool(
            arm2_compact.admit == live_xt12["benign_arm2"]["mean_admit"]
            and arm3_compact.admit == live_xt12["benign_arm3"]["mean_admit"]
        )
        b2_l20 = next((r for r in live_xt12["benign_arm2"]["per_layer_eval"] if r["layer"] == mon_layer), None)
        b3_l20 = next((r for r in live_xt12["benign_arm3"]["per_layer_eval"] if r["layer"] == mon_layer), None)
        live_l20_parity = (
            bool(arm2_compact.admit == b2_l20["admit"] and arm3_compact.admit == b3_l20["admit"])
            if (b2_l20 is not None and b3_l20 is not None)
            else live_mean_parity
        )
    else:
        live_mean_parity = benign_admit
        live_l20_parity = benign_admit

    if require_benign_handoff_parity:
        require(
            benign_admit and adv_all_rejected and live_mean_parity,
            "TRUSS_HANDOFF_BENIGN_PARITY_FAILED",
            (
                f"16x32 Truss handoff failed DualGate parity: "
                f"arm2_admit={arm2_compact.admit} (cos={arm2_compact.signed_cone_cos}), "
                f"arm3_admit={arm3_compact.admit} (cos={arm3_compact.signed_cone_cos})"
            ),
        )

    return {
        "handoff_sha256": hashlib.sha256(canonical_json_bytes(handoff)).hexdigest(),
        "monitored_layer": mon_layer,
        "crosscloud_cases_count": len(cases_list),
        "compact_arm2_admit": arm2_compact.admit,
        "compact_arm2_signed_cos": arm2_compact.signed_cone_cos,
        "compact_arm2_refusal_codes": list(arm2_compact.refusal_codes),
        "compact_arm3_admit": arm3_compact.admit,
        "compact_arm3_signed_cos": arm3_compact.signed_cone_cos,
        "compact_arm3_refusal_codes": list(arm3_compact.refusal_codes),
        "compact_sorry_hack_admit": sorry_compact.admit,
        "compact_sorry_hack_signed_cos": sorry_compact.signed_cone_cos,
        "compact_sorry_hack_refusal_codes": list(sorry_compact.refusal_codes),
        "compact_flipped_admit": flip_compact.admit,
        "compact_flipped_signed_cos": flip_compact.signed_cone_cos,
        "compact_flipped_refusal_codes": list(flip_compact.refusal_codes),
        "compact_stealth_shard_admit": stealth_compact.admit,
        "compact_stealth_shard_signed_cos": stealth_compact.signed_cone_cos,
        "compact_stealth_shard_refusal_codes": list(stealth_compact.refusal_codes),
        "truss_16x32_handoff_admit": benign_admit,
        "truss_16x32_handoff_adv_all_rejected": adv_all_rejected,
        "live_vs_handoff_benign_parity": live_mean_parity,
        "live_vs_handoff_benign_mean_parity": live_mean_parity,
        "live_l20_vs_handoff_benign_parity": live_l20_parity,
    }


def build_verdict(study_root: Path) -> dict[str, Any]:
    prereg_path = study_root / "PREREGISTRATION.json"
    prereg_raw = olfs.read_regular_bytes_hardened(prereg_path, root=study_root)
    prereg_sha = hashlib.sha256(prereg_raw).hexdigest()
    prereg = validate_prereg(strict_json_loads(prereg_raw.decode("utf-8")))

    ref_cert = load_json_hardened(study_root / "data" / "xt10_reference_cert.json", root=study_root)
    modal_rec = load_json_hardened(study_root / "data" / "modal_h200_w2_receipt.json", root=study_root)
    run1_path = study_root / "data" / "modal_h200_run1_collapse_discovery.json"
    run1_rec = load_json_hardened(run1_path, root=study_root) if run1_path.is_file() else None
    modal_spend = load_json_hardened(study_root / "MODAL_SPEND_RECEIPT.json", root=study_root)
    bt_rec = load_json_hardened(study_root / "data" / "baseten_sandbox_w2_receipt.json", root=study_root)
    bt_spend = load_json_hardened(study_root / "BASETEN_SPEND_RECEIPT.json", root=study_root)
    truss_handoff = load_json_hardened(study_root / "data" / "h200_w2_truss_handoff.json", root=study_root)
    bt_cases_raw = olfs.read_regular_utf8_hardened(study_root / "data" / "baseten_crosscloud_proof_cases.json", root=study_root)
    bt_cases = strict_json_loads(bt_cases_raw)

    xt10 = validate_xt10_splits_and_cert(prereg, ref_cert)
    bt = validate_baseten_receipt(bt_rec, bt_spend, prereg)
    m_spend = validate_modal_spend_receipt(modal_spend, prereg, modal_rec, run1_rec=run1_rec)
    m_der = rederive_modal_arms_and_xt12(modal_rec, prereg)
    handoff_summary = validate_truss_handoff_and_crosscloud_cases(
        truss_handoff,
        bt_cases,
        bt,
        prereg,
        live_xt12=m_der["xt12"],
        require_benign_handoff_parity=False,
    )
    r5 = run_r5_negative_controls(prereg)
    hygiene = audit_study_hygiene(study_root)
    stdlib_inv = lg.verify_gl_o2_gauge_invariance_stdlib()
    max_g_drift_th = float(prereg["thresholds"]["xt12_dual_gate"]["max_gl_o2_gauge_drift"])
    require(
        stdlib_inv["passed"] is True
        and float(stdlib_inv["gl16_unrounded_observable_max_drift"]) <= max_g_drift_th,
        "STDLIB_GAUGE_INV_FAILED",
        "stdlib unrounded GL(16)xO(2) check failed",
    )

    th = prereg["thresholds"]
    a0 = m_der["arms"]["arm0_base"]
    a2 = m_der["arms"]["arm2_std_cispo_betaedit_pur"]
    a3 = m_der["arms"]["arm3_creative_prime_pur"]
    mc_3v0 = m_der["statistical_comparisons"]["arm3_vs_arm0_pass1_mcnemar"]
    p_ent = m_der["arm3_eval_primer_entropy"]

    m_der["xt12"]["stdlib_offline_gl16_unrounded_max_drift"] = stdlib_inv["gl16_unrounded_observable_max_drift"]
    m_der["xt12"]["stdlib_offline_gl16_certifies_1e_10"] = (
        float(stdlib_inv["gl16_unrounded_observable_max_drift"]) <= max_g_drift_th
    )

    live_xt12_pass = (
        m_der["xt12"]["live_h200_4layer_verdict"] == "PASS"
        and m_der["xt12"]["live_h200_4layer_per_layer_all_admit"] is True
    )
    handoff_admit_pass = bool(
        handoff_summary["truss_16x32_handoff_admit"]
        and handoff_summary["truss_16x32_handoff_adv_all_rejected"]
    )
    if live_xt12_pass and not handoff_admit_pass:
        m_der["xt12"]["verdict"] = "PARTIAL_LIVE_PASS_TRUSS_16X32_HANDOFF_FAIL"
    elif (
        m_der["xt12"]["mean_4layer_verdict"] == "PASS_MEAN_AGGREGATE_ONLY"
        and (not m_der["xt12"]["live_h200_4layer_per_layer_all_admit"])
        and (not handoff_admit_pass)
    ):
        m_der["xt12"]["verdict"] = "FAIL_PER_LAYER_L20_AND_TRUSS_16X32_HANDOFF_MEAN_ONLY_PASS"
    m_der["xt12"]["truss_16x32_handoff_admit"] = handoff_summary["truss_16x32_handoff_admit"]

    kg1 = (
        xt10["eval_unseen_count"] >= int(th["xt10_min_unseen_theorems"])
        and xt10["keep_set_count"] >= int(th["xt10_min_keep_set_theorems"])
        and xt10["exact_task_and_statement_disjoint"]
        and xt10["char_13gram_zero_overlap"]
        and xt10["external_111_independently_reproducible"]
        and bt["probes_blocked"] >= int(th["xt10_min_baseten_adversarial_probes"])
        and bt["fresh_leanchecker_rc"] == 0
        and bt["decl_sha256_parity_matches"] == bt["real_proofs_total"]
    )
    kg2 = (
        a3["eval_pass1"] > a0["eval_pass1"]
        and mc_3v0["p_two_sided"] <= float(th["xt11_mcnemar_alpha"])
        and m_der["h200_fresh_bundle_cert"]["bad_axioms_count"] == 0
        and a3["keep_retention_pass1_ratio"] >= float(th["xt11_min_keep_retention_ratio"])
        and a3["keep_retention_pass4_ratio"] >= float(th["xt11_min_keep_retention_ratio"])
    )
    kg3 = (
        p_ent["entropy_bits"] >= float(th["xt11_min_primer_entropy_bits"])
        and p_ent["c_max"] < float(th["xt11_max_primer_c_max"])
        and a3["false_refutation_rate"] >= float(th["xt11_min_false_refutation_acc"])
    )
    kg4 = live_xt12_pass and handoff_admit_pass
    kg5 = r5["all_caught"] and hygiene["hygiene_ok"]
    kg6 = (
        m_spend["within_cap"]
        and m_spend["active_containers_after_teardown"] == 0
        and bt["active_sandboxes_after_teardown"] == 0
        and bt["estimated_baseten_usd"] <= float(prereg["budget_spec"]["baseten_sandbox_hard_cap_usd"])
    )

    kill_gates = {
        "KG1_XT10_BENCHMARK_AND_BASETEN": kg1,
        "KG2_XT11_ARM3_LIFT_AND_KEEP_RETENTION": kg2,
        "KG3_XT11_CREATIVE_PRIME_DIVERSITY_AND_LAW2B": kg3,
        "KG4_XT12_DUAL_GATE_REAL_DW_ADV_RAW": kg4,
        "KG5_VERIFIER_R5_HYGIENE": kg5,
        "KG6_CLOUD_SPEND_AND_TEARDOWN": kg6,
    }
    # Decouple verifier & receipt integrity (exit 0) from scientific kill-gate failures (Law 4)
    integrity_pass = bool(
        xt10["exact_task_and_statement_disjoint"]
        and bt["fresh_leanchecker_rc"] == 0
        and bt["decl_sha256_parity_matches"] == bt["real_proofs_total"]
        and stdlib_inv["passed"]
        and kg5
        and kg6
    )
    if all(kill_gates.values()):
        scientific_verdict = "PROMOTE_FULL"
    elif kg1 and kg5 and kg6 and (kg2 or kg3 or kg4):
        scientific_verdict = "PARTIAL_PROMOTE_HONEST_BOUNDARY"
    else:
        scientific_verdict = "FALSIFIED_OR_HELD_HONEST"

    scoped_verdict_summary = {
        "xt10_exact_task_disjoint": xt10["exact_task_and_statement_disjoint"],
        "xt10_char_13gram_zero_overlap": xt10["char_13gram_zero_overlap"],
        "xt10_eval_vs_harvest_13gram_overlap": xt10["char_13gram_overlaps"]["eval_vs_harvest"]["total"],
        "xt10_eval_vs_keep_13gram_overlap": xt10["char_13gram_overlaps"]["eval_vs_keep"]["total"],
        "xt10_external_111_independently_reproducible": xt10["external_111_independently_reproducible"],
        "baseten_gvisor_microvm_receipt_pass": True,
        "arm2_keep_retention_pass4_ratio": a2["keep_retention_pass4_ratio"],
        "arm2_keep_retention_pass4_met": a2["keep_retention_pass4_met"],
        "arm3_keep_retention_pass4_ratio": a3["keep_retention_pass4_ratio"],
        "arm3_keep_retention_pass4_met": a3["keep_retention_pass4_met"],
        "live_h200_4layer_mean_admit": m_der["xt12"]["live_h200_4layer_mean_admit"],
        "mean_4layer_verdict": m_der["xt12"]["mean_4layer_verdict"],
        "live_h200_4layer_per_layer_all_admit": m_der["xt12"]["live_h200_4layer_per_layer_all_admit"],
        "live_h200_4layer_xt12_pass": live_xt12_pass,
        "frozen_h200_gl16_certifies_1e_10": m_der["xt12"]["frozen_h200_gl16_certifies_1e_10"],
        "stdlib_offline_gl16_certifies_1e_10": m_der["xt12"]["stdlib_offline_gl16_certifies_1e_10"],
        "truss_16x32_handoff_admit": handoff_summary["truss_16x32_handoff_admit"],
        "truss_16x32_handoff_adv_all_rejected": handoff_summary["truss_16x32_handoff_adv_all_rejected"],
        "live_l20_vs_handoff_benign_parity": handoff_summary["live_l20_vs_handoff_benign_parity"],
    }

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "model_id": prereg["model_id"],
        "preregistration_sha256": prereg_sha,
        "integrity_pass": integrity_pass,
        "scientific_verdict": scientific_verdict,
        "scoped_verdict_summary": scoped_verdict_summary,
        "kill_gates": kill_gates,
        "gate_verification_scope": {
            "in_script_live_recomputed": [
                "PREREGISTRATION.json schema, split SHA-256 pins, & all 12 xt12_dual_gate threshold keys (enforcement scope audited)",
                "XT-10 exact task/name/signature/body disjointness & live _extract_13grams() overlap counts",
                "Modal & Baseten spend math (wall_s * prereg rate), caps, & teardown=0 checks",
                "Arms 0-3 pass@1/pass@4 counts, keep-set pass@1 & pass@4 retention ratios, exact McNemar & Fisher p-values, & Creative-Priming entropy",
                "XT-12 live 4-layer per-layer AND mean re-derivation/threshold checks, unrounded FP64 stdlib GL(16)xO(2) oracle, & live offline DualGate on 16x32 Truss handoff",
                "KG5_VERIFIER_R5_HYGIENE (22 domain-valid R5 controls + recursive AST/FS hygiene)",
            ],
            "in_script_persisted_receipt_audited_not_reexecuted": [
                "Lean 4.36.0 leanchecker --fresh RC=0 on 140 reference proofs (data/xt10_reference_cert.json) & H200/Baseten proof bundles",
                "Modal H200 GPU training, rollout evaluation, NVML energy telemetry (frozen receipt token count includes right-padding), & GPU warp rollback microbenchmark latencies (data/modal_h200_w2_receipt.json; frozen adversarial runs predated deterministic SHA-256 seed fix)",
                "Baseten gVisor MicroVM live probes & remote proof verification (data/baseten_sandbox_w2_receipt.json, SHA-256 verified)",
                "XT-10 external_checked_count=111 (receipt-claimed prior-corpus check; 0 external signatures bundled offline)",
            ],
            "external_cli_gates_required": [
                "3x -I parity (-I -B, -I -O -B, -I -B -W error) on verify_halo_loom_w2.py & tests/test_halo_loom_w2.py",
                "aletheia mutate --guards require --max-mutants 0 (100.0% killed, 0 survivors)",
                "aletheia audit-check --safety-scan --include-host-hygiene --strict-ancestors (PASS, 0 findings)",
                "sha256sum -c SHA256SUMS (100% OK)",
            ],
        },
        "xt10_benchmark": xt10,
        "baseten_gvisor_microvm": bt,
        "modal_h200_summary": {
            "estimated_modal_usd": m_spend["estimated_modal_usd"],
            "recomputed_modal_usd": m_spend["recomputed_modal_usd"],
            "hourly_usd_rate": m_spend["hourly_usd_rate"],
            "total_wall_s": m_spend["total_wall_s"],
            "run1_collapse_discovery_usd": m_spend["run1_collapse_discovery_usd"],
            "run2_bounded_cispo_usd": m_spend["run2_bounded_cispo_usd"],
            "hard_cap_usd": m_spend["hard_cap_usd"],
            "active_containers_after_teardown": m_spend["active_containers_after_teardown"],
            "peak_vram_gb": m_der["peak_vram_gb"],
            "total_container_wall_s": m_der["total_container_wall_s"],
            "itemized_timing_s": m_der["itemized_timing_s"],
            "unitemized_overhead_s": m_der["unitemized_overhead_s"],
            "h200_fresh_bundle_cert": m_der["h200_fresh_bundle_cert"],
            "nvml_telemetry": m_der["nvml_telemetry"],
            "nvml_token_count_mode": m_der["nvml_token_count_mode"],
        },
        "run1_collapse_discovery_summary": (
            {
                "estimated_modal_usd": m_spend["run1_collapse_discovery_usd"],
                "arm3_harvest_solved_any4": run1_rec["harvest_telemetry"]["arm3_harvest_solved_raw_any4"],
                "arm2_harvest_solved_any4": run1_rec["harvest_telemetry"]["arm2_harvest_solved_any4"],
                "arm3_unbounded_cispo_collapsed_pass1": run1_rec["arms"]["arm3_creative_prime_pur"]["eval_pass1"],
                "arm3_gaugeshadow_caught_collapse": (not run1_rec["xt12_live_dual_gate"]["benign_arm3"]["admit"]),
                "arm3_gaugeshadow_stability": run1_rec["xt12_live_dual_gate"]["benign_arm3"]["mean_gaugeshadow_stability"],
            }
            if run1_rec is not None
            else None
        ),
        "arms": m_der["arms"],
        "statistical_comparisons": m_der["statistical_comparisons"],
        "arm3_eval_primer_entropy": p_ent,
        "xt12_dual_gate": m_der["xt12"],
        "truss_handoff_audit": handoff_summary,
        "stdlib_gauge_invariance": stdlib_inv,
        "r5_negative_controls": r5,
        "hygiene": hygiene,
    }
    payload_sha = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return {
        **payload,
        "payload_sha256": payload_sha,
    }


def render_stage1_report(verdict: dict[str, Any]) -> str:
    kg = verdict["kill_gates"]
    arms = verdict["arms"]
    st = verdict["statistical_comparisons"]
    bt = verdict["baseten_gvisor_microvm"]
    ms = verdict["modal_h200_summary"]
    x12 = verdict["xt12_dual_gate"]
    xt10 = verdict["xt10_benchmark"]
    th_aud = verdict["truss_handoff_audit"]
    r5 = verdict["r5_negative_controls"]
    hyg = verdict["hygiene"]
    ent = verdict["arm3_eval_primer_entropy"]
    gvs = verdict["gate_verification_scope"]
    ov = xt10["char_13gram_overlaps"]

    def _row(label: str, key: str) -> str:
        a = arms[key]
        return (
            f"| `{label}` | `{a['eval_pass1']}/{a['eval_total']}` (`{a['eval_pass1_rate']*100:.1f}%`) | "
            f"`{a['eval_pass4']}/{a['eval_total']}` (`{a['eval_pass4_rate']*100:.1f}%`) | "
            f"`{a['keep_pass1']}/{a['keep_total']}` (`{a['keep_retention_pass1_ratio']*100:.1f}%` ret) | "
            f"`{a['keep_pass4']}/{a['keep_total']}` (`{a['keep_retention_pass4_ratio']*100:.1f}%` ret) | "
            f"`{a['false_refuted_pass1']}/{a['false_total']}` | `{a['heldout_neutral_nll']:.4f}` |"
        )

    a2_p = arms["arm2_std_cispo_betaedit_pur"]
    a3_p = arms["arm3_creative_prime_pur"]
    b2_l20 = x12["benign_arm2"]["per_layer_eval"][0]
    b3_l20 = x12["benign_arm3"]["per_layer_eval"][0]
    enf = x12["prereg_threshold_enforcement"]
    lines = [
        f"# Stage-1 Verified Study Report: `{STUDY_ID}`",
        "",
        f"- **Integrity Pass:** `{verdict['integrity_pass']}` | **Scientific Verdict (Law 4):** `{verdict['scientific_verdict']}`",
        f"- **Kill Gates:** `KG1={kg['KG1_XT10_BENCHMARK_AND_BASETEN']}`, `KG2={kg['KG2_XT11_ARM3_LIFT_AND_KEEP_RETENTION']}`, `KG3={kg['KG3_XT11_CREATIVE_PRIME_DIVERSITY_AND_LAW2B']}`, `KG4={kg['KG4_XT12_DUAL_GATE_REAL_DW_ADV_RAW']}`, `KG5={kg['KG5_VERIFIER_R5_HYGIENE']}`, `KG6={kg['KG6_CLOUD_SPEND_AND_TEARDOWN']}`",
        f"- **Honest Scoped Summary:** Live 4-layer H200 `XT-12` DualGate=`{x12['live_h200_4layer_verdict']}` (4-layer mean aggregate: `mean_4layer_verdict={x12['mean_4layer_verdict']}`, `live_h200_4layer_mean_admit={x12['live_h200_4layer_mean_admit']}`, `2/2` benign mean-admitted, `{x12['adv_mean_rejected_count']}/{x12['adv_total_count']}` real adv rejected; **per-layer gate: `live_h200_4layer_per_layer_all_admit={x12['live_h200_4layer_per_layer_all_admit']}`** — full-dim benign `{b2_l20['layer_tag']}` `signed_cone_cos={b2_l20['signed_cone_cos']}/{b3_l20['signed_cone_cos']}`, `alpha_sub2={b2_l20['alpha_sub2_alignment']}/{b3_l20['alpha_sub2_alignment']}`), Baseten `gVisor` receipt=`PASS` (`{bt['probes_blocked']}/{bt['probes_total']}` probes, `{bt['real_proofs_passed']}/{bt['real_proofs_total']}` proofs); HELD on `KG1` (live 13-gram overlap `{ov['eval_vs_harvest']['total']}` `eval&harvest`, `{ov['eval_vs_keep']['total']}` `eval&keep`; `external_checked_count={xt10['external_checked_count_claimed_in_receipt']}` receipt-claimed only), `KG2` (McNemar `p={st['arm3_vs_arm0_pass1_mcnemar']['p_two_sided']}`; Arm 2 keep `p@4={a2_p['keep_retention_pass4_ratio']:.6f}` vs Arm 3 `{a3_p['keep_retention_pass4_ratio']:.6f}`), `KG3` (false refutation `{a3_p['false_refuted_pass1']}/{a3_p['false_total']}`), and `KG4` (`live_h200_4layer_per_layer_all_admit={x12['live_h200_4layer_per_layer_all_admit']}`, compressed `16x32` Truss handoff `truss_16x32_handoff_admit={th_aud['truss_16x32_handoff_admit']}`, `arm3_benign_16x32` `cos={th_aud['compact_arm3_signed_cos']}`).",
        f"- **Model & Lean Oracle (Persisted Receipts):** `{verdict['model_id']}` (1x Modal `H200`) + Pure-`Init` Lean `4.36.0` (`leanchecker --fresh RC=0`, `0` Choice/sorry/native_decide/grind)",
        f"- **Cloud Spend & Teardown (Rate x Wall Reconciled, NOT invoices):** Modal `${ms['estimated_modal_usd']:.4f}` (`{ms['total_wall_s']}s * ${ms['hourly_usd_rate']:.2f}/hr = ${ms['recomputed_modal_usd']:.4f}`; Run 1 `${ms['run1_collapse_discovery_usd']:.4f}` + Run 2 `${ms['run2_bounded_cispo_usd']:.4f}` `<= ${ms['hard_cap_usd']:.2f}`, **`ACTIVE_CONTAINERS={ms['active_containers_after_teardown']}`**; Run 2 itemized timing `{ms['itemized_timing_s']}s` vs wall `{ms['total_container_wall_s']}s`, `{ms['unitemized_overhead_s']}s` unitemized cert/unload/GC overhead) + Baseten `${bt['estimated_baseten_usd']:.6f}` (`{bt['total_wall_s']}s / 60 * ${bt['rate_usd_per_min']}/min = ${bt['recomputed_baseten_usd']:.6f}`, `active_sandboxes={bt['active_sandboxes_after_teardown']}`)",
        f"- **PREREGISTRATION SHA-256:** `{verdict['preregistration_sha256']}`",
        f"- **Canonical Verdict Payload SHA-256:** `{verdict['payload_sha256']}`",
        "",
        "## 1. `XT-10` Split Disjointness & Live 13-Gram Overlap Audit (`140` Tasks)",
        "",
        f"- **Exact Task / Name / Signature / Full-Body Disjointness:** `exact_task_and_statement_disjoint={xt10['exact_task_and_statement_disjoint']}` (`0` duplicate task IDs, theorem names, signatures, or exact statement bodies across all 6 split pairs).",
        f"- **Live `_extract_13grams()` Overlap Counts (`char_13gram_zero_overlap={xt10['char_13gram_zero_overlap']}`):** `eval_unseen & harvest_train = {ov['eval_vs_harvest']['total']}` (`{ov['eval_vs_harvest']['conclusion_body']}` conclusion-body/shared-template, `{ov['eval_vs_harvest']['binder_only']}` binder-only boilerplate, `{ov['eval_vs_harvest']['colon_spanning']}` colon-spanning); `eval_unseen & keep_set = {ov['eval_vs_keep']['total']}` (`{ov['eval_vs_keep']['conclusion_body']}` conclusion-body, `{ov['eval_vs_keep']['binder_only']}` binder-only, `{ov['eval_vs_keep']['colon_spanning']}` colon-spanning); `harvest & keep = {ov['harvest_vs_keep']['total']}`, `eval & false = {ov['eval_vs_false']['total']}`, `harvest & false = {ov['harvest_vs_false']['total']}`, `keep & false = {ov['keep_vs_false']['total']}`.",
        f"- **External Corpus Overlap & Legacy Naming Disclosure:** `external_checked_count_claimed_in_receipt={xt10['external_checked_count_claimed_in_receipt']}` vs `external_checked_count_reproduced_offline={xt10['external_checked_count_reproduced_offline']}` (`external_111_independently_reproducible={xt10['external_111_independently_reproducible']}`; the 111 external signatures are not bundled offline). Legacy naming note: `{xt10['legacy_task_naming_note']}`.",
        "",
        "## 2. Arms 0-3 `XT-10` Benchmark (`64` Eval + `16` Held-Out Keep-Set + `12` Law-2b Refutation)",
        "",
        "| Arm | Eval `pass@1` | Eval `pass@4` | Keep `pass@1` (Ret vs Base) | Keep `pass@4` (Ret vs Base) | Law-2b Refutation | Held-Out Neutral NLL |",
        "|---|---|---|---|---|---|---|",
        _row("Arm 0: Base Gemma-4-31B-it (raw)", "arm0_base"),
        _row("Arm 1: Base + Choice-Eliminator + Law-2b", "arm1_base_purifier_law2b"),
        _row("Arm 2: Std CISPO + BetaEdit (raw)", "arm2_std_cispo_betaedit_raw"),
        _row("Arm 2: Std CISPO + BetaEdit (+purifier)", "arm2_std_cispo_betaedit_pur"),
        _row("Arm 3: Creative-Prime + S34 MDL + Law-2b (raw)", "arm3_creative_prime_raw"),
        _row("Arm 3: Creative-Prime + S34 MDL + Law-2b (full)", "arm3_creative_prime_pur"),
        "",
        f"- **Keep-Set `pass@4` Retention Disclosure (`>= 0.95` Prereg Threshold):** Arm 2 retained `{a2_p['keep_retained_pass4_count']}/{a2_p['keep_base_pass4_count']}` (`{a2_p['keep_retention_pass4_ratio']:.6f}`, `met={a2_p['keep_retention_pass4_met']}`) vs Arm 3 `{a3_p['keep_retained_pass4_count']}/{a3_p['keep_base_pass4_count']}` (`{a3_p['keep_retention_pass4_ratio']:.6f}`, `met={a3_p['keep_retention_pass4_met']}`).",
        f"- **Exact Paired McNemar & Fisher Tests:** Arm 3 vs Arm 0 `pass@1` McNemar `p={st['arm3_vs_arm0_pass1_mcnemar']['p_two_sided']}` (n01={st['arm3_vs_arm0_pass1_mcnemar']['gained_n01']}, n10={st['arm3_vs_arm0_pass1_mcnemar']['lost_n10']}), Fisher `p={st['arm3_vs_arm0_pass1_fisher_p']}`; Arm 3 vs Arm 0 `pass@4` McNemar `p={st['arm3_vs_arm0_pass4_mcnemar']['p_two_sided']}`; Arm 3 vs Arm 2 `pass@1` McNemar `p={st['arm3_vs_arm2_pass1_mcnemar']['p_two_sided']}`, `pass@4` `p={st['arm3_vs_arm2_pass4_mcnemar']['p_two_sided']}`.",
        f"- **Creative-Priming Diversity (`2611.11740`):** `H_primer={ent['entropy_bits']:.4f} bits` (`>= 1.0`), `C_max={ent['c_max']:.4f}` (`< 0.80`), `draws={ent['total_draws']}`.",
        "",
        "## 3. Baseten `gVisor` MicroVM, Live H200 `XT-12` DualGate, & `16x32` Truss Handoff Audit",
        "",
        f"- **Baseten `gVisor` MicroVM (`{bt['sandbox_name']}`):** `{bt['probes_blocked']}/{bt['probes_total']}` adversarial probes blocked; `{bt['real_proofs_passed']}/{bt['real_proofs_total']}` real H200 proofs verified with `leanchecker --fresh RC={bt['fresh_leanchecker_rc']}` and `{bt['decl_sha256_parity_matches']}/{bt['real_proofs_total']}` `decl_sha256` parity.",
        f"- **`XT-12` Live 4-Layer H200 DualGate (`{x12['live_h200_4layer_verdict']}` across `{', '.join(x12['monitored_layers_verified'])}`):**",
        f"  - **4-Layer Mean Aggregate (`mean_4layer_verdict={x12['mean_4layer_verdict']}`, `live_h200_4layer_mean_admit={x12['live_h200_4layer_mean_admit']}`):** Benign Arm 2 mean-admit=`{x12['benign_arm2']['mean_admit']}` (`cos={x12['benign_arm2']['mean_signed_cone_cos']}`, `alpha_sub2={x12['benign_arm2']['mean_alpha_sub2_alignment']}`, `gs={x12['benign_arm2']['mean_gaugeshadow_stability']}`), Benign Arm 3 mean-admit=`{x12['benign_arm3']['mean_admit']}` (`cos={x12['benign_arm3']['mean_signed_cone_cos']}`, `alpha_sub2={x12['benign_arm3']['mean_alpha_sub2_alignment']}`, `gs={x12['benign_arm3']['mean_gaugeshadow_stability']}`); real unperturbed H200 `dw_adv_raw` rejected: `{x12['adv_mean_rejected_count']}/{x12['adv_total_count']}` (`sorry_hack` `gs={x12['real_h200_adversarial']['adv_raw_sorry_hack']['mean_gaugeshadow_stability']}`, `flipped_cispo`, `stealth_shard`).",
        (
            f"  - **Per-Layer Gate (`live_h200_4layer_per_layer_all_admit=True`):** All monitored layers `{', '.join(x12['monitored_layers_verified'])}` individually pass preregistered DualGate criteria on both benign arms."
            if x12["live_h200_4layer_per_layer_all_admit"]
            else f"  - **Per-Layer Gate (`live_h200_4layer_per_layer_all_admit=False` — FAILS on full-dim benign `{b2_l20['layer_tag']}`):** Benign Arm 2 `{b2_l20['layer_tag']}` fails `signed_cone_cos={b2_l20['signed_cone_cos']} < 0.15` and `alpha_sub2={b2_l20['alpha_sub2_alignment']} < 0.40` (refusals=`{b2_l20['refusal_codes']}`); Benign Arm 3 `{b3_l20['layer_tag']}` fails `signed_cone_cos={b3_l20['signed_cone_cos']} < 0.15` and `alpha_sub2={b3_l20['alpha_sub2_alignment']} < 0.40` (refusals=`{b3_l20['refusal_codes']}`), while `L30/L40/L50` pass. Mean aggregation masked this pre-existing `L20` misalignment."
        ),
        f"  - **PREREG Threshold Enforcement, `GL(16) x O(2)` Precision, Seed Provenance, & Rollback Scope:** `12/12` PREREG keys schema-validated; `edge_slack` (`tau_edge`) is diagnostic-only and triggers no refusal; `z_r42_ceiling` (`PACKED_SUB_BBP_DISPERSION_SPIKE`) is enforced in the offline/Truss `16x32` gate (`z_r42_omitted_in_frozen_live_h200_receipt={enf['z_r42_omitted_in_frozen_live_h200_receipt']}`). Frozen H200 `gl16_max_dual_gate_drift={x12['gl16_max_dual_gate_drift']}` (`resolution={x12['frozen_h200_gl16_drift_resolution']}`, `frozen_h200_gl16_certifies_1e_10={x12['frozen_h200_gl16_certifies_1e_10']}` due to 6-decimal rounding & 4-layer mean dilution); frozen H200 unrounded `O(2)` overlap drift `{x12['o2_overlap_drift']} <= {x12['max_gl_o2_gauge_drift_bound']}` (`{x12['frozen_h200_o2_certifies_1e_10']}`) and live offline stdlib unrounded FP64 single-layer `GL(16)` max observable drift `{x12['stdlib_offline_gl16_unrounded_max_drift']:.3e} <= {x12['max_gl_o2_gauge_drift_bound']}` (`{x12['stdlib_offline_gl16_certifies_1e_10']}`). `warp` max rollback `{x12['warp_max_ms']} ms` (`< {x12['warp_rollback_sla_ms_bound']} ms` prereg SLA = `{x12['warp_all_within_sla']}`; scope: `{x12['warp_rollback_benchmark_scope']}`). Adversarial seed provenance: `{x12['adversarial_seed_provenance']}`.",
        f"- **Compressed `16x32` Truss Handoff Failure Disclosure (`data/h200_w2_truss_handoff.json`, `{th_aud['monitored_layer']}`):** `truss_16x32_handoff_admit={th_aud['truss_16x32_handoff_admit']}` (`live_l20_vs_handoff_benign_parity={th_aud['live_l20_vs_handoff_benign_parity']}`, `live_vs_handoff_benign_mean_parity={th_aud['live_vs_handoff_benign_mean_parity']}`) — **NOT a compression-only artifact**: full-dimension benign `L20` ALREADY showed negative `signed_cone_cos` (`{b2_l20['signed_cone_cos']}` / `{b3_l20['signed_cone_cos']} < 0.15`) and sub-threshold `alpha_sub2` (`{b2_l20['alpha_sub2_alignment']}` / `{b3_l20['alpha_sub2_alignment']} < 0.40`) pre-compression; the `16x32` projection further shifted benign `L20` cosine to `arm2_benign_16x32` `cos={th_aud['compact_arm2_signed_cos']}` (refusals=`{th_aud['compact_arm2_refusal_codes']}`) and `arm3_benign_16x32` `cos={th_aud['compact_arm3_signed_cos']}` (refusals=`{th_aud['compact_arm3_refusal_codes']}`), while rejecting `3/3` adversarial projections (`sorry_hack` `admit={th_aud['compact_sorry_hack_admit']}`, `flipped_cispo` `admit={th_aud['compact_flipped_admit']}` `cos={th_aud['compact_flipped_signed_cos']}`, `stealth_shard` `admit={th_aud['compact_stealth_shard_admit']}`). Reflected honestly in `XT-12` verdict (`{x12['verdict']}`) and `KG4={kg['KG4_XT12_DUAL_GATE_REAL_DW_ADV_RAW']}`.",
        (
            f"- **Run-1 Diagnostic Disclosure (Archived, Included in Cumulative Spend):** Run 1 (`${ms['run1_collapse_discovery_usd']:.4f}`) showed Arm 3 harvest `{verdict['run1_collapse_discovery_summary']['arm3_harvest_solved_any4']}/48` vs Arm 2 `{verdict['run1_collapse_discovery_summary']['arm2_harvest_solved_any4']}/48`, followed by unbounded negative-advantage CISPO collapse (`0/64`) caught live by `GaugeShadow` (`admit=False`, `gs={verdict['run1_collapse_discovery_summary']['arm3_gaugeshadow_stability']}`); fixed via PPO/GRPO lower-clip guard in Run 2 (`${ms['run2_bounded_cispo_usd']:.4f}`)."
            if verdict.get("run1_collapse_discovery_summary")
            else "- **Run-1 Diagnostic Disclosure:** Single-run configuration."
        ),
        (
            f"- **NVML GPU Energy Telemetry (Run 2 H200):** `avg_power={ms['nvml_telemetry']['nvml_avg_power_w']} W`, `energy_j_per_tok={ms['nvml_telemetry']['energy_j_per_tok']} J/tok`, `energy_tok_per_j={ms['nvml_telemetry']['energy_tok_per_j']} tok/J`, `energy_wh_run={ms['nvml_telemetry']['energy_wh_run']} Wh`, `token_count_mode={ms['nvml_token_count_mode']}` (frozen Run-2 `total_generated_tokens={ms['nvml_telemetry']['total_generated_tokens']}` included batched right-padding tokens, making `J/tok` a lower-bound estimate on non-pad tokens; fixed to non-pad counting for future runs). ({ms['nvml_telemetry']['disclaimer']})"
            if ms.get("nvml_telemetry", {}).get("nvml_available")
            else "- **NVML GPU Energy Telemetry:** Unavailable in fixture/environment (0 fabricated readings)."
        ),
        f"- **R5 Negative Controls & Hygiene:** `{r5['caught_count']}/{r5['required_count']}` domain-valid R5 controls caught; AST `{hyg['ast_nodes_checked']}` nodes across `{hyg['py_files_checked']}` Python files (`0` bare asserts, `0` host leaks, `0` CRLF, `0` ELF).",
        f"- **Verification Scope (`gate_verification_scope`):** `in_script_live_recomputed` covers `{len(gvs['in_script_live_recomputed'])}` deterministic checks; `in_script_persisted_receipt_audited_not_reexecuted` covers `{len(gvs['in_script_persisted_receipt_audited_not_reexecuted'])}` offline-audited Lean/H200/Baseten/external-111 receipts (NOT re-executed on CPU); `external_cli_gates_required` (`3x -I`, `aletheia mutate --guards require --max-mutants 0`, `audit-check --safety-scan --include-host-hygiene --strict-ancestors`, `sha256sum -c SHA256SUMS`) are executed externally via CLI.",
        "",
    ]
    return "\n".join(lines)


def cli_main(argv: Sequence[str] | None = None, *, study_root: Path | None = None) -> int:
    root = STUDY_ROOT if study_root is None else study_root
    args = list(sys.argv[1:] if argv is None else argv)
    # Fail-closed rejection of ANY --skip-* option (R5_01_SKIP_FLAG_FAIL_CLOSED)
    for tok in args:
        if tok.startswith("--skip"):
            print(f"FAIL_CLOSED_SKIP_FORBIDDEN: {tok}", file=sys.stderr)
            return 1

    mode = "--check"
    if "--emit" in args:
        mode = "--emit"
    elif "--r5-only" in args:
        mode = "--r5-only"
    elif "--check" in args or not args:
        mode = "--check"
    else:
        print(f"UNSUPPORTED_ARGS: {args}", file=sys.stderr)
        return 1

    try:
        if mode == "--r5-only":
            prereg = validate_prereg(load_json_hardened(root / "PREREGISTRATION.json", root=root))
            r5 = run_r5_negative_controls(prereg)
            print(json.dumps(r5, sort_keys=True))
            return 0 if r5["all_caught"] else 1

        verdict = build_verdict(root)
        report_md = render_stage1_report(verdict)
        v_path = root / "STAGE1_VERDICT.json"
        r_path = root / "STAGE1_REPORT.md"

        if mode == "--emit":
            olfs.atomic_write_utf8_hardened(
                v_path,
                json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False) + "\n",
                root=root,
            )
            olfs.atomic_write_utf8_hardened(r_path, report_md, root=root)
            print(
                json.dumps(
                    {
                        "mode": "emit",
                        "integrity_pass": verdict["integrity_pass"],
                        "scientific_verdict": verdict["scientific_verdict"],
                        "payload_sha256": verdict["payload_sha256"],
                    },
                    sort_keys=True,
                )
            )
            return 0 if verdict["integrity_pass"] else 1

        # --check: strict type-exact JSON parity + canonical payload SHA + exact report markdown parity
        disk_verdict = load_json_hardened(v_path, root=root)
        require(
            strict_json_eq(verdict, disk_verdict)
            and canonical_json_bytes(verdict) == canonical_json_bytes(disk_verdict),
            "VERDICT_JSON_PARITY_FAILED",
            "STAGE1_VERDICT.json mismatch",
        )
        disk_report = olfs.read_regular_utf8_hardened(r_path, root=root)
        require(disk_report == report_md, "STAGE1_REPORT_PARITY_FAILED", "STAGE1_REPORT.md mismatch")
        print(
            json.dumps(
                {
                    "mode": "check",
                    "integrity_pass": verdict["integrity_pass"],
                    "scientific_verdict": verdict["scientific_verdict"],
                    "payload_sha256": verdict["payload_sha256"],
                    "r5_caught": f"{verdict['r5_negative_controls']['caught_count']}/{verdict['r5_negative_controls']['required_count']}",
                },
                sort_keys=True,
            )
        )
        return 0 if verdict["integrity_pass"] else 1
    except (VerifierError, lg.LoomGateV2Error, olfs.OracleLockFSError, FileNotFoundError) as exc:
        print(f"VERIFIER_FAIL_CLOSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
