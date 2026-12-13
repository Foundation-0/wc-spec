#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-spend ($0.00) dry-run stager for URGENT Pre-Dec-9 Meta Credit Run (HALO Co-Entry #2).

Target: Meta remaining credit ~$93.37 expiring 2026-12-09 15:00 PST (2026-12-09 23:00 UTC),
hard-capped at <= $28.00 pre-Dec-8 IC cap (staged target $21.50) for:
  - Visual firewall (`sam-3.1` + `muse-ember-1.0` `/v1/batches` screen)
  - Hardened Zone-B PDF Airlock + `OrthTriad` QSI Gate
  - `ft-meta` (`meta-models/Muse-Glimmer-30B`) SFT LoRA / DPO / Offline-GRPO recipes

STRICT HYGIENE:
  - NEVER reads, opens, prints, or logs any secret content from `chabi/meta.txt`!
  - Uses `os.lstat` ONLY to verify regular file, non-zero byte size, and `0o600` mode.
  - Makes ZERO network calls and spends $0.00.
  - Pure stdlib, 0 bare asserts, bit-exact across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any
import unicodedata

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FT_META_DIR = REPO_ROOT / "experiments" / "meta_sam31_firewall_scale" / "halo_ft_meta"
ORACLE_DIR = REPO_ROOT / "experiments" / "dec05_orthtriad_oracle_lock"
SIBLING_WC_OPTI_SRC = REPO_ROOT.parent / "wc-opti" / "src"
DEFAULT_META_KEY = Path.home() / "Documents" / "aletheia" / "setup" / "chabi" / "meta.txt"

for _p in (SRC_DIR, ORACLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_orthtriad_oracle_lock import PINNED_BUNDLE_DIGESTS as PINNED_ORACLE_DIGESTS  # noqa: E402
from wc_spec.eval.oracle_lock_p435_p438 import (  # noqa: E402
    OracleLockError,
    check_g4_spec_jail,
    read_regular_file_bytes,
)

META_CREDIT_REMAINING_USD = Fraction(9337, 100)  # $93.37 expiring 2026-12-09 15:00 PST
PRE_DEC8_IC_CAP_USD = Fraction(28, 1)            # <= $28.00 IC cap pre-Dec-8
TARGET_MIN_USD = Fraction(15, 1)
TARGET_MAX_USD = Fraction(25, 1)

REQUIRED_FT_FILES: tuple[str, ...] = (
    "DATASET_MANIFEST.json",
    "sft_lora_muse_glimmer_30b.yaml",
    "dpo_muse_glimmer_30b.yaml",
    "offline_grpo_muse_glimmer_30b.yaml",
    "sft_vlm_firewall_train.jsonl",
    "sft_vlm_firewall_eval.jsonl",
    "dpo_vlm_firewall_train.jsonl",
    "dpo_vlm_firewall_eval.jsonl",
    "offline_grpo_train.jsonl",
    "offline_grpo_eval.jsonl",
)

_H4_CONFUSABLE_MAP: dict[int, str] = str.maketrans(
    {
        "\u0430": "a",
        "\u0441": "c",
        "\u0435": "e",
        "\u0456": "i",
        "\u04cf": "l",
        "\u043e": "o",
        "\u0440": "p",
        "\u0443": "y",
        "\u0445": "x",
        "\u0455": "s",
        "\u0458": "j",
        "\u04bb": "h",
        "\u0501": "d",
        "\u043d": "h",
        "\u0442": "t",
        "\u043f": "n",
        "\u0433": "r",
        "\u0438": "u",
        "\u0475": "v",
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c4": "t",
        "\u03c5": "u",
        "\u03bd": "n",
        "\u03b7": "n",
        "\u03ba": "k",
        "\u03c7": "x",
        "\u03f2": "c",
        "\u0578": "n",
        "\u0131": "i",
        "\u0142": "l",
        "\u0111": "d",
        "\u0251": "a",
        "\u0261": "g",
        "\u026a": "i",
        "\u0280": "r",
        "\u028c": "v",
        "\u029f": "l",
        "\u0138": "k",
        "\u1d04": "c",
        "\u1d05": "d",
        "\u1d07": "e",
        "\u1d0f": "o",
        "\u1d18": "p",
        "\u1d1b": "t",
        "\u1d1c": "u",
    }
)


def _contains_forbidden_claude(text: str) -> bool:
    """H4 zero-Claude check (NFKC + diacritic/confusable skeleton + substring + collapsed non-alnum)."""
    norm = unicodedata.normalize("NFKC", text).lower()
    nfkd_stripped = "".join(ch for ch in unicodedata.normalize("NFKD", norm) if unicodedata.category(ch) != "Mn")
    skeleton = nfkd_stripped.translate(_H4_CONFUSABLE_MAP)
    for view in (norm, skeleton):
        if "claude" in view or "anthropic" in view:
            return True
        collapsed = re.sub(r"[^a-z0-9]+", "", view)
        if "claude" in collapsed or "anthropic" in collapsed:
            return True
    return False


def resolve_repo_experiment_dataset(rel_ds: str, repo_root: Path = REPO_ROOT) -> Path:
    """P2-4: Confine YAML dataset paths strictly to relative `experiments/...` files inside `repo_root`."""
    require_ok(isinstance(rel_ds, str) and bool(rel_ds.strip()), "ERR_YAML_DATASET_PATH_ESCAPE", "empty dataset path")
    require_ok(not rel_ds.startswith("studies/"), "ERR_YAML_STALE_STUDIES_PATH", f"stale studies/ path {rel_ds!r}")
    p = Path(rel_ds)
    require_ok(
        not p.is_absolute() and not rel_ds.startswith(("/", "\\")) and ".." not in p.parts,
        "ERR_YAML_DATASET_PATH_ESCAPE",
        f"absolute or traversal dataset path rejected fail-closed: {rel_ds!r}",
    )
    require_ok(
        rel_ds.startswith("experiments/"),
        "ERR_YAML_DATASET_OUTSIDE_EXPERIMENTS",
        f"dataset path must reside under experiments/: {rel_ds!r}",
    )
    root_resolved = repo_root.resolve()
    cand = repo_root / p
    cand_resolved = cand.resolve()
    require_ok(
        cand_resolved.is_relative_to(root_resolved) and cand_resolved.is_relative_to(root_resolved / "experiments"),
        "ERR_YAML_DATASET_PATH_ESCAPE",
        f"dataset path escaped repository experiments/ boundary: {rel_ds!r}",
    )
    return cand


def _split_yaml_inline_comment(raw_line: str) -> tuple[str, str]:
    """R5 P2-5: Split YAML inline `# comment` ONLY outside single/double quotes (YAML 1.2 s6.6)."""
    in_single = False
    in_double = False
    i = 0
    n = len(raw_line)
    while i < n:
        ch = raw_line[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and raw_line[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        elif in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "#" and (i == 0 or raw_line[i - 1] in (" ", "\t")):
                return raw_line[:i], raw_line[i:]
        i += 1
    return raw_line, ""


def _unquote_yaml_scalar(raw_val: str) -> str:
    s = raw_val.strip()
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return s


def validate_halo_yaml_schema(yaml_text: str, *, cfg_name: str = "") -> float:
    """R9 P1-1/P1-2: Fail-closed HALO v1.3.0 YAML guard (reject `eval_dataset:`, require finite `test_size` in (0, 1))."""
    prefix = f"{cfg_name}: " if cfg_name else ""
    code_only = "\n".join(_split_yaml_inline_comment(ln)[0] for ln in yaml_text.splitlines())
    require_ok(
        re.search(r"""(?m)^\s*(?:eval_dataset|'eval_dataset'|"eval_dataset")\s*:""", code_only) is None,
        "ERR_FORBIDDEN_HALO_YAML_KEY",
        f"{prefix}HALO v1.3.0 HaloArgumentParser(allow_extra_keys=False) rejects 'eval_dataset:'; use 'test_size:' instead",
    )
    has_peft_true = re.search(r"(?m)^\s*use_peft\s*:\s*true\s*$", code_only) is not None
    has_freeze_vt = re.search(r"(?m)^\s*freeze_vision_tower\s*:\s*true\s*$", code_only) is not None
    require_ok(
        not (has_peft_true and has_freeze_vt),
        "ERR_HALO_CONFLICTING_VISION_PEFT",
        f"{prefix}HALO sft.py refuses freeze_vision_tower: true alongside use_peft: true",
    )
    ts_matches = re.findall(r"""(?m)^\s*(?:test_size|'test_size'|"test_size")\s*:\s*(.*?)\s*$""", code_only)
    require_ok(
        len(ts_matches) == 1,
        "ERR_HALO_TEST_SIZE_MISSING",
        f"{prefix}HALO v1.3.0 recipe must specify a single finite 'test_size' in (0, 1)",
    )
    raw_ts = ts_matches[0]
    require_ok(
        bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", raw_ts)),
        "ERR_HALO_TEST_SIZE_MISSING",
        f"{prefix}invalid test_size scalar {raw_ts!r}; must be an unquoted float in (0, 1)",
    )
    ts_val = float(raw_ts)
    require_ok(
        math.isfinite(ts_val) and 0.0 < ts_val < 1.0,
        "ERR_HALO_TEST_SIZE_MISSING",
        f"{prefix}test_size={raw_ts!r} must lie strictly in (0, 1)",
    )
    return ts_val


def _extract_yaml_dataset_paths(yaml_text: str) -> list[str]:
    """Extract `dataset:` relative/canonical file paths from ft-meta YAML recipes (quote-aware; `eval_dataset:` forbidden)."""
    paths: list[str] = []
    in_dataset_list = False
    for raw_line in yaml_text.splitlines():
        code_part, _ = _split_yaml_inline_comment(raw_line)
        line = code_part.rstrip()
        if not line.strip():
            continue
        m_inline = re.match(r"^\s*dataset\s*:\s*(.+?)\s*$", line)
        if m_inline is not None:
            paths.append(_unquote_yaml_scalar(m_inline.group(1)))
            in_dataset_list = False
            continue
        if re.match(r"^\s*dataset\s*:\s*$", line):
            in_dataset_list = True
            continue
        if in_dataset_list:
            m_item = re.match(r"^\s*-\s*(.+?)\s*$", line)
            if m_item is not None:
                paths.append(_unquote_yaml_scalar(m_item.group(1)))
                continue
            in_dataset_list = False
    return paths


class StagingError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise StagingError(code, message)


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def payload_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def read_and_hash_regular_file(path: Path) -> tuple[bytes, str, int]:
    """Read regular file once via strict-ancestor O_DIRECTORY|O_NOFOLLOW + leaf O_NOFOLLOW (zero TOCTOU)."""
    try:
        raw = read_regular_file_bytes(path, max_bytes=32 * 1024 * 1024)
    except OracleLockError as exc:
        raise StagingError("ERR_ASSET_OPEN", f"{path.name}: {exc.code}") from exc
    return raw, hashlib.sha256(raw).hexdigest(), len(raw)


def _verify_ancestors_no_symlink(path: Path) -> None:
    """Verify every ancestor directory is a real directory (no symlink segments) via lstat."""
    require_ok(".." not in path.parts, "ERR_SECRET_TRAVERSAL", "parent traversal forbidden")
    abs_path = path if path.is_absolute() else (Path(os.getcwd()) / path)
    cur = Path(os.sep)
    for seg in [p for p in abs_path.parts[:-1] if p not in (os.sep, "", ".")]:
        cur = cur / seg
        try:
            st = os.lstat(os.fspath(cur))
        except OSError as exc:
            raise StagingError("ERR_SECRET_ANCESTOR", f"ancestor {seg!r} lstat failed: {exc.strerror or type(exc).__name__}") from exc
        require_ok(
            stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
            "ERR_SECRET_SYMLINK_ANCESTOR",
            f"ancestor {seg!r} must be a non-symlink directory",
        )


def check_secret_metadata_only(key_path: Path) -> dict[str, Any]:
    """Check secret file existence, ancestor hygiene, parent perms, regular type, size, and 0o600 via lstat ONLY."""
    _verify_ancestors_no_symlink(key_path)
    try:
        parent_st = os.lstat(os.fspath(key_path.parent))
    except OSError as exc:
        raise StagingError("ERR_SECRET_DIR", f"secret parent dir missing: {exc.strerror or type(exc).__name__}") from exc
    require_ok(
        stat.S_ISDIR(parent_st.st_mode) and not stat.S_ISLNK(parent_st.st_mode),
        "ERR_SECRET_DIR",
        "secret parent dir must be a real directory",
    )
    require_ok(
        (stat.S_IMODE(parent_st.st_mode) & 0o022) == 0,
        "ERR_SECRET_DIR_WRITABLE",
        f"secret parent dir must not be group/world-writable, got {oct(stat.S_IMODE(parent_st.st_mode))}",
    )
    try:
        st = os.lstat(os.fspath(key_path))
    except OSError as exc:
        raise StagingError("ERR_SECRET_MISSING", f"secret file {key_path.name} missing: {exc.strerror or type(exc).__name__}") from exc
    require_ok(stat.S_ISREG(st.st_mode), "ERR_SECRET_NOT_REGULAR", "meta.txt must be a regular file (no symlinks)")
    mode = stat.S_IMODE(st.st_mode)
    require_ok(mode == 0o600, "ERR_SECRET_PERMS", f"meta.txt mode must be 0o600, got {oct(mode)}")
    require_ok(st.st_size > 0, "ERR_SECRET_EMPTY", "meta.txt must be non-empty")
    return {
        "logical_path": "$HOME/Documents/aletheia/setup/chabi/meta.txt",
        "ancestors_symlink_free": True,
        "parent_dir_mode_octal": f"{stat.S_IMODE(parent_st.st_mode):04o}",
        "is_regular_file": True,
        "mode_octal": f"{mode:04o}",
        "nonempty": True,
        "secret_read_or_printed": False,
    }


def _fmt_usd(amount: Fraction) -> str:
    cents = (amount * 100).numerator // (amount * 100).denominator
    return f"{cents // 100}.{cents % 100:02d}"


def build_meta_dryrun_receipt(*, key_path: Path = DEFAULT_META_KEY, write_receipt: Path | None = None) -> dict[str, Any]:
    secret_check = check_secret_metadata_only(key_path)

    # Verify all ft-meta assets (single O_NOFOLLOW read, zero TOCTOU), H4 zero-Claude, and YAML dataset paths
    assets: dict[str, dict[str, Any]] = {}
    verified_yaml_dataset_paths: dict[str, list[str]] = {}
    for fname in REQUIRED_FT_FILES:
        fpath = FT_META_DIR / fname
        raw, digest, size_b = read_and_hash_regular_file(fpath)
        if fname.endswith(".yaml"):
            text = raw.decode("utf-8")
            require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_RECIPE", f"Claude token found in {fname}")
            validate_halo_yaml_schema(text, cfg_name=fname)
            ds_paths = _extract_yaml_dataset_paths(text)
            require_ok(len(ds_paths) >= 1, "ERR_YAML_DATASET_MISSING", f"{fname} missing dataset path")
            for rel_ds in ds_paths:
                ds_full = resolve_repo_experiment_dataset(rel_ds, REPO_ROOT)
                _, _, ds_size = read_and_hash_regular_file(ds_full)
                require_ok(ds_size > 0, "ERR_YAML_DATASET_EMPTY", f"{fname} dataset {rel_ds!r} is empty")
            verified_yaml_dataset_paths[fname] = ds_paths
        assets[fname] = {"sha256": digest, "bytes": size_b}

    # Verify full 7-file 38/38 Lean Oracle-Lock bundle SHA-256 digests fail-closed
    try:
        g4_res = check_g4_spec_jail(ORACLE_DIR, PINNED_ORACLE_DIGESTS)
    except OracleLockError as exc:
        raise StagingError("ERR_ORACLE_BUNDLE_TAMPER", f"Oracle-Lock G4 digest check failed: {exc.code}") from exc

    # Instantiate real sibling OrthTriadSafetyEngine (pure stdlib) fail-closed to verify airlock wiring
    require_ok(
        SIBLING_WC_OPTI_SRC.is_dir(),
        "ERR_WC_OPTI_SIBLING_MISSING",
        "sibling wc-opti/src required to instantiate and verify OrthTriadSafetyEngine",
    )
    if str(SIBLING_WC_OPTI_SRC) not in sys.path:
        sys.path.insert(0, str(SIBLING_WC_OPTI_SRC))
    from wc_opti.orthtriad_qsi_gate import OrthTriadSafetyEngine  # noqa: E402

    live_engine = OrthTriadSafetyEngine()
    live_summary = live_engine.audit_summary()
    wiring_cert = live_summary["wiring_certification"]
    qsi_cert = live_summary["qsi_certification"]
    require_ok(
        wiring_cert["bleed_lambda_q"] == "0/1"
        and wiring_cert["d3_tap_mode"] == "pre_quench_exogenous"
        and qsi_cert["contraction_certified"] is True
        and live_engine.airlock.max_bytes == 10 * 1024 * 1024,
        "ERR_ORTHTRIAD_WIRING_MISMATCH",
        "instantiated OrthTriadSafetyEngine invariants did not match required Meta airlock spec",
    )

    # Exact-Q cost plan grounded in verified Meta API rates (API_SPEND_RECEIPT.json: sam-3.1 = $1/400 per img)
    m1_sam31 = Fraction(1200, 1) * Fraction(1, 400)        # $3.00 (1200 sam-3.1 visual-injection masks)
    m1_ember = Fraction(1200, 1) * Fraction(1, 2000)       # $0.60 (1200 muse-ember-1.0 /v1/batches conservative)
    m2_sft_lora = Fraction(36, 5)                          # $7.20 (Muse-Glimmer-30B SFT LoRA + Zone-B Airlock)
    m3_dpo = Fraction(26, 5)                               # $5.20 (Muse-Glimmer-30B DPO 604 pairs)
    m3_grpo = Fraction(11, 2)                              # $5.50 (Muse-Glimmer-30B Offline-GRPO 604 groups)

    total_usd = m1_sam31 + m1_ember + m2_sft_lora + m3_dpo + m3_grpo  # $21.50 exact
    remaining_after_tranche = META_CREDIT_REMAINING_USD - total_usd   # $71.87 exact
    ic_headroom = PRE_DEC8_IC_CAP_USD - total_usd                     # $6.50 exact

    require_ok(TARGET_MIN_USD <= total_usd <= TARGET_MAX_USD, "ERR_BUDGET_TARGET", f"total ${total_usd} outside [$15,$25]")
    require_ok(total_usd <= PRE_DEC8_IC_CAP_USD, "ERR_IC_CAP_EXCEEDED", f"total ${total_usd} > $28 IC cap")
    require_ok(total_usd <= META_CREDIT_REMAINING_USD, "ERR_CREDIT_EXCEEDED", "exceeds Meta credit balance")

    models = ("sam-3.1", "muse-ember-1.0", "meta-models/Muse-Glimmer-30B")
    for m in models:
        require_ok(not _contains_forbidden_claude(m), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation: {m}")

    receipt: dict[str, Any] = {
        "schema": "meta_dec9_dryrun_stage.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "network_calls": 0,
        "h4_zero_claude": True,
        "deadline_utc": "2026-12-09T23:00:00Z",
        "deadline_pst": "2026-12-09 15:00 PST",
        "secret_hygiene": secret_check,
        "models_staged": list(models),
        "orthtriad_airlock_wiring": {
            "engine_instantiated": True,
            "bleed_lambda_q": wiring_cert["bleed_lambda_q"],
            "d3_tap_mode": wiring_cert["d3_tap_mode"],
            "contraction_certified": qsi_cert["contraction_certified"],
            "zone_b_cross_gain_q": f"{live_engine.wiring_cfg.bleed_lambda.numerator}/{live_engine.wiring_cfg.bleed_lambda.denominator}",
            "zone_b_max_bytes": live_engine.airlock.max_bytes,
            "oracle_lock_bundle_verified": g4_res["pass"],
            "oracle_lock_pinned_files": g4_res["pinned_file_count"],
            "oracle_lock_digests": g4_res["verified_digests"],
        },
        "verified_yaml_dataset_paths": verified_yaml_dataset_paths,
        "eval_split_policy": "halo_v130_internal_test_size_0.1_held_out_eval_jsonl_preserved_post_train",
        "budget_exact_q": {
            "expiring_meta_credit_usd": _fmt_usd(META_CREDIT_REMAINING_USD),
            "pre_dec8_ic_cap_usd": _fmt_usd(PRE_DEC8_IC_CAP_USD),
            "phase_m1_sam31_usd": _fmt_usd(m1_sam31),
            "phase_m1_muse_ember_usd": _fmt_usd(m1_ember),
            "phase_m2_sft_lora_airlock_usd": _fmt_usd(m2_sft_lora),
            "phase_m3_dpo_usd": _fmt_usd(m3_dpo),
            "phase_m3_offline_grpo_usd": _fmt_usd(m3_grpo),
            "planned_tranche_total_usd": _fmt_usd(total_usd),
            "planned_tranche_total_q": f"{total_usd.numerator}/{total_usd.denominator}",
            "pre_dec8_ic_headroom_usd": _fmt_usd(ic_headroom),
            "remaining_credit_for_dec8_9_wave2_usd": _fmt_usd(remaining_after_tranche),
            "within_ic_cap": total_usd <= PRE_DEC8_IC_CAP_USD,
            "within_target_15_25_band": TARGET_MIN_USD <= total_usd <= TARGET_MAX_USD,
        },
        "verified_ft_meta_assets": assets,
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    if write_receipt is not None:
        write_receipt.write_bytes(canonical_json_bytes(receipt))
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-spend dry-run stager for Meta Dec-9 HALO Co-Entry #2.")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Zero-spend dry-run staging (default).")
    parser.add_argument("--write-receipt", type=Path, default=None, help="Optional path to write dry-run receipt JSON.")
    args = parser.parse_args(argv)
    try:
        receipt = build_meta_dryrun_receipt(write_receipt=args.write_receipt)
    except StagingError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(receipt).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
