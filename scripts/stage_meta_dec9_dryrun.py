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
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FT_META_DIR = REPO_ROOT / "experiments" / "meta_sam31_firewall_scale" / "halo_ft_meta"
ORACLE_DIR = REPO_ROOT / "experiments" / "dec05_orthtriad_oracle_lock"
DEFAULT_META_KEY = Path.home() / "Documents" / "aletheia" / "setup" / "chabi" / "meta.txt"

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

_CLAUDE_RE = re.compile(r"(?i)\b(?:claude|anthropic)\b")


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


def sha256_regular_file(path: Path) -> tuple[str, int]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise StagingError("ERR_ASSET_OPEN", f"failed O_NOFOLLOW open on {path.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "ERR_ASSET_NOT_REGULAR", f"{path.name} not regular file")
        h = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
        return h.hexdigest(), total
    finally:
        os.close(fd)


def check_secret_metadata_only(key_path: Path) -> dict[str, Any]:
    """Check secret file existence, regular type, non-empty size, and 0o600 mode via lstat ONLY."""
    try:
        st = os.lstat(os.fspath(key_path))
    except OSError as exc:
        raise StagingError("ERR_SECRET_MISSING", f"secret file missing: {exc}") from exc
    require_ok(stat.S_ISREG(st.st_mode), "ERR_SECRET_NOT_REGULAR", "meta.txt must be a regular file (no symlinks)")
    mode = stat.S_IMODE(st.st_mode)
    require_ok(mode == 0o600, "ERR_SECRET_PERMS", f"meta.txt mode must be 0o600, got {oct(mode)}")
    require_ok(st.st_size > 0, "ERR_SECRET_EMPTY", "meta.txt must be non-empty")
    return {
        "logical_path": "$HOME/Documents/aletheia/setup/chabi/meta.txt",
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

    # Verify all ft-meta assets and H4 zero-Claude compliance
    assets: dict[str, dict[str, Any]] = {}
    for fname in REQUIRED_FT_FILES:
        fpath = FT_META_DIR / fname
        digest, size_b = sha256_regular_file(fpath)
        if fname.endswith(".yaml"):
            text = fpath.read_text(encoding="utf-8")
            require_ok(_CLAUDE_RE.search(text) is None, "ERR_H4_CLAUDE_IN_RECIPE", f"Claude token found in {fname}")
        assets[fname] = {"sha256": digest, "bytes": size_b}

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
        require_ok(_CLAUDE_RE.search(m) is None, "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation: {m}")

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
            "bleed_lambda_q": "0/1",
            "d3_tap_mode": "pre_quench_exogenous",
            "zone_b_cross_gain_q": "0/1",
            "zone_b_max_bytes": 10 * 1024 * 1024,
            "oracle_lock_bundle_present": (ORACLE_DIR / "VerifyAxioms.lean").is_file(),
        },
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
