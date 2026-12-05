#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""OrthTriad-guarded launcher & $0.00 dry-run validator for Meta Dec-9 ft-meta YAML recipes.

Closes P1-8 by validating every ft-meta recipe (SFT LoRA, DPO, Offline-GRPO) fail-closed:
  - Strict-ancestor O_DIRECTORY|O_NOFOLLOW read on YAML & every referenced dataset/eval_dataset JSONL
  - Rejects stale `studies/` paths and enforces existing `experiments/` files
  - Enforces H4 strict zero-Claude on YAML recipe and target model
  - Screens YAML through `wc_opti.orthtriad_qsi_gate.ZoneAirlockGate` + certifies `OrthTriadSafetyEngine`
  - Verifies `$HOME/Documents/aletheia/setup/chabi/meta.txt` via `os.lstat` ONLY (0 secrets read/printed)
  - Enforces exact-Q pre-Dec-8 IC cap (`<= $28.00`)
  - In `--dry-run` (default): spends $0.00, makes 0 network calls, emits canonical JSON plan
  - In `--live`: requires explicit `--confirm-live-spend` AND container `halo` CLI on `$PATH`
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SIBLING_WC_OPTI_SRC = REPO_ROOT.parent / "wc-opti" / "src"
for _p in (SCRIPTS_DIR, SIBLING_WC_OPTI_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stage_meta_dec9_dryrun import (  # noqa: E402
    DEFAULT_META_KEY,
    PRE_DEC8_IC_CAP_USD,
    StagingError,
    _contains_forbidden_claude,
    _extract_yaml_dataset_paths,
    _fmt_usd,
    canonical_json_bytes,
    check_secret_metadata_only,
    payload_sha256,
    read_and_hash_regular_file,
    require_ok,
)
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    OrthTriadError,
    OrthTriadSafetyEngine,
)

_MODEL_LINE_RE = re.compile(r"(?m)^\s*model_name_or_path\s*:\s*(\S+)\s*$")


def _parse_exact_usd(raw: str) -> Fraction:
    s = raw.strip()
    require_ok(bool(re.fullmatch(r"\d+(?:\.\d{1,4})?", s)), "ERR_INVALID_BUDGET", f"invalid USD amount {raw!r}")
    if "." in s:
        whole, frac = s.split(".", 1)
        scale = 10 ** len(frac)
        return Fraction(int(whole) * scale + int(frac), scale)
    return Fraction(int(s), 1)


def validate_and_stage_ft_meta_launch(
    *,
    config_path: Path,
    max_budget_usd: Fraction = PRE_DEC8_IC_CAP_USD,
    key_path: Path = DEFAULT_META_KEY,
    live: bool = False,
    confirm_live_spend: bool = False,
) -> dict[str, Any]:
    require_ok(
        Fraction(0, 1) < max_budget_usd <= PRE_DEC8_IC_CAP_USD,
        "ERR_IC_CAP_EXCEEDED",
        f"max_budget_usd {_fmt_usd(max_budget_usd)} exceeds pre-Dec-8 IC cap $28.00",
    )
    secret_check = check_secret_metadata_only(key_path)

    cfg_abs = config_path if config_path.is_absolute() else (REPO_ROOT / config_path)
    raw_yaml, yaml_sha, yaml_bytes = read_and_hash_regular_file(cfg_abs)
    yaml_text = raw_yaml.decode("utf-8")
    require_ok(not _contains_forbidden_claude(yaml_text), "ERR_H4_CLAUDE_IN_RECIPE", f"H4 violation in {cfg_abs.name}")

    m_model = _MODEL_LINE_RE.search(yaml_text)
    require_ok(m_model is not None, "ERR_YAML_MODEL_MISSING", f"{cfg_abs.name} missing model_name_or_path")
    model_id = m_model.group(1).strip("'\"")
    require_ok(not _contains_forbidden_claude(model_id), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation: {model_id}")

    ds_paths = _extract_yaml_dataset_paths(yaml_text)
    require_ok(len(ds_paths) >= 2, "ERR_YAML_DATASET_MISSING", f"{cfg_abs.name} missing dataset/eval_dataset paths")
    verified_datasets: dict[str, dict[str, Any]] = {}
    for rel_ds in ds_paths:
        require_ok(not rel_ds.startswith("studies/"), "ERR_YAML_STALE_STUDIES_PATH", f"stale studies/ path {rel_ds!r}")
        _, ds_sha, ds_size = read_and_hash_regular_file(REPO_ROOT / rel_ds)
        require_ok(ds_size > 0, "ERR_YAML_DATASET_EMPTY", f"empty dataset {rel_ds!r}")
        verified_datasets[rel_ds] = {"sha256": ds_sha, "bytes": ds_size}

    # Certify OrthTriadSafetyEngine & screen YAML through Zone-B Airlock
    try:
        engine = OrthTriadSafetyEngine()
        airlock_rec = engine.airlock.inspect_bytes(cfg_abs.name, raw_yaml, source_zone="Zone-B")
        engine.airlock.assert_zone_a_ingress(airlock_rec, raw_bytes=raw_yaml)
        summ = engine.audit_summary()
    except OrthTriadError as exc:
        raise StagingError("ERR_ORTHTRIAD_PREFLIGHT", f"{exc.code}: {exc.message}") from exc

    rel_cfg = os.path.relpath(cfg_abs, REPO_ROOT)
    halo_bin = shutil.which("halo")
    if live:
        require_ok(confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live launch requires explicit --confirm-live-spend")
        require_ok(
            halo_bin is not None,
            "ERR_HALO_CLI_MISSING",
            "halo CLI not found on local PATH; execute inside HALO training container",
        )

    plan: dict[str, Any] = {
        "schema": "meta_ft_orthtriad_launch.v1",
        "mode": "LIVE_AUTHORIZED" if live else "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "network_calls": 0,
        "h4_zero_claude": True,
        "config_rel_path": rel_cfg,
        "config_sha256": yaml_sha,
        "config_bytes": yaml_bytes,
        "model_name_or_path": model_id,
        "max_budget_usd": _fmt_usd(max_budget_usd),
        "secret_hygiene": secret_check,
        "verified_datasets": verified_datasets,
        "orthtriad_preflight": {
            "airlock_receipt_sha256": airlock_rec.receipt_sha256,
            "bleed_lambda_q": summ["wiring_certification"]["bleed_lambda_q"],
            "d3_tap_mode": summ["wiring_certification"]["d3_tap_mode"],
            "contraction_certified": summ["qsi_certification"]["contraction_certified"],
            "rho_inf_q": summ["qsi_certification"]["rho_inf_q"],
        },
        "halo_cli_on_local_path": halo_bin is not None,
        "container_command": ["halo", "train", "--config", rel_cfg],
        "overall_pass": True,
    }
    plan["payload_sha256"] = payload_sha256(plan)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OrthTriad-guarded launcher for Meta Dec-9 ft-meta YAML recipes.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to ft-meta YAML recipe (relative to wc-spec root or absolute).",
    )
    parser.add_argument("--max-budget-usd", type=str, default="28.00", help="Hard USD budget cap (<= 28.00).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="Zero-spend pre-flight validation (default).")
    mode.add_argument("--live", action="store_true", help="Live execution (requires --confirm-live-spend + halo CLI).")
    parser.add_argument("--confirm-live-spend", action="store_true", help="Explicit PI live-spend authorization guard.")
    args = parser.parse_args(argv)
    try:
        cap = _parse_exact_usd(args.max_budget_usd)
        res = validate_and_stage_ft_meta_launch(
            config_path=args.config,
            max_budget_usd=cap,
            live=bool(args.live),
            confirm_live_spend=bool(args.confirm_live_spend),
        )
    except StagingError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
