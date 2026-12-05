#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""OrthTriad-guarded launcher & $0.00 dry-run validator for Meta Dec-9 ft-meta YAML recipes.

Closes P1-1 & P2-4 by validating every ft-meta recipe (SFT LoRA, DPO, Offline-GRPO) fail-closed
and invoking the REAL verified HALO v1.3.0 CLI (`halo launch <METHOD> <CONFIG>`) in `--live`:
  - Strict-ancestor O_DIRECTORY|O_NOFOLLOW read on YAML & every referenced dataset/eval_dataset JSONL
  - Rejects stale `studies/`, absolute paths (`/etc/hosts`), `..` traversals, and non-`experiments/` paths
  - Enforces H4 strict zero-Claude (NFKC + Cyrillic/Greek confusable skeleton) on YAML recipe & target model
  - Screens YAML through `wc_opti.orthtriad_qsi_gate.ZoneAirlockGate` + certifies `OrthTriadSafetyEngine`
  - Verifies `$HOME/Documents/aletheia/setup/chabi/meta.txt` via `os.lstat` ONLY (0 secrets read/printed)
  - Enforces exact-Q pre-Dec-8 IC cap (`<= $28.00`) and per-recipe cost <= `--max-budget-usd`
  - In `--dry-run` (default): spends $0.00, spawns 0 subprocesses, makes 0 network calls, emits canonical JSON plan
  - In `--live --confirm-live-spend`: invokes REAL `subprocess.run([halo_bin, "launch", method, rel_cfg, ...])`
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable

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
    resolve_repo_experiment_dataset,
)
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    OrthTriadError,
    OrthTriadSafetyEngine,
)

_MODEL_LINE_RE = re.compile(r"(?m)^\s*model_name_or_path\s*:\s*(\S+)\s*$")

# Verified HALO v1.3.0 training methods from `halo/cli.py` (`halo launch METHOD CONFIG`).
ALLOWED_HALO_METHODS: frozenset[str] = frozenset({"sft", "preference/dpo", "grpo/offline"})

# Exact-Q per-recipe staged estimates grounded in Run 1 budget breakdown (<= $28.00 IC cap).
METHOD_EST_USD_Q: dict[str, Fraction] = {
    "sft": Fraction(36, 5),             # $7.20
    "preference/dpo": Fraction(26, 5),  # $5.20
    "grpo/offline": Fraction(11, 2),    # $5.50
}
DEFAULT_LIVE_TIMEOUT_SEC = 10800  # 3h hard subprocess wall-clock cap


def _parse_exact_usd(raw: str) -> Fraction:
    s = raw.strip()
    require_ok(bool(re.fullmatch(r"\d+(?:\.\d{1,4})?", s)), "ERR_INVALID_BUDGET", f"invalid USD amount {raw!r}")
    if "." in s:
        whole, frac = s.split(".", 1)
        scale = 10 ** len(frac)
        return Fraction(int(whole) * scale + int(frac), scale)
    return Fraction(int(s), 1)


def infer_halo_training_method(config_name: str, yaml_text: str, explicit_method: str | None = None) -> str:
    """Resolve the verified HALO v1.3.0 `halo launch` method for a validated ft-meta YAML recipe."""
    if explicit_method is not None:
        m = explicit_method.strip()
        require_ok(
            m in ALLOWED_HALO_METHODS,
            "ERR_UNKNOWN_HALO_METHOD",
            f"method {m!r} must be one of {sorted(ALLOWED_HALO_METHODS)}",
        )
        return m
    low_name = config_name.lower()
    if "offline_grpo" in low_name or re.search(r"(?m)^\s*initial_min_log_prob\s*:", yaml_text) is not None:
        return "grpo/offline"
    if "dpo" in low_name or (
        re.search(r"(?m)^\s*beta\s*:", yaml_text) is not None
        and re.search(r"(?m)^\s*loss_type\s*:\s*sigmoid\b", yaml_text) is not None
    ):
        return "preference/dpo"
    if "sft" in low_name or re.search(r"(?m)^\s*train_on_completions_only\s*:", yaml_text) is not None:
        return "sft"
    raise StagingError(
        "ERR_UNKNOWN_HALO_METHOD",
        f"cannot infer verified HALO launch method from {config_name!r}; pass --method explicitly",
    )


def build_halo_launch_argv(
    *,
    halo_bin: str,
    method: str,
    config_rel_path: str,
    halo_root: Path | None = None,
) -> list[str]:
    """Construct the exact verified HALO v1.3.0 `halo launch` subprocess argv."""
    require_ok(method in ALLOWED_HALO_METHODS, "ERR_UNKNOWN_HALO_METHOD", f"unsupported method {method!r}")
    cmd = [halo_bin, "launch", method, config_rel_path]
    if halo_root is not None:
        cmd.extend(["--root", str(halo_root)])
    return cmd


def validate_and_stage_ft_meta_launch(
    *,
    config_path: Path,
    max_budget_usd: Fraction = PRE_DEC8_IC_CAP_USD,
    key_path: Path = DEFAULT_META_KEY,
    live: bool = False,
    confirm_live_spend: bool = False,
    method_override: str | None = None,
    halo_root: Path | None = None,
    timeout_s: int = DEFAULT_LIVE_TIMEOUT_SEC,
    which_fn: Callable[[str], str | None] = shutil.which,
    subprocess_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    require_ok(
        Fraction(0, 1) < max_budget_usd <= PRE_DEC8_IC_CAP_USD,
        "ERR_IC_CAP_EXCEEDED",
        f"max_budget_usd {_fmt_usd(max_budget_usd)} exceeds pre-Dec-8 IC cap $28.00",
    )
    require_ok(type(timeout_s) is int and 1 <= timeout_s <= 28800, "ERR_INVALID_TIMEOUT", "timeout_s must be in [1, 28800]")
    secret_check = check_secret_metadata_only(key_path)

    cfg_abs = config_path if config_path.is_absolute() else (REPO_ROOT / config_path)
    raw_yaml, yaml_sha, yaml_bytes = read_and_hash_regular_file(cfg_abs)
    yaml_text = raw_yaml.decode("utf-8")
    require_ok(not _contains_forbidden_claude(yaml_text), "ERR_H4_CLAUDE_IN_RECIPE", f"H4 violation in {cfg_abs.name}")

    m_model = _MODEL_LINE_RE.search(yaml_text)
    require_ok(m_model is not None, "ERR_YAML_MODEL_MISSING", f"{cfg_abs.name} missing model_name_or_path")
    model_id = m_model.group(1).strip("'\"")
    require_ok(not _contains_forbidden_claude(model_id), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation: {model_id}")

    halo_method = infer_halo_training_method(cfg_abs.name, yaml_text, explicit_method=method_override)
    est_recipe_usd = METHOD_EST_USD_Q[halo_method]
    require_ok(
        est_recipe_usd <= max_budget_usd,
        "ERR_RECIPE_EXCEEDS_BUDGET_CAP",
        f"recipe {halo_method} est ${_fmt_usd(est_recipe_usd)} exceeds --max-budget-usd ${_fmt_usd(max_budget_usd)}",
    )

    ds_paths = _extract_yaml_dataset_paths(yaml_text)
    require_ok(len(ds_paths) >= 2, "ERR_YAML_DATASET_MISSING", f"{cfg_abs.name} missing dataset/eval_dataset paths")
    verified_datasets: dict[str, dict[str, Any]] = {}
    for rel_ds in ds_paths:
        # P2-4: Strict relative experiments/... confinement inside REPO_ROOT (blocks /etc/hosts, .., studies/)
        ds_full = resolve_repo_experiment_dataset(rel_ds, REPO_ROOT)
        _, ds_sha, ds_size = read_and_hash_regular_file(ds_full)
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
    halo_bin = which_fn("halo")
    preview_cmd = build_halo_launch_argv(
        halo_bin="halo",
        method=halo_method,
        config_rel_path=rel_cfg,
        halo_root=halo_root,
    )

    subprocess_invoked = False
    subprocess_returncode: int | None = None
    exec_cmd = preview_cmd

    if live:
        require_ok(confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live launch requires explicit --confirm-live-spend")
        require_ok(
            halo_bin is not None,
            "ERR_HALO_CLI_MISSING",
            "halo CLI not found on local PATH; execute inside HALO training container",
        )
        require_ok(
            cfg_abs.resolve().is_relative_to(REPO_ROOT.resolve()),
            "ERR_CONFIG_OUTSIDE_REPO",
            f"live launch config {cfg_abs.name!r} must reside inside repository root",
        )
        exec_cmd = build_halo_launch_argv(
            halo_bin=str(halo_bin),
            method=halo_method,
            config_rel_path=rel_cfg,
            halo_root=halo_root,
        )
        sub_env = {
            **os.environ,
            "HALO_OPT_ORTHTRIAD_QSI": "1",
            "HALO_MAX_BUDGET_USD": _fmt_usd(max_budget_usd),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        runner = subprocess_runner if subprocess_runner is not None else subprocess.run
        try:
            proc = runner(
                exec_cmd,
                cwd=str(REPO_ROOT),
                env=sub_env,
                check=False,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise StagingError("ERR_HALO_LAUNCH_TIMEOUT", f"halo launch timed out after {timeout_s}s") from exc
        subprocess_invoked = True
        subprocess_returncode = int(proc.returncode)
        require_ok(
            subprocess_returncode == 0,
            "ERR_HALO_LAUNCH_FAILED",
            f"halo launch exited with non-zero rc={subprocess_returncode}",
        )

    plan: dict[str, Any] = {
        "schema": "meta_ft_orthtriad_launch.v2",
        "mode": "LIVE_EXECUTED" if live else "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": _fmt_usd(est_recipe_usd) if live else "0.00",
        "estimated_recipe_usd": _fmt_usd(est_recipe_usd),
        "network_calls": 0,
        "h4_zero_claude": True,
        "config_rel_path": rel_cfg,
        "config_sha256": yaml_sha,
        "config_bytes": yaml_bytes,
        "model_name_or_path": model_id,
        "halo_method": halo_method,
        "max_budget_usd": _fmt_usd(max_budget_usd),
        "live_timeout_s": timeout_s,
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
        "subprocess_invoked": subprocess_invoked,
        "subprocess_returncode": subprocess_returncode,
        "container_command": exec_cmd,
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
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=sorted(ALLOWED_HALO_METHODS),
        help="Optional explicit HALO v1.3.0 launch method override.",
    )
    parser.add_argument("--halo-root", type=Path, default=None, help="Optional --root path forwarded to `halo launch`.")
    parser.add_argument("--timeout-s", type=int, default=DEFAULT_LIVE_TIMEOUT_SEC, help="Hard live subprocess timeout in seconds.")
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
            method_override=args.method,
            halo_root=args.halo_root,
            timeout_s=args.timeout_s,
        )
    except StagingError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
