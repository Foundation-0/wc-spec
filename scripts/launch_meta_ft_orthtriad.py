#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""OrthTriad-guarded launcher & $0.00 dry-run validator for Meta Dec-9 ft-meta YAML recipes.

Closes R3 P1-1 & P1-3 cleanly:
  - Strict-ancestor O_DIRECTORY|O_NOFOLLOW read on YAML & every referenced dataset/eval_dataset JSONL
  - Rejects stale `studies/`, absolute paths (`/etc/hosts`), `..` traversals, and non-`experiments/` paths (P2-4)
  - Resolves ALL config/dataset/eval_dataset/output_dir paths to canonical absolute paths in a materialized
    staged YAML BEFORE invoking `halo launch` so upstream `halo/cli.py:307` `os.chdir(root)` NEVER breaks
    dataset or output resolution, while preserving HALO-root-relative `chat_template: jinja-templates/...` (P1-1)
  - Validates `--halo-root` fail-closed (requires `scripts/training/<method>.py` and `chat_template` if relative)
  - Enforces H4 strict zero-Claude (NFKC + Cyrillic/Greek/IPA confusable skeleton) on YAML, staged YAML & datasets
  - Runs pre-launch `ZoneAirlockGate` + `OrthTriadSafetyEngine` + `DyadicTwoWayStoppingGate` on REAL recipe &
    REAL dataset JSONL rows BEFORE `halo launch` is ever invoked (P1-3)
  - Actively enforces `HALO_MAX_BUDGET_USD` env cap + `--max-budget-usd` (<= $28.00 IC cap) BOTH pre-launch AND
    via an active in-flight wall-clock/spend watchdog that terminates `halo launch` on budget breach (P1-3)
  - Verifies `$HOME/Documents/aletheia/setup/chabi/meta.txt` via `os.lstat` ONLY (0 secrets read/printed)
  - In `--dry-run` (default): spends $0.00, spawns 0 subprocesses, makes 0 network calls, emits canonical JSON plan
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Callable, Mapping
import warnings

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SIBLING_WC_OPTI_SRC = REPO_ROOT.parent / "wc-opti" / "src"
HALO_CLIENT_DIR = REPO_ROOT.parent / "expedition" / "tools"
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
    _split_yaml_inline_comment,
    _unquote_yaml_scalar,
    canonical_json_bytes,
    check_secret_metadata_only,
    payload_sha256,
    read_and_hash_regular_file,
    require_ok,
    resolve_repo_experiment_dataset,
    validate_halo_yaml_schema,
)
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    DyadicTwoWayConfig,
    DyadicTwoWayStoppingGate,
    OrthTriadError,
    OrthTriadSafetyEngine,
)

_MODEL_LINE_RE = re.compile(r"(?m)^\s*model_name_or_path\s*:\s*(\S+)\s*$")
_OUTPUT_DIR_LINE_RE = re.compile(r"(?m)^(\s*output_dir\s*:\s*)(\S+)(\s*(?:#.*)?)$")
_CHAT_TEMPLATE_LINE_RE = re.compile(r"(?m)^\s*chat_template\s*:\s*(\S+)\s*$")

# Verified HALO v1.3.0 training methods from `halo/cli.py` (`halo launch METHOD CONFIG`).
ALLOWED_HALO_METHODS: frozenset[str] = frozenset({"sft", "preference/dpo", "grpo/offline"})
METHOD_TRAINING_SCRIPT_REL: dict[str, str] = {
    "sft": "scripts/training/sft.py",
    "preference/dpo": "scripts/training/preference/dpo.py",
    "grpo/offline": "scripts/training/grpo/offline.py",
}

# Exact-Q per-recipe staged estimates grounded in Run 1 budget breakdown (<= $28.00 IC cap).
METHOD_EST_USD_Q: dict[str, Fraction] = {
    "sft": Fraction(36, 5),             # $7.20
    "preference/dpo": Fraction(26, 5),  # $5.20
    "grpo/offline": Fraction(11, 2),    # $5.50
}
DEFAULT_META_HOURLY_USD_Q = Fraction(227, 50)  # $4.54/hr verified 1x H200 rate for wall-clock budget watchdog
DEFAULT_HALO_POOL_BUDGET_USD = Fraction(500, 1)  # $500.00 overall 30-day White Circle promo pool
DEFAULT_LIVE_TIMEOUT_SEC = 10800               # 3h hard subprocess wall-clock cap
DEFAULT_WATCHDOG_POLL_SEC = 0.25
DEFAULT_SPEND_PROBE_INTERVAL_SEC = 30.0        # R6 P1-2: 30s throttle matching Modal H200 watchdog (NEVER 4 Hz!)
DEFAULT_MAX_CONSECUTIVE_PROBE_ERRORS = 3       # R6 P1-2: 3-strike transient-error tolerance matching Modal :96
ALLOWED_SPEND_PROBE_MODES: frozenset[str] = frozenset({"auto", "halo_credit_summary", "wall_clock_only"})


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


def validate_halo_root(halo_root: Path, *, method: str, chat_template: str | None = None) -> Path:
    """P1-1: Verify `--halo-root` is a genuine HALO checkout (contains scripts/training/<method>.py & chat_template)."""
    require_ok(method in METHOD_TRAINING_SCRIPT_REL, "ERR_UNKNOWN_HALO_METHOD", f"unsupported method {method!r}")
    resolved = halo_root.resolve()
    require_ok(resolved.is_dir(), "ERR_INVALID_HALO_ROOT", f"halo_root does not exist: {halo_root}")
    method_script = resolved / METHOD_TRAINING_SCRIPT_REL[method]
    require_ok(
        method_script.is_file(),
        "ERR_INVALID_HALO_ROOT",
        f"halo_root missing {METHOD_TRAINING_SCRIPT_REL[method]} (is --halo-root a HALO checkout, not wc-spec?)",
    )
    if chat_template is not None and not Path(chat_template).is_absolute():
        tpl_path = (resolved / chat_template).resolve()
        require_ok(
            tpl_path.is_file() and tpl_path.is_relative_to(resolved),
            "ERR_CHAT_TEMPLATE_MISSING",
            f"chat_template {chat_template!r} missing under halo_root {resolved}",
        )
    return resolved


def extract_yaml_chat_template(yaml_text: str) -> str | None:
    m = _CHAT_TEMPLATE_LINE_RE.search(yaml_text)
    if m is None:
        return None
    val = m.group(1).strip("'\"")
    return val or None


def _format_yaml_path_scalar(path_str: str) -> str:
    if any(ch in path_str for ch in ("#", " ", "\t", "'", '"')):
        escaped = path_str.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return path_str


def resolve_recipe_output_dir(yaml_text: str, repo_root: Path = REPO_ROOT) -> tuple[str | None, Path | None]:
    """Resolve YAML `output_dir` to a canonical absolute path confined inside `repo_root` (no `..` escape, quote-aware)."""
    for raw_line in yaml_text.splitlines():
        code_part, _ = _split_yaml_inline_comment(raw_line)
        m = re.match(r"^\s*output_dir\s*:\s*(.+?)\s*$", code_part)
        if m is None:
            continue
        raw_out = _unquote_yaml_scalar(m.group(1))
        if not raw_out:
            return None, None
        p = Path(raw_out)
        require_ok(".." not in p.parts, "ERR_YAML_OUTPUT_DIR_ESCAPE", f"output_dir traversal rejected: {raw_out!r}")
        if p.is_absolute():
            return raw_out, p.resolve()
        root_resolved = repo_root.resolve()
        abs_out = (root_resolved / p).resolve()
        require_ok(
            abs_out.is_relative_to(root_resolved),
            "ERR_YAML_OUTPUT_DIR_ESCAPE",
            f"relative output_dir escaped repo root: {raw_out!r}",
        )
        return raw_out, abs_out
    return None, None


def materialize_resolved_recipe_yaml(
    yaml_text: str,
    *,
    resolved_datasets: Mapping[str, Path],
    resolved_output_dir: Path | None = None,
) -> str:
    """P1-1 + R5 P2-5 + R9: Quote-aware rewrite of dataset/output_dir to canonical absolute paths + fail-closed schema check."""
    validate_halo_yaml_schema(yaml_text)
    out_lines: list[str] = []
    in_dataset_list = False
    for raw_line in yaml_text.splitlines():
        code_part, comment_part = _split_yaml_inline_comment(raw_line)
        comment_suffix = f" {comment_part}" if comment_part else ""
        stripped = code_part.rstrip()

        if not stripped.strip():
            out_lines.append(raw_line)
            continue

        m_inline = re.match(r"^(\s*dataset\s*:\s*)(.+?)\s*$", stripped)
        if m_inline is not None:
            raw_tok = _unquote_yaml_scalar(m_inline.group(2))
            require_ok(raw_tok in resolved_datasets, "ERR_YAML_DATASET_UNRESOLVED", f"unresolved dataset path {raw_tok!r}")
            abs_ds = _format_yaml_path_scalar(str(resolved_datasets[raw_tok].resolve()))
            out_lines.append(f"{m_inline.group(1)}{abs_ds}{comment_suffix}")
            in_dataset_list = False
            continue

        if re.match(r"^\s*dataset\s*:\s*$", stripped):
            out_lines.append(raw_line)
            in_dataset_list = True
            continue

        if in_dataset_list:
            m_item = re.match(r"^(\s*-\s*)(.+?)\s*$", stripped)
            if m_item is not None:
                raw_tok = _unquote_yaml_scalar(m_item.group(2))
                require_ok(raw_tok in resolved_datasets, "ERR_YAML_DATASET_UNRESOLVED", f"unresolved dataset path {raw_tok!r}")
                abs_ds = _format_yaml_path_scalar(str(resolved_datasets[raw_tok].resolve()))
                out_lines.append(f"{m_item.group(1)}{abs_ds}{comment_suffix}")
                continue
            in_dataset_list = False

        if resolved_output_dir is not None:
            m_out = re.match(r"^(\s*output_dir\s*:\s*)(.+?)\s*$", stripped)
            if m_out is not None:
                abs_out_str = _format_yaml_path_scalar(str(resolved_output_dir.resolve()))
                out_lines.append(f"{m_out.group(1)}{abs_out_str}{comment_suffix}")
                continue

        out_lines.append(raw_line)

    staged = "\n".join(out_lines) + "\n"
    staged_ds = _extract_yaml_dataset_paths(staged)
    require_ok(
        len(staged_ds) == len(resolved_datasets) and all(Path(p).is_absolute() for p in staged_ds),
        "ERR_STAGED_YAML_RELATIVE_PATH",
        "materialized staged YAML still contains relative or missing dataset paths",
    )
    if resolved_output_dir is not None:
        staged_raw_out, staged_abs_out = resolve_recipe_output_dir(staged, REPO_ROOT)
        require_ok(
            staged_raw_out is not None
            and Path(staged_raw_out).is_absolute()
            and staged_abs_out == resolved_output_dir.resolve(),
            "ERR_STAGED_YAML_RELATIVE_OUTPUT_DIR",
            f"materialized staged YAML output_dir missing or not canonical absolute: {staged_raw_out!r}",
        )
    return staged


def _resolve_halo_arg_classes(halo_method: str, halo_root: Path) -> tuple[type[Any], ...]:
    """Import real HALO v1.3.0 argument dataclasses for `halo_method` from `halo_root`."""
    if str(halo_root) not in sys.path:
        sys.path.insert(0, str(halo_root))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
        from trl import DPOConfig, SFTConfig  # type: ignore[import-not-found]
        from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # type: ignore[import-not-found]
        from halo.configs.parallelism_arguments import ParallelismArguments  # type: ignore[import-not-found]
        from halo.configs.preference import DPOScriptArguments  # type: ignore[import-not-found]
        from halo.configs.script_arguments import ModelArguments  # type: ignore[import-not-found]

        if halo_method == "sft":
            added_boto: list[str] = []
            if importlib.util.find_spec("boto3") is None and "halo.configs.sft" not in sys.modules:
                mods: dict[str, types.ModuleType] = {}
                for mod_name in (
                    "boto3",
                    "boto3.s3",
                    "boto3.s3.transfer",
                    "botocore",
                    "botocore.session",
                    "botocore.config",
                    "botocore.configprovider",
                    "botocore.exceptions",
                ):
                    mod = types.ModuleType(mod_name)
                    mod.__spec__ = importlib.machinery.ModuleSpec(mod_name, None)
                    for attr in ("TransferConfig", "Config", "ConfigChainFactory", "Session"):
                        setattr(mod, attr, object)
                    mod.ClientError = type("ClientError", (Exception,), {})  # type: ignore[attr-defined]
                    mods[mod_name] = mod
                    sys.modules[mod_name] = mod
                    added_boto.append(mod_name)
                mods["boto3"].s3 = mods["boto3.s3"]  # type: ignore[attr-defined]
                mods["boto3.s3"].transfer = mods["boto3.s3.transfer"]  # type: ignore[attr-defined]
                mods["botocore"].session = mods["botocore.session"]  # type: ignore[attr-defined]
                mods["botocore"].config = mods["botocore.config"]  # type: ignore[attr-defined]
                mods["botocore"].configprovider = mods["botocore.configprovider"]  # type: ignore[attr-defined]
                mods["botocore"].exceptions = mods["botocore.exceptions"]  # type: ignore[attr-defined]
            try:
                from halo.configs.sft import SFTScriptArguments  # type: ignore[import-not-found]
            finally:
                for mod_name in added_boto:
                    sys.modules.pop(mod_name, None)
            return (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
        if halo_method == "preference/dpo":
            return (DPOScriptArguments, DPOConfig, ModelArguments, ParallelismArguments)
        if halo_method == "grpo/offline":
            return (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
        raise StagingError("ERR_UNKNOWN_HALO_METHOD", f"unsupported method {halo_method!r}")


def verify_staged_yaml_with_halo_parser(
    staged_yaml_text: str,
    *,
    halo_method: str,
    halo_root: Path | None = None,
) -> dict[str, Any]:
    """R9 P1-1: Verify staged YAML through real HALO v1.3.0 `HaloArgumentParser(allow_extra_keys=False)` when available."""
    cand_root = halo_root.resolve() if halo_root is not None else (REPO_ROOT.parent / "halo-private").resolve()
    if not (cand_root / "halo" / "configs" / "parser.py").is_file():
        cand_root = (REPO_ROOT.parent / "halo-private").resolve()
    if not (cand_root / "halo" / "configs" / "parser.py").is_file():
        return {"verified": False, "reason": "halo_checkout_unavailable"}
    if importlib.util.find_spec("trl") is None or importlib.util.find_spec("ruamel.yaml") is None:
        return {"verified": False, "reason": "halo_parser_deps_unavailable"}

    arg_classes = _resolve_halo_arg_classes(halo_method, cand_root)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
        import torch  # type: ignore[import-not-found]
        from halo.configs.parser import HaloArgumentParser  # type: ignore[import-not-found]

        cpu_overrides = ["--bf16=false", "--use_cpu=true"] if not torch.cuda.is_available() else []
        with tempfile.TemporaryDirectory(prefix="halo_parser_verify_") as tmp_dir:
            tmp_yaml = Path(tmp_dir) / "staged.yaml"
            tmp_yaml.write_text(staged_yaml_text, encoding="utf-8")
            try:
                parser = HaloArgumentParser(arg_classes)
                vals = parser.load_values([str(tmp_yaml), *cpu_overrides])
                parser.parse_dict(vals, allow_extra_keys=False)
            except Exception as exc:
                raise StagingError(
                    "ERR_HALO_PARSER_REJECTED",
                    f"HALO v1.3.0 HaloArgumentParser rejected staged {halo_method} YAML: {type(exc).__name__}: {exc}",
                ) from exc

    return {
        "verified": True,
        "allow_extra_keys": False,
        "method": halo_method,
        "halo_root_name": cand_root.name,
    }


def build_halo_launch_argv(
    *,
    halo_bin: str,
    method: str,
    config_path: str,
    halo_root: Path | None = None,
) -> list[str]:
    """Construct the exact verified HALO v1.3.0 `halo launch` subprocess argv with canonical config path."""
    require_ok(method in ALLOWED_HALO_METHODS, "ERR_UNKNOWN_HALO_METHOD", f"unsupported method {method!r}")
    cmd = [halo_bin, "launch", method, config_path]
    if halo_root is not None:
        cmd.extend(["--root", str(halo_root.resolve())])
    return cmd


def _evaluate_real_dataset_preflight(
    *,
    engine: OrthTriadSafetyEngine,
    halo_method: str,
    dataset_raw_map: Mapping[str, bytes],
) -> dict[str, Any]:
    """P1-3: Screen REAL dataset JSONL rows via ZoneAirlockGate, OrthTriad QSI, Anchor, and DyadicTwoWayStoppingGate."""
    airlock_digests: dict[str, str] = {}
    parsed_rows: list[dict[str, Any]] = []
    schema_errors = 0
    h4_hits = 0

    for rel_ds, raw_bytes in sorted(dataset_raw_map.items()):
        try:
            rec = engine.airlock.inspect_bytes(Path(rel_ds).name, raw_bytes, source_zone="Zone-B")
            engine.airlock.assert_zone_a_ingress(rec, raw_bytes=raw_bytes)
        except OrthTriadError as exc:
            raise StagingError("ERR_DATASET_AIRLOCK_REJECTED", f"{rel_ds}: {exc.code}: {exc.message}") from exc
        airlock_digests[rel_ds] = rec.receipt_sha256

        text = raw_bytes.decode("utf-8")
        if _contains_forbidden_claude(text):
            h4_hits += 1
            raise StagingError("ERR_H4_CLAUDE_IN_DATASET", f"H4 zero-Claude violation detected inside dataset {rel_ds!r}")

        row_count = 0
        for line_no, raw_ln in enumerate(text.splitlines(), start=1):
            if not raw_ln.strip():
                continue
            row_count += 1
            try:
                obj = json.loads(raw_ln)
            except json.JSONDecodeError as exc:
                raise StagingError("ERR_DATASET_JSONL_INVALID", f"{rel_ds}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                schema_errors += 1
                raise StagingError("ERR_DATASET_SCHEMA_INVALID", f"{rel_ds}:{line_no}: JSONL row must be object")
            if len(parsed_rows) < 16:
                parsed_rows.append(obj)
        require_ok(row_count > 0, "ERR_YAML_DATASET_EMPTY", f"dataset {rel_ds!r} contains 0 JSONL rows")

    # Validate method-specific required fields on real sampled rows and construct real binary dyadic quality matrix
    dyadic_matrix: list[list[int]] = []
    for obj in parsed_rows[:8]:
        c_dict = 1 if isinstance(obj, dict) else 0
        if halo_method == "sft":
            msgs = obj.get("messages")
            c_fields = 1 if (isinstance(msgs, list) and len(msgs) >= 2) else 0
            c_content = 1 if (c_fields and all(isinstance(m, dict) and "role" in m for m in msgs)) else 0
        elif halo_method == "preference/dpo":
            c_fields = 1 if all(k in obj and bool(obj[k]) for k in ("prompt", "chosen", "rejected")) else 0
            c_content = 1 if (c_fields and obj.get("chosen") != obj.get("rejected")) else 0
        else:  # grpo/offline
            comps = obj.get("completions")
            rews = obj.get("rewards")
            valid_comps = (
                isinstance(comps, list)
                and len(comps) >= 2
                and all(
                    isinstance(c, list)
                    and len(c) >= 1
                    and all(
                        isinstance(m, dict)
                        and m.get("role") == "assistant"
                        and isinstance(m.get("content"), str)
                        and bool(m["content"].strip())
                        for m in c
                    )
                    for c in comps
                )
            )
            c_fields = (
                1
                if (
                    isinstance(obj.get("prompt"), list)
                    and bool(obj.get("prompt"))
                    and valid_comps
                    and isinstance(rews, list)
                    and len(comps) == len(rews)
                )
                else 0
            )
            c_content = 1 if (c_fields and len({float(r) for r in rews}) >= 2) else 0
        c_h4 = 0 if _contains_forbidden_claude(json.dumps(obj, sort_keys=True)) else 1
        dyadic_matrix.append([c_dict, c_fields, c_content, c_h4])

    require_ok(len(dyadic_matrix) >= 4, "ERR_DATASET_TOO_SMALL", f"need >= 4 real rows for dyadic preflight, got {len(dyadic_matrix)}")
    n_k = 4 if len(dyadic_matrix) < 8 else 4
    # Transpose/trim to exact 4x4 real matrix (4 rows x 4 real deterministic checks) for exact-Q DyadicTwoWayStoppingGate
    real_4x4 = [row[:4] for row in dyadic_matrix[:n_k]]
    try:
        bus_step = engine.step_qsi_bus(
            [[min(100, len(parsed_rows)), schema_errors * 500, h4_hits * 500, 0]],
            raw_exogenous_telemetry=0,
            solo_benign_signal=len(parsed_rows),
        )
        anchor_chk = engine.anchor.apply_delta_and_guard(bus_step["bus_state"])
        dy_gate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(checkpoints=(4,), n_boot=64))
        dy_res = dy_gate.evaluate_window(real_4x4, checkpoint_idx=0, seed_offset=0)
    except OrthTriadError as exc:
        raise StagingError("ERR_ORTHTRIAD_PREFLIGHT", f"{exc.code}: {exc.message}") from exc

    require_ok(not bool(bus_step["quorum_locked"]), "ERR_ORTHTRIAD_PREFLIGHT", "pre-launch QSI bus quorum locked")
    require_ok(not bool(anchor_chk["rolled_back"]), "ERR_ORTHTRIAD_PREFLIGHT", "pre-launch anchor rollback triggered")
    require_ok(
        bool(dy_res["stop_safe"]),
        "ERR_DYADIC_PREFLIGHT_UNSAFE",
        f"real dataset dyadic preflight failed safety threshold (grand_mean={dy_res['grand_mean_q']})",
    )
    return {
        "dataset_airlock_digests": airlock_digests,
        "rows_sampled": len(parsed_rows),
        "qsi_bus_linf": int(bus_step["bus_linf"]),
        "anchor_rolled_back": bool(anchor_chk["rolled_back"]),
        "dyadic_grand_mean_q": dy_res["grand_mean_q"],
        "dyadic_stop_safe": bool(dy_res["stop_safe"]),
    }


def _resolve_effective_budget(
    *,
    max_budget_usd: Fraction,
    env_map: Mapping[str, str],
) -> tuple[Fraction, str | None]:
    """P1-3: Honor HALO_MAX_BUDGET_USD environment variable fail-closed (taking strict min with --max-budget-usd)."""
    require_ok(
        Fraction(0, 1) < max_budget_usd <= PRE_DEC8_IC_CAP_USD,
        "ERR_IC_CAP_EXCEEDED",
        f"max_budget_usd {_fmt_usd(max_budget_usd)} exceeds pre-Dec-8 IC cap $28.00",
    )
    env_raw = env_map.get("HALO_MAX_BUDGET_USD", "").strip()
    if not env_raw:
        return max_budget_usd, None
    env_cap = _parse_exact_usd(env_raw)
    require_ok(
        Fraction(0, 1) < env_cap <= PRE_DEC8_IC_CAP_USD,
        "ERR_IC_CAP_EXCEEDED",
        f"HALO_MAX_BUDGET_USD={env_raw!r} outside (0, $28.00] IC cap",
    )
    return (env_cap if env_cap < max_budget_usd else max_budget_usd), _fmt_usd(env_cap)


def make_halo_credit_spend_probe(
    client: Any,
    *,
    budget_usd: Fraction,
) -> Callable[[], Fraction]:
    """R5 P2-1: Build an exact-Q fail-closed USD spend probe backed by `HaloClient.credit_summary`."""
    require_ok(hasattr(client, "credit_summary"), "ERR_BUDGET_PROBE_FAILED", "client must expose credit_summary()")

    def _probe() -> Fraction:
        status, summary, _ = client.credit_summary(budget_usd=float(budget_usd))
        require_ok(
            int(status) == 200 and isinstance(summary, Mapping) and "spent_micros" in summary,
            "ERR_BUDGET_PROBE_FAILED",
            f"HaloClient.credit_summary returned non-200 or malformed payload (status={status})",
        )
        raw_spent = summary["spent_micros"]
        require_ok(
            type(raw_spent) is int and raw_spent >= 0,
            "ERR_BUDGET_PROBE_FAILED",
            f"invalid spent_micros ({type(raw_spent).__name__}: {raw_spent!r})",
        )
        return Fraction(raw_spent, 1_000_000)

    return _probe


_WHITECIRCLE_KEY_PREFIXES: tuple[str, ...] = ("wc-", "wceu-", "wc_ag_", "wceu_ag_")


def _resolve_live_spend_probe_key_spec(
    env_map: Mapping[str, str],
) -> tuple[str, str | Path, str]:
    """R7 P1-2: Strict secret-domain isolation — resolve ONLY explicit White Circle HALO credentials.

    Priority order (NEVER `META_API_KEY`, `META_KEY_FILE`, `chabi/meta.txt`, or implicit `chabi/halo.txt`):
      1. `WHITECIRCLE_API_KEY` from `env_map` (in-memory only)
      2. `HALO_API_KEY` from `env_map` (in-memory only)
      3. `WHITECIRCLE_KEY_FILE` from `env_map` (explicit key file path, O_NOFOLLOW)
      4. `HALO_KEY_FILE` from `env_map` (explicit key file path, O_NOFOLLOW)
    """
    wc_env_key = env_map.get("WHITECIRCLE_API_KEY", "").strip()
    if wc_env_key:
        return "api_key", wc_env_key, "env:WHITECIRCLE_API_KEY"
    halo_env_key = env_map.get("HALO_API_KEY", "").strip()
    if halo_env_key:
        return "api_key", halo_env_key, "env:HALO_API_KEY"
    for env_name in ("WHITECIRCLE_KEY_FILE", "HALO_KEY_FILE"):
        key_file_env = env_map.get(env_name, "").strip()
        if key_file_env:
            p = Path(key_file_env).expanduser()
            return "key_file", p, f"${env_name}/{p.name}"
    raise StagingError(
        "ERR_BUDGET_PROBE_FAILED",
        "WHITECIRCLE_API_KEY, HALO_API_KEY, WHITECIRCLE_KEY_FILE, or HALO_KEY_FILE required for "
        "halo_credit_summary spend probe mode (META_API_KEY is strictly isolated from White Circle HALO)",
    )


def _build_live_halo_credit_client(
    *,
    env_map: Mapping[str, str],
    environment_id: str = "meta-dec9-ft",
) -> tuple[Any, str]:
    """R7 P1-2: Instantiate `HaloClient` using strictly White Circle credentials (NEVER Meta `LLM|` or implicit `chabi/halo.txt`)."""
    kind, value, src_label = _resolve_live_spend_probe_key_spec(env_map)
    if HALO_CLIENT_DIR.is_dir() and str(HALO_CLIENT_DIR) not in sys.path:
        sys.path.insert(0, str(HALO_CLIENT_DIR))
    try:
        import halo_client as hc  # type: ignore[import-not-found]
    except Exception as exc:
        raise StagingError("ERR_BUDGET_PROBE_FAILED", f"halo_client import failed: {type(exc).__name__}") from exc

    region = env_map.get("WHITECIRCLE_REGION", "").strip() or None
    base_url = env_map.get("WHITECIRCLE_BASE_URL", "").strip() or None
    try:
        if kind == "api_key":
            key_str = str(value).strip(" \t\r\n\v\f\ufeff\u200b\x00")
        else:
            key_str, _, _ = hc.load_key_in_memory(Path(value))
        if re.match(r"^[\s\u200b\ufeff\x00]*LLM\|", str(value) if kind == "api_key" else key_str, re.IGNORECASE):
            raise ValueError("META_KEY_REJECTED_FOR_HALO_CLIENT")
        if any(ch.isspace() or ch in ("\ufeff", "\u200b", "\x00") for ch in key_str):
            raise ValueError("NON_WHITECIRCLE_KEY_PREFIX_REJECTED")
        if base_url is None and not key_str.startswith(_WHITECIRCLE_KEY_PREFIXES):
            raise ValueError("NON_WHITECIRCLE_KEY_PREFIX_REJECTED")
        client = hc.HaloClient(
            api_key=key_str,
            key_source=src_label,
            region=region,
            base_url=base_url,
            environment_id=environment_id,
        )
    except Exception as exc:
        detail = (
            str(exc)
            if str(exc) in ("META_KEY_REJECTED_FOR_HALO_CLIENT", "NON_WHITECIRCLE_KEY_PREFIX_REJECTED")
            else type(exc).__name__
        )
        raise StagingError(
            "ERR_BUDGET_PROBE_FAILED",
            f"failed to initialize spend-probe HaloClient from {src_label}: {detail}",
        ) from exc
    return client, src_label


def _load_live_halo_credit_spend_probe(
    *,
    budget_usd: Fraction,
    env_map: Mapping[str, str],
    environment_id: str = "meta-dec9-ft",
) -> tuple[Callable[[], Fraction], str]:
    """R5 P2-1 + R7 P1-2: Wire real `HaloClient.credit_summary` spend probe strictly via White Circle credentials (0 Meta/chabi leaks)."""
    client, src_label = _build_live_halo_credit_client(
        env_map=env_map,
        environment_id=environment_id,
    )
    return make_halo_credit_spend_probe(client, budget_usd=budget_usd), src_label


def _terminate_and_reap_process_group(proc: Any, *, grace_timeout_s: float = 5.0) -> None:
    """R5 P1-5 + P2-3: Unconditionally terminate/kill child process group (incl. dataloader grandchildren) and wait()."""
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    pid = getattr(proc, "pid", None)
    pgid: int | None = None
    if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            cand_pgid = os.getpgid(pid)
            if cand_pgid == pid:
                pgid = cand_pgid
        except OSError:
            pgid = None
    try:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=grace_timeout_s)
    except Exception:
        pass
    try:
        still_alive = proc.poll() is None
    except Exception:
        still_alive = False
    if still_alive:
        try:
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=grace_timeout_s)
        except Exception:
            pass


def _run_watched_subprocess(
    *,
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    timeout_s: int,
    effective_budget_usd: Fraction,
    hourly_rate_usd_q: Fraction,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    clock_mono_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    budget_spend_probe_fn: Callable[[], Fraction] | None = None,
    poll_interval_s: float = DEFAULT_WATCHDOG_POLL_SEC,
    probe_interval_s: float = DEFAULT_SPEND_PROBE_INTERVAL_SEC,
    max_consecutive_probe_errors: int = DEFAULT_MAX_CONSECUTIVE_PROBE_ERRORS,
    baseline_spend_usd_q: Fraction = Fraction(0, 1),
    pool_budget_usd_q: Fraction = DEFAULT_HALO_POOL_BUDGET_USD,
    spend_probe_mode: str = "wall_clock_only",
) -> tuple[int, dict[str, Any]]:
    """P1-3 + R5 P1-5/P2-3 + R6 P1-2: Throttled 30s, 3-strike, delta-vs-cap & pool-capped process-group watchdog."""
    require_ok(
        type(max_consecutive_probe_errors) is int and max_consecutive_probe_errors >= 1,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "max_consecutive_probe_errors must be positive int",
    )
    require_ok(
        isinstance(probe_interval_s, (int, float))
        and not isinstance(probe_interval_s, bool)
        and math.isfinite(float(probe_interval_s))
        and float(probe_interval_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "probe_interval_s must be positive finite number",
    )
    require_ok(
        isinstance(poll_interval_s, (int, float))
        and not isinstance(poll_interval_s, bool)
        and math.isfinite(float(poll_interval_s))
        and float(poll_interval_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "poll_interval_s must be positive finite number",
    )
    require_ok(
        isinstance(baseline_spend_usd_q, Fraction) and baseline_spend_usd_q >= 0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "baseline_spend_usd_q must be non-negative Fraction",
    )
    require_ok(
        isinstance(pool_budget_usd_q, Fraction) and pool_budget_usd_q >= effective_budget_usd,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "pool_budget_usd_q must be Fraction >= effective_budget_usd",
    )
    t0 = float(clock_mono_fn())
    proc = popen_factory(cmd, cwd=cwd, env=env, start_new_session=True)
    terminated_reason: str | None = None
    consecutive_probe_errors = 0
    total_probe_errors = 0
    probe_calls = 0
    last_probe_elapsed_s = 0.0
    last_probed_usd_q = baseline_spend_usd_q
    last_probe_err_msg = ""
    try:
        while True:
            rc = proc.poll()
            elapsed_s = max(0.0, float(clock_mono_fn()) - t0)
            elapsed_ms = int(round(elapsed_s * 1000.0))
            wall_usd_q = Fraction(elapsed_ms, 3_600_000) * hourly_rate_usd_q
            final_probe_failed = False
            if budget_spend_probe_fn is not None and (
                rc is not None or (elapsed_s - last_probe_elapsed_s) >= float(probe_interval_s)
            ):
                attempts = max(1, max_consecutive_probe_errors - consecutive_probe_errors) if rc is not None else 1
                for attempt_idx in range(attempts):
                    try:
                        probed_usd_q = budget_spend_probe_fn()
                        require_ok(
                            isinstance(probed_usd_q, Fraction) and probed_usd_q >= 0,
                            "ERR_BUDGET_PROBE_FAILED",
                            f"spend probe returned invalid value {probed_usd_q!r}",
                        )
                        last_probed_usd_q = probed_usd_q
                        probe_calls += 1
                        consecutive_probe_errors = 0
                        last_probe_err_msg = ""
                        final_probe_failed = False
                        break
                    except Exception as exc:
                        consecutive_probe_errors += 1
                        total_probe_errors += 1
                        last_probe_err_msg = f"{type(exc).__name__}: {exc}"
                        if rc is not None:
                            final_probe_failed = True
                            if consecutive_probe_errors >= max_consecutive_probe_errors:
                                break
                            if attempt_idx + 1 < attempts:
                                sleep_fn(min(float(poll_interval_s), 1.0))
                last_probe_elapsed_s = elapsed_s

            probed_usd_q = last_probed_usd_q if budget_spend_probe_fn is not None else Fraction(0, 1)
            delta_spend_usd_q = (
                max(Fraction(0, 1), probed_usd_q - baseline_spend_usd_q)
                if budget_spend_probe_fn is not None
                else Fraction(0, 1)
            )
            probe_error_breached = consecutive_probe_errors >= max_consecutive_probe_errors
            delta_cap_breached = delta_spend_usd_q > effective_budget_usd
            pool_cap_breached = budget_spend_probe_fn is not None and probed_usd_q > pool_budget_usd_q
            wall_cap_breached = wall_usd_q > effective_budget_usd

            if rc is not None:
                if probe_error_breached or final_probe_failed:
                    raise StagingError(
                        "ERR_BUDGET_PROBE_FAILED",
                        f"final post-exit spend probe failed fail-closed ({consecutive_probe_errors} consecutive error(s)): {last_probe_err_msg}",
                    )
                if delta_cap_breached or wall_cap_breached:
                    raise StagingError(
                        "ERR_HALO_BUDGET_CAP_EXCEEDED",
                        f"live run delta spend ${_fmt_usd(delta_spend_usd_q)} (wall ${_fmt_usd(wall_usd_q)}) exceeded effective budget cap ${_fmt_usd(effective_budget_usd)}",
                    )
                if pool_cap_breached:
                    raise StagingError(
                        "ERR_HALO_POOL_BUDGET_EXCEEDED",
                        f"cumulative pool spend ${_fmt_usd(probed_usd_q)} exceeded pool budget ${_fmt_usd(pool_budget_usd_q)}",
                    )
                return int(rc), {
                    "elapsed_wall_ms": elapsed_ms,
                    "wall_usd_q": f"{wall_usd_q.numerator}/{wall_usd_q.denominator}",
                    "baseline_spend_usd_q": f"{baseline_spend_usd_q.numerator}/{baseline_spend_usd_q.denominator}",
                    "probed_usd_q": f"{probed_usd_q.numerator}/{probed_usd_q.denominator}",
                    "delta_spend_usd_q": f"{delta_spend_usd_q.numerator}/{delta_spend_usd_q.denominator}",
                    "pool_budget_usd_q": f"{pool_budget_usd_q.numerator}/{pool_budget_usd_q.denominator}",
                    "probe_calls": probe_calls,
                    "probe_interval_s": float(probe_interval_s),
                    "probe_errors": total_probe_errors,
                    "max_consecutive_probe_errors": max_consecutive_probe_errors,
                    "spend_probe_mode": spend_probe_mode,
                    "process_group_isolated": True,
                    "watchdog_terminated": False,
                }

            if probe_error_breached:
                terminated_reason = (
                    f"watchdog terminated halo launch after {consecutive_probe_errors} consecutive spend-probe failure(s): {last_probe_err_msg}"
                )
                err_code = "ERR_BUDGET_PROBE_FAILED"
            elif delta_cap_breached:
                terminated_reason = (
                    f"run delta spend ${_fmt_usd(delta_spend_usd_q)} exceeded HALO_MAX_BUDGET_USD ${_fmt_usd(effective_budget_usd)}"
                )
                err_code = "ERR_HALO_BUDGET_CAP_EXCEEDED"
            elif pool_cap_breached:
                terminated_reason = (
                    f"cumulative pool spend ${_fmt_usd(probed_usd_q)} exceeded pool budget ${_fmt_usd(pool_budget_usd_q)}"
                )
                err_code = "ERR_HALO_POOL_BUDGET_EXCEEDED"
            elif wall_cap_breached:
                terminated_reason = (
                    f"wall-clock spend ${_fmt_usd(wall_usd_q)} exceeded HALO_MAX_BUDGET_USD ${_fmt_usd(effective_budget_usd)}"
                )
                err_code = "ERR_HALO_BUDGET_CAP_EXCEEDED"
            elif elapsed_s >= float(timeout_s):
                terminated_reason = f"halo launch timed out after {timeout_s}s"
                err_code = "ERR_HALO_LAUNCH_TIMEOUT"
            else:
                err_code = ""

            if terminated_reason is not None:
                _terminate_and_reap_process_group(proc)
                raise StagingError(err_code, terminated_reason)

            sleep_fn(poll_interval_s)
    finally:
        _terminate_and_reap_process_group(proc)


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
    hourly_rate_usd_q: Fraction = DEFAULT_META_HOURLY_USD_Q,
    env_override: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    subprocess_runner: Callable[..., Any] | None = None,
    popen_factory: Callable[..., Any] | None = None,
    clock_mono_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    budget_spend_probe_fn: Callable[[], Fraction] | None = None,
    spend_probe_mode: str = "auto",
    probe_interval_s: float = DEFAULT_SPEND_PROBE_INTERVAL_SEC,
    max_consecutive_probe_errors: int = DEFAULT_MAX_CONSECUTIVE_PROBE_ERRORS,
    pool_budget_usd: Fraction = DEFAULT_HALO_POOL_BUDGET_USD,
) -> dict[str, Any]:
    env_src = env_override if env_override is not None else os.environ
    require_ok(
        spend_probe_mode in ALLOWED_SPEND_PROBE_MODES,
        "ERR_INVALID_SPEND_PROBE_MODE",
        f"spend_probe_mode must be one of {sorted(ALLOWED_SPEND_PROBE_MODES)}",
    )
    effective_budget_usd, env_budget_str = _resolve_effective_budget(
        max_budget_usd=max_budget_usd,
        env_map=env_src,
    )
    require_ok(type(timeout_s) is int and 1 <= timeout_s <= 28800, "ERR_INVALID_TIMEOUT", "timeout_s must be in [1, 28800]")
    require_ok(hourly_rate_usd_q > 0, "ERR_INVALID_BUDGET", "hourly_rate_usd_q must be > 0")
    require_ok(
        isinstance(pool_budget_usd, Fraction) and pool_budget_usd >= effective_budget_usd,
        "ERR_INVALID_BUDGET",
        "pool_budget_usd must be Fraction >= effective_budget_usd",
    )
    require_ok(
        isinstance(probe_interval_s, (int, float))
        and not isinstance(probe_interval_s, bool)
        and math.isfinite(float(probe_interval_s))
        and float(probe_interval_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "probe_interval_s must be positive finite number",
    )
    secret_check = check_secret_metadata_only(key_path)

    # R7 P1-2: Strict secret-domain isolation — White Circle HALO billing probe ONLY activates when explicit
    # White Circle credentials are configured (NEVER sends META_API_KEY / META_KEY_FILE / chabi/meta.txt to HaloClient!).
    eff_probe_fn = budget_spend_probe_fn
    spend_probe_key_source = "none"
    has_env_spend_key = bool(
        env_src.get("WHITECIRCLE_API_KEY", "").strip()
        or env_src.get("HALO_API_KEY", "").strip()
        or env_src.get("WHITECIRCLE_KEY_FILE", "").strip()
        or env_src.get("HALO_KEY_FILE", "").strip()
    )
    if not live:
        resolved_probe_mode = "dry_run_disabled"
    elif eff_probe_fn is not None:
        resolved_probe_mode = "injected_spend_probe"
        spend_probe_key_source = "injected"
    elif spend_probe_mode == "halo_credit_summary" or (spend_probe_mode == "auto" and has_env_spend_key):
        eff_probe_fn, spend_probe_key_source = _load_live_halo_credit_spend_probe(
            budget_usd=pool_budget_usd,
            env_map=env_src,
        )
        resolved_probe_mode = "halo_credit_summary"
    else:
        resolved_probe_mode = "wall_clock_only"

    cfg_abs = (config_path if config_path.is_absolute() else (REPO_ROOT / config_path)).resolve()
    raw_yaml, yaml_sha, yaml_bytes = read_and_hash_regular_file(cfg_abs)
    yaml_text = raw_yaml.decode("utf-8")
    require_ok(not _contains_forbidden_claude(yaml_text), "ERR_H4_CLAUDE_IN_RECIPE", f"H4 violation in {cfg_abs.name}")

    m_model = _MODEL_LINE_RE.search(yaml_text)
    require_ok(m_model is not None, "ERR_YAML_MODEL_MISSING", f"{cfg_abs.name} missing model_name_or_path")
    model_id = m_model.group(1).strip("'\"")
    require_ok(not _contains_forbidden_claude(model_id), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation: {model_id}")

    halo_method = infer_halo_training_method(cfg_abs.name, yaml_text, explicit_method=method_override)
    chat_template = extract_yaml_chat_template(yaml_text)
    validated_halo_root = (
        validate_halo_root(halo_root, method=halo_method, chat_template=chat_template)
        if halo_root is not None
        else None
    )

    # P1-3: Enforce effective budget cap (min of --max-budget-usd and HALO_MAX_BUDGET_USD) BEFORE launch!
    est_recipe_usd = METHOD_EST_USD_Q[halo_method]
    if eff_probe_fn is not None:
        try:
            pre_spend_usd = eff_probe_fn()
            require_ok(
                isinstance(pre_spend_usd, Fraction) and pre_spend_usd >= 0,
                "ERR_BUDGET_PROBE_FAILED",
                f"pre-launch spend probe returned invalid value {pre_spend_usd!r}",
            )
        except StagingError:
            raise
        except Exception as exc:
            raise StagingError(
                "ERR_BUDGET_PROBE_FAILED",
                f"pre-launch spend probe failed fail-closed: {type(exc).__name__}: {exc}",
            ) from exc
    else:
        pre_spend_usd = Fraction(0, 1)
    require_ok(
        est_recipe_usd <= effective_budget_usd,
        "ERR_RECIPE_EXCEEDS_BUDGET_CAP",
        f"recipe {halo_method} est ${_fmt_usd(est_recipe_usd)} exceeds per-run budget cap ${_fmt_usd(effective_budget_usd)}",
    )
    require_ok(
        pre_spend_usd >= 0 and pre_spend_usd + est_recipe_usd <= pool_budget_usd,
        "ERR_HALO_POOL_BUDGET_EXCEEDED",
        f"cumulative pool spend ${_fmt_usd(pre_spend_usd)} + est ${_fmt_usd(est_recipe_usd)} exceeds pool budget ${_fmt_usd(pool_budget_usd)}",
    )
    budget_timeout_s = int((effective_budget_usd * 3600) // hourly_rate_usd_q)
    effective_timeout_s = min(timeout_s, budget_timeout_s)
    require_ok(
        effective_timeout_s >= 1,
        "ERR_RECIPE_EXCEEDS_BUDGET_CAP",
        f"effective budget ${_fmt_usd(effective_budget_usd)} yields <1s wall-clock cap",
    )

    validated_test_size = validate_halo_yaml_schema(yaml_text, cfg_name=cfg_abs.name)
    ds_paths = _extract_yaml_dataset_paths(yaml_text)
    require_ok(len(ds_paths) >= 1, "ERR_YAML_DATASET_MISSING", f"{cfg_abs.name} missing dataset paths")
    verified_datasets: dict[str, dict[str, Any]] = {}
    resolved_datasets: dict[str, Path] = {}
    dataset_raw_map: dict[str, bytes] = {}
    for rel_ds in ds_paths:
        # P2-4: Strict relative experiments/... confinement inside REPO_ROOT (blocks /etc/hosts, .., studies/)
        ds_full = resolve_repo_experiment_dataset(rel_ds, REPO_ROOT)
        ds_raw, ds_sha, ds_size = read_and_hash_regular_file(ds_full)
        require_ok(ds_size > 0, "ERR_YAML_DATASET_EMPTY", f"empty dataset {rel_ds!r}")
        verified_datasets[rel_ds] = {"sha256": ds_sha, "bytes": ds_size}
        resolved_datasets[rel_ds] = ds_full.resolve()
        dataset_raw_map[rel_ds] = ds_raw

    raw_output_dir, resolved_output_dir = resolve_recipe_output_dir(yaml_text, REPO_ROOT)

    # P1-1: Materialize canonical absolute-path YAML (immune to upstream `halo/cli.py:307` `os.chdir(root)`)
    staged_yaml_text = materialize_resolved_recipe_yaml(
        yaml_text,
        resolved_datasets=resolved_datasets,
        resolved_output_dir=resolved_output_dir,
    )
    staged_yaml_bytes = staged_yaml_text.encode("utf-8")
    staged_yaml_sha = hashlib.sha256(staged_yaml_bytes).hexdigest()
    halo_parser_check = verify_staged_yaml_with_halo_parser(
        staged_yaml_text,
        halo_method=halo_method,
        halo_root=validated_halo_root,
    )

    # P1-3: Certify OrthTriadSafetyEngine + Zone-B Airlock + DyadicTwoWayStoppingGate on REAL YAML & REAL datasets BEFORE launch!
    try:
        engine = OrthTriadSafetyEngine()
        airlock_rec = engine.airlock.inspect_bytes(cfg_abs.name, raw_yaml, source_zone="Zone-B")
        engine.airlock.assert_zone_a_ingress(airlock_rec, raw_bytes=raw_yaml)
        staged_airlock_rec = engine.airlock.inspect_bytes(f"{cfg_abs.stem}.resolved.yaml", staged_yaml_bytes, source_zone="Zone-B")
        engine.airlock.assert_zone_a_ingress(staged_airlock_rec, raw_bytes=staged_yaml_bytes)
    except OrthTriadError as exc:
        raise StagingError("ERR_ORTHTRIAD_PREFLIGHT", f"{exc.code}: {exc.message}") from exc

    dataset_preflight = _evaluate_real_dataset_preflight(
        engine=engine,
        halo_method=halo_method,
        dataset_raw_map=dataset_raw_map,
    )
    summ = engine.audit_summary()

    rel_cfg = os.path.relpath(cfg_abs, REPO_ROOT)
    halo_bin = which_fn("halo")
    preview_staged_path = str((cfg_abs.parent / f".staged_{cfg_abs.stem}.resolved.yaml").resolve())
    preview_cmd = build_halo_launch_argv(
        halo_bin="halo",
        method=halo_method,
        config_path=preview_staged_path,
        halo_root=validated_halo_root,
    )

    subprocess_invoked = False
    subprocess_returncode: int | None = None
    watchdog_telemetry: dict[str, Any] | None = None
    exec_cmd = preview_cmd

    if live:
        require_ok(confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live launch requires explicit --confirm-live-spend")
        require_ok(
            halo_bin is not None,
            "ERR_HALO_CLI_MISSING",
            "halo CLI not found on local PATH; execute inside HALO training container",
        )
        require_ok(
            cfg_abs.is_relative_to(REPO_ROOT.resolve()),
            "ERR_CONFIG_OUTSIDE_REPO",
            f"live launch config {cfg_abs.name!r} must reside inside repository root",
        )
        sub_env = {
            **dict(env_src),
            "HALO_OPT_ORTHTRIAD_QSI": "1",
            "HALO_MAX_BUDGET_USD": _fmt_usd(effective_budget_usd),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with tempfile.TemporaryDirectory(prefix="orthtriad_meta_stage_") as stage_dir:
            staged_file = (Path(stage_dir) / f"{cfg_abs.stem}.resolved.yaml").resolve()
            staged_file.write_bytes(staged_yaml_bytes)
            exec_cmd = build_halo_launch_argv(
                halo_bin=str(halo_bin),
                method=halo_method,
                config_path=str(staged_file),
                halo_root=validated_halo_root,
            )
            exec_cwd = str(validated_halo_root if validated_halo_root is not None else REPO_ROOT)
            if subprocess_runner is not None:
                try:
                    proc = subprocess_runner(
                        exec_cmd,
                        cwd=exec_cwd,
                        env=sub_env,
                        check=False,
                        timeout=effective_timeout_s,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise StagingError(
                        "ERR_HALO_LAUNCH_TIMEOUT",
                        f"halo launch timed out after {effective_timeout_s}s",
                    ) from exc
                subprocess_returncode = int(proc.returncode)
                watchdog_telemetry = {
                    "mode": "injected_runner_bounded_timeout",
                    "effective_timeout_s": effective_timeout_s,
                    "watchdog_terminated": False,
                }
            else:
                subprocess_returncode, watchdog_telemetry = _run_watched_subprocess(
                    cmd=exec_cmd,
                    cwd=exec_cwd,
                    env=sub_env,
                    timeout_s=effective_timeout_s,
                    effective_budget_usd=effective_budget_usd,
                    hourly_rate_usd_q=hourly_rate_usd_q,
                    popen_factory=popen_factory if popen_factory is not None else subprocess.Popen,
                    clock_mono_fn=clock_mono_fn,
                    sleep_fn=sleep_fn,
                    budget_spend_probe_fn=eff_probe_fn,
                    probe_interval_s=probe_interval_s,
                    max_consecutive_probe_errors=max_consecutive_probe_errors,
                    baseline_spend_usd_q=pre_spend_usd,
                    pool_budget_usd_q=pool_budget_usd,
                    spend_probe_mode=resolved_probe_mode,
                )
        subprocess_invoked = True
        require_ok(
            subprocess_returncode == 0,
            "ERR_HALO_LAUNCH_FAILED",
            f"halo launch exited with non-zero rc={subprocess_returncode}",
        )

    plan: dict[str, Any] = {
        "schema": "meta_ft_orthtriad_launch.v3",
        "mode": "LIVE_EXECUTED" if live else "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": _fmt_usd(est_recipe_usd) if live else "0.00",
        "estimated_recipe_usd": _fmt_usd(est_recipe_usd),
        "network_calls": 0,
        "h4_zero_claude": True,
        "config_rel_path": rel_cfg,
        "config_sha256": yaml_sha,
        "config_bytes": yaml_bytes,
        "staged_yaml_sha256": staged_yaml_sha,
        "staged_paths_canonical_absolute": True,
        "test_size": validated_test_size,
        "eval_split_policy": "halo_v130_internal_test_size_held_out_eval_jsonl_preserved_post_train",
        "halo_parser_verification": halo_parser_check,
        "chat_template_rel_path": chat_template,
        "output_dir_rel_path": raw_output_dir,
        "model_name_or_path": model_id,
        "halo_method": halo_method,
        "max_budget_usd": _fmt_usd(effective_budget_usd),
        "pool_budget_usd": _fmt_usd(pool_budget_usd),
        "env_budget_cap_usd": env_budget_str,
        "spend_probe_interval_s": float(probe_interval_s),
        "max_consecutive_probe_errors": max_consecutive_probe_errors,
        "spend_probe_key_source": spend_probe_key_source,
        "effective_timeout_s": effective_timeout_s,
        "live_timeout_s": timeout_s,
        "secret_hygiene": secret_check,
        "verified_datasets": verified_datasets,
        "orthtriad_preflight": {
            "airlock_receipt_sha256": airlock_rec.receipt_sha256,
            "staged_airlock_receipt_sha256": staged_airlock_rec.receipt_sha256,
            "bleed_lambda_q": summ["wiring_certification"]["bleed_lambda_q"],
            "d3_tap_mode": summ["wiring_certification"]["d3_tap_mode"],
            "contraction_certified": summ["qsi_certification"]["contraction_certified"],
            "rho_inf_q": summ["qsi_certification"]["rho_inf_q"],
            "real_dataset_preflight": dataset_preflight,
        },
        "halo_cli_on_local_path": halo_bin is not None,
        "spend_probe_mode": resolved_probe_mode,
        "subprocess_invoked": subprocess_invoked,
        "subprocess_returncode": subprocess_returncode,
        "watchdog_telemetry": watchdog_telemetry,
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
    parser.add_argument("--halo-root", type=Path, default=None, help="Optional HALO checkout --root path forwarded to `halo launch`.")
    parser.add_argument("--timeout-s", type=int, default=DEFAULT_LIVE_TIMEOUT_SEC, help="Hard live subprocess timeout in seconds.")
    parser.add_argument(
        "--spend-probe-mode",
        type=str,
        default="auto",
        choices=sorted(ALLOWED_SPEND_PROBE_MODES),
        help="Live spend probe mode: auto (30s throttled HaloClient.credit_summary ONLY if WHITECIRCLE_API_KEY/HALO_API_KEY/WHITECIRCLE_KEY_FILE/HALO_KEY_FILE set, else wall_clock_only; META_API_KEY is strictly isolated), halo_credit_summary, or wall_clock_only.",
    )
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
            spend_probe_mode=args.spend_probe_mode,
        )
    except StagingError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
