"""Submission readiness checker for HALO competition (`schema: 1`) staging repos."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Mapping

import yaml

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
VALID_GPUS = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
VALID_PARTNERS = frozenset({"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"})
VALID_TRACKS = frozenset(f"{p}-{m}" for p in ("opt", "ft") for m in ("gpt-oss", "gemma", "mistral", "inkling", "nemotron", "hf", "meta"))
TOP_KEYS = frozenset({
    "schema", "track", "partner_tracks", "title", "description", "base_commit", "run", "result",
    "optimization", "finetune", "partner", "final_review", "trajectories", "builds_on",
    "writeup", "artifacts", "agents", "notes", "limitations", "extra",
})
SECTION_KEYS: dict[str, frozenset[str]] = {
    "run": frozenset({"command", "config", "gpus", "hardware", "minutes"}),
    "result": frozenset({"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}),
    "optimization": frozenset({"category", "dataset", "subset", "dataset_reason", "post"}),
    "finetune": frozenset({"checkpoint", "recipe", "command", "dataset", "dataset_code", "generated_with", "eval_command", "eval_data", "post"}),
    "partner": frozenset({"used", "url", "video"}),
}
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HOME_PATH", re.compile("/" + r"home/")),
    ("INTERNAL_TRACK_ID", re.compile(r"\bTrack" + r"\s+S\d+\b")),
    ("INTERNAL_EXP_ID", re.compile(r"\bEXP" + r"-Q\d+")),
    ("INTERNAL_SOP_ID", re.compile(r"\bSOP" + r"-\d+\b")),
    ("INTERNAL_CS_ID", re.compile(r"\bCS" + r"-\d+\b")),
    ("INTERNAL_AUDIT_ID", re.compile(r"\bAUDIT" + r"-\d+")),
    ("INTERNAL_PORTAL_ID", re.compile(r"\bPortal" + r"\s+37[34]\b")),
    ("SECRET_GH", re.compile(r"\b(?:ghp|github_pat)" + r"_[A-Za-z0-9_]{12,}")),
    ("SECRET_HF", re.compile(r"\bhf" + r"_[A-Za-z0-9]{16,}")),
)
TEXT_EXTS = frozenset({".py", ".md", ".yaml", ".yml", ".toml", ".json", ".txt", ".sh", ".lean"})
WEIGHT_EXTS = frozenset({".safetensors", ".pt", ".pth", ".bin", ".gguf", ".ckpt", ".slqw", ".slgb", ".slhs", ".npy", ".npz", ".pkl"})


def validate_exact_schema_v1(payload: Mapping[str, Any], *, require_draft: bool = True) -> list[str]:
    """Validate exact `whitecircle/halo@competition` `schema: 1` keys and value types."""
    errs: list[str] = []
    if set(payload.keys()) != TOP_KEYS:
        errs.append(f"top-level key drift: {sorted(set(payload.keys()) ^ TOP_KEYS)}")
    if type(payload.get("schema")) is not int or payload.get("schema") != 1:
        errs.append(f"schema must be unquoted int 1, got {payload.get('schema')!r}")
    if payload.get("track") not in VALID_TRACKS:
        errs.append(f"invalid track: {payload.get('track')!r}")
    if not isinstance(payload.get("base_commit"), str) or not HEX40_RE.match(payload["base_commit"]):
        errs.append("base_commit must be 40-char lowercase hex")
    if type(payload.get("final_review")) is not bool or (require_draft and payload["final_review"]):
        errs.append("final_review must be boolean false in simulated staging")
    partners = payload.get("partner_tracks")
    if not isinstance(partners, list) or any(p not in VALID_PARTNERS for p in partners):
        errs.append(f"invalid partner_tracks: {partners!r}")
    for sec, expected in SECTION_KEYS.items():
        obj = payload.get(sec)
        if not isinstance(obj, Mapping) or set(obj.keys()) != expected:
            errs.append(f"section {sec} missing or key drift")
    run_s = payload.get("run") if isinstance(payload.get("run"), Mapping) else {}
    res_s = payload.get("result") if isinstance(payload.get("result"), Mapping) else {}
    ft_s = payload.get("finetune") if isinstance(payload.get("finetune"), Mapping) else {}
    if run_s.get("hardware") not in VALID_GPUS:
        errs.append(f"invalid run.hardware: {run_s.get('hardware')!r}")
    if type(run_s.get("gpus")) is not int or not (1 <= run_s["gpus"] <= 8):
        errs.append(f"run.gpus must be int in [1, 8], got {run_s.get('gpus')!r}")
    if type(run_s.get("minutes")) is not int or run_s["minutes"] > 30:
        errs.append(f"run.minutes must be int <= 30, got {run_s.get('minutes')!r}")
    if type(res_s.get("repeats")) is not int or res_s["repeats"] < 3 or type(res_s.get("seed")) is not int:
        errs.append("result.repeats (>=3) and result.seed must be unquoted ints")
    for k, v in (("run.command", run_s.get("command", "")), ("finetune.command", ft_s.get("command", "")), ("finetune.eval_command", ft_s.get("eval_command", ""))):
        if "pip install" in str(v):
            errs.append(f"{k} must not invoke pip install")
    if "--report_to=none" not in str(run_s.get("command", "")):
        errs.append("run.command must pass --report_to=none")
    extra_s = payload.get("extra")
    if not isinstance(extra_s, Mapping) or not isinstance(extra_s.get("model"), str) or not extra_s["model"].strip():
        errs.append("extra.model must be a non-empty quoted string")
    elif any(not isinstance(v, str) for v in extra_s.values()):
        errs.append("all values under extra must be quoted strings")
    return errs


def check_repo_readiness(repo_root: Path, yaml_path: Path, *, require_draft: bool = True) -> dict[str, Any]:
    """Run size, pip-free, exact-schema, hygiene, and forbidden-pattern checks."""
    errors: list[str] = []
    total_bytes, max_file_bytes, files_checked, weights_in_git = 0, 0, 0, 0
    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        if "__pycache__" in dirnames:
            errors.append(f"__pycache__ found under {dirpath}")
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(repo_root).as_posix()
            if fpath.is_symlink() or fname.lower().endswith(".pyc"):
                errors.append(f"forbidden symlink/bytecode: {rel}")
                continue
            if fpath.suffix.lower() in WEIGHT_EXTS:
                weights_in_git += 1
                errors.append(f"forbidden weight artifact in git: {rel}")
            raw = fpath.read_bytes()
            sz = len(raw)
            files_checked, total_bytes, max_file_bytes = files_checked + 1, total_bytes + sz, max(max_file_bytes, sz)
            if sz > MAX_FILE_BYTES:
                errors.append(f"file exceeds 10 MB ({sz} B): {rel}")
            if fpath.suffix.lower() in TEXT_EXTS:
                if b"\r" in raw:
                    errors.append(f"CRLF forbidden: {rel}")
                text = raw.decode("utf-8", errors="strict")
                is_sam_receipt_shard = rel.startswith("experiments/meta_sam31_firewall_scale/receipts/") and "_receipts_part" in fname
                for tag, pat in FORBIDDEN_PATTERNS:
                    # Immutable SAM-3.1 API receipt shards contain ASCII85-encoded mask blobs (random 4-byte ASCII tokens).
                    if tag == "INTERNAL_CS_ID" and is_sam_receipt_shard:
                        continue
                    if pat.search(text):
                        errors.append(f"forbidden pattern {tag} in {rel}")
    if total_bytes > MAX_TOTAL_BYTES:
        errors.append(f"total payload exceeds 100 MB ({total_bytes} B)")
    pyproj = repo_root / "pyproject.toml"
    if pyproj.is_file():
        deps = tomllib.loads(pyproj.read_text(encoding="utf-8")).get("project", {}).get("dependencies", [])
        if deps:
            errors.append(f"pyproject.toml must have 0 runtime pip dependencies, got {deps!r}")
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        errors.append("submission yaml must parse as a mapping")
    else:
        errors.extend(validate_exact_schema_v1(payload, require_draft=require_draft))
        cfg = str(payload.get("run", {}).get("config", ""))
        if cfg:
            cfg_path = repo_root / cfg
            if not cfg_path.is_file():
                errors.append(f"run.config path missing: {cfg}")
            else:
                cfg_doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                if not isinstance(cfg_doc, Mapping):
                    errors.append(f"run.config must parse as mapping: {cfg}")
                else:
                    extra_model = str(payload.get("extra", {}).get("model", "")).strip()
                    cfg_model = str(cfg_doc.get("model_id", "")).strip()
                    if extra_model and cfg_model and extra_model != cfg_model:
                        errors.append(f"model drift between extra.model ({extra_model!r}) and {cfg} ({cfg_model!r})")
    return {
        "passed": not errors,
        "files_checked": files_checked,
        "max_file_bytes": max_file_bytes,
        "total_bytes": total_bytes,
        "weights_in_git": weights_in_git,
        "readiness_scope": "structural_schema_and_manifest_parity_not_live_3seed_retrain",
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify HALO competition submission readiness.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--yaml", type=Path, default=None)
    parser.add_argument("--allow-final", action="store_true")
    args = parser.parse_args(argv)
    yaml_path = args.yaml or (args.repo / "simulated_submission" / "submission_ft_lean.yaml")
    report = check_repo_readiness(args.repo.resolve(), yaml_path.resolve(), require_draft=not args.allow_final)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
