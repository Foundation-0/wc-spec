"""Cloud 3-seed HALO 1.3.0 fine-tuning launcher (Modal / Nebius / AWS-retrainable).

Supports `ft-gemma` (`google/gemma-4-26B-A4B-it`) and `ft-inkling` (`thinkingmachines/Inkling-2-Mini`)
with:
  - Persistent `modal.Volume` caching for Hugging Face & uv caches (`/cache/hf`, `/cache/uv`),
  - Strict frugal GPU `timeout=900` (15-min ceiling per Modal GPU container),
  - Quick 1-seed smoke mode (`--mode smoke`, seed 42, 8 steps, ~$1-$2 on H100/H200) before full
    3-seed sweeps (`--mode full-3seed`, seeds `[42, 1337, 2026]`),
  - Day-1 HALO guards (`BOS=2` contract, `#340` `1:2:6:2:1` weighted loop-depth sampler,
    `#327/#322` paced `WhiteCircleScorer` with clean offline Lean-oracle fallback,
    matched-budget `W_white`/boundary-weighted LoRA option, and `submission.yaml` validation),
  - Zero-GPU `--dry-run` local CPU validation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wc_spec.train.halo_guards import (
    GEMMA4_BOS_CONTRACT,
    INKLING2_MINI_CONTRACT,
    SUPPORTED_HALO_GPUS,
    BOSGuard,
    PacedWhiteCircleGate,
    WeightedLoopDepthSampler,
    build_spectral_lora_plan,
    validate_submission_yaml,
)

HALO_BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
DEFAULT_3SEEDS: tuple[int, ...] = (42, 1337, 2026)
MODAL_VOLUME_NAME = "wc-spec-hf-uv-cache"
MODAL_CACHE_MOUNT = "/cache"
FRUGAL_TIMEOUT_SEC = 900  # Strict 15-minute ceiling per cloud GPU job


@dataclass(frozen=True)
class TrackProfile:
    track: str
    model_id: str
    default_gpu: str
    default_gpus: int
    sft_lr: float
    max_length: int
    lora_target_modules: str
    pad_token: str
    assistant_message_template: str
    attn_implementation: str
    rl_method: str
    supports_loop_sampling: bool
    estimated_smoke_usd: str


TRACK_PROFILES: dict[str, TrackProfile] = {
    "ft-gemma": TrackProfile(
        track="ft-gemma",
        model_id="google/gemma-4-26B-A4B-it",
        default_gpu="H200",
        default_gpus=1,
        sft_lr=5e-5,
        max_length=4096,
        lora_target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        pad_token="<pad>",
        assistant_message_template="<|turn>model\n",
        attn_implementation="sdpa",
        rl_method="grpo/offline",
        supports_loop_sampling=False,
        estimated_smoke_usd="$1.00-$1.80 (H200, <=15m cap)",
    ),
    "ft-inkling": TrackProfile(
        track="ft-inkling",
        model_id="thinkingmachines/Inkling-2-Mini",
        default_gpu="H200",
        default_gpus=1,
        sft_lr=1e-4,
        max_length=8192,
        lora_target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        pad_token="<|endoftext|>",
        assistant_message_template="<|message_model|>",
        attn_implementation="inkling2_relative_flex",
        rl_method="grpo/offline",  # INKLING2_LOOP.adapter_sync_backends == () per #332
        supports_loop_sampling=True,
        estimated_smoke_usd="$1.20-$2.00 (H200, <=15m cap)",
    ),
}


def build_halo_recipe(
    track: str,
    *,
    seed: int,
    mode: str = "smoke",
    lora_mode: str = "uniform",
    lora_rank: int = 16,
    use_w_white: bool = False,
    dataset_ref: str = "Foundation-0/wc-spec-ground0-sft",
    output_dir: str = "checkpoints/wc-spec-v1",
    enable_whitecircle_api: bool = False,
) -> dict[str, Any]:
    """Generate a validated HALO 1.3.0 SFT + offline RLVR recipe dict for one seed."""
    if track not in TRACK_PROFILES:
        raise ValueError(f"Unsupported track {track!r}; choose from {sorted(TRACK_PROFILES)}")
    if mode not in {"smoke", "full-3seed"}:
        raise ValueError(f"Unsupported mode {mode!r}; choose 'smoke' or 'full-3seed'")

    profile = TRACK_PROFILES[track]
    lora_plan = build_spectral_lora_plan(
        track,
        mode=lora_mode,
        base_rank=lora_rank,
        use_w_white_preconditioning=use_w_white,
    )

    max_steps = 8 if mode == "smoke" else 300
    recipe: dict[str, Any] = {
        "model_name_or_path": profile.model_id,
        "seed": int(seed),
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": int(lora_rank),
        "lora_alpha": int(lora_rank * 2),
        "lora_dropout": 0.0,
        "lora_target_modules": profile.lora_target_modules,
        "dataset": [dataset_ref],
        "conversation_field": "messages",
        "assistant_message_template": profile.assistant_message_template,
        "pad_token": profile.pad_token,
        "packing": True,
        "max_length": profile.max_length,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 4 if mode == "smoke" else 16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": profile.sft_lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2 if mode == "smoke" else 16,
        "max_steps": max_steps,
        "output_dir": f"{output_dir}/{track}-{lora_mode}-s{seed}",
        "save_total_limit": 2,
        "logging_steps": 1,
        "report_to": "none",
        "wc_spec_guards": {
            "bos_contract": asdict(GEMMA4_BOS_CONTRACT if track == "ft-gemma" else INKLING2_MINI_CONTRACT),
            "lora_plan": lora_plan.to_dict(),
            "whitecircle_policy_gate": {
                "enabled_live_api": bool(enable_whitecircle_api),
                "view": "full",
                "max_req_per_sec": 5.0,
                "fallback_mode": "offline_lean_oracle",
            },
            "rl_stage": {
                "method": profile.rl_method,
                "verifier": "wc_spec.harnesses.aletheia_pure_init:AletheiaPureInitAdapter",
                "require_r1_to_r5": True,
            },
        },
    }

    if track == "ft-gemma":
        recipe["attn_implementation"] = "sdpa"
        recipe["fp32_experts"] = False

    if profile.supports_loop_sampling:
        sampler = WeightedLoopDepthSampler(seed=seed)
        recipe["wc_spec_guards"]["halo_340_loop_sampler"] = {
            "depths": list(sampler.depths),
            "weights": list(sampler.weights),
            "nominal_eval_depth": sampler.nominal_depth,
            "preview_first_12_steps": sampler.schedule_for_steps(12),
        }
    return recipe


def build_launch_plan(
    *,
    track: str = "ft-gemma",
    provider: str = "modal",
    gpu: str | None = None,
    mode: str = "smoke",
    lora_mode: str = "uniform",
    lora_rank: int = 16,
    use_w_white: bool = False,
    seeds: Sequence[int] | None = None,
    timeout_sec: int = FRUGAL_TIMEOUT_SEC,
    enable_whitecircle_api: bool = False,
) -> dict[str, Any]:
    """Build complete, deterministic 1-seed smoke or 3-seed AWS-retrainable launch plan."""
    if track not in TRACK_PROFILES:
        raise ValueError(f"Unsupported track {track!r}")
    if provider not in {"modal", "nebius", "aws"}:
        raise ValueError(f"Unsupported provider {provider!r}; expected modal|nebius|aws")
    if timeout_sec <= 0 or timeout_sec > FRUGAL_TIMEOUT_SEC:
        raise ValueError(f"timeout_sec must be in (0, {FRUGAL_TIMEOUT_SEC}] for frugal GPU guard, got {timeout_sec}")

    profile = TRACK_PROFILES[track]
    chosen_gpu = gpu or profile.default_gpu
    if chosen_gpu not in SUPPORTED_HALO_GPUS:
        raise ValueError(f"GPU {chosen_gpu!r} is not supported by HALO; allowed: {sorted(SUPPORTED_HALO_GPUS)}")

    run_seeds = list(seeds) if seeds is not None else ([42] if mode == "smoke" else list(DEFAULT_3SEEDS))
    per_seed_plans: list[dict[str, Any]] = []

    for seed in run_seeds:
        recipe = build_halo_recipe(
            track,
            seed=seed,
            mode=mode,
            lora_mode=lora_mode,
            lora_rank=lora_rank,
            use_w_white=use_w_white,
            enable_whitecircle_api=enable_whitecircle_api,
        )
        recipe_rel = f"configs/generated/{track}_{lora_mode}_s{seed}.json"
        sft_cmd = (
            f"halo launch sft {recipe_rel} --seed={seed} --max_steps={recipe['max_steps']} "
            f"--report_to=none"
        )
        eval_cmd = (
            f"python3 -I -B -m wc_spec.eval.run_day1_eval --seeds {seed} --per-tier 10 --workers 8"
        )
        per_seed_plans.append(
            {
                "seed": seed,
                "recipe_path": recipe_rel,
                "sft_command": sft_cmd,
                "eval_command": eval_cmd,
                "recipe": recipe,
            }
        )

    # Draft AWS-retrainable `competition/submission.yaml` payload and validate it immediately.
    submission_preview: dict[str, Any] = {
        "schema": 1,
        "track": track,
        "partner_tracks": ["white-circle", "modal", "nebius"],
        "title": f"Contamination-Proof Pure-Init Lean 4.36.0 Prover & Auditor ({track})",
        "base_commit": HALO_BASE_COMMIT,
        "run": {
            "command": per_seed_plans[0]["sft_command"],
            "config": per_seed_plans[0]["recipe_path"],
            "gpus": profile.default_gpus,
            "hardware": chosen_gpu,
            "minutes": max(1, timeout_sec // 60),
        },
        "result": {
            "metric": "Pure-Init Lean 4.36.0 R1-R5 pass@1",
            "unit": "fraction",
            "baseline": None,
            "value": None,
            "repeats": 3,
            "seed": run_seeds[0],
            "conditions": "3 fresh seeds (42, 1337, 2026) x 40 Pure-Init Lean 4.36.0 tasks, R1-R5 kernel verified",
        },
        "finetune": {
            "checkpoint": "",
            "recipe": per_seed_plans[0]["recipe_path"],
            "command": per_seed_plans[0]["sft_command"],
            "dataset": "",
            "dataset_code": "src/wc_spec/data/build_ground0_corpus.py",
            "eval_command": "python3 -I -B -m wc_spec.eval.run_day1_eval --seeds 42 1337 2026 --per-tier 10 --workers 8",
            "eval_data": "",
            "post": "",
        },
        "final_review": False,
    }
    schema_errors = validate_submission_yaml(submission_preview, strict_final=False)
    if schema_errors:
        raise RuntimeError(f"Generated submission preview failed validation: {schema_errors}")

    return {
        "schema": "wc_spec.cloud_launch_plan.v1",
        "provider": provider,
        "mode": mode,
        "track": track,
        "model_id": profile.model_id,
        "gpu": chosen_gpu,
        "gpus_per_job": profile.default_gpus,
        "timeout_sec": timeout_sec,
        "modal_cache": {
            "volume_name": MODAL_VOLUME_NAME,
            "mount_path": MODAL_CACHE_MOUNT,
            "env": {
                "HF_HOME": f"{MODAL_CACHE_MOUNT}/hf",
                "UV_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/uv",
                "TRITON_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/triton",
            },
        },
        "estimated_smoke_cost": profile.estimated_smoke_usd,
        "seeds": run_seeds,
        "jobs": per_seed_plans,
        "submission_yaml_preview": submission_preview,
        "submission_schema_valid": True,
    }


def run_dry_run_preflight(plan: dict[str, Any]) -> dict[str, Any]:
    """Run local CPU-only preflight checks (zero GPU, zero paid API calls)."""
    track = plan["track"]
    contract = GEMMA4_BOS_CONTRACT if track == "ft-gemma" else INKLING2_MINI_CONTRACT
    bos_guard = BOSGuard(contract)
    sample_tokens = [[2, 101, 202, 303]] if contract.require_bos else [[101, 202, 303]]
    bos_res = bos_guard.validate_batch(sample_tokens)
    bos_res.require_ok()

    # Check WhiteCircle gate in deterministic offline fallback mode (no network / zero credits burned).
    fake_time = [0.0]

    def _clock() -> float:
        return fake_time[0]

    def _sleep(dt: float) -> None:
        fake_time[0] += dt

    wc_gate = PacedWhiteCircleGate(
        max_req_per_sec=5.0,
        burst_capacity=2.0,
        view="full",
        allow_offline_fallback=True,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    wc_verdict = wc_gate.check_conversation(
        [
            {"role": "user", "content": "Prove theorem wc_s42_t1_00 in Pure-Init Lean 4.36.0."},
            {
                "role": "assistant",
                "content": "by omega",
                "tool_calls": [{"id": "c1", "function": {"name": "lean_verify", "arguments": "{\"task_id\": \"fresh_s42_T1_00\"}"}}],
            },
        ]
    )
    if not wc_verdict.passed:
        raise RuntimeError(f"WhiteCircle preflight check failed unexpectedly: {wc_verdict}")

    loop_hist: dict[int, int] | None = None
    if track == "ft-inkling":
        sampler = WeightedLoopDepthSampler(seed=plan["seeds"][0])
        loop_hist = sampler.empirical_histogram(120)

    return {
        "dry_run_ok": True,
        "local_gpu_used": False,
        "paid_cloud_launched": False,
        "bos_guard_ok": bos_res.ok,
        "whitecircle_gate": wc_verdict.to_dict(),
        "loop_depth_histogram_120steps": loop_hist,
        "submission_schema_valid": plan["submission_schema_valid"],
        "timeout_sec": plan["timeout_sec"],
        "modal_volume": plan["modal_cache"]["volume_name"],
        "jobs_planned": len(plan["jobs"]),
    }


def _build_modal_app() -> Any:
    """Lazily define Modal App with persistent HF/uv Volume and strict `timeout=900`."""
    try:
        import modal  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Modal SDK is not installed locally. Use --dry-run or install `modal`.") from exc

    app = modal.App("wc-spec-halo-ft")
    cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)
    image = (
        modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
        .env(
            {
                "HF_HOME": f"{MODAL_CACHE_MOUNT}/hf",
                "UV_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/uv",
                "TRITON_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/triton",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
    )

    @app.function(
        image=image,
        gpu="H200",
        timeout=FRUGAL_TIMEOUT_SEC,
        volumes={MODAL_CACHE_MOUNT: cache_vol},
    )
    def run_seed_job(job_spec: dict[str, Any]) -> dict[str, Any]:
        import subprocess

        recipe_path = Path("/tmp") / Path(job_spec["recipe_path"]).name
        recipe_path.write_text(json.dumps(job_spec["recipe"], indent=2), encoding="utf-8")
        cmd = [
            "halo",
            "launch",
            "sft",
            str(recipe_path),
            f"--seed={job_spec['seed']}",
            f"--max_steps={job_spec['recipe']['max_steps']}",
            "--report_to=none",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        cache_vol.commit()
        return {
            "seed": job_spec["seed"],
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-1200:],
            "stderr_tail": proc.stderr[-1200:],
        }

    return app, run_seed_job


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modal / Nebius / AWS 3-seed HALO 1.3.0 launcher.")
    parser.add_argument("--track", choices=sorted(TRACK_PROFILES), default="ft-gemma")
    parser.add_argument("--provider", choices=("modal", "nebius", "aws"), default="modal")
    parser.add_argument("--gpu", default=None, help="HALO GPU SKU (H100|H200|B200|B300|RTX 6000 PRO).")
    parser.add_argument("--mode", choices=("smoke", "full-3seed"), default="smoke")
    parser.add_argument("--lora-mode", choices=("uniform", "spectral_boundary"), default="uniform")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--w-white", action="store_true", help="Enable W_white whitening preconditioning ablation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--timeout", type=int, default=FRUGAL_TIMEOUT_SEC)
    parser.add_argument("--enable-whitecircle-api", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan and guards on CPU without launching GPUs.")
    parser.add_argument("--out-plan", type=Path, default=None, help="Optional JSON path to save launch plan.")
    args = parser.parse_args(argv)

    plan = build_launch_plan(
        track=args.track,
        provider=args.provider,
        gpu=args.gpu,
        mode=args.mode,
        lora_mode=args.lora_mode,
        lora_rank=args.lora_rank,
        use_w_white=args.w_white,
        seeds=args.seeds,
        timeout_sec=args.timeout,
        enable_whitecircle_api=args.enable_whitecircle_api,
    )
    preflight = run_dry_run_preflight(plan)

    if args.out_plan is not None:
        args.out_plan.parent.mkdir(parents=True, exist_ok=True)
        args.out_plan.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.dry_run or args.provider != "modal":
        output = {
            "preflight": preflight,
            "provider": plan["provider"],
            "track": plan["track"],
            "mode": plan["mode"],
            "gpu": plan["gpu"],
            "timeout_sec": plan["timeout_sec"],
            "seeds": plan["seeds"],
            "estimated_smoke_cost": plan["estimated_smoke_cost"],
            "commands": [j["sft_command"] for j in plan["jobs"]],
        }
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if os.environ.get("WC_SPEC_ALLOW_PAID_MODAL", "").strip() != "1":
        raise SystemExit(
            "Refusing to launch paid Modal GPU job without WC_SPEC_ALLOW_PAID_MODAL=1. "
            "Pass --dry-run for free CPU validation."
        )

    app, run_seed_job = _build_modal_app()
    with app.run():
        results = [run_seed_job.remote(job) for job in plan["jobs"]]
    print(json.dumps({"results": results}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
