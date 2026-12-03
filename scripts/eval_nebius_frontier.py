"""Nebius Token Factory Frontier Ceiling Evaluator on 120 Fresh Pure-Init Lean 4.36.0 Theorems.

Reads the Nebius API key strictly in memory from `NEBIUS_API_KEY` env var or `--api-key-file`
(`utf-8-sig`), NEVER prints or serializes credentials, and verifies every completion live
through Lean 4.36.0 (`R1-R5` + `#print axioms` + `14/14` adversarial R5 self-check).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, benchmark_fingerprint, generate_multiseed_benchmark
from wc_spec.eval.model_eval import build_chat_messages, evaluate_condition_live_lean, verify_r5_oracle_selfcheck

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast": (0.20, 0.80),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (0.60, 2.40),
    "zai-org/GLM-5.4": (0.60, 2.20),
    "openai/gpt-oss-120b": (0.20, 0.60),
}
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _load_api_key(key_file: Path | None) -> str:
    env_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_file is None:
        raise RuntimeError("Set NEBIUS_API_KEY or pass --api-key-file")
    raw = key_file.read_text(encoding="utf-8-sig").strip()
    line = next((ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")), "")
    if "=" in line and not line.startswith("v1."):
        line = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not line:
        raise RuntimeError("Nebius API key is empty")
    return line


def _call_one(
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
    timeout_sec: int = 90,
    max_retries: int = 4,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": model_id, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload).encode("utf-8")
    last_err = ""
    for attempt in range(max_retries):
        req = urllib.request.Request(
            f"{NEBIUS_BASE_URL}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "wc-spec-scale-ladder/1.0",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            ch = data["choices"][0]
            msg = ch.get("message", {})
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            return {
                "ok": True,
                "content": _THINK_TAG_RE.sub("", content).strip(),
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "latency_sec": round(dt, 3),
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt + 1 < max_retries:
                time.sleep(min(15.0, 1.5 * (2**attempt)))
                continue
            break
    return {
        "ok": False,
        "content": "",
        "finish_reason": f"error:{last_err}",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_sec": 0.0,
    }


def evaluate_nebius_model(
    api_key: str,
    problems: list[Any],
    model_id: str,
    *,
    tag: str,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
    api_workers: int = 8,
    lean_workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results_by_tid: dict[str, dict[str, Any]] = {}

    def _run_task(prob: Any) -> tuple[str, dict[str, Any]]:
        msgs = build_chat_messages(prob.task.theorem_signature, context=prob.task.prelude_code)
        return prob.task.task_id, _call_one(api_key, model_id, msgs, max_tokens=max_tokens, extra_body=extra_body)

    with ThreadPoolExecutor(max_workers=api_workers) as pool:
        for fut in as_completed([pool.submit(_run_task, p) for p in problems]):
            tid, res = fut.result()
            results_by_tid[tid] = res

    api_wall_sec = round(time.perf_counter() - t0, 2)
    prompt_toks = sum(r["prompt_tokens"] for r in results_by_tid.values())
    comp_toks = sum(r["completion_tokens"] for r in results_by_tid.values())
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_id, (0.50, 2.00))
    est_cost_usd = round((prompt_toks / 1e6) * in_rate + (comp_toks / 1e6) * out_rate, 4)

    completions = {p.task.task_id: [results_by_tid[p.task.task_id]["content"]] for p in problems}
    lean_metrics = evaluate_condition_live_lean(
        problems, completions, condition_name=f"nebius_{tag}", max_workers=lean_workers
    )
    return {
        "model_id": model_id,
        "tag": tag,
        "provider": "Nebius Token Factory",
        "decoding": {"temperature": 0.0, "max_tokens": max_tokens, "extra_body": extra_body or {}},
        "api_telemetry": {
            "api_wall_sec": api_wall_sec,
            "ok_calls": sum(1 for r in results_by_tid.values() if r["ok"]),
            "total_calls": len(problems),
            "empty_outputs": sum(1 for r in results_by_tid.values() if not r["content"].strip()),
            "length_truncated": sum(1 for r in results_by_tid.values() if r["finish_reason"] == "length"),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "output_tok_per_sec_wall": round(comp_toks / max(1e-6, api_wall_sec), 1),
            "pricing_usd_per_1m_in_out": [in_rate, out_rate],
            "estimated_cost_usd": est_cost_usd,
        },
        "lean_metrics": lean_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Nebius TF frontier ceiling on 120 Pure-Init Lean 4.36.0 tasks.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path, default=None)
    parser.add_argument("--api-workers", type=int, default=8)
    parser.add_argument("--lean-workers", type=int, default=8)
    args = parser.parse_args()

    api_key = _load_api_key(args.api_key_file)
    problems = generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10)
    fp = benchmark_fingerprint(problems)
    specs = [
        {
            "model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
            "tag": "deepseek_v4_1_flash_nothink",
            "max_tokens": 512,
            "extra_body": {"chat_template_kwargs": {"thinking": False, "enable_thinking": False}},
        },
        {"model_id": "zai-org/GLM-5.4", "tag": "glm_5_4_thinking", "max_tokens": 2560, "extra_body": {}},
    ]

    model_reports: list[dict[str, Any]] = []
    total_cost = 0.0
    for sp in specs:
        rep = evaluate_nebius_model(
            api_key,
            problems,
            sp["model_id"],
            tag=sp["tag"],
            max_tokens=sp["max_tokens"],
            extra_body=sp["extra_body"],
            api_workers=args.api_workers,
            lean_workers=args.lean_workers,
        )
        total_cost += rep["api_telemetry"]["estimated_cost_usd"]
        model_reports.append(rep)

    r5 = verify_r5_oracle_selfcheck()
    if not r5["all_caught"]:
        raise RuntimeError(f"R5 selfcheck failed: {r5}")

    out_payload = {
        "schema": "wc_spec.nebius_frontier_ceiling.v1",
        "benchmark_fingerprint_sha256": fp,
        "seeds": list(DEFAULT_EVAL_SEEDS),
        "total_theorems": len(problems),
        "total_estimated_cost_usd": round(total_cost, 4),
        "r5_oracle_selfcheck": {
            "caught": r5["caught"],
            "total_attacks": r5["total_attacks"],
            "false_passes": r5["false_passes"],
            "kernel_tripwires_caught": sum(1 for t in r5["kernel_direct_tripwires"] if t["caught"]),
            "kernel_tripwires_total": len(r5["kernel_direct_tripwires"]),
            "all_caught": r5["all_caught"],
        },
        "models": model_reports,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
