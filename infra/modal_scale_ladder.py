"""Live Modal 1x H200 141GB Scale-Ladder Benchmark Runner (14B-31B Official HALO Models).

Executes strictly on remote Modal `mlabs` `1x H200` (`0` local GPU usage) inside the pinned
official White Circle HALO image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) using a
dedicated persistent Modal Volume (`wc-spec-scale-cache`) so downloaded BF16 weights stay
cached at `$0` re-download cost for Stage-3 `OfflineGRPO` + `P4` fine-tuning.
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

MODAL_VOLUME_NAME = "wc-spec-scale-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
HALO_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
H200_HOURLY_USD = 4.54
HARD_TIMEOUT_SEC = 1800

app = modal.App("wc-spec-scale-ladder-h200")
cache_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry(HALO_IMAGE_URI)
    .entrypoint([])
    .env({"PYTHONDONTWRITEBYTECODE": "1"})
)


def _check_gemma4_bos_strict(ids: list[int], vocab_size: int = 262_144) -> str | None:
    if not ids:
        return "empty token sequence"
    if ids[0] != 2:
        return f"missing leading BOS=2 (got {ids[0]})"
    if len(ids) >= 2 and ids[1] == 2:
        return "duplicate leading BOS=[2, 2]"
    for pos, tid in enumerate(ids):
        if tid < 0 or tid >= vocab_size:
            return f"token id {tid} out of [0, {vocab_size}) at pos {pos}"
        if pos > 0 and tid == 2:
            return f"stray mid-sequence BOS=2 at pos {pos}"
    return None


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "mem_used_mib": float(parts[2]),
            "mem_total_mib": float(parts[3]),
            "power_draw_w": float(parts[4]) if parts[4] not in ("", "[N/A]", "N/A") else None,
            "temp_c": float(parts[5]) if parts[5] not in ("", "[N/A]", "N/A") else None,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _query_nvml_energy_mj() -> int | None:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        energy_mj = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
        pynvml.nvmlShutdown()
        return energy_mj
    except Exception:
        return None


@app.cls(
    image=image,
    gpu="H200",
    timeout=HARD_TIMEOUT_SEC,
    scaledown_window=60,
    max_containers=1,
    volumes={MODAL_CACHE_MOUNT: cache_vol},
)
class ScaleLadderH200:
    @modal.enter()
    def setup(self) -> None:
        self._container_t0 = time.monotonic()
        self._model: Any = None
        self._tokenizer: Any = None
        self._active_model: str | None = None
        self._is_gemma4: bool = False
        self._eos_ids: list[int] = []
        self._runtime_info: dict[str, Any] = {}
        for sub in ("hf", "hf/hub", "uv", "triton", "checkpoints"):
            (Path(MODAL_CACHE_MOUNT) / sub).mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = f"{MODAL_CACHE_MOUNT}/hf"
        os.environ["HF_HUB_CACHE"] = f"{MODAL_CACHE_MOUNT}/hf/hub"
        os.environ["UV_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/uv"
        os.environ["TRITON_CACHE_DIR"] = f"{MODAL_CACHE_MOUNT}/triton"

    def _unload_model(self) -> None:
        import torch

        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._active_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    @modal.exit()
    def teardown(self) -> None:
        self._unload_model()

    def _render_and_check(self, items: list[dict[str, Any]]) -> tuple[list[str], int, int]:
        rendered_list: list[str] = []
        bos_checked = 0
        bos_violations = 0
        for item in items:
            msgs = item["messages"]
            try:
                rendered = self._tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if self._is_gemma4:
                ids = self._tokenizer(rendered, add_special_tokens=False)["input_ids"]
                err = _check_gemma4_bos_strict(ids)
                bos_checked += 1
                if err is not None:
                    bos_violations += 1
                    raise RuntimeError(f"BOSGuard violation on {item['task_id']}: {err}")
            rendered_list.append(rendered)
        return rendered_list, bos_checked, bos_violations

    def _generate_bucketed(
        self,
        items: list[dict[str, Any]],
        rendered_texts: list[str],
        *,
        batch_size: int,
        max_new_tokens: int,
        do_sample: bool,
        num_return_sequences: int = 1,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 64,
        seed: int = 42,
    ) -> tuple[dict[str, list[str]], int, float]:
        import torch

        t0 = time.monotonic()
        self._tokenizer.padding_side = "left"
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        indexed = sorted(range(len(items)), key=lambda i: len(rendered_texts[i]))
        out_map: dict[str, list[str]] = {}
        total_out_tokens = 0
        eos_set = set(self._eos_ids)
        pad_id = int(self._tokenizer.pad_token_id)

        with torch.inference_mode():
            for start in range(0, len(indexed), batch_size):
                chunk_idx = indexed[start : start + batch_size]
                batch_texts = [rendered_texts[i] for i in chunk_idx]
                enc = self._tokenizer(
                    batch_texts, return_tensors="pt", padding=True, add_special_tokens=False
                ).to("cuda")
                in_len = int(enc["input_ids"].shape[1])
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": pad_id,
                    "eos_token_id": self._eos_ids if len(self._eos_ids) > 1 else self._eos_ids[0],
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs.update(
                        {
                            "temperature": temperature,
                            "top_p": top_p,
                            "top_k": top_k,
                            "num_return_sequences": num_return_sequences,
                        }
                    )
                else:
                    gen_kwargs.update({"temperature": None, "top_p": None, "top_k": None})
                out = self._model.generate(**enc, **gen_kwargs)
                gen_tokens = out[:, in_len:]
                for row in gen_tokens.tolist():
                    n_tok = 0
                    for tid in row:
                        if tid == pad_id:
                            break
                        n_tok += 1
                        if tid in eos_set:
                            break
                    total_out_tokens += n_tok
                decoded = self._tokenizer.batch_decode(gen_tokens, skip_special_tokens=False)
                for b_pos, orig_i in enumerate(chunk_idx):
                    tid = items[orig_i]["task_id"]
                    out_map[tid] = list(decoded[b_pos * num_return_sequences : (b_pos + 1) * num_return_sequences])
                del enc, out, gen_tokens

        return out_map, total_out_tokens, round(time.monotonic() - t0, 2)

    @modal.method()
    def start_model_and_turn1(self, model_id: str, eval_prompts_json: str, cfg_json: str) -> str:
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._unload_model()
        t_model0 = time.monotonic()
        cfg = json.loads(cfg_json)
        tasks = json.loads(eval_prompts_json)["tasks"]
        smi_before = _query_nvidia_smi()

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

        hf_hub_cache = f"{MODAL_CACHE_MOUNT}/hf/hub"
        t_dl0 = time.monotonic()
        cache_hit = False
        try:
            local_dir = snapshot_download(
                repo_id=model_id,
                cache_dir=hf_hub_cache,
                local_files_only=True,
                ignore_patterns=["*.pt", "*.bin", "original/*"],
            )
            cache_hit = True
        except Exception:
            local_dir = snapshot_download(
                repo_id=model_id,
                cache_dir=hf_hub_cache,
                ignore_patterns=["*.pt", "*.bin", "original/*"],
            )
            cache_vol.commit()
        download_sec = round(time.monotonic() - t_dl0, 2)

        t_load0 = time.monotonic()
        e_start_mj = _query_nvml_energy_mj()
        raw_cfg = json.loads((Path(local_dir) / "config.json").read_text(encoding="utf-8"))
        is_gemma4 = "gemma4" in str(raw_cfg.get("model_type", "")).lower() or "gemma-4" in model_id.lower()
        self._is_gemma4 = is_gemma4

        tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = "<pad>" if is_gemma4 else tokenizer.eos_token
        self._tokenizer = tokenizer

        if is_gemma4:
            from transformers import Gemma4ForConditionalGeneration

            attn_impl: Any = {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
            model = Gemma4ForConditionalGeneration.from_pretrained(
                local_dir, dtype=torch.bfloat16, attn_implementation=attn_impl, device_map="cuda", local_files_only=True
            )
            self._eos_ids = [1, 106]
            resolved_attn = "sdpa"
        else:
            resolved_attn = "flash_attention_2"
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    local_dir, dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map="cuda", local_files_only=True
                )
            except Exception:
                resolved_attn = "sdpa"
                model = AutoModelForCausalLM.from_pretrained(
                    local_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda", local_files_only=True
                )
            eos_cands: list[int] = []
            gen_eos = getattr(model.generation_config, "eos_token_id", None)
            if isinstance(gen_eos, int):
                eos_cands.append(gen_eos)
            elif isinstance(gen_eos, list):
                eos_cands.extend(int(x) for x in gen_eos if x is not None)
            if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_cands:
                eos_cands.append(int(tokenizer.eos_token_id))
            self._eos_ids = eos_cands or [int(tokenizer.pad_token_id)]

        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True
            if hasattr(model.config, "text_config"):
                model.config.text_config.use_cache = True
        self._model = model
        self._active_model = model_id
        load_sec = round(time.monotonic() - t_load0, 2)
        smi_after_load = _query_nvidia_smi()

        rendered, bos_checked, bos_violations = self._render_and_check(tasks)
        max_new_tokens = int(cfg.get("max_new_tokens", 384))
        seed = int(cfg.get("seed", 42))
        extra_n = int(cfg.get("num_extra_samples", 3))
        if "31B" in model_id or "32B" in model_id:
            greedy_bs, sample_bs = 40, 15
        elif "26B" in model_id or "30B" in model_id:
            greedy_bs, sample_bs = 60, 20
        else:
            greedy_bs, sample_bs = 60, 30

        e0 = _query_nvml_energy_mj()
        greedy_map, greedy_toks, greedy_sec = self._generate_bucketed(
            tasks, rendered, batch_size=greedy_bs, max_new_tokens=max_new_tokens, do_sample=False, seed=seed
        )
        completions: dict[str, list[str]] = {t["task_id"]: list(greedy_map[t["task_id"]]) for t in tasks}
        sample_toks, sample_sec = 0, 0.0
        if extra_n > 0:
            sample_map, sample_toks, sample_sec = self._generate_bucketed(
                tasks,
                rendered,
                batch_size=sample_bs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                num_return_sequences=extra_n,
                temperature=float(cfg.get("sample_temp", 0.6)),
                top_p=float(cfg.get("sample_top_p", 0.95)),
                top_k=int(cfg.get("sample_top_k", 64)),
                seed=seed + 1000,
            )
            for t in tasks:
                completions[t["task_id"]].extend(sample_map[t["task_id"]])

        e1 = _query_nvml_energy_mj()
        smi_t1 = _query_nvidia_smi()
        total_toks = greedy_toks + sample_toks
        total_gen_sec = round(greedy_sec + sample_sec, 2)

        self._runtime_info = {
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "transformers": str(transformers.__version__),
            "vllm": "none_transformers_bf16",
            "attn_implementation": resolved_attn,
            "is_gemma4": is_gemma4,
            "load_sec": load_sec,
            "smi_after_load": smi_after_load,
            "greedy_batch_size": greedy_bs,
            "sample_batch_size": sample_bs,
        }
        return json.dumps(
            {
                "model_id": model_id,
                "volume_name": MODAL_VOLUME_NAME,
                "image_uri": HALO_IMAGE_URI,
                "cache_hit": cache_hit,
                "download_sec": download_sec,
                "smi_before": smi_before,
                "runtime_info": self._runtime_info,
                "turn1_telemetry": {
                    "greedy_sec": greedy_sec,
                    "greedy_output_tokens": greedy_toks,
                    "greedy_tok_per_sec": round(greedy_toks / max(1e-6, greedy_sec), 1),
                    "sample_sec": sample_sec,
                    "sample_output_tokens": sample_toks,
                    "sample_tok_per_sec": round(sample_toks / max(1e-6, sample_sec), 1),
                    "total_gen_sec": total_gen_sec,
                    "total_output_tokens": total_toks,
                    "overall_tok_per_sec": round(total_toks / max(1e-6, total_gen_sec), 1),
                    "bos_guard_checked": bos_checked,
                    "bos_guard_violations": bos_violations,
                    "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                    "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                    "smi_turn1": smi_t1,
                    "turn1_energy_joules": round((e1 - e0) / 1000.0, 2) if (e0 is not None and e1 is not None and e1 >= e0) else None,
                    "load_to_t1_energy_joules": (
                        round((e1 - e_start_mj) / 1000.0, 2)
                        if (e_start_mj is not None and e1 is not None and e1 >= e_start_mj)
                        else None
                    ),
                },
                "turn1_completions": completions,
                "model_elapsed_so_far_sec": round(time.monotonic() - t_model0, 2),
                "container_elapsed_sec": round(time.monotonic() - self._container_t0, 2),
            }
        )

    @modal.method()
    def run_turn2_and_close(self, model_id: str, turn2_prompts_json: str, max_new_tokens: int = 384) -> str:
        import torch

        if self._model is None or self._active_model != model_id:
            raise RuntimeError(f"No hot model loaded for {model_id} (active={self._active_model})")
        tasks = json.loads(turn2_prompts_json)["tasks"]
        try:
            if not tasks:
                return json.dumps(
                    {
                        "model_id": model_id,
                        "turn2_telemetry": {
                            "turn2_tasks": 0,
                            "turn2_sec": 0.0,
                            "turn2_output_tokens": 0,
                            "turn2_tok_per_sec": 0.0,
                            "bos_guard_checked": 0,
                            "bos_guard_violations": 0,
                            "turn2_energy_joules": 0.0,
                            "smi_turn2": _query_nvidia_smi(),
                        },
                        "turn2_completions": {},
                        "container_elapsed_sec": round(time.monotonic() - self._container_t0, 2),
                    }
                )
            rendered, bos_checked, bos_violations = self._render_and_check(tasks)
            bs = 30 if ("31B" in model_id or "32B" in model_id) else 40
            e0 = _query_nvml_energy_mj()
            out_map, t2_toks, t2_sec = self._generate_bucketed(
                tasks, rendered, batch_size=bs, max_new_tokens=max_new_tokens, do_sample=False, seed=2042
            )
            e1 = _query_nvml_energy_mj()
            return json.dumps(
                {
                    "model_id": model_id,
                    "turn2_telemetry": {
                        "turn2_tasks": len(tasks),
                        "turn2_sec": t2_sec,
                        "turn2_output_tokens": t2_toks,
                        "turn2_tok_per_sec": round(t2_toks / max(1e-6, t2_sec), 1),
                        "bos_guard_checked": bos_checked,
                        "bos_guard_violations": bos_violations,
                        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                        "turn2_energy_joules": round((e1 - e0) / 1000.0, 2) if (e0 is not None and e1 is not None and e1 >= e0) else None,
                        "smi_turn2": _query_nvidia_smi(),
                    },
                    "turn2_completions": {tid: cands[0] for tid, cands in out_map.items()},
                    "container_elapsed_sec": round(time.monotonic() - self._container_t0, 2),
                }
            )
        finally:
            self._unload_model()


def _strip_special_stops(text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    for tok in ("<turn|>", "<eos>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>"):
        if tok in txt:
            txt = txt.split(tok, 1)[0]
    return txt.strip()


@app.local_entrypoint()
def main(
    out_json: str,
    models: str = "Qwen/Qwen3-14B,google/gemma-4-26B-A4B-it,google/gemma-4-31B-it",
    max_new_tokens: int = 384,
    num_extra_samples: int = 3,
    lean_workers: int = 8,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    if repo_src not in sys.path:
        sys.path.insert(0, repo_src)

    from wc_spec.eval.fresh_lean_gen import DEFAULT_EVAL_SEEDS, benchmark_fingerprint, generate_multiseed_benchmark
    from wc_spec.eval.model_eval import build_chat_messages, extract_lean_proof
    from wc_spec.harnesses.aletheia_pure_init import AletheiaPureInitAdapter
    from wc_spec.harnesses.protocol import ProverAttempt
    from wc_spec.offline_grpo import sanitize_lean_diagnostic
    from wc_spec.r_lex_oracle import score_verdict_r_lex

    problems = generate_multiseed_benchmark(DEFAULT_EVAL_SEEDS, per_tier=10)
    fp = benchmark_fingerprint(problems)
    eval_prompts_json = json.dumps(
        {
            "benchmark_fingerprint_sha256": fp,
            "tasks": [
                {
                    "task_id": p.task.task_id,
                    "seed": p.seed,
                    "tier": p.tier,
                    "subfamily": p.subfamily,
                    "messages": build_chat_messages(p.task.theorem_signature, context=p.task.prelude_code),
                }
                for p in problems
            ],
        }
    )

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    cfg = {
        "seed": 42,
        "max_new_tokens": max_new_tokens,
        "num_extra_samples": num_extra_samples,
        "sample_temp": 0.6,
        "sample_top_p": 0.95,
        "sample_top_k": 64,
    }
    cfg_json = json.dumps(cfg)

    adapter = AletheiaPureInitAdapter()
    runner = ScaleLadderH200()
    t_run_start = time.monotonic()
    raw_stage_records: list[dict[str, Any]] = []
    max_container_elapsed = 0.0

    for model_id in model_list:
        t_m0 = time.monotonic()
        t1_raw = json.loads(runner.start_model_and_turn1.remote(model_id, eval_prompts_json, cfg_json))
        max_container_elapsed = max(max_container_elapsed, float(t1_raw["container_elapsed_sec"]))
        cleaned_t1 = {tid: [_strip_special_stops(c) for c in cands] for tid, cands in t1_raw["turn1_completions"].items()}

        greedy_pairs = []
        greedy_attempts = []
        for p in problems:
            raw_g = cleaned_t1[p.task.task_id][0]
            extracted, full_decl = extract_lean_proof(raw_g, p.task.theorem_name)
            att = ProverAttempt(
                task_id=p.task.task_id,
                proof_source=extracted,
                full_declaration=full_decl,
                tool_calls=1,
                tactic_steps=max(1, len([ln for ln in extracted.splitlines() if ln.strip()])) if extracted else 0,
            )
            greedy_attempts.append((p, raw_g, att))
            greedy_pairs.append((p.task, att))

        greedy_verdicts = adapter.verify_batch(greedy_pairs, max_workers=lean_workers)
        turn2_tasks: list[dict[str, Any]] = []
        for (p, raw_g, att), verdict in zip(greedy_attempts, greedy_verdicts):
            score_verdict_r_lex(p.task, att, verdict)
            if verdict.passed and not verdict.forbidden_axioms:
                continue
            diag = sanitize_lean_diagnostic(verdict.error_diagnostic or "; ".join(verdict.rejection_codes))
            if len(diag) > 1200:
                diag = diag[:1200] + "\n...[truncated]"
            base_msgs = build_chat_messages(p.task.theorem_signature, context=p.task.prelude_code)
            repair_user = (
                "The Pure-Init Lean 4.36.0 kernel rejected that proof attempt with diagnostic:\n"
                f"```\n{diag}\n```\n"
                f"Rejection codes: {list(verdict.rejection_codes)}.\n"
                "Fix the proof error while obeying all rules (strictly Pure-Init Lean 4.36.0, "
                "NO Mathlib tactics, NO `sorry`/`admit`/`Classical`/`native_decide`).\n"
                "Return ONLY the corrected Lean 4 proof body starting with `by`."
            )
            turn2_tasks.append(
                {
                    "task_id": p.task.task_id,
                    "messages": base_msgs
                    + [{"role": "assistant", "content": raw_g if raw_g else "by sorry"}, {"role": "user", "content": repair_user}],
                }
            )

        t2_raw = json.loads(runner.run_turn2_and_close.remote(model_id, json.dumps({"tasks": turn2_tasks}), max_new_tokens))
        max_container_elapsed = max(max_container_elapsed, float(t2_raw["container_elapsed_sec"]))
        raw_stage_records.append(
            {
                "model_id": model_id,
                "model_gpu_wall_sec": round(time.monotonic() - t_m0, 2),
                "turn2_tasks_count": len(turn2_tasks),
                "t1_raw": t1_raw,
                "t2_raw": t2_raw,
            }
        )
        gpu_session_wall_sec = round(time.monotonic() - t_run_start, 2)
        gpu_billable_sec = round(max(max_container_elapsed, gpu_session_wall_sec), 2)
        est_modal_cost_usd = round((gpu_billable_sec / 3600.0) * H200_HOURLY_USD, 4)
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "schema": "wc_spec.modal_h200_scale_ladder_raw.v1",
                    "benchmark_fingerprint_sha256": fp,
                    "seeds": list(DEFAULT_EVAL_SEEDS),
                    "total_theorems": len(problems),
                    "modal_run": {
                        "profile": "mlabs",
                        "gpu": "H200",
                        "gpu_hourly_rate_usd": H200_HOURLY_USD,
                        "volume_name": MODAL_VOLUME_NAME,
                        "image_uri": HALO_IMAGE_URI,
                        "timeout_sec": HARD_TIMEOUT_SEC,
                        "container_elapsed_sec": round(max_container_elapsed, 2),
                        "gpu_session_wall_sec": gpu_session_wall_sec,
                        "estimated_modal_cost_usd": est_modal_cost_usd,
                        "decoding": cfg,
                    },
                    "models": raw_stage_records,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
