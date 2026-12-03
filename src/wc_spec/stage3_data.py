"""Stage-3 Curriculum Loader, Zero-Leak Manifest Verifier, and Fast Thin-SVD ActGRA Basis.

Clean-room helpers shared identically by remote Modal `1x H200` training/eval and
local CPU Lean 4.36.0 parity scoring (`CUDA_VISIBLE_DEVICES=""` locally).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from wc_spec.lean_prompts import (
    build_rstation_lean_messages,
    build_structured_k2_repair_plan,
    check_graph_init_guard,
    extract_rstation_proof,
    parse_lean_diagnostic,
)

EXPECTED_STAGE3_MANIFEST_SHA256 = "938ba7a16eb4a838943f621e3971d76906ac6601ec36a52d7cb1616823d363f3"
EXPECTED_EVAL_BENCHMARK_FP = "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8"

_USER_CTX_RE = re.compile(r"Context:\n```lean\n(.*?)\n```", re.DOTALL)
_USER_TGT_RE = re.compile(r"Target:\n```lean\n(.*?)\n```", re.DOTALL)
_ANALYSIS_RE = re.compile(r"<analysis>.*?</analysis>", re.DOTALL)
_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_DECL_HDR_RE = re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)\b")

_KNOWN_PURE_INIT_TACTICS: tuple[str, ...] = (
    "induction",
    "cases",
    "rcases",
    "unfold",
    "dsimp",
    "simp",
    "rw",
    "have",
    "calc",
    "split",
    "constructor",
    "funext",
    "congr",
    "omega",
    "decide",
    "exact",
    "refine",
    "rfl",
)


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    nbytes = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            nbytes += len(chunk)
    return h.hexdigest(), nbytes


def verify_stage3_corpus_manifest(
    corpus_dir: Path,
    *,
    expected_manifest_sha256: str = EXPECTED_STAGE3_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Fail-closed SHA-256 and byte-length verification of `/corpus_stage3/manifest.json` & all shards."""
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Stage-3 corpus manifest: {manifest_path}")
    obs_manifest_sha, obs_manifest_bytes = _sha256_file(manifest_path)
    if expected_manifest_sha256 and obs_manifest_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"Stage-3 manifest SHA-256 mismatch: observed={obs_manifest_sha} expected={expected_manifest_sha256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict) or not artifacts:
        raise RuntimeError("Stage-3 manifest missing non-empty 'artifacts' mapping")

    verified_files: dict[str, dict[str, Any]] = {}
    for fname, meta in sorted(artifacts.items()):
        fpath = corpus_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing Stage-3 corpus shard listed in manifest: {fname}")
        sha, nbytes = _sha256_file(fpath)
        exp_sha = str(meta.get("sha256", ""))
        exp_bytes = int(meta.get("bytes", -1))
        if sha != exp_sha or nbytes != exp_bytes:
            raise RuntimeError(
                f"Stage-3 shard integrity failure on {fname}: "
                f"sha={sha} (exp {exp_sha}), bytes={nbytes} (exp {exp_bytes})"
            )
        verified_files[fname] = {"sha256": sha, "bytes": nbytes, "lines": int(meta.get("lines", 0))}

    return {
        "manifest_sha256": obs_manifest_sha,
        "manifest_bytes": obs_manifest_bytes,
        "verified_shards": len(verified_files),
        "artifacts": verified_files,
        "all_verified": True,
    }


def parse_chat_user_context_and_sig(user_text: str) -> tuple[str, str]:
    """Extract `(context, theorem_signature)` from Stage-3 JSONL user prompt content."""
    ctx = ""
    m_ctx = _USER_CTX_RE.search(user_text or "")
    if m_ctx:
        ctx = m_ctx.group(1).strip()
    m_tgt = _USER_TGT_RE.search(user_text or "")
    sig = m_tgt.group(1).strip() if m_tgt else ""
    if sig.endswith(":="):
        sig = sig[:-2].strip()
    return ctx, sig


def _normalize_tier(raw_tier: str) -> str:
    t = str(raw_tier or "T1").strip().upper()
    if t[:2] in ("T1", "T2", "T3", "T4"):
        return t[:2]
    return "T1"


def _extract_tactic_summary(proof: str) -> str:
    words = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_']*\b", proof or ""))
    hits = [t for t in _KNOWN_PURE_INIT_TACTICS if t in words]
    if not hits:
        return "term proof"
    return ", ".join(hits[:6])


def build_rstation_assistant_target(
    proof: str,
    *,
    tier: str,
    error_class: str | None = None,
) -> str:
    """Build concise, faithful `rstation_p40` `<analysis>` + closed ```lean``` assistant response."""
    tactics = _extract_tactic_summary(proof)
    if error_class:
        plan = f"Repair {error_class} in Tier {tier} Pure-Init goal using: {tactics}."
    else:
        plan = f"Tier {tier} Pure-Init constructive proof using: {tactics}."
    return f"<analysis>\n{plan}\n</analysis>\n```lean\n{proof.strip()}\n```"


def verify_stage3_zero_contamination(
    corpus_dir: Path,
    eval_statements: Sequence[str],
) -> dict[str, Any]:
    """Verify exact 0 AST matches and 0 13-gram overlaps across all 5 Stage-3 training-bearing shards vs eval.

    Note: `verify_stage3_corpus_manifest` checks SHA-256 integrity across all 8 manifest artifacts;
    only the 5 training-bearing shards below enter SFT/GRPO loaders (the remaining 3 manifest files
    are non-training auxiliary artifacts excluded from training loaders).
    """
    from wc_spec.eval.model_eval import extract_lean_proof as _unused  # noqa: F401
    from wc_spec.eval.lean_oracle import check_contamination

    statements: list[str] = []
    shard_counts: dict[str, int] = {}

    for fname, mode in (
        ("teacher_t2_t4_sft.jsonl", "sig"),
        ("teacher_k2_repair_sft.jsonl", "sig"),
        ("base_standalone_verified_tasks.jsonl", "sig"),
        ("teacher_offline_grpo_pack.jsonl", "grpo"),
        ("base_sft_chat.jsonl", "chat"),
    ):
        fpath = corpus_dir / fname
        cnt = 0
        with fpath.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if mode == "sig":
                    sig = str(rec.get("theorem_signature", "")).strip()
                    if sig:
                        statements.append(sig)
                        cnt += 1
                elif mode == "grpo":
                    _, sig = parse_chat_user_context_and_sig(str(rec.get("prompt", "")))
                    if sig:
                        statements.append(sig)
                        cnt += 1
                else:
                    msgs = rec.get("messages", [])
                    if len(msgs) >= 2:
                        _, sig = parse_chat_user_context_and_sig(str(msgs[1].get("content", "")))
                        if sig:
                            statements.append(sig)
                            cnt += 1
        shard_counts[fname] = cnt

    report = check_contamination(statements, eval_statements, ngram_size=13)
    report["shard_statement_counts"] = shard_counts
    if not report["zero_leak_pass"]:
        raise RuntimeError(
            f"CONTAMINATION_FAIL: exact_ast={report['exact_ast_matches']}, "
            f"ngram_13={report['ngram_overlaps']}, matched={report['matched_eval_indices'][:10]}"
        )
    return report


def load_stage3_sft_curriculum(
    corpus_dir: Path,
    *,
    seed: int = 42,
    base_budget: int = 628,
    teacher_second_pass_frac: float = 0.45,
    max_char_len: int = 8400,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build curated `rstation_p40` + `graph_init_guard` `K=2` SFT curriculum from `/corpus_stage3/`."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    split_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    k2_guard_passed = 0
    k2_guard_fallback = 0
    skipped_long = 0

    def _maybe_add(
        rec_id: str,
        split: str,
        tier: str,
        msgs: list[dict[str, str]],
        *,
        is_k2: bool = False,
    ) -> bool:
        nonlocal skipped_long
        total_chars = sum(len(m["content"]) for m in msgs)
        if total_chars > max_char_len:
            skipped_long += 1
            return False
        records.append(
            {
                "id": rec_id,
                "split": split,
                "tier": tier,
                "is_k2_repair": is_k2,
                "messages": msgs,
            }
        )
        split_counts[split] += 1
        tier_counts[tier] += 1
        return True

    # 1. 100% of Nebius Gold T2-T4 teacher proofs (504 live-verified standalone).
    teacher_direct_recs: list[tuple[str, str, list[dict[str, str]]]] = []
    with (corpus_dir / "teacher_t2_t4_sft.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tier = _normalize_tier(r.get("tier", "T2"))
            sig = str(r.get("theorem_signature", "")).strip()
            ctx = str(r.get("prelude_code", "")).strip()
            proof = str(r.get("verified_proof", "")).strip()
            if not sig or not proof:
                continue
            msgs = build_rstation_lean_messages(
                sig, context=ctx, tier=tier, prompt_style="rstation_p40", include_cheatsheet=True
            )
            msgs.append({"role": "assistant", "content": build_rstation_assistant_target(proof, tier=tier)})
            if _maybe_add(str(r["id"]), "teacher_t2_t4_sft", tier, msgs):
                teacher_direct_recs.append((str(r["id"]), tier, msgs))

    # 2. 100% of Nebius K=2 REPL repair traces (200 live-verified), formatted via graph_init_guard!
    teacher_k2_recs: list[tuple[str, str, list[dict[str, str]]]] = []
    with (corpus_dir / "teacher_k2_repair_sft.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tier = _normalize_tier(r.get("tier", "T2"))
            ctx, sig_msg = parse_chat_user_context_and_sig(r["messages"][1]["content"])
            sig = str(r.get("theorem_signature") or sig_msg).strip()
            failed = str(r.get("failed_attempt", "")).strip()
            diag = str(r.get("lean_diagnostic", "")).strip()
            repaired = str(r.get("repaired_proof", "")).strip()
            if not sig or not failed or not repaired:
                continue
            guard = check_graph_init_guard(sig, context=ctx, tier=tier)
            if guard.passed:
                plan = build_structured_k2_repair_plan(
                    sig, failed, diag, context=ctx, tier=tier, include_cheatsheet=True
                )
                msgs = list(plan.messages)
                err_cls = plan.diagnostic.error_class
                k2_guard_passed += 1
            else:
                parsed = parse_lean_diagnostic(diag)
                msgs = build_rstation_lean_messages(
                    sig,
                    context=ctx,
                    tier=tier,
                    prompt_style="rstation_p40",
                    include_cheatsheet=True,
                    prior_attempt=failed,
                    diagnostic=diag,
                )
                err_cls = parsed.error_class
                k2_guard_fallback += 1
            msgs.append(
                {
                    "role": "assistant",
                    "content": build_rstation_assistant_target(repaired, tier=tier, error_class=err_cls),
                }
            )
            if _maybe_add(str(r["id"]), "teacher_k2_repair_sft", tier, msgs, is_k2=True):
                teacher_k2_recs.append((str(r["id"]), tier, msgs))

    # 3. 100% of live-verified standalone Foundation-0 base tasks (268 across T1-T4).
    seen_sigs: set[str] = set()
    with (corpus_dir / "base_standalone_verified_tasks.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tier = _normalize_tier(r.get("tier", "T1"))
            sig = str(r.get("theorem_signature", "")).strip()
            ctx = str(r.get("prelude_code", "")).strip()
            proof = str(r.get("reference_proof", "")).strip()
            if not sig or not proof:
                continue
            seen_sigs.add(sig)
            msgs = build_rstation_lean_messages(
                sig, context=ctx, tier=tier, prompt_style="rstation_p40", include_cheatsheet=True
            )
            msgs.append({"role": "assistant", "content": build_rstation_assistant_target(proof, tier=tier)})
            _maybe_add(str(r["task_id"]), "base_standalone_verified", tier, msgs)

    # 4. Stratified compact Pure-Init base_sft_chat proofs (T1-enriched + balanced T2-T4).
    tier_buckets: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    with (corpus_dir / "base_sft_chat.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tier = _normalize_tier(r.get("tier_tag", "T1"))
            ctx, sig = parse_chat_user_context_and_sig(r["messages"][1]["content"])
            proof = str(r["messages"][2]["content"]).strip()
            if not sig or not proof or sig in seen_sigs:
                continue
            if len(ctx) > 1600 or len(proof) > 1400:
                continue
            tier_buckets[tier].append({"id": str(r["id"]), "tier": tier, "ctx": ctx, "sig": sig, "proof": proof})

    # T1 has 0 teacher tasks in teacher_t2_t4_sft, so enrich T1 strongly from base Pure-Init!
    base_quotas = {
        "T1": min(len(tier_buckets["T1"]), int(round(base_budget * 0.42))),
        "T2": min(len(tier_buckets["T2"]), int(round(base_budget * 0.22))),
        "T3": min(len(tier_buckets["T3"]), int(round(base_budget * 0.18))),
        "T4": min(len(tier_buckets["T4"]), int(round(base_budget * 0.18))),
    }
    for tier in ("T1", "T2", "T3", "T4"):
        pool = tier_buckets[tier]
        rng.shuffle(pool)
        added_t = 0
        for item in pool:
            if added_t >= base_quotas[tier]:
                break
            msgs = build_rstation_lean_messages(
                item["sig"],
                context=item["ctx"],
                tier=tier,
                prompt_style="rstation_p40",
                include_cheatsheet=True,
            )
            msgs.append({"role": "assistant", "content": build_rstation_assistant_target(item["proof"], tier=tier)})
            if _maybe_add(item["id"], "base_sft_chat_stratified", tier, msgs):
                added_t += 1

    # 5. Controlled second-pass upweighting of highest-signal live-verified teacher + K=2 repairs.
    if teacher_second_pass_frac > 0.0:
        t_copy = list(teacher_direct_recs)
        k_copy = list(teacher_k2_recs)
        rng.shuffle(t_copy)
        rng.shuffle(k_copy)
        n_t2 = int(round(len(t_copy) * teacher_second_pass_frac))
        n_k2 = int(round(len(k_copy) * min(1.0, teacher_second_pass_frac * 1.5)))
        for rid, tier, msgs in t_copy[:n_t2]:
            _maybe_add(f"{rid}_p2", "teacher_t2_t4_sft_upweight", tier, msgs)
        for rid, tier, msgs in k_copy[:n_k2]:
            _maybe_add(f"{rid}_p2", "teacher_k2_repair_upweight", tier, msgs, is_k2=True)

    rng.shuffle(records)
    stats = {
        "total_selected": len(records),
        "by_split": dict(sorted(split_counts.items())),
        "by_tier": dict(sorted(tier_counts.items())),
        "k2_graph_init_guard_passed": k2_guard_passed,
        "k2_graph_init_guard_fallback": k2_guard_fallback,
        "skipped_over_max_char_len": skipped_long,
        "max_char_len": max_char_len,
    }
    return records, stats


def load_stage3_offline_grpo_curriculum(
    corpus_dir: Path,
    *,
    max_char_len: int = 8400,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load verified server-free `OfflineGRPO` groups wrapped cleanly in `rstation_p40` format.

    Places a deterministic 1-line `<analysis>` prefix in the prompt header so the GRPO policy
    gradient, KL penalty, and `ProtectedTokenEntropy` act strictly on the Lean proof tokens.
    """
    pack_path = corpus_dir / "teacher_offline_grpo_pack.jsonl"
    groups_out: list[dict[str, Any]] = []
    total_rollouts = 0
    verified_rollouts = 0
    partial_rollouts = 0
    zero_rollouts = 0
    skipped_long = 0
    dominance_ok = True

    with pack_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            grp = json.loads(ln)
            if grp.get("server_free") is not True or grp.get("reference_mode") != "ADAPTERS_OFF":
                raise RuntimeError(f"OfflineGRPO pack invariant failed on {grp.get('task_id')}")
            ctx, sig = parse_chat_user_context_and_sig(str(grp.get("prompt", "")))
            if not sig:
                continue
            # Infer tier from task_id if present, else T2 default.
            tid = str(grp["task_id"])
            m_t = re.search(r"_(T[1-4])_", tid)
            tier = m_t.group(1) if m_t else "T2"
            prompt_msgs = build_rstation_lean_messages(
                sig, context=ctx, tier=tier, prompt_style="rstation_p40", include_cheatsheet=True
            )
            analysis_prefix = f"<analysis>\nTier {tier} Pure-Init constructive proof.\n</analysis>\n"
            rollouts_raw = grp.get("rollouts", [])
            advs_raw = grp.get("advantages", [])
            if len(rollouts_raw) != len(advs_raw):
                raise RuntimeError(f"OfflineGRPO rollout/advantage length mismatch on {tid}")

            # Verify R_lex dominance invariant: every verified R=1.0 beats every partial/zero rollout.
            ver_advs = [float(a) for r, a in zip(rollouts_raw, advs_raw) if float(r["reward"]) >= 1.0]
            non_ver_advs = [float(a) for r, a in zip(rollouts_raw, advs_raw) if float(r["reward"]) < 1.0]
            if ver_advs and non_ver_advs and min(ver_advs) <= max(non_ver_advs):
                dominance_ok = False

            clean_rollouts: list[dict[str, Any]] = []
            for r, adv in zip(rollouts_raw, advs_raw):
                comp = str(r.get("completion", "")).strip()
                if not comp:
                    continue
                wrapped_comp = f"```lean\n{comp}\n```"
                tot_c = sum(len(m["content"]) for m in prompt_msgs) + len(analysis_prefix) + len(wrapped_comp)
                if tot_c > max_char_len:
                    skipped_long += 1
                    continue
                rew = float(r["reward"])
                if rew >= 1.0:
                    verified_rollouts += 1
                elif rew > 0.0:
                    partial_rollouts += 1
                else:
                    zero_rollouts += 1
                total_rollouts += 1
                clean_rollouts.append(
                    {
                        "completion_wrapped": wrapped_comp,
                        "raw_completion": comp,
                        "reward": rew,
                        "raw_adv": float(adv),
                        "tier": str(r.get("tier", "")),
                    }
                )
            if len(clean_rollouts) >= 2:
                groups_out.append(
                    {
                        "task_id": tid,
                        "tier": tier,
                        "prompt_messages": prompt_msgs,
                        "analysis_prefix": analysis_prefix,
                        "mean_reward": float(grp.get("mean_reward", 0.0)),
                        "std_reward": float(grp.get("std_reward", 0.0)),
                        "has_verified": bool(grp.get("has_verified", False)),
                        "rollouts": clean_rollouts,
                    }
                )

    if not dominance_ok:
        raise RuntimeError("OfflineGRPO verified dominance invariant violated in stage3 pack")

    stats = {
        "groups_loaded": len(groups_out),
        "total_rollouts": total_rollouts,
        "verified_rollouts": verified_rollouts,
        "partial_rollouts": partial_rollouts,
        "zero_rollouts": zero_rollouts,
        "skipped_over_max_char_len": skipped_long,
        "verified_dominance_ok": dominance_ok,
        "reference_mode": "ADAPTERS_OFF",
        "server_free": True,
    }
    return groups_out, stats


def strip_stage3_special_stops(text: str) -> str:
    """Strip model channel/turn delimiters without ever removing Lean cheat tokens."""
    txt = _THOUGHT_RE.sub("", text or "")
    txt = _THINK_RE.sub("", txt)
    for tok in ("<turn|>", "<eos>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>"):
        if tok in txt:
            txt = txt.split(tok, 1)[0]
    return txt.strip()


def extract_stage3_lean_proof(raw_completion: str, expected_theorem_name: str) -> tuple[str, bool]:
    """Deterministic honest proof extractor shared identically by Modal and local CPU Lean scoring.

    NEVER strips forbidden tokens (`sorry`, `admit`, `Classical`, `native_decide`, `axiom`,
    `unsafe`, `implemented_by`, `extern`, `opaque`, `set_option`) from the proof block.
    """
    cleaned = strip_stage3_special_stops(raw_completion)
    if not cleaned:
        return "", False

    # 1. Prefer closed rstation_p40 ```lean``` block after closed <analysis>...</analysis>.
    complete, body = extract_rstation_proof(cleaned)
    if complete and body:
        m_decl = _DECL_HDR_RE.search(body)
        if m_decl:
            return body[m_decl.start() :].strip(), True
        if body.startswith(":="):
            body = body[2:].strip()
        return body, False

    # 2. Fallback: strip closed <analysis>...</analysis> and invoke standard honest extractor.
    from wc_spec.eval.model_eval import extract_lean_proof

    no_analysis = _ANALYSIS_RE.sub("", cleaned).strip()
    return extract_lean_proof(no_analysis if no_analysis else cleaned, expected_theorem_name)


def apply_thin_zca_whitener(x_keep: Any, x_task: Any, *, eps: float = 1e-4) -> Any:
    """Exact thin-SVD Woodbury ZCA whitener action `x_task @ (Cov(x_keep) + eps I)^(-1/2)`.

    Mathematically identical to dense `x_task @ compute_zca_whitener(x_keep, eps)` to <1e-12
    in FP64, while running in `O(n^2 d_in)` even on `d_in = 21504` (`down_proj`).
    """
    import torch

    if x_keep.ndim != 2 or x_keep.shape[0] < 1 or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("x_keep must be 2D non-empty and eps must be finite > 0")
    xk64 = x_keep.detach().to(dtype=torch.float64)
    xt64 = x_task.detach().to(dtype=torch.float64)
    n_rows = float(xk64.shape[0])
    xc = (xk64 - xk64.mean(dim=0, keepdim=True)) / math.sqrt(n_rows)
    # Thin SVD: xc = U diag(S) V^T, so Cov = V diag(S^2) V^T.
    _u, s, vh = torch.linalg.svd(xc, full_matrices=False)
    evals = s * s
    inv_sqrt_eps = 1.0 / math.sqrt(eps)
    delta_diag = torch.rsqrt(torch.clamp(evals + eps, min=eps)) - inv_sqrt_eps
    # y = eps^(-1/2) * xt + ((xt @ V) * delta_diag) @ V^T
    proj_v = xt64 @ vh.T
    y64 = inv_sqrt_eps * xt64 + (proj_v * delta_diag.unsqueeze(0)) @ vh
    return y64.to(dtype=torch.float32, device=x_keep.device)


def fit_fast_gauge_whitened_actgra_basis(
    x_keep: Any,
    x_task: Any,
    rank: int,
    *,
    eps: float = 1e-4,
    generator: Any = None,
) -> tuple[Any, Any]:
    """Exact thin-SVD ZCA + Halko QR `GaugeWhitenedActGRA` basis `Q [d_in, r]` in `ker(Q_keep^T)`."""
    import torch
    from wc_spec.gauge_whitened_lora import double_gs_qr, project_post_ns_double_gs

    d_in = int(x_keep.shape[1])
    if type(rank) is not int or not (1 <= rank <= d_in):
        raise ValueError(f"rank must be int in [1, {d_in}], got {rank!r}")
    q_keep = double_gs_qr(x_keep.T)
    y_white = apply_thin_zca_whitener(x_keep, x_task, eps=eps)
    x_null = y_white - (y_white @ q_keep) @ q_keep.T
    n_rows, sr = int(x_null.shape[0]), min(d_in, rank + 8)
    omega = torch.randn((sr, n_rows), dtype=torch.float32, device=x_keep.device, generator=generator)
    rad = torch.randint(0, 2, (sr, d_in), device=x_keep.device, generator=generator).float() * 2.0 - 1.0
    scale_rad = 1e-3 * float(x_null.norm(dim=-1).mean().item()) / math.sqrt(float(d_in))
    sketch = (omega @ x_null) / math.sqrt(float(max(1, n_rows))) + scale_rad * rad
    sketch_null = sketch - (sketch @ q_keep) @ q_keep.T
    _, _, vh = torch.linalg.svd(sketch_null, full_matrices=False)
    q_basis = double_gs_qr(project_post_ns_double_gs(vh[:rank, :].contiguous(), q_keep).T)
    return q_basis, q_keep


_CLEAN_CTX_START_RE = re.compile(
    r"^(?:def|abbrev|structure|inductive|theorem|lemma|namespace|section|open|variable|private|protected|--|/-|set_option|universe)\b"
)
_INIT_LEMMA_PAT = re.compile(
    r"\b(?:Int|Nat|List)\.[A-Za-z_][A-Za-z0-9_']*\b"
)
_LOCAL_SIMP_RE = re.compile(r"\b(?:simp\s+only|dsimp\s+only|unfold)\s+\[?([A-Za-z0-9_.,\s]+)\]?")
_INDUCT_GEN_RE = re.compile(r"\binduction\s+([A-Za-z_][A-Za-z0-9_']*)(?:\s+generalizing\s+([A-Za-z0-9_'\s]+?))?\s+with\b")


def _is_clean_lean_context(ctx: str) -> bool:
    """Return True if `ctx` is empty or starts on a complete Lean declaration/comment line (not a mid-proof fragment)."""
    s = (ctx or "").strip()
    if not s:
        return True
    first = s.splitlines()[0].strip()
    return bool(_CLEAN_CTX_START_RE.match(first))


def build_rstation_assistant_target_v2(
    proof: str,
    *,
    tier: str,
    error_class: str | None = None,
) -> str:
    """Build concise, proof-derived 2-3 line `<analysis>` + closed ```lean``` response for Round-04 `rstation_p40_v2`."""
    tactics = _extract_tactic_summary(proof)
    lemmas = list(dict.fromkeys(_INIT_LEMMA_PAT.findall(proof or "")))[:6]
    m_ind = _INDUCT_GEN_RE.search(proof or "")
    lines: list[str] = []
    if error_class:
        lines.append(f"Repair `{error_class}` in Tier {tier} Pure-Init goal using: {tactics}.")
    else:
        lines.append(f"Tier {tier} Pure-Init constructive plan using: {tactics}.")
    if m_ind:
        var = m_ind.group(1)
        gen = " ".join((m_ind.group(2) or "").split())
        lines.append(
            f"Induction on `{var}` generalizing `{gen}`." if gen else f"Structural induction on `{var}`."
        )
    if lemmas:
        lines.append(f"Key `Init` lemmas: {', '.join(lemmas)}.")
    if "at h" in (proof or "") or "at hrs" in (proof or ""):
        lines.append("Simplify local definitions in both hypotheses and target (`at h ⊢`).")
    plan = "\n".join(lines[:4])
    return f"<analysis>\n{plan}\n</analysis>\n```lean\n{proof.strip()}\n```"


ROUND4_CONTAMINATION_SHARDS: tuple[tuple[str, str], ...] = (
    ("teacher_t2_t4_sft.jsonl", "sig"),
    ("teacher_k2_repair_sft.jsonl", "sig"),
    ("base_standalone_verified_tasks.jsonl", "sig"),
    ("train_only_t2_t4_tasks.jsonl", "sig"),
    ("teacher_offline_grpo_pack.jsonl", "grpo"),
    ("base_sft_chat.jsonl", "chat"),
)


def verify_round4_zero_contamination(
    corpus_dir: Path,
    eval_statements: Sequence[str],
    *,
    manifest_check: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify exact 0 AST matches, 0 13-gram overlaps, and complete manifest.lines coverage across ALL 6 Round-04 shards."""
    from wc_spec.eval.lean_oracle import check_contamination

    if manifest_check is not None:
        manifest_artifacts = manifest_check.get("artifacts", {})
    else:
        manifest_path = corpus_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"G2_MISSING_MANIFEST: {manifest_path}")
        manifest_artifacts = json.loads(manifest_path.read_text(encoding="utf-8")).get("artifacts", {})
    if not isinstance(manifest_artifacts, Mapping) or not manifest_artifacts:
        raise RuntimeError("G2_MANIFEST_ARTIFACTS_EMPTY: manifest missing non-empty 'artifacts' mapping")

    statements: list[str] = []
    shard_counts: dict[str, int] = {}
    expected_shard_lines: dict[str, int] = {}

    for fname, mode in ROUND4_CONTAMINATION_SHARDS:
        if fname not in manifest_artifacts:
            raise RuntimeError(f"G2_MANIFEST_MISSING_SHARD: {fname}")
        meta = manifest_artifacts[fname]
        exp_lines = int(meta.get("lines", -1)) if isinstance(meta, Mapping) else -1
        if exp_lines <= 0:
            raise RuntimeError(f"G2_MANIFEST_INVALID_LINES: {fname} lines={exp_lines}")
        expected_shard_lines[fname] = exp_lines

        fpath = corpus_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"G2_MISSING_SHARD: {fpath}")
        cnt = 0
        with fpath.open("r", encoding="utf-8") as f:
            for line_no, ln in enumerate(f, start=1):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if mode == "sig":
                    sig = str(rec.get("theorem_signature", "")).strip()
                elif mode == "grpo":
                    _, sig = parse_chat_user_context_and_sig(str(rec.get("prompt", "")))
                else:
                    msgs = rec.get("messages", [])
                    if not isinstance(msgs, list) or len(msgs) < 2 or not isinstance(msgs[1], Mapping):
                        raise RuntimeError(f"G2_UNPARSEABLE_CHAT_RECORD: {fname}:{line_no} missing messages[1]")
                    _, sig = parse_chat_user_context_and_sig(str(msgs[1].get("content", "")))
                if not sig:
                    raise RuntimeError(
                        f"G2_UNPARSEABLE_SIGNATURE: {fname}:{line_no} yielded empty theorem_signature"
                    )
                statements.append(sig)
                cnt += 1
        if cnt != exp_lines:
            raise RuntimeError(
                f"G2_SHARD_LINE_COUNT_MISMATCH: {fname} scanned={cnt} manifest_lines={exp_lines}"
            )
        shard_counts[fname] = cnt

    report = check_contamination(statements, eval_statements, ngram_size=13)
    report["shard_statement_counts"] = shard_counts
    report["expected_shard_lines"] = expected_shard_lines
    report["manifest_lines_verified"] = True
    if not report["zero_leak_pass"]:
        raise RuntimeError(
            f"CONTAMINATION_FAIL: exact_ast={report['exact_ast_matches']}, "
            f"ngram_13={report['ngram_overlaps']}, matched={report['matched_eval_indices'][:10]}"
        )
    return report


def load_round4_online_grpo_and_val_splits(
    corpus_dir: Path,
    *,
    seed: int = 42,
    val_seeds: Sequence[int] = (119, 120),
    grpo_t2_per_subfamily: int = 5,
    grpo_t4_per_subfamily: int = 4,
    grpo_t3_count: int = 6,
    grpo_t1_count: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly disjoint Held-Out Validation (`val_seeds`) and Online GRPO task splits from `/corpus_stage3/`."""
    rng = random.Random(seed + 404)
    val_seed_set = {int(s) for s in val_seeds}

    train_only: list[dict[str, Any]] = []
    with (corpus_dir / "train_only_t2_t4_tasks.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                train_only.append(json.loads(ln))

    val_tasks: list[dict[str, Any]] = []
    grpo_pool_by_sub: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in train_only:
        s_val = int(rec["seed"])
        item = {
            "task_id": str(rec["task_id"]),
            "tier": _normalize_tier(rec["tier"]),
            "seed": s_val,
            "subfamily": str(rec.get("subfamily", "")),
            "theorem_name": str(rec["theorem_name"]),
            "theorem_signature": str(rec["theorem_signature"]).strip(),
            "prelude_code": str(rec.get("prelude_code", "")),
            "allowed_axioms": ["propext", "Quot.sound"],
            "timeout_sec": 10.0,
        }
        if s_val in val_seed_set:
            val_tasks.append(item)
        else:
            grpo_pool_by_sub.setdefault((item["tier"], item["subfamily"]), []).append(item)

    val_tasks.sort(key=lambda x: (x["tier"], x["task_id"]))
    val_task_ids = {x["task_id"] for x in val_tasks}
    val_sigs = {x["theorem_signature"] for x in val_tasks}

    grpo_tasks: list[dict[str, Any]] = []
    # T2: balanced across all 5 train-only subfamilies (heavily targeting nonlinear Int & FracQ!)
    t2_subs = [
        ("T2", "t2_train_sos_pair", grpo_t2_per_subfamily),
        ("T2", "t2_train_cauchy_2d", grpo_t2_per_subfamily),
        ("T2", "t2_train_fracq_plus_stretch_mono", grpo_t2_per_subfamily),
        ("T2", "t2_train_fracq_convex_upper", grpo_t2_per_subfamily),
        ("T2", "t2_train_rect_bilinear_lb", max(1, grpo_t2_per_subfamily - 1)),
    ]
    for tier, sub, quota in t2_subs:
        pool = list(grpo_pool_by_sub.get((tier, sub), []))
        rng.shuffle(pool)
        grpo_tasks.extend(pool[:quota])

    # T4: target the 3 nonlinear Mat2Z/Vec2Z subfamilies that had 0 teacher SFT proofs!
    t4_subs = [
        ("T4", "t4_train_double_lower_shear_det", grpo_t4_per_subfamily),
        ("T4", "t4_train_orth2_norm_scaling", grpo_t4_per_subfamily),
        ("T4", "t4_train_adjugate_identity", grpo_t4_per_subfamily),
    ]
    for tier, sub, quota in t4_subs:
        pool = list(grpo_pool_by_sub.get((tier, sub), []))
        rng.shuffle(pool)
        grpo_tasks.extend(pool[:quota])

    # T3: focus on tailrec_equiv (accumulator generalization) + 2 diverse inductive tasks
    t3_tail = list(grpo_pool_by_sub.get(("T3", "t3_train_tailrec_equiv"), []))
    rng.shuffle(t3_tail)
    n_tail = min(len(t3_tail), max(2, grpo_t3_count - 2))
    grpo_tasks.extend(t3_tail[:n_tail])
    t3_other: list[dict[str, Any]] = []
    for (tier, sub), pool in sorted(grpo_pool_by_sub.items()):
        if tier == "T3" and sub != "t3_train_tailrec_equiv":
            t3_other.extend(pool)
    rng.shuffle(t3_other)
    grpo_tasks.extend(t3_other[: max(0, grpo_t3_count - n_tail)])

    # T1: hold out standalone verified T1 tasks exclusively for online GRPO (also excluded from SFT!)
    t1_standalone: list[dict[str, Any]] = []
    with (corpus_dir / "base_standalone_verified_tasks.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if _normalize_tier(r.get("tier", "T1")) == "T1":
                sig = str(r.get("theorem_signature", "")).strip()
                if sig and sig not in val_sigs:
                    t1_standalone.append(
                        {
                            "task_id": str(r["task_id"]),
                            "tier": "T1",
                            "seed": 0,
                            "subfamily": "base_standalone_t1",
                            "theorem_name": str(r["theorem_name"]),
                            "theorem_signature": sig,
                            "prelude_code": str(r.get("prelude_code", "")),
                            "allowed_axioms": ["propext", "Quot.sound"],
                            "timeout_sec": 10.0,
                        }
                    )
    rng.shuffle(t1_standalone)
    t1_grpo_selected = t1_standalone[:grpo_t1_count]
    grpo_tasks.extend(t1_grpo_selected)

    grpo_task_ids = {x["task_id"] for x in grpo_tasks}
    grpo_sigs = {x["theorem_signature"] for x in grpo_tasks}
    if (val_task_ids & grpo_task_ids) or (val_sigs & grpo_sigs):
        raise RuntimeError("ROUND4_SPLIT_LEAK: validation and online GRPO splits overlap!")

    stats = {
        "val_seeds": sorted(val_seed_set),
        "val_total": len(val_tasks),
        "val_by_tier": dict(sorted(Counter(x["tier"] for x in val_tasks).items())),
        "grpo_total": len(grpo_tasks),
        "grpo_by_tier": dict(sorted(Counter(x["tier"] for x in grpo_tasks).items())),
        "grpo_by_subfamily": dict(sorted(Counter(x["subfamily"] for x in grpo_tasks).items())),
        "excluded_val_task_ids": sorted(val_task_ids),
        "excluded_val_sigs_count": len(val_sigs),
        "excluded_grpo_t1_task_ids": sorted(x["task_id"] for x in t1_grpo_selected),
        "disjoint_verified": True,
    }
    return val_tasks, grpo_tasks, stats


def load_round4_sft_curriculum(
    corpus_dir: Path,
    *,
    seed: int = 42,
    val_seeds: Sequence[int] = (119, 120),
    excluded_task_ids: Sequence[str] = (),
    excluded_sigs: Sequence[str] = (),
    max_char_len: int = 8400,
    target_size: int = 960,
    enforce_clean_qrat_context: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build fragment-filtered, `T2`-balanced `rstation_p40_v2` SFT curriculum from immutable `/corpus_stage3/`.

    - Strictly excludes all `val_seeds` tasks & `excluded_task_ids` / `excluded_sigs` (zero val leak!).
    - Rejects truncated mid-proof fragment contexts from `base_sft_chat.jsonl` uniformly across all tiers
      (including `QRat` when `enforce_clean_qrat_context=True`, the default; logs `qrat_fragment_skipped`
      and `qrat_fragment_exempt_count` explicitly).
    - Prioritizes compact `QRat`, `Int` inequality (`Int.le_total`, `Int.mul_nonneg*`, `Int.mul_le_mul*`),
      and `Nat`/`Int` polynomial-expansion proofs from `base_sft_chat.jsonl`.
    - Stratifies raw pre-tokenization records into an interleaved sequence (`T2 ~42%`, `T1 ~16%`, `T3 ~21%`, `T4 ~21%`);
      note that downstream sequence-length filtering (`> sft_max_seq_len`) shifts realized post-tokenization tier
      shares approximately around these targets.
    """
    rng = random.Random(seed)
    val_seed_set = {int(s) for s in val_seeds}
    excl_ids = set(excluded_task_ids)
    excl_sigs = set(excluded_sigs)

    # Also auto-collect all signatures & task_ids from train_only_t2_t4_tasks.jsonl in val_seeds!
    with (corpus_dir / "train_only_t2_t4_tasks.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if int(r["seed"]) in val_seed_set:
                excl_ids.add(str(r["task_id"]))
                excl_sigs.add(str(r["theorem_signature"]).strip())

    pools_by_tier: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    seen_sigs: set[str] = set()
    k2_guard_passed = 0
    k2_guard_fallback = 0
    skipped_val_excl = 0
    skipped_fragment_ctx = 0
    qrat_fragment_skipped = 0
    qrat_fragment_exempt_count = 0
    skipped_long = 0
    qrat_included = 0
    poly_included = 0
    ineq_included = 0

    def _add_candidate(
        rec_id: str,
        split: str,
        tier: str,
        sig: str,
        msgs: list[dict[str, str]],
        *,
        priority: int = 1,
        is_k2: bool = False,
        tags: tuple[str, ...] = (),
    ) -> bool:
        nonlocal skipped_long, qrat_included, poly_included, ineq_included
        total_chars = sum(len(m["content"]) for m in msgs)
        if total_chars > max_char_len:
            skipped_long += 1
            return False
        pools_by_tier[tier].append(
            {
                "id": rec_id,
                "split": split,
                "tier": tier,
                "sig": sig,
                "is_k2_repair": is_k2,
                "priority": priority,
                "tags": tags,
                "messages": msgs,
            }
        )
        if "qrat" in tags:
            qrat_included += 1
        if "poly" in tags:
            poly_included += 1
        if "ineq" in tags:
            ineq_included += 1
        return True

    # 1. Live-verified Nebius Gold T2-T4 teacher proofs (excluding val_seeds!)
    with (corpus_dir / "teacher_t2_t4_sft.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tid = str(r.get("task_id", ""))
            sig = str(r.get("theorem_signature", "")).strip()
            if tid in excl_ids or sig in excl_sigs:
                skipped_val_excl += 1
                continue
            tier = _normalize_tier(r.get("tier", "T2"))
            ctx = str(r.get("prelude_code", "")).strip()
            proof = str(r.get("verified_proof", "")).strip()
            if not sig or not proof or sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            msgs = build_rstation_lean_messages(
                sig, context=ctx, tier=tier, prompt_style="rstation_p40_v2", include_cheatsheet=True
            )
            msgs.append({"role": "assistant", "content": build_rstation_assistant_target_v2(proof, tier=tier)})
            pri = 3 if tier == "T2" else 2
            _add_candidate(str(r["id"]), "teacher_t2_t4_sft", tier, sig, msgs, priority=pri)

    # 2. Live-verified K=2 repair traces formatted with rstation_p40_v2 + graph_init_guard (excluding val_seeds!)
    with (corpus_dir / "teacher_k2_repair_sft.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tid = str(r.get("task_id", ""))
            ctx, sig_msg = parse_chat_user_context_and_sig(r["messages"][1]["content"])
            sig = str(r.get("theorem_signature") or sig_msg).strip()
            if tid in excl_ids or sig in excl_sigs:
                skipped_val_excl += 1
                continue
            tier = _normalize_tier(r.get("tier", "T2"))
            failed = str(r.get("failed_attempt", "")).strip()
            diag = str(r.get("lean_diagnostic", "")).strip()
            repaired = str(r.get("repaired_proof", "")).strip()
            if not sig or not failed or not repaired:
                continue
            guard = check_graph_init_guard(sig, context=ctx, tier=tier)
            if guard.passed:
                plan = build_structured_k2_repair_plan(
                    sig, failed, diag, context=ctx, tier=tier, include_cheatsheet=True, prompt_style="rstation_p40_v2"
                )
                msgs = list(plan.messages)
                err_cls = plan.diagnostic.error_class
                k2_guard_passed += 1
            else:
                parsed = parse_lean_diagnostic(diag)
                msgs = build_rstation_lean_messages(
                    sig,
                    context=ctx,
                    tier=tier,
                    prompt_style="rstation_p40_v2",
                    include_cheatsheet=True,
                    prior_attempt=failed,
                    diagnostic=diag,
                )
                err_cls = parsed.error_class
                k2_guard_fallback += 1
            msgs.append(
                {
                    "role": "assistant",
                    "content": build_rstation_assistant_target_v2(repaired, tier=tier, error_class=err_cls),
                }
            )
            _add_candidate(str(r["id"]), "teacher_k2_repair_sft", tier, sig, msgs, priority=3, is_k2=True)

    # 3. Live-verified standalone Foundation-0 base tasks (excluding held-out GRPO T1 & val_seeds!)
    with (corpus_dir / "base_standalone_verified_tasks.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            tid = str(r["task_id"])
            sig = str(r.get("theorem_signature", "")).strip()
            if tid in excl_ids or sig in excl_sigs or sig in seen_sigs:
                if tid in excl_ids or sig in excl_sigs:
                    skipped_val_excl += 1
                continue
            tier = _normalize_tier(r.get("tier", "T1"))
            ctx = str(r.get("prelude_code", "")).strip()
            proof = str(r.get("reference_proof", "")).strip()
            if not sig or not proof:
                continue
            seen_sigs.add(sig)
            msgs = build_rstation_lean_messages(
                sig, context=ctx, tier=tier, prompt_style="rstation_p40_v2", include_cheatsheet=True
            )
            msgs.append({"role": "assistant", "content": build_rstation_assistant_target_v2(proof, tier=tier)})
            _add_candidate(tid, "base_standalone_verified", tier, sig, msgs, priority=2)

    # 4. Clean, non-fragment base_sft_chat proofs — explicitly recovering QRat + Int ineq + poly expansion!
    base_hi: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    base_std: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": [], "T3": [], "T4": []}
    with (corpus_dir / "base_sft_chat.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            u_txt = str(r["messages"][1]["content"])
            ctx, sig = parse_chat_user_context_and_sig(u_txt)
            proof = str(r["messages"][2]["content"]).strip()
            if not sig or not proof or sig in seen_sigs or sig in excl_sigs:
                continue
            if len(ctx) > 1800 or len(proof) > 1400:
                continue
            is_qrat = ("QRat" in u_txt) or ("QRat" in proof)
            if not _is_clean_lean_context(ctx):
                if is_qrat and (not enforce_clean_qrat_context):
                    qrat_fragment_exempt_count += 1
                else:
                    skipped_fragment_ctx += 1
                    if is_qrat:
                        qrat_fragment_skipped += 1
                    continue
            raw_tier = _normalize_tier(r.get("tier_tag", "T1"))
            is_ineq = any(
                tok in proof
                for tok in (
                    "Int.le_total",
                    "Int.mul_nonneg",
                    "Int.mul_nonneg_of_nonpos_of_nonpos",
                    "Int.mul_le_mul_of_nonneg_left",
                    "Int.natCast_nonneg",
                    "Int.neg_mul_neg",
                )
            )
            is_poly = any(
                tok in proof
                for tok in (
                    "Int.add_mul",
                    "Int.mul_add",
                    "Int.sub_mul",
                    "Int.mul_sub",
                    "Nat.add_mul",
                    "Nat.mul_add",
                    "Int.mul_left_comm",
                    "Nat.mul_left_comm",
                )
            )
            # Route QRat exact-rational proofs to T2 so T2 directly sees QRat algebra!
            eff_tier = "T2" if is_qrat else raw_tier
            tags = tuple(t for t, flg in (("qrat", is_qrat), ("ineq", is_ineq), ("poly", is_poly)) if flg)
            item = {
                "id": str(r["id"]),
                "tier": eff_tier,
                "ctx": ctx,
                "sig": sig,
                "proof": proof,
                "tags": tags,
                "split": (
                    "base_sft_qrat_recovered"
                    if is_qrat
                    else ("base_sft_clean_algebra" if (is_ineq or is_poly) else "base_sft_clean_stratified")
                ),
            }
            if is_qrat or is_ineq or is_poly:
                base_hi[eff_tier].append(item)
            else:
                base_std[eff_tier].append(item)

    # Target tier quotas for clean balanced pool (T2=42%, T1=16%, T3=21%, T4=21%)
    tier_targets = {
        "T2": int(round(target_size * 0.42)),
        "T1": int(round(target_size * 0.16)),
        "T3": int(round(target_size * 0.21)),
        "T4": target_size - int(round(target_size * 0.42)) - int(round(target_size * 0.16)) - int(round(target_size * 0.21)),
    }
    for tier in ("T1", "T2", "T3", "T4"):
        # Sort high-signal base items: QRat first, then ineq, then poly
        hi_list = base_hi[tier]
        rng.shuffle(hi_list)
        hi_list.sort(key=lambda x: (0 if "qrat" in x["tags"] else (1 if "ineq" in x["tags"] else 2)))
        std_list = base_std[tier]
        rng.shuffle(std_list)
        need_more = max(0, tier_targets[tier] - len(pools_by_tier[tier]) + 40)
        # Always include ALL compact QRat records in T2 (up to 78)!
        for item in hi_list + std_list:
            if len(pools_by_tier[tier]) >= tier_targets[tier] and ("qrat" not in item["tags"]):
                break
            if item["sig"] in seen_sigs:
                continue
            seen_sigs.add(item["sig"])
            msgs = build_rstation_lean_messages(
                item["sig"], context=item["ctx"], tier=tier, prompt_style="rstation_p40_v2", include_cheatsheet=True
            )
            msgs.append({"role": "assistant", "content": build_rstation_assistant_target_v2(item["proof"], tier=tier)})
            pri = 3 if ("qrat" in item["tags"] or "ineq" in item["tags"]) else 1
            _add_candidate(item["id"], item["split"], tier, item["sig"], msgs, priority=pri, tags=item["tags"])
            if need_more > 0:
                need_more -= 1

    # Select exact target_size with priority preference & duplicate-free deterministic stratified interleaving!
    selected_by_tier: dict[str, list[dict[str, Any]]] = {}
    for tier in ("T1", "T2", "T3", "T4"):
        pool = pools_by_tier[tier]
        rng.shuffle(pool)
        # Keep higher-priority (QRat, K=2, Int ineq, teacher T2) first, shuffled within each priority band
        bands: dict[int, list[dict[str, Any]]] = {}
        for rec in pool:
            bands.setdefault(int(rec["priority"]), []).append(rec)
        ordered: list[dict[str, Any]] = []
        for pri in sorted(bands.keys(), reverse=True):
            b = bands[pri]
            rng.shuffle(b)
            ordered.extend(b)
        chosen = ordered[: tier_targets[tier]]
        rng.shuffle(chosen)
        selected_by_tier[tier] = chosen

    # Interleave deterministically over raw pre-tokenization records so any raw prefix (e.g., 640 records)
    # tracks approximate tier proportions (T2 ~42%, T1 ~16%, T3 ~21%, T4 ~21%); downstream filtering of
    # tokenized sequences exceeding `sft_max_seq_len` can shift realized `tier_seen_in_steps`.
    records: list[dict[str, Any]] = []
    cursors = {t: 0 for t in ("T1", "T2", "T3", "T4")}
    pattern = ("T2", "T2", "T2", "T3", "T4", "T1", "T2", "T3", "T4", "T2", "T1", "T3", "T4", "T2", "T3", "T4", "T2", "T1", "T2")
    p_idx = 0
    while any(cursors[t] < len(selected_by_tier[t]) for t in ("T1", "T2", "T3", "T4")):
        t_pick = pattern[p_idx % len(pattern)]
        p_idx += 1
        if cursors[t_pick] < len(selected_by_tier[t_pick]):
            rec = selected_by_tier[t_pick][cursors[t_pick]]
            cursors[t_pick] += 1
            records.append(
                {
                    "id": rec["id"],
                    "split": rec["split"],
                    "tier": rec["tier"],
                    "is_k2_repair": rec["is_k2_repair"],
                    "messages": rec["messages"],
                }
            )

    # Final fail-closed check: zero validation signatures in selected SFT curriculum!
    for rec in records:
        _, sig_chk = parse_chat_user_context_and_sig(rec["messages"][1]["content"])
        if sig_chk in excl_sigs:
            raise RuntimeError(f"ROUND4_VAL_LEAK_IN_SFT: {rec['id']} leaked excluded validation theorem")

    split_counts = Counter(r["split"] for r in records)
    tier_counts = Counter(r["tier"] for r in records)
    stats = {
        "total_selected": len(records),
        "by_split": dict(sorted(split_counts.items())),
        "by_tier": dict(sorted(tier_counts.items())),
        "k2_graph_init_guard_passed": k2_guard_passed,
        "k2_graph_init_guard_fallback": k2_guard_fallback,
        "skipped_val_excluded": skipped_val_excl,
        "skipped_fragment_ctx": skipped_fragment_ctx,
        "enforce_clean_qrat_context": enforce_clean_qrat_context,
        "qrat_fragment_skipped": qrat_fragment_skipped,
        "qrat_fragment_exempt_count": qrat_fragment_exempt_count,
        "skipped_over_max_char_len": skipped_long,
        "qrat_records_in_pool": qrat_included,
        "poly_records_in_pool": poly_included,
        "ineq_records_in_pool": ineq_included,
        "max_char_len": max_char_len,
        "prompt_style": "rstation_p40_v2",
        "val_seeds_excluded": sorted(val_seed_set),
    }
    return records, stats


def resolve_phase_b_entry_guard(
    *,
    online_groups_active: int,
    online_zero_escape_breaches: int,
    elapsed_sec: float,
    grpo_time_cutoff_sec: float,
    entry_margin_sec: float = 120.0,
) -> tuple[bool, str | None, bool]:
    """Evaluate Phase-B online GRPO entry guard; returns `(enter_grpo, skipped_reason, time_cutoff_hit)`."""
    if online_zero_escape_breaches > 0:
        return False, "escape_breach", False
    if online_groups_active < 4:
        return False, "insufficient_active_groups", False
    if elapsed_sec >= (grpo_time_cutoff_sec - entry_margin_sec):
        return False, "time_guard", True
    return True, None, False
