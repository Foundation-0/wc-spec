"""CPU-only unit tests for Round 04 (`T2` recovery prompts, 3-way split hygiene, & scorer)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from wc_spec.lean_prompts import (
    PURE_INIT_TACTIC_CHEATSHEET_V2,
    TIER_PURE_INIT_HINTS_V2,
    build_rstation_lean_messages,
    build_structured_k2_repair_plan,
)
from wc_spec.stage3_data import (
    ROUND4_CONTAMINATION_SHARDS,
    _is_clean_lean_context,
    build_rstation_assistant_target_v2,
    extract_stage3_lean_proof,
    load_round4_sft_curriculum,
    resolve_phase_b_entry_guard,
    verify_round4_zero_contamination,
)


def test_rstation_p40_v2_prompts_and_repair() -> None:
    sig = "theorem demo_t2 (x y : Int) : 0 ≤ (3 * x - 2 * y) * (3 * x - 2 * y) + 5"
    msgs_v1 = build_rstation_lean_messages(sig, tier="T2", prompt_style="rstation_p40")
    msgs_v2 = build_rstation_lean_messages(sig, tier="T2", prompt_style="rstation_p40_v2")
    if "Int.mul_nonneg_of_nonpos_of_nonpos" in msgs_v1[0]["content"]:
        raise AssertionError("v1 cheatsheet must stay untouched for Round 01..03 parity")
    if "Int.mul_nonneg_of_nonpos_of_nonpos" not in msgs_v2[0]["content"]:
        raise AssertionError("v2 cheatsheet missing Int.mul_nonneg_of_nonpos_of_nonpos")
    if "Int.le_total" not in msgs_v2[1]["content"]:
        raise AssertionError("v2 Turn-1 prompt missing T2 Pure-Init strategy hint")
    for tier in ("T1", "T2", "T3", "T4"):
        if not TIER_PURE_INIT_HINTS_V2.get(tier):
            raise AssertionError(f"missing TIER_PURE_INIT_HINTS_V2[{tier}]")
    if "Int.mul_left_comm" not in PURE_INIT_TACTIC_CHEATSHEET_V2:
        raise AssertionError("v2 cheatsheet missing polynomial normalizer Int.mul_left_comm")
    if "Vec2" in TIER_PURE_INIT_HINTS_V2["T4"][0] or "Mat2" in TIER_PURE_INIT_HINTS_V2["T4"][0]:
        raise AssertionError("v2 T4 hint must not hardcode eval struct identifiers Vec2/Mat2")

    plan = build_structured_k2_repair_plan(
        sig,
        "by omega",
        "Verify.lean:1:1: error: omega could not prove the goal",
        tier="T2",
        prompt_style="rstation_p40_v2",
    )
    if not plan.guard.passed:
        raise AssertionError(f"graph_init_guard unexpectedly rejected valid T2 task: {plan.guard.codes}")
    if "Int.mul_nonneg_of_nonpos_of_nonpos" not in plan.messages[0]["content"]:
        raise AssertionError("K=2 v2 repair prompt missing v2 cheatsheet")


def test_v2_assistant_target_and_clean_context_filter() -> None:
    prf = (
        "by\n"
        "  induction xs generalizing acc with\n"
        "  | nil => simp only [List.length] at h ⊢; omega\n"
        "  | cons x xs ih => simp only [Int.add_mul, Int.mul_add]; exact ih"
    )
    asst = build_rstation_assistant_target_v2(prf, tier="T3")
    if "generalizing `acc`" not in asst:
        raise AssertionError("v2 analysis target did not capture generalizing var")
    if "Int.add_mul" not in asst:
        raise AssertionError("v2 analysis target did not capture Init lemmas")
    body, full_decl = extract_stage3_lean_proof(asst + "<turn|>", "demo_t3")
    if full_decl or "induction xs generalizing acc with" not in body:
        raise AssertionError("extract_stage3_lean_proof failed on v2 target")

    if not _is_clean_lean_context(""):
        raise AssertionError("empty context should be clean")
    if not _is_clean_lean_context("structure QRat where\n  num : Int"):
        raise AssertionError("structure context should be clean")
    if _is_clean_lean_context("rw [Int.mul_assoc]\n  omega"):
        raise AssertionError("mid-proof rw fragment should be rejected")
    if _is_clean_lean_context("(hab : a ≤ b) :"):
        raise AssertionError("mid-signature fragment should be rejected")


def _load_scorer_module():
    scorer_path = REPO_ROOT / "scripts" / "score_round4_t2_recovery.py"
    spec = importlib.util.spec_from_file_location("score_round4_t2_recovery_testmod", scorer_path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"failed to load scorer spec: {scorer_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_p1_1_phase_b_entry_guard() -> None:
    if resolve_phase_b_entry_guard(
        online_groups_active=7, online_zero_escape_breaches=0, elapsed_sec=1400.0, grpo_time_cutoff_sec=1780.0
    ) != (True, None, False):
        raise AssertionError("entry guard should allow GRPO when groups>=4, breaches=0, elapsed<1660")
    if resolve_phase_b_entry_guard(
        online_groups_active=7, online_zero_escape_breaches=0, elapsed_sec=1680.0, grpo_time_cutoff_sec=1780.0
    ) != (False, "time_guard", True):
        raise AssertionError("entry guard must set skipped_reason='time_guard' and time_cutoff_hit=True on time skip")
    if resolve_phase_b_entry_guard(
        online_groups_active=2, online_zero_escape_breaches=0, elapsed_sec=1400.0, grpo_time_cutoff_sec=1780.0
    ) != (False, "insufficient_active_groups", False):
        raise AssertionError("entry guard must classify insufficient_active_groups without time_cutoff_hit")
    if resolve_phase_b_entry_guard(
        online_groups_active=7, online_zero_escape_breaches=1, elapsed_sec=1400.0, grpo_time_cutoff_sec=1780.0
    ) != (False, "escape_breach", False):
        raise AssertionError("entry guard must classify escape_breach first")


def test_p1_4_contamination_completeness_and_p1_5_qrat_filter() -> None:
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        manifest_arts: dict[str, dict[str, object]] = {}

        def _write_jsonl(fname: str, rows: list[dict[str, object]]) -> None:
            text = "\n".join(json.dumps(r) for r in rows) + "\n"
            (cdir / fname).write_text(text, encoding="utf-8")
            manifest_arts[fname] = {"lines": len(rows), "bytes": len(text.encode("utf-8")), "sha256": "0" * 64}

        _write_jsonl("teacher_t2_t4_sft.jsonl", [{"id": "s1", "task_id": "s1", "tier": "T2", "theorem_signature": "theorem t_s1 (n : Nat) : n = n", "prelude_code": "", "verified_proof": "by rfl"}])
        _write_jsonl(
            "teacher_k2_repair_sft.jsonl",
            [
                {
                    "id": "k1",
                    "task_id": "k1",
                    "tier": "T2",
                    "theorem_signature": "theorem t_k1 (n : Nat) : n + 0 = n",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Context:\n```lean\n```\nTarget:\n```lean\ntheorem t_k1 (n : Nat) : n + 0 = n\n```"},
                    ],
                    "failed_attempt": "by rfl",
                    "lean_diagnostic": "error: unsolved goals",
                    "repaired_proof": "by omega",
                }
            ],
        )
        _write_jsonl("base_standalone_verified_tasks.jsonl", [{"task_id": "b1", "tier": "T1", "theorem_signature": "theorem t_b1 (n : Nat) : 0 + n = n", "prelude_code": "", "reference_proof": "by omega"}])
        _write_jsonl("train_only_t2_t4_tasks.jsonl", [{"task_id": "tr1", "seed": 101, "tier": "T2", "subfamily": "demo", "theorem_signature": "theorem t_tr1 (n : Nat) : n ≤ n"}])
        _write_jsonl("teacher_offline_grpo_pack.jsonl", [{"prompt": "Context:\n```lean\n```\nTarget:\n```lean\ntheorem t_g1 (n : Nat) : n = n\n```"}])
        _write_jsonl(
            "base_sft_chat.jsonl",
            [
                {
                    "id": "qrat_frag_1",
                    "tier_tag": "T2",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Context:\n```lean\nrw [Int.mul_assoc]\n  omega\n```\nTarget:\n```lean\ntheorem t_qrat_frag (q : QRat) : q = q\n```"},
                        {"role": "assistant", "content": "by rfl"},
                    ],
                },
                {
                    "id": "qrat_clean_1",
                    "tier_tag": "T2",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Context:\n```lean\nstructure QRat where\n  num : Int\n```\nTarget:\n```lean\ntheorem t_qrat_clean (q : QRat) : q = q\n```"},
                        {"role": "assistant", "content": "by rfl"},
                    ],
                },
            ],
        )
        (cdir / "manifest.json").write_text(json.dumps({"artifacts": manifest_arts}), encoding="utf-8")

        rep = verify_round4_zero_contamination(cdir, ["theorem eval_only (k : Nat) : k + 1 = 1 + k"])
        if not rep["zero_leak_pass"] or not rep["manifest_lines_verified"] or len(rep["shard_statement_counts"]) != len(ROUND4_CONTAMINATION_SHARDS):
            raise AssertionError(f"contamination happy path failed: {rep}")

        # P1-5: default enforce_clean_qrat_context=True rejects fragment QRat and logs qrat_fragment_skipped=1
        _recs_strict, stats_strict = load_round4_sft_curriculum(cdir, target_size=10)
        if stats_strict["qrat_fragment_skipped"] != 1 or stats_strict["qrat_fragment_exempt_count"] != 0:
            raise AssertionError(f"strict QRat fragment filter stats mismatch: {stats_strict}")
        _recs_exempt, stats_exempt = load_round4_sft_curriculum(cdir, target_size=10, enforce_clean_qrat_context=False)
        if stats_exempt["qrat_fragment_skipped"] != 0 or stats_exempt["qrat_fragment_exempt_count"] != 1:
            raise AssertionError(f"exempt QRat fragment filter stats mismatch: {stats_exempt}")

        # P1-4a: manifest.lines mismatch must fail closed
        bad_manifest = {"artifacts": {**manifest_arts, "train_only_t2_t4_tasks.jsonl": {**manifest_arts["train_only_t2_t4_tasks.jsonl"], "lines": 2}}}
        (cdir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        try:
            verify_round4_zero_contamination(cdir, ["theorem eval_only (k : Nat) : k + 1 = 1 + k"])
            raise AssertionError("verify_round4_zero_contamination failed to catch manifest.lines mismatch")
        except RuntimeError as exc:
            if "G2_SHARD_LINE_COUNT_MISMATCH" not in str(exc):
                raise

        # P1-4b: unparseable/empty signature must fail closed
        (cdir / "manifest.json").write_text(json.dumps({"artifacts": manifest_arts}), encoding="utf-8")
        (cdir / "train_only_t2_t4_tasks.jsonl").write_text(json.dumps({"task_id": "tr1", "theorem_signature": ""}) + "\n", encoding="utf-8")
        try:
            verify_round4_zero_contamination(cdir, ["theorem eval_only (k : Nat) : k + 1 = 1 + k"])
            raise AssertionError("verify_round4_zero_contamination failed to catch empty signature")
        except RuntimeError as exc:
            if "G2_UNPARSEABLE_SIGNATURE" not in str(exc):
                raise


def test_p1_2_p2_4_p2_10_scorer_helpers() -> None:
    scorer = _load_scorer_module()

    # P1-2: dynamic Riccati validity (zero hardcoded 768 on post-patch runs)
    v_2048_ok = scorer._derive_riccati_hidden_eval(
        {
            "truncation_max_length": 2048,
            "non_k1_prompt_truncated_tasks": 0,
            "h1_truncated_count": 0,
            "h2_truncated_count": 0,
            "measured_non_k1_tasks": 82,
            "measured_non_k1_mean_rho_hat": 0.0,
        },
        cfg={"riccati_pool_max_length": 2048},
    )
    if v_2048_ok["truncation_max_length"] != 2048 or v_2048_ok["measurement_validity"] != "VALID":
        raise AssertionError(f"genuine rho_hat==0.0 at 2048 must stay VALID: {v_2048_ok}")

    v_2048_trunc = scorer._derive_riccati_hidden_eval(
        {
            "truncation_max_length": 2048,
            "non_k1_prompt_truncated_tasks": 5,
            "measured_non_k1_tasks": 82,
            "measured_non_k1_mean_rho_hat": 0.1,
        },
        cfg={"riccati_pool_max_length": 2048},
    )
    if v_2048_trunc["measurement_validity"] != "INVALID_TRUNCATION_ARTIFACT_PROMPT_EXCEEDS_2048_TOKENS":
        raise AssertionError(f"prompt truncation at 2048 not flagged: {v_2048_trunc}")

    v_legacy = scorer._derive_riccati_hidden_eval(
        {"measured_non_k1_tasks": 82, "measured_non_k1_mean_rho_hat": 0.0},
        cfg={},
    )
    if (
        v_legacy["truncation_max_length"] != 768
        or v_legacy["measurement_validity"] != "INVALID_TRUNCATION_ARTIFACT_PROMPT_EXCEEDS_768_TOKENS"
        or v_legacy["non_k1_prompt_truncated_tasks"] is not None
    ):
        raise AssertionError(f"legacy R04 Riccati audit mismatch: {v_legacy}")

    # P2-4: standalone R1_FORBIDDEN_AXIOM gets dedicated bucket instead of r4_compile_or_timeout
    @dataclass
    class _FakeVerdict:
        passed: bool
        forbidden_axioms: tuple[str, ...]
        rejection_codes: tuple[str, ...]

    rej = scorer._rejection_summary(
        [
            _FakeVerdict(False, ("Classical.choice",), ("R1_FORBIDDEN_AXIOM",)),
            _FakeVerdict(False, ("sorryAx",), ("R1_FORBIDDEN_AXIOM", "R4_LEAN_COMPILE_ERROR")),
        ]
    )
    if rej["r1_forbidden_axiom"] != 1 or rej["r4_compile_or_timeout"] != 1:
        raise AssertionError(f"standalone R1_FORBIDDEN_AXIOM bucketing failed: {rej}")

    # P2-10: fixed-point byte sizing converges cleanly across decimal digit-width crossings
    payload: dict[str, object] = {
        "pad": "x" * 20,
        "kill_gates": {"G10_weft_loom_artifact_contract": {"results_json_bytes": 1}},
    }
    n_bytes = scorer._finalize_g10_bytes_fixed_point(
        payload, lambda nb: {"results_json_bytes": nb}
    )
    rendered = len((json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    if n_bytes != rendered or payload["kill_gates"]["G10_weft_loom_artifact_contract"]["results_json_bytes"] != rendered:
        raise AssertionError(f"fixed-point G10 bytes mismatch: {n_bytes} vs {rendered}")


def main() -> int:
    test_rstation_p40_v2_prompts_and_repair()
    test_v2_assistant_target_and_clean_context_filter()
    test_p1_1_phase_b_entry_guard()
    test_p1_4_contamination_completeness_and_p1_5_qrat_filter()
    test_p1_2_p2_4_p2_10_scorer_helpers()
    print('{"status": "PASS", "tests": 5}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
