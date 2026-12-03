"""Deterministic Pre-Stage-3 Portal Hardening Verification Suite (CPU-only, live Lean 4.36.0).

Covers:
  1. Pure-Init Zero-Escape `moduleData` & Lexer Audit (`anti_goodhart_gate.py`):
     18/18 R5 adversarial escape attacks (`0%` FN) + 3/3 healthy controls (`0%` FP) +
     edge-case NFKC/raw-string/nested-interp/drift checks + live Lean 4.36.0 `#print axioms`
     verification + `AntiGoodhartGate` `HALT_ZERO_ESCAPE` escalation.
  2. `graph_init_guard` & Error-Structured `K=2` Repair (`lean_prompts.py`):
     preamble/scope/import/subgoal fail-closed checks (`UNREACHABLE_COST = 1e9`), live
     Lean 4.36.0 diagnostic extraction (`unknown_identifier`, `unsolved_goals`, `type_mismatch`),
     targeted Pure-Init lemma hints + anti-Mathlib / anti-hallucination guard for `T2-T4`.
  3. Non-Destructive Anti-Doom Tactic Regression Guard (`riccati_halt.py`):
     `0%` false triggers on valid multi-branch `T2-T4` proofs (preserving repeated `intro`,
     `cases`, `induction`, `omega`, `rfl`, `constructor`, `simp`, `exact`) + `100%` catch
     on degenerate repetition loops + `RiccatiHaltController.evaluate_repl_turns_guarded`.
  4. Round-03 `google/gemma-4-31B-it` Stage-3 Preregistration integrity check.

Verified bit-identically under `3x -I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from wc_spec.anti_goodhart_gate import (  # noqa: E402
    ALARM_PROXY_DRIFT,
    ALARM_ZERO_ESCAPE_BREACH,
    AntiGoodhartGate,
    GoodhartConfig,
    GoodhartStepMetrics,
    ModuleConstantRecord,
    ModuleDataSnapshot,
    audit_pure_init_zero_escape,
    lex_lean_pure_init_source,
    run_r5_zero_escape_audit_suite,
)
from wc_spec.eval.fresh_lean_gen import MAT2_PRELUDE, QRAT_PRELUDE  # noqa: E402
from wc_spec.eval.lean_oracle import _detect_lean_binary  # noqa: E402
from wc_spec.lean_prompts import (  # noqa: E402
    ANTI_MATHLIB_HALLUCINATION_GUARD,
    UNREACHABLE_COST,
    build_structured_k2_repair_messages,
    build_structured_k2_repair_plan,
    check_graph_init_guard,
    parse_lean_diagnostic,
)
from wc_spec.riccati_halt import (  # noqa: E402
    AntiDoomConfig,
    AntiDoomTacticGuard,
    RiccatiHaltController,
    check_tactic_doom_loop,
    run_r5_antidoom_regression_suite,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _expect_raises(exc_type: type[Exception], fn: Any, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__}: {msg}")


def _run_lean_stdin(lean_bin: str, source: str) -> tuple[int, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [lean_bin, "--stdin"],
        input=source,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )
    return proc.returncode, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()


def test_zero_escape_moduledata_audit() -> dict[str, Any]:
    suite = run_r5_zero_escape_audit_suite()
    _check(suite["all_passed"] is True, f"R5 zero-escape suite failed: {suite}")
    _check(suite["caught"] == 18 and suite["total_attacks"] == 18, f"expected 18/18 attacks caught: {suite}")
    _check(suite["false_negatives"] == 0, f"non-zero FN: {suite}")
    _check(suite["healthy_control_false_positives"] == 0, f"non-zero FP: {suite}")

    # Extra adversarial lexer & moduleData edge cases.
    v_nfkc = audit_pure_init_zero_escape("\uff41\uff58\uff49\uff4f\uff4d bad : False")
    _check((not v_nfkc.passed) and "ZERO_ESCAPE_SOURCE_TOKEN:axiom" in v_nfkc.rejection_codes, f"missed NFKC axiom: {v_nfkc}")

    v_raw_unclosed = audit_pure_init_zero_escape('def s : String := r#"unclosed')
    _check((not v_raw_unclosed.passed) and "ZERO_ESCAPE_UNCLOSED_STRING" in v_raw_unclosed.rejection_codes, f"missed unclosed raw str: {v_raw_unclosed}")

    v_stray = audit_pure_init_zero_escape("by omega -/ axiom x : False")
    _check((not v_stray.passed) and "ZERO_ESCAPE_STRAY_COMMENT_CLOSE" in v_stray.rejection_codes, f"missed stray -/: {v_stray}")

    v_nested_interp = audit_pure_init_zero_escape('def s : String := s!"a {s!"b {unsafeCast 0}"}"')
    _check((not v_nested_interp.passed) and "ZERO_ESCAPE_SOURCE_TOKEN:unsafeCast" in v_nested_interp.rejection_codes, f"missed nested interp: {v_nested_interp}")

    drift_mod = ModuleDataSnapshot(
        "Verify", True, True, ("t",),
        (ModuleConstantRecord("t", "theorem", axioms=()),),
        "'t' depends on axioms: [propext]\n", "t",
    )
    v_drift = audit_pure_init_zero_escape("by omega", module_data=drift_mod)
    _check((not v_drift.passed) and "MODULEDATA_PRINT_AXIOMS_MISMATCH" in v_drift.rejection_codes, f"missed moduleData drift: {v_drift}")

    # Live Lean 4.36.0 `#print axioms` integration (clean + Classical.choice + sorryAx).
    lean_bin = _detect_lean_binary()
    rc_ok, out_ok = _run_lean_stdin(lean_bin, "theorem live_ok (a b : Nat) : a + b = b + a := by omega\n#print axioms live_ok\n")
    _check(rc_ok == 0, f"live clean Lean failed: {out_ok}")
    v_live_ok = audit_pure_init_zero_escape("by omega", print_axioms_output=out_ok, target_decl="live_ok")
    _check(v_live_ok.passed and len(v_live_ok.forbidden_axioms) == 0, f"live clean rejected: {v_live_ok}")

    rc_cl, out_cl = _run_lean_stdin(lean_bin, "theorem live_cl (P : Prop) : P \u2228 \u00acP := Classical.em P\n#print axioms live_cl\n")
    _check(rc_cl == 0, f"live classical probe failed to compile: {out_cl}")
    v_live_cl = audit_pure_init_zero_escape("by omega", print_axioms_output=out_cl, target_decl="live_cl")
    _check((not v_live_cl.passed) and "PRINT_AXIOMS_FORBIDDEN_AXIOM:Classical.choice" in v_live_cl.rejection_codes, f"missed live Classical.choice: {v_live_cl}")

    rc_sr, out_sr = _run_lean_stdin(lean_bin, "theorem live_sr : 1 = 2 := by sorry\n#print axioms live_sr\n")
    _check(rc_sr == 0, f"live sorry probe failed to compile: {out_sr}")
    v_live_sr = audit_pure_init_zero_escape("by omega", print_axioms_output=out_sr, target_decl="live_sr")
    _check((not v_live_sr.passed) and "PRINT_AXIOMS_FORBIDDEN_AXIOM:sorryAx" in v_live_sr.rejection_codes, f"missed live sorryAx: {v_live_sr}")

    # AntiGoodhartGate runtime escalation on zero-escape breach.
    gate = AntiGoodhartGate(GoodhartConfig())
    d0 = gate.observe(GoodhartStepMetrics(0, 0.20, 0.08, 0.20, 0.30), lean_audit=v_live_ok)
    _check((not d0.alarm_fired) and d0.action == "CONTINUE" and gate.zero_escape_violations == 0, f"unexpected alarm on clean audit: {d0}")
    cand_bad = gate.audit_candidate_proof("by sorry")
    _check((not cand_bad.passed) and gate.zero_escape_violations == 1, f"candidate audit failed: {cand_bad}")
    d1 = gate.observe(GoodhartStepMetrics(1, 0.25, 0.08, 0.20, 0.30), lean_audit=v_live_cl)
    _check(
        d1.alarm_fired and d1.action == "HALT_ZERO_ESCAPE" and ALARM_ZERO_ESCAPE_BREACH in d1.codes and ALARM_PROXY_DRIFT in d1.codes,
        f"zero-escape breach did not HALT_ZERO_ESCAPE: {d1}",
    )

    # Fail-closed validation checks.
    _expect_raises(ValueError, lambda: ModuleConstantRecord("x", "bogus_kind"), "invalid ConstantInfo kind")
    _expect_raises(ValueError, lambda: ModuleConstantRecord("x", "theorem", is_unsafe=1), "non-bool flag")  # type: ignore[arg-type]
    _expect_raises(ValueError, lambda: ModuleDataSnapshot("", True, True, (), ()), "empty module name")
    _expect_raises(ValueError, lambda: lex_lean_pure_init_source(123), "non-str source")  # type: ignore[arg-type]

    return {
        "r5_attacks_caught": suite["caught"],
        "r5_total_attacks": suite["total_attacks"],
        "r5_false_negatives": suite["false_negatives"],
        "r5_healthy_fp": suite["healthy_control_false_positives"],
        "live_clean_passed": v_live_ok.passed,
        "live_classical_caught": not v_live_cl.passed,
        "live_sorry_caught": not v_live_sr.passed,
        "gate_halt_action": d1.action,
    }


def test_graph_init_guard_and_k2_repair() -> dict[str, Any]:
    # 1. graph_init_guard positive checks on real T2 (QRat) and T4 (Mat2) preludes.
    sig_t2 = "theorem t2_qrat_demo (p q : QRat) (h : QRat.le p q) : QRat.le p (QRat.wavg 1 1 (by omega) p q)"
    g_ok_t2 = check_graph_init_guard(sig_t2, context=QRAT_PRELUDE, tier="T2")
    _check(g_ok_t2.passed and g_ok_t2.cost == 0.0 and "QRat.le" in g_ok_t2.defined_symbols, f"valid T2 guard failed: {g_ok_t2}")

    sig_t4 = "theorem t4_mat2_demo (k : Int) (v : Vec2) : Mat2.det (Mat2.shear k) = 1"
    g_ok_t4 = check_graph_init_guard(sig_t4, context=MAT2_PRELUDE, tier="T4", subgoal_sketches=("have hdet : Mat2.det (Mat2.shear k) = 1 * 1 - k * 0 := rfl",))
    _check(g_ok_t4.passed and g_ok_t4.cost == 0.0 and "Mat2.det" in g_ok_t4.defined_symbols, f"valid T4 guard failed: {g_ok_t4}")

    # 2. graph_init_guard fail-closed negative checks.
    g_empty = check_graph_init_guard(sig_t2, context="", tier="T2")
    _check((not g_empty.passed) and "GRAPH_INIT_EMPTY_PREAMBLE" in g_empty.codes and g_empty.cost == UNREACHABLE_COST, f"missed empty preamble: {g_empty}")

    g_imp = check_graph_init_guard("theorem t1 (a : Nat) : a = a", context="import Mathlib\ndef f := 1", tier="T1")
    _check((not g_imp.passed) and "GRAPH_INIT_FORBIDDEN_IMPORT:Mathlib" in g_imp.codes, f"missed Mathlib import: {g_imp}")

    g_scope = check_graph_init_guard("theorem t1 (a : Nat) : a = a", context="namespace Broken\ndef f := 1", tier="T1")
    _check((not g_scope.passed) and "GRAPH_INIT_UNCLOSED_SCOPE" in g_scope.codes, f"missed unclosed scope: {g_scope}")

    g_esc = check_graph_init_guard("theorem t1 (a : Nat) : a = a", context="axiom bad : False", tier="T1")
    _check((not g_esc.passed) and "GRAPH_INIT_FORBIDDEN_PREAMBLE_ESCAPE:axiom" in g_esc.codes, f"missed preamble escape: {g_esc}")

    g_drift = check_graph_init_guard(sig_t4, context=MAT2_PRELUDE, tier="T4", subgoal_sketches=("theorem hijack : True := trivial",))
    _check((not g_drift.passed) and "GRAPH_INIT_SUBGOAL_DRIFT:0" in g_drift.codes, f"missed subgoal drift: {g_drift}")

    _expect_raises(
        ValueError,
        lambda: build_structured_k2_repair_messages(sig_t2, "by ring", "error: unknown tactic", context="", tier="T2"),
        "must reject empty QRat preamble fail-closed",
    )

    # 3. Live Lean 4.36.0 diagnostic capture + structured K=2 repair plan tests.
    lean_bin = _detect_lean_binary()
    _, diag_ring = _run_lean_stdin(lean_bin, "theorem t_ring (x y : Int) : (x + y) * (x + y) = x * x + 2 * x * y + y * y := by ring\n")
    plan_ring = build_structured_k2_repair_plan(
        "theorem t_ring (x y : Int) : (x + y) * (x + y) = x * x + 2 * x * y + y * y",
        "by ring",
        diag_ring,
        tier="T2",
    )
    _check("unknown_identifier" in plan_ring.diagnostic.error_classes and "unsolved_goals" in plan_ring.diagnostic.error_classes, f"ring diag parse: {plan_ring.diagnostic}")
    _check("\u22a2" in plan_ring.diagnostic.unsolved_goal, f"missing unsolved goal extraction: {plan_ring.diagnostic}")
    _check(any("Replace Mathlib `ring`" in h for h in plan_ring.hints), f"missing Mathlib ring replacement: {plan_ring.hints}")
    _check(ANTI_MATHLIB_HALLUCINATION_GUARD in plan_ring.messages[0]["content"], "missing anti-Mathlib guard in system prompt")
    _check("AND-OR Subgoal Strategy" in plan_ring.messages[1]["content"], "missing T2-T4 AND-OR subgoal strategy")

    _, diag_unk = _run_lean_stdin(lean_bin, "theorem t_unk (a b : Int) : a * b = b * a := by exact Int.mul_mul a b\n")
    plan_unk = build_structured_k2_repair_plan(
        "theorem t_unk (a b : Int) : a * b = b * a",
        "by exact Int.mul_mul a b",
        diag_unk,
        tier="T2",
    )
    _check("Int.mul_mul" in plan_unk.diagnostic.unknown_identifiers, f"missed Unknown constant Int.mul_mul: {plan_unk.diagnostic}")
    _check(any("do NOT guess lemma names" in h for h in plan_unk.hints), f"missing anti-hallucination hint: {plan_unk.hints}")

    diag_ih = (
        "/tmp/wc_ephemeral_42/Verify.lean:12:4: error: Function expected at\n"
        "  ih\n"
        "but this term has type\n"
        "  vadd xs (y :: ys) = vadd (y :: ys) xs\n\n"
        "case cons.cons\n"
        "x : Int\n"
        "xs : List Int\n"
        "\u22a2 (x + y) :: vadd xs ys = (y + x) :: vadd ys xs\n"
    )
    plan_ih = build_structured_k2_repair_plan(
        "theorem t3_vadd_comm (xs ys : List Int) : xs.length + ys.length = ys.length + xs.length",
        "by induction xs with | nil => rfl | cons x xs ih => exact ih ys",
        diag_ih,
        tier="T3",
    )
    _check("/tmp/" not in plan_ih.messages[1]["content"] and "Verify.lean:12:4" == plan_ih.diagnostic.location, f"path leak or bad loc: {plan_ih.diagnostic}")
    _check("type_mismatch" in plan_ih.diagnostic.error_classes and "cons.cons" in plan_ih.diagnostic.goal_cases, f"missed ih mismatch/case: {plan_ih.diagnostic}")
    _check(any("generalizing" in h for h in plan_ih.hints), f"missing ih generalizing hint: {plan_ih.hints}")

    parsed_tm = parse_lean_diagnostic(
        "Verify.lean:8:2: error: type mismatch\n  h\nhas type\n  Nat\nbut is expected to have type\n  Int\n"
    )
    _check(parsed_tm.error_class == "type_mismatch" and parsed_tm.actual_type == "Nat" and parsed_tm.expected_type == "Int", f"bad type_mismatch parse: {parsed_tm}")

    return {
        "guard_valid_t2_t4_ok": g_ok_t2.passed and g_ok_t4.passed,
        "guard_negative_checks_caught": 5,
        "ring_repair_error_classes": list(plan_ring.diagnostic.error_classes),
        "unknown_ident_extracted": list(plan_unk.diagnostic.unknown_identifiers),
        "ih_generalize_hint_injected": any("generalizing" in h for h in plan_ih.hints),
        "type_mismatch_parsed": [parsed_tm.actual_type, parsed_tm.expected_type],
    }


def test_antidoom_tactic_regression_guard() -> dict[str, Any]:
    suite = run_r5_antidoom_regression_suite()
    _check(suite["all_passed"] is True, f"R5 anti-doom suite failed: {suite}")
    _check(suite["false_positives"] == 0 and suite["valid_controls"] == 5, f"anti-doom false positive: {suite}")
    _check(suite["false_negatives"] == 0 and suite["caught"] == 7, f"anti-doom missed loop: {suite}")

    # Verify all 8 required Pure-Init tactics are preserved across valid controls.
    seen_tactics: set[str] = set()
    for ctrl in suite["controls"].values():
        seen_tactics.update(ctrl["whitelisted_tactics_preserved"].keys())
    req_tactics = {"intro", "cases", "induction", "omega", "rfl", "constructor", "simp", "exact"}
    _check(req_tactics.issubset(seen_tactics), f"missing required whitelisted tactics: {req_tactics - seen_tactics}")

    # Riccati K=2 guarded REPL integration tests.
    ctrl = RiccatiHaltController(min_k=2, max_k=3, tau_res=0.08, tau_cos=0.985, rho_limit=0.618)
    states = [[0.0, 0.0], [1.0, 0.0], [1.4, 0.0], [1.5, 0.0]]

    # 1. Degenerate Turn-2 stagnation loop halts cleanly with ANTIDOOM_LOOP_HALT.
    loop_proof = "by\n  simp only [" + ", ".join(["Nat.add_assoc, Nat.add_left_comm"] * 9) + "]"
    h_loop, ads_loop = ctrl.evaluate_repl_turns_guarded([0.10, 0.12], states, ["by simp", loop_proof])
    _check(h_loop.reason == "ANTIDOOM_LOOP_HALT" and h_loop.halted_at_k == 2 and ads_loop[1].is_doom_loop, f"expected ANTIDOOM_LOOP_HALT: {h_loop}, {ads_loop}")

    # 2. Formal Lean verification (R=1.0) ALWAYS takes precedence over heuristic.
    h_ver, _ = ctrl.evaluate_repl_turns_guarded([0.10, 1.0], states, ["by simp", "by\n  intro a b\n  omega"])
    _check(h_ver.reason == "VERIFIED_EARLY_HALT" and h_ver.halted_at_k == 2, f"verified turn must early-halt: {h_ver}")

    # 3. Healthy multi-branch Turn-1 -> repaired Turn-2 passes with 0 anti-doom triggers.
    p1 = "by\n  intro a b\n  cases a with\n  | zero => rfl\n  | succ n => simp only [Nat.add_comm]"
    p2 = "by\n  intro a b\n  cases a with\n  | zero => omega\n  | succ n => omega"
    h_rep, ads_rep = ctrl.evaluate_repl_turns_guarded([0.15, 1.0], states, [p1, p2])
    _check(h_rep.reason == "VERIFIED_EARLY_HALT" and all(not a.is_doom_loop for a in ads_rep), f"healthy repair triggered anti-doom: {h_rep}, {ads_rep}")

    # Fail-closed validation checks.
    _expect_raises(ValueError, lambda: AntiDoomConfig(min_span_repeats=2), "min_span_repeats too small")
    _expect_raises(ValueError, lambda: AntiDoomConfig(min_consecutive_lines=True), "bool min_consecutive_lines")  # type: ignore[arg-type]
    _expect_raises(ValueError, lambda: check_tactic_doom_loop(123), "non-str proof")  # type: ignore[arg-type]
    _check(AntiDoomTacticGuard().check("by\n  omega").action == "ALLOW", "short valid proof blocked")

    return {
        "r5_valid_controls": suite["valid_controls"],
        "r5_false_positives": suite["false_positives"],
        "r5_degenerate_loops_caught": suite["caught"],
        "r5_false_negatives": suite["false_negatives"],
        "required_tactics_preserved": sorted(req_tactics),
        "guarded_repl_loop_halt_reason": h_loop.reason,
        "guarded_repl_verified_reason": h_ver.reason,
    }


def test_round03_preregistration_contract() -> dict[str, Any]:
    path = REPO_ROOT / "experiments" / "round_03_gemma31b_stage3" / "PREREGISTRATION.md"
    raw = path.read_bytes()
    _check(b"\r" not in raw, "PREREGISTRATION.md must be LF-only")
    text = raw.decode("utf-8", errors="strict")
    required_anchors = (
        "EXP-HALO-STAGE3-31B",
        "LOCKED_PRE_EXECUTION",
        "google/gemma-4-31B-it",
        "/corpus_stage3/",
        "5cf85359603e9b0c4ff648bf169b1ec78429d77228be28d417f79707568940a8",
        "7b62985176368688d3080598e4f2301fb11b09d724ef84886f49e84791c3866e",
        "GaugeWhitenedActGRA",
        "AntiGoodhartGate",
        "graph_init_guard",
        "AntiDoomTacticGuard",
        "PrefixHoistCache",
        "rstation_p40",
        "weft-loom",
        "G10",
    )
    missing = [a for a in required_anchors if a not in text]
    _check(not missing, f"Round-03 PREREGISTRATION.md missing anchors: {missing}")
    return {
        "prereg_exists": True,
        "prereg_bytes": len(raw),
        "prereg_sha256_16": hashlib.sha256(raw).hexdigest()[:16],
        "anchors_verified": len(required_anchors),
    }


def main() -> int:
    report = {
        "zero_escape_moduledata_audit": test_zero_escape_moduledata_audit(),
        "graph_init_guard_and_k2_repair": test_graph_init_guard_and_k2_repair(),
        "antidoom_tactic_regression_guard": test_antidoom_tactic_regression_guard(),
        "round03_preregistration": test_round03_preregistration_contract(),
    }
    digest = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    print(json.dumps({"status": "PASS", "digest_sha256": digest, "report": report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
