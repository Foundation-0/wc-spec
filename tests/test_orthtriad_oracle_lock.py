# SPDX-License-Identifier: Apache-2.0
"""Unit and R5 adversarial tests for P435/P438 OrthTriad Oracle-Lock in wc-spec."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
BUNDLE_DIR = REPO_ROOT / "experiments" / "dec05_orthtriad_oracle_lock"
for _p in (SRC_DIR, BUNDLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_orthtriad_oracle_lock import PINNED_BUNDLE_DIGESTS  # noqa: E402
from wc_spec.eval.oracle_lock_p435_p438 import (  # noqa: E402
    AirlockClearedToken,
    OracleLockError,
    ZoneATrustedToken,
    ZoneBUntrustedToken,
    audit_lean4_oracle_lock_source,
    check_g1_hyp_consistency,
    check_g2_spec_unambiguity,
    check_g4_spec_jail,
    check_g5_detreduce_and_tolerance_free,
    check_g6_typed_capability_and_hygiene,
    compute_detreduce_qsafe,
    issue_airlock_cleared_token,
    lex_lean4_source,
    run_r5_negative_controls,
    strict_json_loads,
    verify_orthtriad_bundle,
)


class TestOrthTriadOracleLock(unittest.TestCase):
    def test_static_bundle_and_all_r5_controls(self) -> None:
        verdict = verify_orthtriad_bundle(BUNDLE_DIR, PINNED_BUNDLE_DIGESTS, live_lean=False)
        self.assertTrue(verdict["overall_pass"])
        self.assertEqual(verdict["total_theorems"], 38)
        self.assertEqual(verdict["axiom_verification_mode"], "static_only")
        self.assertFalse(verdict["live_lean_verified"])
        self.assertEqual(verdict["r5_negative_controls"]["total_controls"], 30)
        self.assertTrue(verdict["r5_negative_controls"]["all_caught"])

    def test_p438_c1_c2_c4_and_import_lean(self) -> None:
        with self.assertRaises(OracleLockError) as c1:
            audit_lean4_oracle_lock_source("#eval IO.println \"forged\"\n")
        self.assertEqual(c1.exception.code, "ERR_P438_C1_EVAL_MARKER_FORGERY")

        with self.assertRaises(OracleLockError) as c2a:
            audit_lean4_oracle_lock_source("def q : Char := '\"'\ntheorem t : False := by sorry\n")
        self.assertEqual(c2a.exception.code, "ERR_P435_G3_ESCAPE_HATCH")

        with self.assertRaises(OracleLockError) as c2b:
            audit_lean4_oracle_lock_source('def r : String := r#"\\"#\ntheorem t : False := by sorry\n')
        self.assertEqual(c2b.exception.code, "ERR_P435_G3_ESCAPE_HATCH")

        with self.assertRaises(OracleLockError) as c4:
            audit_lean4_oracle_lock_source("def A.«_@».B : Nat := 0\n")
        self.assertEqual(c4.exception.code, "ERR_P438_C4_INTERNAL_IDENT_FORGERY")

        with self.assertRaises(OracleLockError) as imp:
            audit_lean4_oracle_lock_source("import Lean\ntheorem t : True := trivial\n")
        self.assertEqual(imp.exception.code, "ERR_P438_IMPORT_LEAN_FORBIDDEN")

    def test_nested_comments_and_raw_strings(self) -> None:
        src = '/- outer /- nested sorry -/ still comment #eval -/\ndef s := r##"sorry " #eval"##\ntheorem ok : Nat := 1\n'
        lex = lex_lean4_source(src)
        self.assertEqual(lex.comment_count, 1)
        self.assertEqual(lex.raw_string_count, 1)
        res = audit_lean4_oracle_lock_source(src)
        self.assertTrue(res["pass"])

    def test_g1_g2_g5_g6_positive_and_negative(self) -> None:
        g1 = check_g1_hyp_consistency(["a", "b"], [([1, 1], 10), ([-1, 0], -3)], witness=[4, 5])
        self.assertTrue(g1["witness_verified"])
        g2 = check_g2_spec_unambiguity([0, 1, 2, 3], [0, 2, 4, 6], lambda x, y: y == 2 * x)
        self.assertTrue(g2["unique_output_everywhere"])
        self.assertEqual(compute_detreduce_qsafe(1 << 20, 1 << 13), 29)
        g5 = check_g5_detreduce_and_tolerance_free([10, -3, 42, 99])
        self.assertEqual(g5["exact_sum"], 148)
        g6a = check_g6_typed_capability_and_hygiene(ZoneATrustedToken("verifier"))
        self.assertEqual(g6a["capability_class"], "ZoneATrustedToken")
        key = b"orthtriad-test-airlock-hmac-key-v1"
        tok = issue_airlock_cleared_token("doc.pdf", "a" * 64, hmac_key=key)
        g6c = check_g6_typed_capability_and_hygiene(tok, airlock_hmac_key=key)
        self.assertEqual(g6c["capability_class"], "AirlockClearedToken")
        with self.assertRaises(OracleLockError) as forged:
            check_g6_typed_capability_and_hygiene(AirlockClearedToken("doc.pdf", "a" * 64, "b" * 64), airlock_hmac_key=key)
        self.assertEqual(forged.exception.code, "ERR_P435_G6_FORGED_AIRLOCK_TOKEN")
        with self.assertRaises(OracleLockError):
            check_g6_typed_capability_and_hygiene(ZoneBUntrustedToken("doc.pdf"))
        r5 = run_r5_negative_controls(BUNDLE_DIR, PINNED_BUNDLE_DIGESTS)
        self.assertTrue(r5["all_caught"])

    def test_p1_3_open_in_axiom_and_r2_hardening(self) -> None:
        for exploit in (
            "open Nat in axiom evil : False\ntheorem t : True := trivial\n",
            "theorem t : True := trivial; axiom evil : False\n",
            "open Nat in opaque secret : Nat := 0\n",
            "open Nat in partial def inf (x : Nat) : Nat := inf x\n",
            "open Nat in extern def c_fn : Nat := 0\n",
        ):
            with self.assertRaises(OracleLockError) as exc:
                audit_lean4_oracle_lock_source(exploit)
            self.assertEqual(exc.exception.code, "ERR_P435_G3_ESCAPE_HATCH")

        with self.assertRaises(OracleLockError) as imp:
            audit_lean4_oracle_lock_source("open Nat in import Lean\ntheorem t : True := trivial\n")
        self.assertEqual(imp.exception.code, "ERR_P438_IMPORT_LEAN_FORBIDDEN")

        with self.assertRaises(OracleLockError) as nz:
            strict_json_loads('{"v": -0.0}')
        self.assertEqual(nz.exception.code, "ERR_JSON_NEGATIVE_ZERO")
        self.assertEqual(strict_json_loads('{"v": 0.00, "w": 0.0E0}'), {"v": 0.0, "w": 0.0})

        with self.assertRaises(OracleLockError) as ov:
            compute_detreduce_qsafe(1 << 80, 1 << 80)
        self.assertEqual(ov.exception.code, "ERR_G5_QSAFE_OVERFLOW")

        with self.assertRaises(OracleLockError) as trav:
            check_g4_spec_jail(BUNDLE_DIR, {"../README.md": "a" * 64})
        self.assertEqual(trav.exception.code, "ERR_P435_G4_PATH_TRAVERSAL")

    def test_p1_8_meta_ft_yaml_launcher_and_h4_dryrun(self) -> None:
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        self.assertTrue(smd._contains_forbidden_claude("claude_3_5_sonnet"))
        self.assertTrue(smd._contains_forbidden_claude("anthropic_v1"))
        self.assertFalse(smd._contains_forbidden_claude("meta-models/Muse-Glimmer-30B"))

        for yml, exp_method in (
            ("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml", "sft"),
            ("experiments/meta_sam31_firewall_scale/halo_ft_meta/dpo_muse_glimmer_30b.yaml", "preference/dpo"),
            ("experiments/meta_sam31_firewall_scale/halo_ft_meta/offline_grpo_muse_glimmer_30b.yaml", "grpo/offline"),
        ):
            plan = lmf.validate_and_stage_ft_meta_launch(config_path=Path(yml))
            self.assertTrue(plan["overall_pass"])
            self.assertEqual(plan["halo_method"], exp_method)
            self.assertFalse(plan["subprocess_invoked"])
            self.assertEqual(plan["container_command"], ["halo", "launch", exp_method, yml])
            self.assertEqual(len(plan["verified_datasets"]), 2)
            self.assertTrue(plan["orthtriad_preflight"]["contraction_certified"])

    def test_r3_p1_1_live_halo_launch_argv_and_p2_3_to_6(self) -> None:
        from fractions import Fraction
        import tempfile
        from types import SimpleNamespace

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402
        from wc_spec.eval.oracle_lock_p435_p438 import _DECL_START_RE  # noqa: E402

        # P2-3: Cyrillic homoglyph H4 Claude check
        self.assertTrue(smd._contains_forbidden_claude("cl\u0430ude-opus"))

        # P1-1: --live --confirm-live-spend invokes REAL `halo launch <method> <config>` argv with --max-budget-usd 28.0
        for yml, exp_method in (
            ("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml", "sft"),
            ("experiments/meta_sam31_firewall_scale/halo_ft_meta/dpo_muse_glimmer_30b.yaml", "preference/dpo"),
            ("experiments/meta_sam31_firewall_scale/halo_ft_meta/offline_grpo_muse_glimmer_30b.yaml", "grpo/offline"),
        ):
            invoked: list[tuple[list[str], dict]] = []

            def _mock_subproc(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                invoked.append((list(cmd), dict(kwargs)))
                return SimpleNamespace(returncode=0)

            res = lmf.validate_and_stage_ft_meta_launch(
                config_path=Path(yml),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda name: "/mock/bin/halo" if name == "halo" else None,
                subprocess_runner=_mock_subproc,
            )
            self.assertTrue(res["overall_pass"])
            self.assertEqual(res["mode"], "LIVE_EXECUTED")
            self.assertTrue(res["subprocess_invoked"])
            self.assertEqual(res["subprocess_returncode"], 0)
            self.assertEqual(len(invoked), 1)
            self.assertEqual(invoked[0][0], ["/mock/bin/halo", "launch", exp_method, yml])
            self.assertEqual(invoked[0][1]["env"]["HALO_MAX_BUDGET_USD"], "28.00")
            self.assertEqual(invoked[0][1]["env"]["HALO_OPT_ORTHTRIAD_QSI"], "1")

        # P1-1 fail-closed: non-zero rc & recipe cost exceeding --max-budget-usd
        with self.assertRaises(smd.StagingError) as e_rc:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda _: "/mock/bin/halo",
                subprocess_runner=lambda *a, **k: SimpleNamespace(returncode=1),
            )
        self.assertEqual(e_rc.exception.code, "ERR_HALO_LAUNCH_FAILED")

        with self.assertRaises(smd.StagingError) as e_cap:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(5, 1),  # sft est $7.20 > $5.00
            )
        self.assertEqual(e_cap.exception.code, "ERR_RECIPE_EXCEEDS_BUDGET_CAP")

        # P2-4: Absolute YAML dataset path escape (/etc/hosts) rejected fail-closed
        with tempfile.TemporaryDirectory(prefix="orthtriad_p2_4_") as tmp:
            evil_yaml = Path(tmp) / "sft_escape.yaml"
            evil_yaml.write_text(
                "model_name_or_path: meta-models/Muse-Glimmer-30B\n"
                "dataset: /etc/hosts\n"
                "eval_dataset: /etc/hostname\n",
                encoding="utf-8",
            )
            with self.assertRaises(smd.StagingError) as e_esc:
                lmf.validate_and_stage_ft_meta_launch(config_path=evil_yaml)
            self.assertEqual(e_esc.exception.code, "ERR_YAML_DATASET_PATH_ESCAPE")

        # P2-5: G6 trusted_receipts binds source_id (accepts matching pair, rejects replay & bare string)
        g6_ok = check_g6_typed_capability_and_hygiene(
            AirlockClearedToken("doc_A", "a" * 64, "0" * 64),
            trusted_receipts=frozenset({("doc_A", "a" * 64)}),
        )
        self.assertTrue(g6_ok["pass"])
        with self.assertRaises(OracleLockError) as e_rep:
            check_g6_typed_capability_and_hygiene(
                AirlockClearedToken("doc_EVIL", "a" * 64, "0" * 64),
                trusted_receipts=frozenset({("doc_A", "a" * 64)}),
            )
        self.assertEqual(e_rep.exception.code, "ERR_P435_G6_FORGED_AIRLOCK_TOKEN")
        with self.assertRaises(OracleLockError) as e_unb:
            check_g6_typed_capability_and_hygiene(
                AirlockClearedToken("doc_A", "a" * 64, "0" * 64),
                trusted_receipts=frozenset({"a" * 64}),  # type: ignore[arg-type]
            )
        self.assertEqual(e_unb.exception.code, "ERR_P435_G6_UNBOUND_REGISTRY")

        # P2-6: _DECL_START_RE detects `example` declarations
        self.assertIsNotNone(_DECL_START_RE.search("example : True := trivial"))


if __name__ == "__main__":
    unittest.main()
