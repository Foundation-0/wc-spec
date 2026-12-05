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
            self.assertTrue(plan["staged_paths_canonical_absolute"])
            self.assertEqual(plan["container_command"][:3], ["halo", "launch", exp_method])
            self.assertTrue(Path(plan["container_command"][3]).is_absolute())
            expected_ds_cnt = 1
            self.assertEqual(len(plan["verified_datasets"]), expected_ds_cnt)
            self.assertTrue(plan["orthtriad_preflight"]["contraction_certified"])
            self.assertTrue(plan["orthtriad_preflight"]["real_dataset_preflight"]["dyadic_stop_safe"])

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
            self.assertEqual(invoked[0][0][:3], ["/mock/bin/halo", "launch", exp_method])
            self.assertTrue(Path(invoked[0][0][3]).is_absolute())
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
                "test_size: 0.1\n",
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

    def test_r4_p1_1_os_chdir_halo_root_and_p1_3_budget_and_watchdog(self) -> None:
        from fractions import Fraction
        import os
        import subprocess
        import tempfile
        from types import SimpleNamespace

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        # P2-6 mirror: IPA \u0251 Claude homoglyph caught in stage_meta_dec9_dryrun too
        self.assertTrue(smd._contains_forbidden_claude("cl\u0251ude-4"))

        # P1-1: Passing wc-spec as --halo-root MUST fail closed BEFORE halo launch!
        with self.assertRaises(smd.StagingError) as e_root:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                halo_root=REPO_ROOT,
            )
        self.assertEqual(e_root.exception.code, "ERR_INVALID_HALO_ROOT")

        # P1-1: Simulate upstream `halo/cli.py:307` `os.chdir(fake_halo_root)` for ALL 3 recipes!
        with tempfile.TemporaryDirectory(prefix="orthtriad_fake_halo_root_") as fake_root_str:
            fake_root = Path(fake_root_str).resolve()
            for rel_script in lmf.METHOD_TRAINING_SCRIPT_REL.values():
                p_scr = fake_root / rel_script
                p_scr.parent.mkdir(parents=True, exist_ok=True)
                p_scr.write_text("# stub training script\n", encoding="utf-8")
            tpl = fake_root / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
            tpl.parent.mkdir(parents=True, exist_ok=True)
            tpl.write_text("{{ bos_token }}\n", encoding="utf-8")

            for yml, exp_method in (
                ("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml", "sft"),
                ("experiments/meta_sam31_firewall_scale/halo_ft_meta/dpo_muse_glimmer_30b.yaml", "preference/dpo"),
                ("experiments/meta_sam31_firewall_scale/halo_ft_meta/offline_grpo_muse_glimmer_30b.yaml", "grpo/offline"),
            ):
                verified_after_chdir: list[str] = []

                def _chdir_sim_runner(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    self.assertEqual(cmd[:3], ["/mock/bin/halo", "launch", exp_method])
                    self.assertIn("--root", cmd)
                    staged_cfg = Path(cmd[3])
                    self.assertTrue(staged_cfg.is_absolute())
                    self.assertTrue(staged_cfg.is_file())
                    prev_cwd = os.getcwd()
                    try:
                        # Exact simulation of `halo/cli.py:307` `os.chdir(root)`!
                        os.chdir(fake_root)
                        staged_txt = staged_cfg.read_text(encoding="utf-8")
                        ds_list = smd._extract_yaml_dataset_paths(staged_txt)
                        exp_ds_n = 1
                        self.assertEqual(len(ds_list), exp_ds_n)
                        for ds_p in ds_list:
                            self.assertTrue(Path(ds_p).is_absolute(), f"relative path survived: {ds_p}")
                            self.assertTrue(Path(ds_p).is_file(), f"dataset broken after os.chdir(root): {ds_p}")
                            verified_after_chdir.append(ds_p)
                        raw_out, abs_out = lmf.resolve_recipe_output_dir(staged_txt, REPO_ROOT)
                        self.assertIsNotNone(raw_out)
                        self.assertTrue(Path(str(raw_out)).is_absolute())
                        self.assertTrue(abs_out is not None and abs_out.is_relative_to(REPO_ROOT.resolve()))
                        ct = lmf.extract_yaml_chat_template(staged_txt)
                        self.assertIsNotNone(ct)
                        self.assertTrue(Path(str(ct)).is_file(), f"chat_template missing under chdir(root): {ct}")
                    finally:
                        os.chdir(prev_cwd)
                    return SimpleNamespace(returncode=0)

                res = lmf.validate_and_stage_ft_meta_launch(
                    config_path=Path(yml),
                    max_budget_usd=Fraction(28, 1),
                    live=True,
                    confirm_live_spend=True,
                    halo_root=fake_root,
                    which_fn=lambda _: "/mock/bin/halo",
                    subprocess_runner=_chdir_sim_runner,
                )
                self.assertTrue(res["overall_pass"])
                self.assertEqual(len(verified_after_chdir), 1)

        # P1-1: Real non-mocked `halo.cli launch ... --dry_run` verification when sibling halo-private & typer exist
        real_halo_root = REPO_ROOT.parent / "halo-private"
        if (real_halo_root / "halo" / "cli.py").is_file():
            try:
                import typer  # type: ignore[import-not-found]  # noqa: F401
                has_typer = True
            except Exception:
                has_typer = False
            if has_typer:
                with tempfile.TemporaryDirectory(prefix="orthtriad_real_halo_cli_") as tmp_cli:
                    for yml, exp_method in (
                        ("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml", "sft"),
                        ("experiments/meta_sam31_firewall_scale/halo_ft_meta/dpo_muse_glimmer_30b.yaml", "preference/dpo"),
                        ("experiments/meta_sam31_firewall_scale/halo_ft_meta/offline_grpo_muse_glimmer_30b.yaml", "grpo/offline"),
                    ):
                        raw_txt = (REPO_ROOT / yml).read_text(encoding="utf-8")
                        ds_map = {
                            rel: smd.resolve_repo_experiment_dataset(rel, REPO_ROOT)
                            for rel in smd._extract_yaml_dataset_paths(raw_txt)
                        }
                        _, abs_out = lmf.resolve_recipe_output_dir(raw_txt, REPO_ROOT)
                        staged_p = Path(tmp_cli) / f"{Path(yml).stem}.resolved.yaml"
                        staged_p.write_text(
                            lmf.materialize_resolved_recipe_yaml(
                                raw_txt, resolved_datasets=ds_map, resolved_output_dir=abs_out
                            ),
                            encoding="utf-8",
                        )
                        cli_proc = subprocess.run(
                            [sys.executable, "-B", "-m", "halo.cli", "launch", exp_method, str(staged_p), "--root", str(real_halo_root), "--dry_run"],
                            env={**os.environ, "PYTHONPATH": str(real_halo_root)},
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(cli_proc.returncode, 0, msg=cli_proc.stderr)
                        self.assertIn(str(staged_p.resolve()), cli_proc.stdout)

        # P1-3: HALO_MAX_BUDGET_USD env cap aborts BEFORE halo launch is ever invoked!
        called_env_cap: list[list[str]] = []
        with self.assertRaises(smd.StagingError) as e_env:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                env_override={"HALO_MAX_BUDGET_USD": "5.00"},  # sft est $7.20 > $5.00!
                which_fn=lambda _: "/mock/bin/halo",
                subprocess_runner=lambda cmd, **k: (called_env_cap.append(cmd), SimpleNamespace(returncode=0))[1],
            )
        self.assertEqual(e_env.exception.code, "ERR_RECIPE_EXCEEDS_BUDGET_CAP")
        self.assertEqual(called_env_cap, [])

        # P1-3: Active watchdog terminates Popen when live spend exceeds HALO_MAX_BUDGET_USD!
        class _FakeMetaPopen:
            def __init__(self) -> None:
                self.terminated = False

            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                self.terminated = True

            def kill(self) -> None:
                self.terminated = True

            def wait(self, timeout: float | None = None) -> int:
                return -15

        fake_mp = _FakeMetaPopen()
        wd_clock = [100.0]

        def _wd_sleep(dt: float) -> None:
            wd_clock[0] += float(dt)

        spend_seq = iter([Fraction(0, 1), Fraction(29, 1)])  # pre-flight $0 -> 30s in-flight $29 > $28 cap!
        with self.assertRaises(smd.StagingError) as e_wd:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda _: "/mock/bin/halo",
                popen_factory=lambda *a, **k: fake_mp,
                clock_mono_fn=lambda: wd_clock[0],
                sleep_fn=_wd_sleep,
                budget_spend_probe_fn=lambda: next(spend_seq, Fraction(29, 1)),
            )
        self.assertEqual(e_wd.exception.code, "ERR_HALO_BUDGET_CAP_EXCEEDED")
        self.assertTrue(fake_mp.terminated)

    def test_r5_p1_5_p2_1_p2_3_p2_5_try_finally_child_reap_credit_probe_pgid_and_yaml_quotes(self) -> None:
        from fractions import Fraction
        import os
        import subprocess
        import tempfile
        import time

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        # 1. R5 P1-5 + P2-3: Real OS Popen child + grandchild MUST be terminated & reaped (poll() is not None)
        #    when budget_spend_probe_fn() raises RuntimeError!
        with tempfile.TemporaryDirectory(prefix="orthtriad_r5_reap_") as tmp:
            tmp_p = Path(tmp)
            gc_pid_file = tmp_p / "gc.pid"
            spawned: list[subprocess.Popen[bytes]] = []

            def _real_popen_factory(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
                self.assertTrue(kwargs.get("start_new_session"))
                child_code = (
                    "import pathlib, subprocess, sys, time; "
                    f"gp = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(gp.pid)); "
                    "time.sleep(60)"
                )
                p = subprocess.Popen(
                    [sys.executable, "-B", "-c", child_code],
                    start_new_session=True,
                )
                spawned.append(p)
                deadline = time.monotonic() + 2.0
                while not gc_pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                return p

            probe_calls = {"n": 0}
            reap_clock = [100.0]

            def _reap_sleep(dt: float) -> None:
                reap_clock[0] += float(dt)

            def _raising_inflight_probe() -> Fraction:
                probe_calls["n"] += 1
                if probe_calls["n"] == 1:
                    return Fraction(0, 1)  # pre-launch check passes
                raise RuntimeError("simulated transient network reset inside spend probe")

            with self.assertRaises(smd.StagingError) as e_probe:
                lmf.validate_and_stage_ft_meta_launch(
                    config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                    max_budget_usd=Fraction(28, 1),
                    live=True,
                    confirm_live_spend=True,
                    which_fn=lambda _: "/mock/bin/halo",
                    popen_factory=_real_popen_factory,
                    clock_mono_fn=lambda: reap_clock[0],
                    sleep_fn=_reap_sleep,
                    budget_spend_probe_fn=_raising_inflight_probe,
                )
            self.assertEqual(e_probe.exception.code, "ERR_BUDGET_PROBE_FAILED")
            # 1 pre-launch + 3 consecutive in-flight errors at 30s/60s/90s -> 4 total calls
            self.assertEqual(probe_calls["n"], 4)
            self.assertEqual(len(spawned), 1)
            self.assertIsNotNone(spawned[0].poll(), "paid child process was orphaned on budget_spend_probe_fn RuntimeError!")
            if gc_pid_file.is_file():
                gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
                dead = False
                for _ in range(30):
                    try:
                        os.kill(gc_pid, 0)
                        time.sleep(0.02)
                    except ProcessLookupError:
                        dead = True
                        break
                self.assertTrue(dead, f"grandchild pid={gc_pid} survived process-group teardown")

            # Also verify unexpected non-probe exception (e.g. sleep_fn raises KeyboardInterrupt/RuntimeError)
            # STILL reaps the child unconditionally via `finally:`!
            spawned2: list[subprocess.Popen[bytes]] = []

            def _real_popen_simple(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
                p = subprocess.Popen(
                    [sys.executable, "-B", "-c", "import time; time.sleep(60)"],
                    start_new_session=True,
                )
                spawned2.append(p)
                return p

            with self.assertRaises(RuntimeError):
                lmf._run_watched_subprocess(
                    cmd=["/mock/bin/halo", "launch", "sft", "/tmp/x.yaml"],
                    cwd=str(REPO_ROOT),
                    env=dict(os.environ),
                    timeout_s=60,
                    effective_budget_usd=Fraction(28, 1),
                    hourly_rate_usd_q=Fraction(227, 50),
                    popen_factory=_real_popen_simple,
                    clock_mono_fn=lambda: 100.0,
                    sleep_fn=lambda _: (_ for _ in ()).throw(RuntimeError("unexpected watchdog loop fault")),
                )
            self.assertEqual(len(spawned2), 1)
            self.assertIsNotNone(spawned2[0].poll(), "child process was orphaned when watchdog loop raised RuntimeError!")

        # 2. R5 P2-1: make_halo_credit_spend_probe wires exact-micros HaloClient.credit_summary fail-closed,
        #    and wall_clock_only mode is honestly disclosed when no API key/probe is configured.
        class _FakeHaloCreditClient:
            def __init__(self, seq: list[tuple[int, dict]]) -> None:
                self.seq = list(seq)
                self.idx = 0

            def credit_summary(self, *, budget_usd: float = 28.0) -> tuple[int, dict, float]:
                item = self.seq[min(self.idx, len(self.seq) - 1)]
                self.idx += 1
                return item[0], item[1], 1.5

        hc_ok = _FakeHaloCreditClient([(200, {"spent_micros": 12_500_000}), (200, {"spent_micros": 29_000_000})])
        probe_fn = lmf.make_halo_credit_spend_probe(hc_ok, budget_usd=Fraction(28, 1))
        self.assertEqual(probe_fn(), Fraction(25, 2))
        self.assertEqual(probe_fn(), Fraction(29, 1))

        hc_err = _FakeHaloCreditClient([(503, {"error": "unavailable"})])
        with self.assertRaises(smd.StagingError) as e_hc:
            lmf.make_halo_credit_spend_probe(hc_err, budget_usd=Fraction(28, 1))()
        self.assertEqual(e_hc.exception.code, "ERR_BUDGET_PROBE_FAILED")

        class _QuickDonePopen:
            def poll(self) -> int:
                return 0

        res_wc_only = lmf.validate_and_stage_ft_meta_launch(
            config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
            max_budget_usd=Fraction(28, 1),
            live=True,
            confirm_live_spend=True,
            env_override={},
            spend_probe_mode="auto",
            which_fn=lambda _: "/mock/bin/halo",
            popen_factory=lambda *a, **k: _QuickDonePopen(),
            clock_mono_fn=lambda: 100.0,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(res_wc_only["spend_probe_mode"], "wall_clock_only")
        self.assertEqual(res_wc_only["watchdog_telemetry"]["spend_probe_mode"], "wall_clock_only")
        self.assertTrue(res_wc_only["watchdog_telemetry"]["process_group_isolated"])

        # 3. R5 P2-5: Quote-aware YAML `#` handling + post-rewrite output_dir absoluteness assertion!
        ds_train = (REPO_ROOT / "experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_train.jsonl").resolve()
        quoted_yaml = (
            'model_name_or_path: meta-models/Muse-Glimmer-30B\n'
            'run_name: "meta #1 #safe" # real trailing comment\n'
            'dataset:\n'
            '- experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_train.jsonl # train comment\n'
            'test_size: 0.1 # split comment\n'
            'output_dir: "checkpoints/run#1" # output comment\n'
        )
        raw_out, abs_out = lmf.resolve_recipe_output_dir(quoted_yaml, REPO_ROOT)
        self.assertEqual(raw_out, "checkpoints/run#1")
        self.assertEqual(abs_out, (REPO_ROOT / "checkpoints/run#1").resolve())
        staged_quoted = lmf.materialize_resolved_recipe_yaml(
            quoted_yaml,
            resolved_datasets={
                "experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_train.jsonl": ds_train,
            },
            resolved_output_dir=abs_out,
        )
        self.assertIn('run_name: "meta #1 #safe" # real trailing comment', staged_quoted)
        staged_raw_out, staged_abs_out = lmf.resolve_recipe_output_dir(staged_quoted, REPO_ROOT)
        self.assertIsNotNone(staged_raw_out)
        self.assertTrue(Path(str(staged_raw_out)).is_absolute())
        self.assertEqual(staged_abs_out, abs_out)

        # Negative P2-5: YAML missing output_dir line when resolved_output_dir is requested fails closed!
        yaml_no_out = (
            "model_name_or_path: meta-models/Muse-Glimmer-30B\n"
            "dataset:\n"
            "- experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_train.jsonl\n"
            "test_size: 0.1\n"
        )
        with self.assertRaises(smd.StagingError) as e_out:
            lmf.materialize_resolved_recipe_yaml(
                yaml_no_out,
                resolved_datasets={
                    "experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_train.jsonl": ds_train,
                },
                resolved_output_dir=abs_out,
            )
        self.assertEqual(e_out.exception.code, "ERR_STAGED_YAML_RELATIVE_OUTPUT_DIR")

    def test_r6_p1_2_throttled_30s_3strike_delta_vs_pool_and_key_resolution(self) -> None:
        """R6 P1-2: Prove 30s probe throttle (<=3 calls/60s, NEVER 4 Hz), 3-strike tolerance (2 survive, 3rd killpg),
        delta-vs-$28-cap / cumulative-vs-$500-pool math, and Meta/env key resolution (NEVER reading chabi/halo.txt)."""
        from fractions import Fraction
        import os
        import subprocess
        import tempfile
        import time

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        self.assertEqual(lmf.DEFAULT_SPEND_PROBE_INTERVAL_SEC, 30.0)
        self.assertEqual(lmf.DEFAULT_MAX_CONSECUTIVE_PROBE_ERRORS, 3)
        self.assertEqual(lmf.DEFAULT_HALO_POOL_BUDGET_USD, Fraction(500, 1))

        # 1. 60s simulated run at 0.25s watchdog tick MUST throttle credit probe to <= 3 calls total (1 pre + 2 in-flight)!
        sim_t = [1000.0]

        def _sim_sleep(dt: float) -> None:
            sim_t[0] += float(dt)

        class _TimedDonePopen:
            def __init__(self, finish_at: float) -> None:
                self.finish_at = finish_at

            def poll(self) -> int | None:
                return 0 if sim_t[0] >= self.finish_at else None

        calls_60s = {"n": 0}

        def _probe_60s() -> Fraction:
            calls_60s["n"] += 1
            # Prior 30-day White Circle account spend is $120.00 (>> $28.00 IC cap!),
            # and this run adds only $5.00 delta ($125.00 cumulative <= $500 pool, $5.00 delta <= $28 cap) -> MUST PASS!
            if calls_60s["n"] == 1:
                return Fraction(120, 1)
            return Fraction(125, 1)

        res_60s = lmf.validate_and_stage_ft_meta_launch(
            config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
            max_budget_usd=Fraction(28, 1),
            live=True,
            confirm_live_spend=True,
            which_fn=lambda _: "/mock/bin/halo",
            popen_factory=lambda *a, **k: _TimedDonePopen(1060.0),
            clock_mono_fn=lambda: sim_t[0],
            sleep_fn=_sim_sleep,
            budget_spend_probe_fn=_probe_60s,
        )
        self.assertTrue(res_60s["overall_pass"])
        # Total calls across pre-launch + 60s run (240 poll ticks): strictly <= 3 (NOT 241!)
        self.assertLessEqual(calls_60s["n"], 3)
        self.assertEqual(res_60s["watchdog_telemetry"]["probe_calls"], 2)
        self.assertEqual(res_60s["watchdog_telemetry"]["baseline_spend_usd_q"], "120/1")
        self.assertEqual(res_60s["watchdog_telemetry"]["probed_usd_q"], "125/1")
        self.assertEqual(res_60s["watchdog_telemetry"]["delta_spend_usd_q"], "5/1")
        self.assertEqual(res_60s["watchdog_telemetry"]["pool_budget_usd_q"], "500/1")

        # 2. 3-strike transient-error tolerance: 2 consecutive errors survive and reset on 3rd valid 200!
        sim_t2 = [2000.0]

        def _sim_sleep2(dt: float) -> None:
            sim_t2[0] += float(dt)

        class _TimedDonePopen2:
            def poll(self) -> int | None:
                return 0 if sim_t2[0] >= 2095.0 else None

        seq_2err_survive = {"n": 0}

        def _probe_2err_then_ok() -> Fraction:
            seq_2err_survive["n"] += 1
            if seq_2err_survive["n"] == 1:
                return Fraction(200, 1)  # pre-launch baseline $200/500 pool
            if seq_2err_survive["n"] in (2, 3):
                raise RuntimeError("HTTP 429 transient rate-limit blip")
            return Fraction(206, 1)  # recovered: +$6 delta <= $28 cap, $206 <= $500 pool

        res_survive = lmf.validate_and_stage_ft_meta_launch(
            config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
            max_budget_usd=Fraction(28, 1),
            live=True,
            confirm_live_spend=True,
            which_fn=lambda _: "/mock/bin/halo",
            popen_factory=lambda *a, **k: _TimedDonePopen2(),
            clock_mono_fn=lambda: sim_t2[0],
            sleep_fn=_sim_sleep2,
            budget_spend_probe_fn=_probe_2err_then_ok,
        )
        self.assertTrue(res_survive["overall_pass"])
        self.assertEqual(res_survive["watchdog_telemetry"]["probe_errors"], 2)
        self.assertEqual(res_survive["watchdog_telemetry"]["delta_spend_usd_q"], "6/1")

        # 3. Delta cap breach ($120 baseline -> $149 cumulative => $29 delta > $28 cap, even though $149 << $500 pool!)
        sim_t3 = [3000.0]

        def _sim_sleep3(dt: float) -> None:
            sim_t3[0] += float(dt)

        class _NeverDonePopen:
            def __init__(self) -> None:
                self.killed = False

            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                self.killed = True

            def kill(self) -> None:
                self.killed = True

            def wait(self, timeout: float | None = None) -> int:
                return -15

        p_delta = _NeverDonePopen()
        delta_seq = iter([Fraction(120, 1), Fraction(149, 1)])
        with self.assertRaises(smd.StagingError) as e_delta:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda _: "/mock/bin/halo",
                popen_factory=lambda *a, **k: p_delta,
                clock_mono_fn=lambda: sim_t3[0],
                sleep_fn=_sim_sleep3,
                budget_spend_probe_fn=lambda: next(delta_seq, Fraction(149, 1)),
            )
        self.assertEqual(e_delta.exception.code, "ERR_HALO_BUDGET_CAP_EXCEEDED")
        self.assertTrue(p_delta.killed)

        # 4. Pool cap breach: pre-launch $495 + $7.20 > $500 pool fails closed BEFORE launch;
        #    and in-flight $492 baseline -> $501 cumulative ($9 delta <= $28 cap, but $501 > $500 pool) kills cleanly!
        with self.assertRaises(smd.StagingError) as e_pool_pre:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda _: "/mock/bin/halo",
                budget_spend_probe_fn=lambda: Fraction(495, 1),
            )
        self.assertEqual(e_pool_pre.exception.code, "ERR_HALO_POOL_BUDGET_EXCEEDED")

        sim_t4 = [4000.0]

        def _sim_sleep4(dt: float) -> None:
            sim_t4[0] += float(dt)

        p_pool = _NeverDonePopen()
        pool_seq = iter([Fraction(492, 1), Fraction(501, 1)])
        with self.assertRaises(smd.StagingError) as e_pool_live:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda _: "/mock/bin/halo",
                popen_factory=lambda *a, **k: p_pool,
                clock_mono_fn=lambda: sim_t4[0],
                sleep_fn=_sim_sleep4,
                budget_spend_probe_fn=lambda: next(pool_seq, Fraction(501, 1)),
            )
        self.assertEqual(e_pool_live.exception.code, "ERR_HALO_POOL_BUDGET_EXCEEDED")
        self.assertTrue(p_pool.killed)

        # 5. 3rd consecutive probe error kills REAL OS process group via killpg (child + grandchild reaped)
        with tempfile.TemporaryDirectory(prefix="orthtriad_r6_3strike_") as tmp:
            tmp_p = Path(tmp)
            gc_pid_file = tmp_p / "gc3.pid"
            real_p: list[subprocess.Popen[bytes]] = []
            sim_t5 = [5000.0]

            def _sim_sleep5(dt: float) -> None:
                sim_t5[0] += float(dt)

            def _popen_pg(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
                self.assertTrue(kwargs.get("start_new_session"))
                code = (
                    "import pathlib, subprocess, sys, time; "
                    "gp = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(gp.pid)); "
                    "time.sleep(60)"
                )
                p = subprocess.Popen([sys.executable, "-B", "-c", code], start_new_session=True)
                real_p.append(p)
                deadline = time.monotonic() + 2.0
                while not gc_pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                return p

            err3_n = {"n": 0}

            def _probe_3strikes() -> Fraction:
                err3_n["n"] += 1
                if err3_n["n"] == 1:
                    return Fraction(50, 1)
                raise RuntimeError(f"outage #{err3_n['n'] - 1}")

            with self.assertRaises(smd.StagingError) as e_3s:
                lmf.validate_and_stage_ft_meta_launch(
                    config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                    max_budget_usd=Fraction(28, 1),
                    live=True,
                    confirm_live_spend=True,
                    which_fn=lambda _: "/mock/bin/halo",
                    popen_factory=_popen_pg,
                    clock_mono_fn=lambda: sim_t5[0],
                    sleep_fn=_sim_sleep5,
                    budget_spend_probe_fn=_probe_3strikes,
                )
            self.assertEqual(e_3s.exception.code, "ERR_BUDGET_PROBE_FAILED")
            self.assertEqual(err3_n["n"], 4)  # 1 pre + 3 strikes at 30s/60s/90s
            self.assertEqual(len(real_p), 1)
            self.assertIsNotNone(real_p[0].poll())
            if gc_pid_file.is_file():
                gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
                dead = False
                for _ in range(30):
                    try:
                        os.kill(gc_pid, 0)
                        time.sleep(0.02)
                    except ProcessLookupError:
                        dead = True
                        break
                self.assertTrue(dead, f"grandchild pid={gc_pid} survived 3-strike killpg")

            # 6. R7 P1-2: Strict secret-domain isolation — ONLY White Circle credentials enter HaloClient;
            #    META_API_KEY / META_KEY_FILE / chabi/meta.txt NEVER touch HaloClient or us.whitecircle.com!
            c_both, src_both = lmf._build_live_halo_credit_client(
                env_map={"META_API_KEY": "LLM|synthetic-meta-secret-0001", "WHITECIRCLE_API_KEY": "wc-synthetic-wc-key-0002"},
            )
            self.assertEqual(src_both, "env:WHITECIRCLE_API_KEY")
            self.assertEqual(c_both.key_source, "env:WHITECIRCLE_API_KEY")
            self.assertEqual(c_both._api_key, "wc-synthetic-wc-key-0002")
            self.assertEqual(c_both.region, "us")
            self.assertNotIn("halo.txt", c_both.key_source)

            c_wc_env, src_wc_env = lmf._build_live_halo_credit_client(
                env_map={"WHITECIRCLE_API_KEY": "wceu-synthetic-test-key-0003"},
            )
            self.assertEqual(src_wc_env, "env:WHITECIRCLE_API_KEY")
            self.assertEqual(c_wc_env.key_source, "env:WHITECIRCLE_API_KEY")
            self.assertEqual(c_wc_env._api_key, "wceu-synthetic-test-key-0003")
            self.assertEqual(c_wc_env.region, "eu")

            fake_wc_file = tmp_p / "wc_synthetic.txt"
            fake_wc_file.write_text("wc-synthetic-file-key-0004\n", encoding="utf-8")
            os.chmod(fake_wc_file, 0o600)
            c_wc_file, src_wc_file = lmf._build_live_halo_credit_client(
                env_map={"WHITECIRCLE_KEY_FILE": str(fake_wc_file)},
            )
            self.assertEqual(src_wc_file, "$WHITECIRCLE_KEY_FILE/wc_synthetic.txt")
            self.assertEqual(c_wc_file._api_key, "wc-synthetic-file-key-0004")
            self.assertNotIn("halo.txt", c_wc_file.key_source)

            # Without White Circle env credentials (even if META_API_KEY or META_KEY_FILE is set), fails closed!
            for bad_env in (
                {},
                {"META_API_KEY": "LLM|synthetic-meta-only-0005"},
                {"META_KEY_FILE": str(fake_wc_file)},
            ):
                with self.assertRaises(smd.StagingError) as e_nokey:
                    lmf._build_live_halo_credit_client(env_map=bad_env)
                self.assertEqual(e_nokey.exception.code, "ERR_BUDGET_PROBE_FAILED")

    def test_r7_p1_2_secret_domain_isolation_and_p2_1_p2_3_hardening(self) -> None:
        """R7 P1-2, P2-1, P2-3: Strict Meta-vs-WhiteCircle secret-domain isolation (0 HTTP calls for LLM|),
        fail-closed post-exit spend probe, and finite watchdog interval validation."""
        from fractions import Fraction
        import io
        import json
        import os
        import tempfile
        import urllib.request

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        tools_dir = REPO_ROOT.parent / "expedition" / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import halo_client as hc  # type: ignore[import-not-found]

        captured_reqs: list[tuple[str, str]] = []
        orig_urlopen = urllib.request.urlopen

        class _MockResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __init__(self, body: bytes) -> None:
                self._buf = io.BytesIO(body)

            def read(self) -> bytes:
                return self._buf.read()

            def __enter__(self) -> "_MockResp":
                return self

            def __exit__(self, *args: object) -> None:
                pass

        def _capture_urlopen(req: object, *args: object, **kwargs: object) -> _MockResp:
            url = str(getattr(req, "full_url", req))
            auth = ""
            if hasattr(req, "get_header"):
                auth = str(req.get_header("Authorization") or "")
            captured_reqs.append((url, auth))
            if "LLM|" in auth:
                raise RuntimeError(f"CRITICAL: Meta LLM| key leaked to {url}!")
            return _MockResp(json.dumps({"total_micros": 1_000_000}).encode("utf-8"))

        class _QuickZeroProc:
            def __init__(self) -> None:
                self.pid = 0

            def poll(self) -> int:
                return 0

            def terminate(self) -> None:
                pass

            def kill(self) -> None:
                pass

            def wait(self, timeout: float | None = None) -> int:
                return 0

        urllib.request.urlopen = _capture_urlopen  # type: ignore[assignment]
        try:
            # (a) Passing fake LLM|test directly to HaloClient fails closed immediately with 0 HTTP calls!
            with self.assertRaises(ValueError) as e_hc_llm:
                hc.HaloClient(api_key="LLM|test")
            self.assertEqual(str(e_hc_llm.exception), "META_KEY_REJECTED_FOR_HALO_CLIENT")
            with self.assertRaises(ValueError) as e_hc_llm_us:
                hc.HaloClient(api_key="LLM|test", region="us", base_url="https://us.whitecircle.com")
            self.assertEqual(str(e_hc_llm_us.exception), "META_KEY_REJECTED_FOR_HALO_CLIENT")
            self.assertEqual(captured_reqs, [])

            # (b1) launch_meta_ft_orthtriad with ONLY META_API_KEY (WHITECIRCLE_API_KEY unset):
            #      --spend-probe-mode auto stays in wall_clock_only (0 HTTP calls, 0 LLM| sent to HaloClient!)
            res_meta_only = lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                env_override={"META_API_KEY": "LLM|synthetic-meta-live-0001"},
                which_fn=lambda _: "/mock/bin/halo",
                popen_factory=lambda *a, **k: _QuickZeroProc(),
                clock_mono_fn=lambda: 10.0,
                sleep_fn=lambda _: None,
                spend_probe_mode="auto",
            )
            self.assertTrue(res_meta_only["overall_pass"])
            self.assertEqual(res_meta_only["spend_probe_mode"], "wall_clock_only")
            self.assertEqual(res_meta_only["spend_probe_key_source"], "none")
            self.assertEqual(captured_reqs, [])

            # (b2) Forced --spend-probe-mode halo_credit_summary with ONLY META_API_KEY / META_KEY_FILE -> fails closed, 0 HTTP!
            with tempfile.TemporaryDirectory(prefix="orthtriad_r7_meta_iso_") as tmp:
                fake_meta_p = Path(tmp) / "fake_meta.txt"
                fake_meta_p.write_text("LLM|synthetic-meta-file-0002\n", encoding="utf-8")
                os.chmod(fake_meta_p, 0o600)
                with self.assertRaises(smd.StagingError) as e_force_meta:
                    lmf.validate_and_stage_ft_meta_launch(
                        config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                        max_budget_usd=Fraction(28, 1),
                        key_path=fake_meta_p,
                        live=True,
                        confirm_live_spend=True,
                        env_override={"META_API_KEY": "LLM|synthetic-meta-live-0001", "META_KEY_FILE": str(fake_meta_p)},
                        which_fn=lambda _: "/mock/bin/halo",
                        popen_factory=lambda *a, **k: _QuickZeroProc(),
                        clock_mono_fn=lambda: 10.0,
                        sleep_fn=lambda _: None,
                        spend_probe_mode="halo_credit_summary",
                    )
                self.assertEqual(e_force_meta.exception.code, "ERR_BUDGET_PROBE_FAILED")
                self.assertEqual(captured_reqs, [])

                # (b3) LLM| accidentally placed inside WHITECIRCLE_API_KEY or WHITECIRCLE_KEY_FILE -> rejected fail-closed, 0 HTTP!
                for poison_env in (
                    {"WHITECIRCLE_API_KEY": "LLM|poisoned-wc-env-0003"},
                    {"WHITECIRCLE_KEY_FILE": str(fake_meta_p)},
                    {"WHITECIRCLE_API_KEY": "sk-non-whitecircle-prefix-0004"},
                ):
                    with self.assertRaises(smd.StagingError) as e_poison:
                        lmf._build_live_halo_credit_client(env_map=poison_env)
                    self.assertEqual(e_poison.exception.code, "ERR_BUDGET_PROBE_FAILED")
                self.assertEqual(captured_reqs, [])

            # (c) When BOTH META_API_KEY and WHITECIRCLE_API_KEY are set, ONLY WHITECIRCLE_API_KEY is sent to HaloClient!
            res_both = lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                env_override={
                    "META_API_KEY": "LLM|synthetic-meta-never-send-0005",
                    "WHITECIRCLE_API_KEY": "wc-synthetic-wc-live-0006",
                },
                which_fn=lambda _: "/mock/bin/halo",
                popen_factory=lambda *a, **k: _QuickZeroProc(),
                clock_mono_fn=lambda: 10.0,
                sleep_fn=lambda _: None,
                spend_probe_mode="auto",
            )
            self.assertTrue(res_both["overall_pass"])
            self.assertEqual(res_both["spend_probe_mode"], "halo_credit_summary")
            self.assertEqual(res_both["spend_probe_key_source"], "env:WHITECIRCLE_API_KEY")
            self.assertGreaterEqual(len(captured_reqs), 2)
            for url, auth in captured_reqs:
                self.assertIn("us.whitecircle.com/api/usage", url)
                self.assertEqual(auth, "Bearer wc-synthetic-wc-live-0006")
                self.assertNotIn("LLM|", auth)
        finally:
            urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]

        # (d) R7 P2-3: Non-finite / non-positive probe_interval_s & poll_interval_s rejected fail-closed!
        for bad_iv in (float("inf"), float("nan"), 0.0, -5.0, True):
            with self.assertRaises(smd.StagingError, msg=f"bad probe_interval_s={bad_iv!r}") as e_iv:
                lmf.validate_and_stage_ft_meta_launch(
                    config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                    max_budget_usd=Fraction(28, 1),
                    live=False,
                    probe_interval_s=bad_iv,  # type: ignore[arg-type]
                )
            self.assertEqual(e_iv.exception.code, "ERR_INVALID_WATCHDOG_CONFIG")

        with self.assertRaises(smd.StagingError) as e_poll_inf:
            lmf._run_watched_subprocess(
                cmd=["true"],
                cwd=str(REPO_ROOT),
                env={},
                timeout_s=60,
                effective_budget_usd=Fraction(28, 1),
                hourly_rate_usd_q=Fraction(227, 50),
                popen_factory=lambda *a, **k: _QuickZeroProc(),
                clock_mono_fn=lambda: 1.0,
                sleep_fn=lambda _: None,
                poll_interval_s=float("inf"),
            )
        self.assertEqual(e_poll_inf.exception.code, "ERR_INVALID_WATCHDOG_CONFIG")

        # (e) R7 P2-1: Final post-exit spend probe failure MUST fail closed (NEVER swallow error & return rc=0!)
        post_err_calls = {"n": 0}

        def _post_exit_always_fail() -> Fraction:
            post_err_calls["n"] += 1
            if post_err_calls["n"] == 1:
                return Fraction(10, 1)  # pre-launch baseline ok
            raise RuntimeError(f"post-exit HTTP 429 #{post_err_calls['n']}")

        with self.assertRaises(smd.StagingError) as e_post_fail:
            lmf.validate_and_stage_ft_meta_launch(
                config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
                max_budget_usd=Fraction(28, 1),
                live=True,
                confirm_live_spend=True,
                which_fn=lambda _: "/mock/bin/halo",
                popen_factory=lambda *a, **k: _QuickZeroProc(),
                clock_mono_fn=lambda: 5.0,
                sleep_fn=lambda _: None,
                budget_spend_probe_fn=_post_exit_always_fail,
                max_consecutive_probe_errors=3,
            )
        self.assertEqual(e_post_fail.exception.code, "ERR_BUDGET_PROBE_FAILED")
        self.assertEqual(post_err_calls["n"], 4)  # 1 pre-launch + 3 bounded post-exit retries -> fail closed

        # Single transient post-exit blip retries cleanly and reports exact non-zero delta_spend_usd_q!
        post_retry_calls = {"n": 0}

        def _post_exit_retry_ok() -> Fraction:
            post_retry_calls["n"] += 1
            if post_retry_calls["n"] == 1:
                return Fraction(10, 1)  # pre-launch baseline
            if post_retry_calls["n"] == 2:
                raise RuntimeError("single transient post-exit 429")
            return Fraction(14, 1)  # +$4 delta

        res_retry_ok = lmf.validate_and_stage_ft_meta_launch(
            config_path=Path("experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_lora_muse_glimmer_30b.yaml"),
            max_budget_usd=Fraction(28, 1),
            live=True,
            confirm_live_spend=True,
            which_fn=lambda _: "/mock/bin/halo",
            popen_factory=lambda *a, **k: _QuickZeroProc(),
            clock_mono_fn=lambda: 5.0,
            sleep_fn=lambda _: None,
            budget_spend_probe_fn=_post_exit_retry_ok,
            max_consecutive_probe_errors=3,
        )
        self.assertTrue(res_retry_ok["overall_pass"])
        self.assertEqual(post_retry_calls["n"], 3)
        self.assertEqual(res_retry_ok["watchdog_telemetry"]["delta_spend_usd_q"], "4/1")
        self.assertEqual(res_retry_ok["watchdog_telemetry"]["probe_errors"], 1)

    def test_r8_halo_v130_coentry2_parser_renderer_and_r7_p2_hardening(self) -> None:
        from fractions import Fraction
        import json
        import warnings

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        # 1. R8 P2: Strict non-bool non-negative int check on spent_micros in _build_halo_credit_spend_probe
        class _BadSpentClient:
            def __init__(self, bad_val: object) -> None:
                self.bad_val = bad_val

            def credit_summary(self, *, budget_usd: float = 500.0) -> tuple[int, dict[str, object], float]:
                return 200, {"spent_micros": self.bad_val}, 1.0

        for bad_val in (True, False, "100", 1.5, -1, None):
            probe_fn = lmf.make_halo_credit_spend_probe(_BadSpentClient(bad_val), budget_usd=Fraction(500, 1))
            with self.assertRaises(smd.StagingError) as e_bad:
                probe_fn()
            self.assertEqual(e_bad.exception.code, "ERR_BUDGET_PROBE_FAILED")

        # 2. R8 P2: Exotic BOM/ZWSP/NUL prefixed LLM| keys rejected before any HTTP
        for bad_key in (" \ufeffLLM|exotic-meta-1", "\x00LLM|exotic-meta-2", "\u200bLLM|exotic-meta-3"):
            with self.assertRaises(smd.StagingError) as e_meta:
                lmf._build_live_halo_credit_client(env_map={"WHITECIRCLE_API_KEY": bad_key})
            self.assertEqual(e_meta.exception.code, "ERR_BUDGET_PROBE_FAILED")
            self.assertIn("META_KEY_REJECTED_FOR_HALO_CLIENT", e_meta.exception.message)

        # 3. Blocker 1 + 2: Real HaloArgumentParser(allow_extra_keys=False) on offline_grpo_muse_glimmer_30b.yaml
        halo_repo = REPO_ROOT.parent / "halo-private"
        if halo_repo.is_dir() and str(halo_repo) not in sys.path:
            sys.path.insert(0, str(halo_repo))
        from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # type: ignore[import-not-found]
        from halo.configs.parallelism_arguments import ParallelismArguments  # type: ignore[import-not-found]
        from halo.configs.parser import HaloArgumentParser  # type: ignore[import-not-found]
        from halo.configs.script_arguments import ModelArguments  # type: ignore[import-not-found]
        from halo.data.pipeline.prompt_completion import render_prompt_completions  # type: ignore[import-not-found]

        yml_path = REPO_ROOT / "experiments" / "meta_sam31_firewall_scale" / "halo_ft_meta" / "offline_grpo_muse_glimmer_30b.yaml"
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
            parser = HaloArgumentParser(
                (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
            )
            s_args, g_cfg, _, _ = parser.parse_yaml_file(str(yml_path), allow_extra_keys=False)
            self.assertEqual(s_args.test_size, 0.1)
            self.assertEqual(g_cfg.loss_type, "dapo")

        # Real render_prompt_completions on coentry2 offline_grpo_train.jsonl sample rows (0 TypeError!)
        def _render(messages: list[dict[str, object]]) -> str:
            return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)

        ds_path = REPO_ROOT / "experiments" / "meta_sam31_firewall_scale" / "halo_ft_meta" / "offline_grpo_train.jsonl"
        for raw_ln in ds_path.read_text(encoding="utf-8").splitlines()[:5]:
            row = json.loads(raw_ln)
            p_txt, c_txts = render_prompt_completions(
                _render,
                row["prompt"],
                [("completions", comp) for comp in row["completions"]],
            )
            self.assertIn("<user>", p_txt)
            self.assertEqual(len(c_txts), 4)
            self.assertTrue(all(ct.startswith("<assistant>") for ct in c_txts))

    def test_r9_all_three_ft_meta_yamls_halo_v130_parser_and_fail_closed_guards(self) -> None:
        """R9 P0-1/P0-2/P1-1/P1-2/P2-4/P2-6: Prove ALL 3 wc-spec YAMLs pass real HaloArgumentParser(allow_extra_keys=False)
        and any `eval_dataset:`, invalid `test_size:`, or unknown HALO key fails closed in launcher, dry-run, and parser."""
        import shutil
        import tempfile
        import warnings
        import torch

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import launch_meta_ft_orthtriad as lmf  # noqa: E402
        import stage_meta_dec9_dryrun as smd  # noqa: E402

        halo_repo = REPO_ROOT.parent / "halo-private"
        self.assertTrue((halo_repo / "halo" / "configs" / "parser.py").is_file())
        if str(halo_repo) not in sys.path:
            sys.path.insert(0, str(halo_repo))
        from halo.configs.parser import HaloArgumentParser  # type: ignore[import-not-found]

        ft_dir = REPO_ROOT / "experiments" / "meta_sam31_firewall_scale" / "halo_ft_meta"
        cpu_overrides = ["--bf16=false", "--use_cpu=true"] if not torch.cuda.is_available() else []

        recipe_specs = (
            ("sft_lora_muse_glimmer_30b.yaml", "sft"),
            ("dpo_muse_glimmer_30b.yaml", "preference/dpo"),
            ("offline_grpo_muse_glimmer_30b.yaml", "grpo/offline"),
        )
        for fname, method in recipe_specs:
            rel_cfg = Path("experiments/meta_sam31_firewall_scale/halo_ft_meta") / fname
            abs_cfg = ft_dir / fname
            raw_txt = abs_cfg.read_text(encoding="utf-8")

            # 1. Schema validator + launcher dry-run + integrated HaloArgumentParser verification
            self.assertEqual(smd.validate_halo_yaml_schema(raw_txt, cfg_name=fname), 0.1)
            plan = lmf.validate_and_stage_ft_meta_launch(config_path=rel_cfg)
            self.assertTrue(plan["overall_pass"])
            self.assertEqual(plan["test_size"], 0.1)
            self.assertEqual(len(plan["verified_datasets"]), 1)
            self.assertTrue(plan["halo_parser_verification"]["verified"])
            self.assertFalse(plan["halo_parser_verification"]["allow_extra_keys"])

            # 2. Direct real HaloArgumentParser(allow_extra_keys=False) on each YAML
            arg_classes = lmf._resolve_halo_arg_classes(method, halo_repo)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
                parser = HaloArgumentParser(arg_classes)
                vals = parser.load_values([str(abs_cfg), *cpu_overrides])
                s_args, _, m_args, _ = parser.parse_dict(vals, allow_extra_keys=False)
                self.assertEqual(s_args.test_size, 0.1)
                self.assertTrue(m_args.use_peft)
                self.assertTrue(bool(m_args.lora_target_modules))
                if method == "sft":
                    self.assertFalse(s_args.freeze_vision_tower)

        # 3. Comment containing `eval_dataset:` is ignored safely (quote/comment-aware)
        sft_base_txt = (ft_dir / "sft_lora_muse_glimmer_30b.yaml").read_text(encoding="utf-8")
        commented_ok = sft_base_txt + "# eval_dataset: ignored_in_comment\n"
        self.assertEqual(smd.validate_halo_yaml_schema(commented_ok, cfg_name="commented"), 0.1)

        # 4. R5 negative controls: ANY `eval_dataset:` injection fails closed in validator, materializer, launcher, dry-run, AND HaloArgumentParser
        with tempfile.TemporaryDirectory(prefix="orthtriad_r9_neg_") as tmp:
            tmp_dir = Path(tmp)
            for idx, snippet in enumerate(
                (
                    "eval_dataset: experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_eval.jsonl\n",
                    "eval_dataset:\n- experiments/meta_sam31_firewall_scale/halo_ft_meta/dpo_vlm_firewall_eval.jsonl\n",
                    "'eval_dataset': experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_eval.jsonl\n",
                    '"eval_dataset": experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_eval.jsonl\n',
                )
            ):
                bad_txt = sft_base_txt + snippet
                with self.assertRaises(smd.StagingError) as e_val:
                    smd.validate_halo_yaml_schema(bad_txt, cfg_name=f"bad_{idx}")
                self.assertEqual(e_val.exception.code, "ERR_FORBIDDEN_HALO_YAML_KEY")

                with self.assertRaises(smd.StagingError) as e_mat:
                    lmf.materialize_resolved_recipe_yaml(
                        bad_txt,
                        resolved_datasets={"experiments/meta_sam31_firewall_scale/halo_ft_meta/sft_vlm_firewall_train.jsonl": ft_dir / "sft_vlm_firewall_train.jsonl"},
                        resolved_output_dir=(REPO_ROOT / "checkpoints/tmp").resolve(),
                    )
                self.assertEqual(e_mat.exception.code, "ERR_FORBIDDEN_HALO_YAML_KEY")

                bad_yp = tmp_dir / f"bad_eval_{idx}.yaml"
                bad_yp.write_text(bad_txt, encoding="utf-8")
                with self.assertRaises(smd.StagingError) as e_launch:
                    lmf.validate_and_stage_ft_meta_launch(config_path=bad_yp, method_override="sft")
                self.assertEqual(e_launch.exception.code, "ERR_FORBIDDEN_HALO_YAML_KEY")

                if idx < 2:
                    arg_classes = lmf._resolve_halo_arg_classes("sft", halo_repo)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
                        p_bad = HaloArgumentParser(arg_classes)
                        vals_bad = p_bad.load_values([str(bad_yp), *cpu_overrides])
                        with self.assertRaises(ValueError) as e_halo:
                            p_bad.parse_dict(vals_bad, allow_extra_keys=False)
                        self.assertIn("eval_dataset", str(e_halo.exception))

            # 5. R5 negative control on stage_meta_dec9_dryrun.build_meta_dryrun_receipt (P1-2)
            fake_ft = tmp_dir / "ft_meta_copy"
            shutil.copytree(ft_dir, fake_ft)
            (fake_ft / "dpo_muse_glimmer_30b.yaml").write_text(
                (fake_ft / "dpo_muse_glimmer_30b.yaml").read_text(encoding="utf-8")
                + "eval_dataset: experiments/meta_sam31_firewall_scale/halo_ft_meta/dpo_vlm_firewall_eval.jsonl\n",
                encoding="utf-8",
            )
            orig_ft_dir = smd.FT_META_DIR
            try:
                smd.FT_META_DIR = fake_ft
                with self.assertRaises(smd.StagingError) as e_dry:
                    smd.build_meta_dryrun_receipt()
                self.assertEqual(e_dry.exception.code, "ERR_FORBIDDEN_HALO_YAML_KEY")
            finally:
                smd.FT_META_DIR = orig_ft_dir

            # 6. R5 negative controls for invalid/missing test_size, freeze_vision_tower+use_peft, and unknown HALO keys
            no_ts = "\n".join(ln for ln in sft_base_txt.splitlines() if not ln.strip().startswith("test_size:")) + "\n"
            for bad_ts_txt in (
                no_ts,
                no_ts + "test_size: 0.0\n",
                no_ts + "test_size: 1.0\n",
                no_ts + "test_size: -0.1\n",
                no_ts + 'test_size: "0.1"\n',
                no_ts + "test_size: true\n",
                sft_base_txt + "test_size: 0.2\n",
            ):
                with self.assertRaises(smd.StagingError) as e_ts:
                    smd.validate_halo_yaml_schema(bad_ts_txt, cfg_name="bad_ts")
                self.assertEqual(e_ts.exception.code, "ERR_HALO_TEST_SIZE_MISSING")

            with self.assertRaises(smd.StagingError) as e_vt:
                smd.validate_halo_yaml_schema(sft_base_txt + "freeze_vision_tower: true\n", cfg_name="bad_vt")
            self.assertEqual(e_vt.exception.code, "ERR_HALO_CONFLICTING_VISION_PEFT")

            bogus_yp = tmp_dir / "bad_unknown_key.yaml"
            bogus_yp.write_text(sft_base_txt + "bogus_halo_key: 123\n", encoding="utf-8")
            with self.assertRaises(smd.StagingError) as e_unk:
                lmf.validate_and_stage_ft_meta_launch(config_path=bogus_yp, method_override="sft")
            self.assertEqual(e_unk.exception.code, "ERR_HALO_PARSER_REJECTED")
            self.assertIn("bogus_halo_key", e_unk.exception.message)


if __name__ == "__main__":
    unittest.main()
