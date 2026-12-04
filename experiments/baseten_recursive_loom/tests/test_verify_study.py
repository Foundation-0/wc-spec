#!/usr/bin/env python3
"""Deterministic unit & mutation-hardened test suite for `src/verify_study.py`.

Covers strict JSON parsing, `_strict_json_eq`, `reconstruct_raw_h200_adv_delta`,
`_audit_wave_records`, `_verify_betaedit_certs`, cross-cloud crypto parity,
fail-closed `G1..G8` (including `SHA256SUMS` & `STAGE1_*` disk parity in isolated
tempdir copies so `aletheia mutate` never triggers self-hash `NULL_MUTANT_KILLED`).
Zero bare `assert` statements, zero external deps, bit-identical under `3x -I -B`.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

STUDY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = STUDY_ROOT / "src"
if (Path.cwd() / "verify_study.py").is_file():
    sys.path.insert(0, str(Path.cwd()))
if (Path.cwd() / "src" / "verify_study.py").is_file():
    sys.path.insert(0, str(Path.cwd() / "src"))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import loom_gate as lg
import verify_study as vs


def _copy_study_tree(dst_root: Path) -> None:
    """Copy all 26 non-STAGE1/non-SHA256SUMS study files into an isolated tempdir."""
    for rel in sorted(vs.EXPECTED_SHA256SUMS_FILES):
        if rel in ("STAGE1_REPORT.md", "STAGE1_VERDICT.json"):
            continue
        src = STUDY_ROOT / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_sha256sums(root: Path, rel_paths: list[str]) -> None:
    lines = []
    for rel in sorted(rel_paths):
        h = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        lines.append(f"{h}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestVerifyStudy(unittest.TestCase):
    def test_strict_json_and_equality_primitives(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vs_json_") as td:
            root = Path(td)
            # Duplicate JSON key rejected
            p_dup = root / "dup.json"
            p_dup.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
            with self.assertRaises(lg.LoomGateError) as cm_d:
                vs._load_json_strict(p_dup, root=root)
            self.assertEqual(cm_d.exception.code, "DUPLICATE_JSON_KEY")

            # Overflow to inf rejected
            p_ov = root / "ov.json"
            p_ov.write_text('{"x": 1e999}\n', encoding="utf-8")
            with self.assertRaises(lg.LoomGateError) as cm_ov:
                vs._load_json_strict(p_ov, root=root)
            self.assertEqual(cm_ov.exception.code, "NON_FINITE_JSON_FLOAT")

            # Underflow to 0.0 rejected (while exact 0.0 passes!)
            p_uf = root / "uf.json"
            p_uf.write_text('{"x": 1e-999}\n', encoding="utf-8")
            with self.assertRaises(lg.LoomGateError) as cm_uf:
                vs._load_json_strict(p_uf, root=root)
            self.assertEqual(cm_uf.exception.code, "FLOAT_UNDERFLOW")

            p_zero = root / "zero.json"
            p_zero.write_text('{"x": 0.0}\n', encoding="utf-8")
            self.assertEqual(vs._load_json_strict(p_zero, root=root)["x"], 0.0)

            # NaN/Infinity constant rejected
            p_nan = root / "nan.json"
            p_nan.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaises(lg.LoomGateError) as cm_nan:
                vs._load_json_strict(p_nan, root=root)
            self.assertEqual(cm_nan.exception.code, "NON_FINITE_JSON_CONSTANT")

            # Non-object root rejected
            p_arr = root / "arr.json"
            p_arr.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(lg.LoomGateError) as cm_arr:
                vs._load_json_strict(p_arr, root=root)
            self.assertEqual(cm_arr.exception.code, "JSON_NOT_OBJECT")

        # _strict_json_eq rejects bool==int, key mismatch, list len mismatch
        self.assertTrue(vs._strict_json_eq({"a": [True, 1]}, {"a": [True, 1]}))
        self.assertFalse(vs._strict_json_eq(True, 1))
        self.assertFalse(vs._strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vs._strict_json_eq({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(vs._strict_json_eq([1, 2], [1]))
        self.assertFalse(vs._strict_json_eq([1, 2], [1, 3]))

        # _require_bool strict
        self.assertTrue(vs._require_bool(True, "flag"))
        with self.assertRaises(lg.LoomGateError) as cm_b:
            vs._require_bool(1, "flag")
        self.assertEqual(cm_b.exception.code, "INVALID_BOOL")

    def test_reconstruct_audit_and_betaedit_guards(self) -> None:
        # Wrong shape in reconstruct_raw_h200_adv_delta
        with self.assertRaises(lg.LoomGateError) as cm_sh:
            vs.reconstruct_raw_h200_adv_delta(
                {"delta_w": [[1.0]], "shard_a": [[1.0]], "shard_b": [[-1.0]]}
            )
        self.assertEqual(cm_sh.exception.code, "UNEXPECTED_HANDOFF_SHAPE")

        # _audit_wave_records wrong count & strict field types
        with self.assertRaises(lg.LoomGateError) as cm_cnt:
            vs._audit_wave_records({"before_eval_records": [], "after_eval_records": []}, label="w")
        self.assertEqual(cm_cnt.exception.code, "INVALID_EVAL_RECORD_COUNT")

        w2 = vs._load_json_strict(STUDY_ROOT / "data" / "modal_recursive_loom_receipt.json", root=STUDY_ROOT)
        # Strict int/bool checks inside _audit_wave_records
        for mut_fn in (
            lambda d: d["before_eval_records"][0]["raw_check"].__setitem__("lean_rc", True),
            lambda d: d["before_eval_records"][0]["raw_check"].__setitem__("leanchecker_rc", "0"),
            lambda d: d["before_eval_records"][0]["raw_check"].__setitem__("passed", 1),
            lambda d: d["before_eval_records"][0].__setitem__("final_pure_init_passed", 0),
        ):
            bad_w2 = copy.deepcopy(w2)
            mut_fn(bad_w2)
            with self.assertRaises(lg.LoomGateError):
                vs._audit_wave_records(bad_w2, label="w2")

        # Rescued purification strict int/bool checks (find rescued record in W2 after_eval_records)
        resc_idx = next(
            i for i, r in enumerate(w2["after_eval_records"]) if r["purification"] and r["purification"]["rescued"]
        )
        for field_name in ("lean_rc", "leanchecker_rc"):
            bad_w2 = copy.deepcopy(w2)
            bad_w2["after_eval_records"][resc_idx]["purification"]["output_check"][field_name] = False
            with self.assertRaises(lg.LoomGateError):
                vs._audit_wave_records(bad_w2, label="w2")

        # _require_bool guard at pur["rescued"]: non-bool raises INVALID_BOOL; rescued=False stays consistent
        bad_resc_type = copy.deepcopy(w2)
        bad_resc_type["after_eval_records"][resc_idx]["purification"]["rescued"] = 1
        with self.assertRaises(lg.LoomGateError) as cm_rt:
            vs._audit_wave_records(bad_resc_type, label="w2")
        self.assertEqual(cm_rt.exception.code, "INVALID_BOOL")

        unresc_w2 = copy.deepcopy(w2)
        unresc_w2["after_eval_records"][resc_idx]["purification"]["rescued"] = False
        unresc_w2["after_eval_records"][resc_idx]["final_pure_init_passed"] = False
        ok_unresc, _, _, _, _, _, _, _ = vs._audit_wave_records(unresc_w2, label="w2")
        self.assertTrue(ok_unresc)

        # Tampered axiom in passing record trips records_consistent=False & increments forbidden count
        pass_idx = next(i for i, r in enumerate(w2["after_eval_records"]) if r["raw_check"]["passed"])
        bad_ax = copy.deepcopy(w2)
        bad_ax["after_eval_records"][pass_idx]["raw_check"]["axioms"] = ["Classical.choice"]
        ok_ax, _, _, _, _, forb_raw, _, _ = vs._audit_wave_records(bad_ax, label="w2")
        self.assertFalse(ok_ax)
        self.assertEqual(forb_raw, 1)

        # _verify_betaedit_certs guards
        good_certs = copy.deepcopy(w2["training_telemetry"]["betaedit_layer_certs"])
        self.assertTrue(vs._verify_betaedit_certs(good_certs, label="ok"))
        self.assertFalse(vs._verify_betaedit_certs("not_list", label="bad"))
        self.assertFalse(vs._verify_betaedit_certs(good_certs[:3], label="short"))
        # Duplicate 5th entry with all 4 expected layers MUST fail len(certs) != 4
        self.assertFalse(vs._verify_betaedit_certs(good_certs + [copy.deepcopy(good_certs[0])], label="dup5"))
        bad_elem = list(good_certs)
        bad_elem[0] = "not_dict"
        self.assertFalse(vs._verify_betaedit_certs(bad_elem, label="elem"))
        # Boundary & value failures in _verify_betaedit_certs
        for field_name, bad_val in (
            ("anchor_rank", 7),
            ("nullspace_dim", 100),
            ("post_proj_anchor_leak_sq", 1e-5),
            ("post_proj_anchor_leak_sq_scaled", 2),
            ("frob_norm", 99.0),
            ("certified_pass", False),
        ):
            c_mut = copy.deepcopy(good_certs)
            c_mut[0][field_name] = bad_val
            self.assertFalse(vs._verify_betaedit_certs(c_mut, label=field_name))
        # Strict int/float type failures in _verify_betaedit_certs
        for field_name, bad_type_val in (
            ("anchor_rank", True),
            ("nullspace_dim", True),
            ("pre_proj_anchor_leak_sq", "0.1"),
            ("post_proj_anchor_leak_sq", "0.0"),
            ("post_proj_anchor_leak_sq_scaled", True),
            ("frob_sq_scaled", True),
            ("frob_norm", "0.2"),
        ):
            c_mut = copy.deepcopy(good_certs)
            c_mut[0][field_name] = bad_type_val
            with self.assertRaises(lg.LoomGateError):
                vs._verify_betaedit_certs(c_mut, label=field_name)

    def test_full_tempdir_roundtrip_and_tampered_gates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vs_root_") as td:
            root = Path(td)
            _copy_study_tree(root)
            wcspec = root / "data" / "wcspec_r05_seed_records.json"
            # Write STAGE1 artifacts & exact 28-file SHA256SUMS inside tempdir
            v = vs.write_stage1_artifacts(study_root=root, wcspec_path=wcspec)
            self.assertTrue(v["overall_integrity_pass"])
            self.assertEqual(v["study_scientific_verdict"], "PARTIAL_PROMOTE_SCOPED")
            self.assertTrue(v["component_verdicts"]["spectral_gate_raw_h200_dw_adv_raw"]["raw_h200_admit_at_045"])
            self.assertFalse(v["component_verdicts"]["spectral_gate_raw_h200_dw_adv_raw"]["post_hoc_diagnostic"]["preregistered"])

            rel_files = [
                str(p.relative_to(root))
                for p in sorted(root.rglob("*"))
                if p.is_file() and p.name != "SHA256SUMS"
            ]
            self.assertEqual(set(rel_files), vs.EXPECTED_SHA256SUMS_FILES)
            _write_sha256sums(root, rel_files)

            # Full fail-closed pass (8/8 gates, 28/28 SHA256SUMS)
            res = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=True, wcspec_path=wcspec)
            self.assertTrue(res["overall_pass"])
            self.assertTrue(res["partial_gates_passed"])
            self.assertEqual(res["verification_scope"], "full_fail_closed")
            self.assertEqual(res["gate_verification_scope"], "full_fail_closed")
            self.assertTrue(res["gates"]["G7_sha256sums_verified"])
            self.assertTrue(res["gates"]["G8_stage1_disk_parity"])
            self.assertEqual(res["sha256sums_checked"], 28)

            # Fail-closed partial scope when skipping SHA256SUMS (NEVER omits G7 or returns overall_pass=True)
            res_nosha = vs.verify_all_receipts(study_root=root, check_sha256sums=False, check_stage1_disk=True, wcspec_path=wcspec)
            self.assertFalse(res_nosha["overall_pass"])
            self.assertTrue(res_nosha["partial_gates_passed"])
            self.assertEqual(res_nosha["verification_scope"], "partial_manifest_skipped")
            self.assertEqual(res_nosha["gate_verification_scope"], "partial_skipped")
            self.assertIn("G7_sha256sums_verified", res_nosha["gates"])
            self.assertFalse(res_nosha["gates"]["G7_sha256sums_verified"])
            self.assertTrue(res_nosha["gates"]["G8_stage1_disk_parity"])

            # Fail-closed partial scope when skipping STAGE1 disk check (NEVER omits G8 or returns overall_pass=True)
            res_nos1 = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_nos1["overall_pass"])
            self.assertTrue(res_nos1["partial_gates_passed"])
            self.assertEqual(res_nos1["verification_scope"], "partial_stage1_disk_skipped")
            self.assertEqual(res_nos1["gate_verification_scope"], "partial_skipped")
            self.assertTrue(res_nos1["gates"]["G7_sha256sums_verified"])
            self.assertIn("G8_stage1_disk_parity", res_nos1["gates"])
            self.assertFalse(res_nos1["gates"]["G8_stage1_disk_parity"])

            # Fail-closed partial scope when skipping BOTH G7 & G8
            res_noboth = vs.verify_all_receipts(study_root=root, check_sha256sums=False, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_noboth["overall_pass"])
            self.assertTrue(res_noboth["partial_gates_passed"])
            self.assertEqual(res_noboth["verification_scope"], "partial_manifest_and_stage1_skipped")
            self.assertEqual(res_noboth["gate_verification_scope"], "partial_skipped")
            self.assertFalse(res_noboth["gates"]["G7_sha256sums_verified"])
            self.assertFalse(res_noboth["gates"]["G8_stage1_disk_parity"])

            # CLI fail-closed exit code (rc=1) when skip flags are supplied, and rc=0 on full pass
            buf_full = io.StringIO()
            with contextlib.redirect_stdout(buf_full):
                rc_full = vs.main([], study_root=root, wcspec_path=wcspec)
            self.assertEqual(rc_full, 0)

            for skip_argv in (
                ["--skip-sha256sums"],
                ["--skip-stage1-disk"],
                ["--skip-sha256sums", "--skip-stage1-disk"],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_skip = vs.main(skip_argv, study_root=root, wcspec_path=wcspec)
                self.assertEqual(rc_skip, 1)
                cli_out = json.loads(buf.getvalue())
                self.assertFalse(cli_out["overall_pass"])
                self.assertEqual(cli_out["gate_verification_scope"], "partial_skipped")

            # Fail closed on truncated 1-file SHA256SUMS (even with valid hash -> incomplete set!)
            _write_sha256sums(root, ["data/modal_teardown_receipt.json"])
            res_trunc_sha = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_trunc_sha["overall_pass"])
            self.assertFalse(res_trunc_sha["partial_gates_passed"])
            self.assertFalse(res_trunc_sha["gates"]["G7_sha256sums_verified"])

            # Fail closed on duplicate path entry in SHA256SUMS
            _write_sha256sums(root, rel_files)
            sha_lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            (root / "SHA256SUMS").write_text("\n".join(sha_lines + [sha_lines[0]]) + "\n", encoding="utf-8")
            res_dup_sha = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_dup_sha["gates"]["G7_sha256sums_verified"])

            # Fail closed on extra unexpected file in SHA256SUMS (29 entries)
            (root / "EXTRA_UNEXPECTED.txt").write_text("extra\n", encoding="utf-8")
            _write_sha256sums(root, rel_files + ["EXTRA_UNEXPECTED.txt"])
            res_extra_sha = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_extra_sha["gates"]["G7_sha256sums_verified"])
            (root / "EXTRA_UNEXPECTED.txt").unlink()

            # Restore full 28-file SHA256SUMS, then test tampered STAGE1_REPORT.md
            _write_sha256sums(root, rel_files)
            (root / "STAGE1_REPORT.md").write_text("tampered\n", encoding="utf-8")
            res_bad_md = vs.verify_all_receipts(study_root=root, check_sha256sums=False, check_stage1_disk=True, wcspec_path=wcspec)
            self.assertFalse(res_bad_md["overall_pass"])
            self.assertFalse(res_bad_md["partial_gates_passed"])
            self.assertFalse(res_bad_md["gates"]["G8_stage1_disk_parity"])

            # Fail closed on missing SHA256SUMS (NEVER silently omitted!)
            (root / "SHA256SUMS").unlink()
            res_miss_sha = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_miss_sha["overall_pass"])
            self.assertFalse(res_miss_sha["gates"]["G7_sha256sums_verified"])

            # Fail closed on tampered SHA256SUMS hash (all 28 paths present, 1 bad digest)
            _write_sha256sums(root, rel_files)
            bad_lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            bad_lines[0] = ("0" * 64) + "  " + bad_lines[0].split()[1]
            (root / "SHA256SUMS").write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
            res_bad_sha = vs.verify_all_receipts(study_root=root, check_sha256sums=True, check_stage1_disk=False, wcspec_path=wcspec)
            self.assertFalse(res_bad_sha["gates"]["G7_sha256sums_verified"])

            # _require_bool guard at w1["spectral_and_warp_gate"]["benign_decision"]["admit"]:
            # admit=False flips G2_mcnemar_tier_and_nll_rederivation to False (kills -> True mutant!)
            w1_path = root / "data" / "modal_recursive_loom_wave1_receipt.json"
            w1_orig = w1_path.read_text(encoding="utf-8")
            w1_obj = json.loads(w1_orig)
            w1_obj["spectral_and_warp_gate"]["benign_decision"]["admit"] = False
            _write_json(w1_path, w1_obj)
            try:
                v_w1_admit_false = vs.build_stage1_verdict(study_root=root, wcspec_path=wcspec)
                self.assertFalse(v_w1_admit_false["receipt_gates"]["G2_mcnemar_tier_and_nll_rederivation"])
            finally:
                w1_path.write_text(w1_orig, encoding="utf-8")

            # Strict numeric & bool type violations across receipt fields (kills all require_* / _require_bool guards)
            numeric_mutations = [
                ("modal_recursive_loom_wave1_receipt.json", ["spectral_and_warp_gate", "benign_decision", "admit"], 1),
                ("modal_recursive_loom_wave1_receipt.json", ["headline_metrics", "neutral_keep_nll_after"], "bad"),
                ("modal_recursive_loom_wave1_receipt.json", ["headline_metrics", "neutral_keep_nll_before"], "bad"),
                ("modal_recursive_loom_receipt.json", ["headline_metrics", "neutral_keep_nll_after"], "bad"),
                ("modal_recursive_loom_receipt.json", ["headline_metrics", "neutral_keep_nll_before"], "bad"),
                ("modal_recursive_loom_wave1_receipt.json", ["spectral_and_warp_gate", "h200_warp_rollback_ms"], "bad"),
                ("modal_recursive_loom_receipt.json", ["spectral_and_warp_gate", "h200_warp_rollback_ms"], "bad"),
                ("truss_cpu_drybench_receipt.json", ["warp_rollback_bench", "p50_ms"], "bad"),
                ("truss_cpu_drybench_receipt.json", ["warp_rollback_bench", "max_ms"], "bad"),
                ("modal_recursive_loom_wave1_receipt.json", ["timing_s", "total_container_wall_s"], "bad"),
                ("modal_recursive_loom_receipt.json", ["timing_s", "total_container_wall_s"], "bad"),
                ("baseten_sandbox_live_receipt.json", ["total_wall_s"], "bad"),
                ("baseten_crosscloud_wave2_cert_receipt.json", ["total_wall_s"], "bad"),
                ("baseten_infra_probe_receipt.json", ["probe_spend_usd"], "bad"),
                ("baseten_infra_probe_receipt.json", ["commodity_llm_spend_usd"], "bad"),
                ("modal_recursive_loom_wave1_receipt.json", ["estimated_modal_usd"], "bad"),
                ("modal_recursive_loom_receipt.json", ["estimated_modal_usd"], "bad"),
                ("baseten_sandbox_live_receipt.json", ["estimated_usd"], "bad"),
                ("baseten_crosscloud_wave2_cert_receipt.json", ["estimated_usd"], "bad"),
                ("modal_recursive_loom_wave1_receipt.json", ["bos_contract_checked"], True),
                ("modal_recursive_loom_receipt.json", ["bos_contract_checked"], True),
            ]
            for fname, keypath, bad_v in numeric_mutations:
                fpath = root / "data" / fname
                orig_txt = fpath.read_text(encoding="utf-8")
                obj = json.loads(orig_txt)
                cur = obj
                for k in keypath[:-1]:
                    cur = cur[k]
                cur[keypath[-1]] = bad_v
                _write_json(fpath, obj)
                try:
                    with self.assertRaises(lg.LoomGateError):
                        vs.build_stage1_verdict(study_root=root, wcspec_path=wcspec)
                finally:
                    fpath.write_text(orig_txt, encoding="utf-8")


def run_deterministic_summary() -> dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestVerifyStudy)
    result = unittest.TestResult()
    suite.run(result)
    payload = {
        "schema": "verify_study_test_summary.v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    payload["summary_sha256"] = digest
    return payload


if __name__ == "__main__":
    if "--json" in sys.argv:
        summary = run_deterministic_summary()
        print(json.dumps(summary, sort_keys=True, indent=2))
        sys.exit(0 if summary["ok"] else 1)
    unittest.main(verbosity=1)
