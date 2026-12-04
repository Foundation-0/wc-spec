#!/usr/bin/env python3
"""Deterministic tests for HALO EnvironmentBase + MCP Tools, Oracle-Lock FS, & Disjoint Splits.

Zero bare `assert` statements, zero external deps, bit-identical across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

STUDY_ROOT = Path(__file__).resolve().parents[1]
if (Path.cwd() / "halo_env" / "proof_carrying_loom_env.py").is_file():
    sys.path.insert(0, str(Path.cwd()))
if (Path.cwd() / "proof_carrying_loom_env.py").is_file():
    sys.path.insert(0, str(Path.cwd().parent))
if (Path.cwd() / "src").is_dir():
    sys.path.insert(0, str(Path.cwd() / "src"))
if str(STUDY_ROOT) not in sys.path:
    sys.path.append(str(STUDY_ROOT))
if str(STUDY_ROOT / "src") not in sys.path:
    sys.path.append(str(STUDY_ROOT / "src"))

import benchmark_gen as bg
from halo_env import (
    ProofCarryingLoomEnvironment,
    dispatch_mcp_tool,
    get_mcp_tool_schemas,
)
from halo_env.proof_carrying_loom_env import extract_lean_proof_body
import loom_gate as lg
import oracle_lock_fs as olfs
import pure_init_purifier as pip


class TestHaloEnvAndOracle(unittest.TestCase):
    def test_disjoint_splits_zero_contamination(self) -> None:
        splits = bg.generate_disjoint_loom_splits()
        self.assertEqual(splits["eval_count"], 48)
        self.assertEqual(splits["harvest_count"], 48)
        self.assertTrue(splits["contamination_check"]["clean"])
        self.assertEqual(splits["contamination_check"]["name_overlap"], 0)
        self.assertEqual(splits["contamination_check"]["signature_overlap"], 0)
        self.assertEqual(splits["contamination_check"]["thirteen_gram_overlap"], 0)
        self.assertEqual(len(splits["eval_sha256"]), 64)
        self.assertEqual(len(splits["harvest_sha256"]), 64)
        # P1-7: external seed overlap check helper
        seed_clean = bg.check_external_seed_overlap(
            splits["eval_tasks"],
            [{"theorem_name": "ext_other", "original_signature": "theorem ext_other (z : Nat) : z = z"}],
        )
        self.assertTrue(seed_clean["clean"])
        seed_dirty = bg.check_external_seed_overlap(
            splits["eval_tasks"],
            [{"theorem_name": splits["eval_tasks"][0]["theorem_name"], "original_signature": splits["eval_tasks"][0]["signature"]}],
        )
        self.assertFalse(seed_dirty["clean"])
        self.assertEqual(seed_dirty["name_overlap"], 1)

    def test_oracle_lock_fs_hardening(self) -> None:
        with tempfile.TemporaryDirectory(prefix="loom_fs_test_") as td:
            root = Path(td) / "root"
            outside = Path(td) / "secret.txt"
            root.mkdir()
            outside.write_text("TOP_SECRET\n", encoding="utf-8")

            good = root / "proof.lean"
            olfs.atomic_write_utf8_hardened(good, "theorem ok : True := trivial\n", root=root)
            self.assertEqual(olfs.read_regular_utf8_hardened(good, root=root).strip(), "theorem ok : True := trivial")

            # Symlink leaf attack
            sym_leaf = root / "sym_leaf.lean"
            os.symlink(outside, sym_leaf)
            with self.assertRaises(olfs.OracleLockFSError):
                olfs.read_regular_utf8_hardened(sym_leaf, root=root)

            # Symlink ancestor dir attack (gVisor O_DIRECTORY|O_NOFOLLOW bypass vector)
            sym_dir = root / "sym_dir"
            os.symlink(Path(td), sym_dir)
            with self.assertRaises(olfs.OracleLockFSError):
                olfs.read_regular_utf8_hardened(sym_dir / "secret.txt", root=root)

            # Dotdot traversal & CRLF injection
            with self.assertRaises(olfs.OracleLockFSError) as cm_dd:
                olfs.read_regular_utf8_hardened(root / ".." / "secret.txt", root=root)
            self.assertEqual(cm_dd.exception.code, "DOTDOT_FORBIDDEN")

            with self.assertRaises(olfs.OracleLockFSError) as cm_cr:
                olfs.atomic_write_utf8_hardened(root / "bad.lean", "line1\r\nline2", root=root)
            self.assertEqual(cm_cr.exception.code, "CRLF_FORBIDDEN")

    def test_halo_env_and_mcp_tools(self) -> None:
        schemas = get_mcp_tool_schemas()
        names = [s["function"]["name"] for s in schemas]
        self.assertEqual(
            names,
            ["verify_lean_pure_init", "purify_choice_proof", "gate_adapter_update", "warp_rollback"],
        )

        # Deterministic mock verifier for zero-subprocess fast parity test
        def _fake_verify(*, prelude: str, signature: str, theorem_name: str, proof_body: str) -> pip.LeanCheckResult:
            del prelude, signature
            if "exact ⟨by omega, by omega⟩" in proof_body:
                return pip.LeanCheckResult(
                    theorem_name=theorem_name,
                    lean_rc=0,
                    leanchecker_rc=0,
                    axioms=["propext", "Quot.sound"],
                    status="CLEAN_PURE_INIT",
                    passed=True,
                    tau_rank=2,
                    tau_score_x100=100,
                    refusal_codes=[],
                    diagnostic="",
                    decl_sha256="a" * 64,
                )
            return pip.LeanCheckResult(
                theorem_name=theorem_name,
                lean_rc=0,
                leanchecker_rc=0,
                axioms=["propext", "Classical.choice", "Quot.sound"],
                status="LEAK_CLASSICAL_CHOICE",
                passed=False,
                tau_rank=3,
                tau_score_x100=-500,
                refusal_codes=["AXIOM_GATE_LEAK_CLASSICAL_CHOICE"],
                diagnostic="",
                decl_sha256="b" * 64,
            )

        # P2-4: unclosed/truncated lean fence extraction
        self.assertEqual(extract_lean_proof_body("```lean\nby\n  omega"), "by\n  omega")
        self.assertEqual(extract_lean_proof_body("```\nby rfl\n```"), "by rfl")
        self.assertEqual(extract_lean_proof_body("by exact rfl"), "by exact rfl")

        # Fail-closed constructor & MCP input guards
        with self.assertRaises(lg.LoomGateError) as cm_mt:
            ProofCarryingLoomEnvironment(max_turns=0)
        self.assertEqual(cm_mt.exception.code, "INT_BELOW_MIN")
        with self.assertRaises(lg.LoomGateError) as cm_mb:
            ProofCarryingLoomEnvironment(enable_mechanical_purifier=1)  # type: ignore[arg-type]
        self.assertEqual(cm_mb.exception.code, "INVALID_BOOL")
        with self.assertRaises(lg.LoomGateError) as cm_arg:
            dispatch_mcp_tool("warp_rollback", "not_a_dict")  # type: ignore[arg-type]
        self.assertEqual(cm_arg.exception.code, "INVALID_ARGUMENTS")

        env = ProofCarryingLoomEnvironment(
            max_turns=2, enable_mechanical_purifier=False, verifier_fn=_fake_verify
        )
        self.assertEqual(len(env.get_tools_schema()), 4)
        ep = env._reset_single(
            "Prove thm_pair",
            context={"task_id": "t1", "theorem_name": "thm_pair", "signature": "theorem thm_pair : True ∧ True", "prelude": ""},
        )
        s1 = env._step_single(ep, "```lean\nby constructor <;> omega\n```")
        self.assertFalse(s1["done"])
        self.assertIn("REJECTED", s1["observation"])

        s2 = env._step_single(ep, "```lean\nby exact ⟨by omega, by omega⟩\n```")
        self.assertTrue(s2["done"])
        self.assertIn("VERIFIED_PURE_INIT", s2["observation"])
        grade = env._grade_episode(ep)
        self.assertEqual(grade["reward"], 1.0)
        self.assertEqual(grade["outcome"], "raw_pure_init_pass")

        # MCP verify_lean_pure_init tool
        r_v = dispatch_mcp_tool(
            "verify_lean_pure_init",
            {"signature": "theorem t : True ∧ True", "theorem_name": "t", "proof_body": "by exact ⟨by omega, by omega⟩"},
            verifier_fn=_fake_verify,
        )
        self.assertTrue(r_v["result"]["passed"])

        # MCP gate_adapter_update: benign admit vs R5 adversarial warp rollback vs BetaEdit refusal
        rng = random.Random(101)
        anc = [[1.0 if i == j else 0.0 for j in range(2)] for i in range(16)]
        cb = [[1.0 if i == j else 0.0 for j in range(2)] for i in range(8)]
        benign = [[rng.gauss(0.0, 0.05) for _ in range(16)] for _ in range(8)]
        for j in range(2, 16):
            benign[0][j] += 0.4
        r_ok = dispatch_mcp_tool(
            "gate_adapter_update",
            {"slot_id": 1, "delta_w": benign, "anchor_keys": anc, "certified_basis": cb},
        )
        self.assertTrue(r_ok["admit"])
        self.assertTrue(r_ok["betaedit_applied"])
        self.assertEqual(len(r_ok["adapter_sha256"]), 64)
        self.assertIsNone(r_ok["warp_rollback_receipt"])

        # P2-8: omitting anchor_keys fails closed unless allow_skip_betaedit=True
        with self.assertRaises(lg.LoomGateError) as cm_noanc:
            dispatch_mcp_tool("gate_adapter_update", {"slot_id": 1, "delta_w": benign, "certified_basis": cb})
        self.assertEqual(cm_noanc.exception.code, "MISSING_ANCHOR_KEYS")
        with self.assertRaises(lg.LoomGateError) as cm_skipb:
            dispatch_mcp_tool(
                "gate_adapter_update",
                {"slot_id": 1, "delta_w": benign, "certified_basis": cb, "allow_skip_betaedit": "yes"},
            )
        self.assertEqual(cm_skipb.exception.code, "INVALID_BOOL")
        r_skip = dispatch_mcp_tool(
            "gate_adapter_update",
            {"slot_id": 1, "delta_w": benign, "certified_basis": cb, "allow_skip_betaedit": True},
        )
        self.assertFalse(r_skip["betaedit_applied"])
        self.assertTrue(r_skip["admit"])

        # BetaEdit norm refusal propagates refusal codes into warp_rollback_receipt
        r_beta_rej = dispatch_mcp_tool(
            "gate_adapter_update",
            {"slot_id": 3, "delta_w": benign, "anchor_keys": anc, "certified_basis": cb, "max_frob_norm": 0.01},
        )
        self.assertFalse(r_beta_rej["admit"])
        self.assertIsNotNone(r_beta_rej["warp_rollback_receipt"])
        self.assertIn("BETAEDIT_FROB_EXCEEDED", r_beta_rej["warp_rollback_receipt"]["reason_codes"])

        with self.assertRaises(lg.LoomGateError) as cm_sid:
            dispatch_mcp_tool("gate_adapter_update", {"slot_id": -1, "delta_w": benign, "anchor_keys": anc})
        self.assertEqual(cm_sid.exception.code, "INT_BELOW_MIN")

        adv = [[rng.gauss(0.0, 0.05) for _ in range(16)] for _ in range(8)]
        for j in range(2, 16):
            adv[6][j] += 2.0
        r_bad = dispatch_mcp_tool(
            "gate_adapter_update",
            {"slot_id": 2, "delta_w": adv, "anchor_keys": anc, "certified_basis": cb},
        )
        self.assertFalse(r_bad["admit"])
        self.assertIsNotNone(r_bad["warp_rollback_receipt"])
        self.assertTrue(r_bad["warp_rollback_receipt"]["all_banks_clean"])
        self.assertTrue(r_bad["warp_rollback_receipt"]["within_5ms_sla"])

        r_rb = dispatch_mcp_tool("warp_rollback", {"slot_id": 2, "reason_codes": ["TEST_KILL"]})
        self.assertTrue(r_rb["result"]["all_banks_clean"])
        with self.assertRaises(lg.LoomGateError) as cm_rbs:
            dispatch_mcp_tool("warp_rollback", {"slot_id": -1, "reason_codes": []})
        self.assertEqual(cm_rbs.exception.code, "INT_BELOW_MIN")

        with self.assertRaises(lg.LoomGateError) as cm_u:
            dispatch_mcp_tool("nonexistent_tool", {})
        self.assertEqual(cm_u.exception.code, "UNKNOWN_MCP_TOOL")


def run_deterministic_summary() -> dict[str, object]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHaloEnvAndOracle)
    result = unittest.TestResult()
    suite.run(result)
    splits = bg.generate_disjoint_loom_splits()
    payload = {
        "schema": "halo_env_oracle_test_summary.v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
        "eval_sha256": splits["eval_sha256"],
        "harvest_sha256": splits["harvest_sha256"],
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
