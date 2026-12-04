#!/usr/bin/env python3
"""Stdlib-only 3x -I verifier for Dec-04 Inverse Psychophysics & QuasimetricHolonomy Lean package.

Verifies:
  1. AST compile, zero bare asserts, and zero host paths in Python modules.
  2. Locked `psychophysics_residual_results.json` invariants (Rothkopf 1957 83.01% curl,
     Wish 1967 73.62% curl z=41.49, LANL Snowflake beta=0.55 z=36.85).
  3. Static Pure-Init purity of `lean/QuasimetricHolonomy.lean` (zero imports, zero sorry/axiom/
     admit/unsafe/native_decide/grind/funext, 25 theorems) and declarative `lean/lakefile.toml`.

Zero bare asserts, zero GPU touch, 3x -I bit-exact parity (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"INVERSE_PSYCHOPHYSICS_VERIFY_FAILED: {msg}")


def main() -> None:
    py_files = sorted(HERE.glob("*.py"))
    _require(len(py_files) >= 2, f"Expected >=2 Python files, got {len(py_files)}")
    bare_asserts = 0
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        compile(src, pf.name, "exec")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        _require(("/" + "home" + "/") not in src, f"Host path detected in {pf.name}")
    _require(bare_asserts == 0, f"Bare asserts found: {bare_asserts}")

    res_path = HERE / "psychophysics_residual_results.json"
    res_raw = res_path.read_bytes()
    res = json.loads(res_raw.decode("utf-8"))
    roth = res["axiom2a_quasimetric_hodge_curl"]["rothkopf_1957"]
    wish = res["axiom2a_quasimetric_hodge_curl"]["wish_1967"]
    snow = res["axiom2b_nonriemannian_snowflake"]
    _require(float(roth["curl_var_pct"]) > 80.0, "Rothkopf curl_var_pct unexpected")
    _require(float(roth["nonlinear_logistic_tversky_mle"]["z_chi2"]) > 35.0, "Rothkopf z_chi2 unexpected")
    _require(float(wish["curl_var_pct"]) > 70.0, "Wish curl_var_pct unexpected")
    _require(float(wish["curl_vs_tversky_bin_null"]["z"]) > 40.0, "Wish z unexpected")
    _require(abs(float(snow["best_snowflake_beta"]) - 0.55) < 1e-6, "Snowflake beta != 0.55")
    _require(float(snow["equiv_chi2_1_z"]) > 36.0, "Snowflake z unexpected")

    lean_path = HERE / "lean" / "QuasimetricHolonomy.lean"
    lean_raw = lean_path.read_bytes()
    lean_txt = lean_raw.decode("utf-8")
    # Strip block and line comments before keyword scan
    code_only = re.sub(r"/-.*?-/", "", lean_txt, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for bad in ("import", "sorry", "admit", "axiom", "unsafe", "native_decide", "grind", "funext"):
        _require(re.search(rf"\b{bad}\b", code_only) is None, f"Forbidden Lean token in code: {bad}")
    pub_thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    _require(len(pub_thms) == 25, f"Expected 25 public theorems, found {len(pub_thms)}")

    lake_cfg = tomllib.loads((HERE / "lean" / "lakefile.toml").read_text(encoding="utf-8"))
    _require(lake_cfg["name"] == "QuasimetricHolonomy", "Unexpected lakefile name")
    tc = (HERE / "lean" / "lean-toolchain").read_text(encoding="utf-8").strip()
    _require(tc == "leanprover/lean4:v4.36.0", f"Unexpected lean-toolchain: {tc}")

    payload = {
        "schema": "wc_spec.dec04_inverse_psychophysics_verify.v1",
        "passed": True,
        "py_files_checked": len(py_files),
        "bare_asserts": bare_asserts,
        "public_theorem_count": len(pub_thms),
        "rothkopf_curl_pct": roth["curl_var_pct"],
        "wish_curl_z": wish["curl_vs_tversky_bin_null"]["z"],
        "snowflake_beta": snow["best_snowflake_beta"],
        "snowflake_z": snow["equiv_chi2_1_z"],
        "lean_sha256": hashlib.sha256(lean_raw).hexdigest(),
        "results_json_sha256": hashlib.sha256(res_raw).hexdigest(),
    }
    canon = json.dumps(payload, sort_keys=True, indent=2)
    payload["payload_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(json.dumps(payload, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
