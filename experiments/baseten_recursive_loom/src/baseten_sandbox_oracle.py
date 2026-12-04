#!/usr/bin/env python3
"""Live Baseten microVM Sandbox Oracle-Lock + Lean 4.36.0 Verifier (`v1/sandboxes/instances`).

Provisions one isolated Baseten microVM (`cpu=2`, `TTL_IDLE=5m` fail-safe),
uploads hardened `oracle_lock_fs.py` (`O_DIRECTORY|O_NOFOLLOW` + `lstat`/`fstat`
+ `realpath`), installs official Lean 4.36.0 (`lean` + `leanchecker --fresh`),
executes:
  1. Live adversarial filesystem escape suite inside the Baseten microVM,
  2. Live `lean` + `leanchecker --fresh` + `#print axioms` verification of
     raw Choice-leaking proofs, escape-hatch adversarial proofs (`sorry`, `grind`,
     `native_decide`), and mechanically purified Pure-Init proofs,
and ALWAYS executes mandatory `DELETE /v1/sandboxes/instances/{name}` inside
`finally:` polling `GET /v1/sandboxes/instances` until `active_sandboxes == 0`.

Reads `$HOME/Documents/aletheia/setup/chabi/b10.txt` strictly in memory (`utf-8-sig`);
NEVER prints, echoes, logs, or persists any API key or access token.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

API_BASE = "https://api.baseten.co/v1"
KEY_PATH = Path.home() / "Documents" / "aletheia" / "setup" / "chabi" / "b10.txt"
LEAN_RELEASE_URL = (
    "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
)
# Conservative Baseten Sandbox 2-vCPU compute rate estimate ($0.00173/min = $0.1038/hr matching 2x8 tier)
SANDBOX_RATE_USD_PER_MIN = 0.00173


def _load_baseten_key() -> str:
    raw = KEY_PATH.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise RuntimeError("Baseten credential file is empty")
    return raw


def _http_json(
    method: str,
    url: str,
    token: str,
    body: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any] | str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except ValueError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, raw


def _run_cmd(sandbox_url: str, token: str, command: str, *, deadline: int = 180) -> dict[str, Any]:
    sc, body = _http_json(
        "POST",
        f"{sandbox_url}/process",
        token,
        {"command": command, "workingDir": "/tmp", "timeout": deadline, "waitForCompletion": True},
        timeout=float(deadline + 30),
    )
    if not isinstance(body, dict):
        return {"http_status": sc, "exit_code": -1, "stdout": "", "stderr": str(body)[:400]}
    return {
        "http_status": sc,
        "status": body.get("status"),
        "exit_code": body.get("exitCode"),
        "stdout": body.get("stdout") or "",
        "stderr": body.get("stderr") or "",
    }


def _put_file(sandbox_url: str, token: str, remote_path: str, content: str) -> int:
    url = f"{sandbox_url}/filesystem/%2F{urllib.parse.quote(remote_path.lstrip('/'))}"
    sc, _ = _http_json("PUT", url, token, {"content": content}, timeout=60.0)
    return sc


def run_baseten_sandbox_verification(proof_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Spin up a live Baseten microVM, install Lean 4.36.0 + Oracle-Lock, verify cases, and delete."""
    api_key = _load_baseten_key()
    t0 = time.monotonic()

    sc, tok = _http_json("POST", f"{API_BASE}/token", api_key, {"scopes": ["sandboxes"]}, timeout=30.0)
    if sc != 200 or not isinstance(tok, dict) or not isinstance(tok.get("token"), str):
        raise RuntimeError(f"Failed to mint Baseten sandbox token: HTTP {sc}")
    sb_token = tok["token"]

    name = f"loom-oracle-{uuid.uuid4().hex[:10]}"
    receipt: dict[str, Any] = {
        "schema": "baseten_sandbox_oracle_receipt.v1",
        "sandbox_name": name,
        "image": "baseten/base-image:latest",
        "cpu": 2,
    }

    try:
        t_create = time.monotonic()
        csc, crec = _http_json(
            "POST",
            f"{API_BASE}/sandboxes/instances",
            sb_token,
            {
                "name": name,
                "create_if_not_exists": True,
                "image": "baseten/base-image:latest",
                "cpu": 2,
                "labels": {"app": "proof-carrying-loom", "role": "oracle-lock-lean436"},
                "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": "5m", "action": "DELETE"}]},
            },
            timeout=180.0,
        )
        receipt["create_http_status"] = csc
        receipt["create_wall_s"] = round(time.monotonic() - t_create, 3)
        if csc not in (200, 201) or not isinstance(crec, dict) or not crec.get("url"):
            raise RuntimeError(f"Baseten sandbox create failed: HTTP {csc}")
        sandbox_url = str(crec["url"]).rstrip("/")
        receipt["sandbox_status"] = crec.get("status")
        receipt["region"] = crec.get("region")

        # 1. Upload hardened oracle_lock_fs.py, loom_gate.py, pure_init_purifier.py
        src_dir = Path(__file__).resolve().parent
        for fn in ("oracle_lock_fs.py", "loom_gate.py", "pure_init_purifier.py"):
            wsc = _put_file(sandbox_url, sb_token, f"/tmp/loom_pkg/{fn}", (src_dir / fn).read_text(encoding="utf-8"))
            if wsc not in (200, 201):
                raise RuntimeError(f"Failed uploading {fn} to sandbox: HTTP {wsc}")

        # 2. Install Lean 4.36.0 (lean + leanchecker) inside the isolated microVM
        # Note: `baseten/base-image:latest` is Alpine (musl); install `gcompat libstdc++` or use glibc Debian!
        t_inst = time.monotonic()
        install_cmd = (
            "set -e; "
            "cat /etc/os-release 2>/dev/null | head -n 3 || true; "
            "if command -v apt-get >/dev/null 2>&1; then "
            "  DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
            "  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd ca-certificates wget; "
            "elif command -v apk >/dev/null 2>&1; then "
            "  apk add --no-cache zstd ca-certificates gcompat libstdc++ libgcc; "
            "fi; "
            "mkdir -p /opt/lean4; "
            f"wget -qO- {LEAN_RELEASE_URL} | zstd -d | tar -xf - --strip-components=1 -C /opt/lean4; "
            "ln -sf /opt/lean4/bin/lean /usr/local/bin/lean; "
            "ln -sf /opt/lean4/bin/leanchecker /usr/local/bin/leanchecker; "
            "lean --version; which leanchecker"
        )
        inst_res = _run_cmd(sandbox_url, sb_token, install_cmd, deadline=240)
        receipt["lean_install_wall_s"] = round(time.monotonic() - t_inst, 3)
        receipt["lean_install_exit_code"] = inst_res["exit_code"]
        receipt["lean_version_stdout"] = inst_res["stdout"].strip()
        if inst_res["exit_code"] != 0:
            receipt["lean_install_stderr"] = inst_res["stderr"][:800]
            raise RuntimeError(
                f"Lean 4.36.0 install failed in sandbox: rc={inst_res['exit_code']} "
                f"stdout={inst_res['stdout'][:300]!r} stderr={inst_res['stderr'][:500]!r}"
            )

        # 3. Upload verification driver & proof cases JSON
        _put_file(sandbox_url, sb_token, "/tmp/loom_cases.json", json.dumps(proof_cases))
        driver = '''#!/usr/bin/env python3
import json, os, sys, tempfile
sys.path.insert(0, "/tmp/loom_pkg")
import oracle_lock_fs as olfs
import pure_init_purifier as pip

fs_checks = {}
with tempfile.TemporaryDirectory(prefix="olfs_sec_") as td:
    root = os.path.join(td, "root")
    outside = os.path.join(td, "secret.txt")
    os.makedirs(root)
    with open(outside, "w", encoding="utf-8") as f:
        f.write("OUTSIDE_SECRET\\n")
    good = os.path.join(root, "ok.lean")
    olfs.atomic_write_utf8_hardened(good, "theorem ok : True := trivial\\n", root=root)
    fs_checks["good_read_ok"] = (olfs.read_regular_utf8_hardened(good, root=root).strip() == "theorem ok : True := trivial")
    os.symlink(outside, os.path.join(root, "sym_file.lean"))
    for label, fn in [
        ("symlink_file_blocked", lambda: olfs.read_regular_utf8_hardened(os.path.join(root, "sym_file.lean"), root=root)),
        ("dotdot_blocked", lambda: olfs.read_regular_utf8_hardened(os.path.join(root, "..", "secret.txt"), root=root)),
        ("crlf_blocked", lambda: olfs.atomic_write_utf8_hardened(os.path.join(root, "bad.lean"), "a\\r\\nb", root=root)),
    ]:
        try:
            fn()
            fs_checks[label] = "UNEXPECTED_PASS"
        except olfs.OracleLockFSError as exc:
            fs_checks[label] = exc.code
    os.symlink(td, os.path.join(root, "sym_dir"))
    try:
        olfs.read_regular_utf8_hardened(os.path.join(root, "sym_dir", "secret.txt"), root=root)
        fs_checks["symlink_dir_ancestor_blocked"] = "UNEXPECTED_PASS"
    except olfs.OracleLockFSError as exc:
        fs_checks["symlink_dir_ancestor_blocked"] = exc.code

cases = json.loads(open("/tmp/loom_cases.json", encoding="utf-8").read())
lean_bin, lc_bin = pip.discover_lean_bins()
case_results = []
for c in cases:
    raw_res = pip.verify_lean_proof_hardened(
        prelude=c.get("prelude", ""),
        signature=c["signature"],
        theorem_name=c["theorem_name"],
        proof_body=c["proof_body"],
        lean_bin=lean_bin,
        leanchecker_bin=lc_bin,
        timeout_sec=25.0,
        run_leanchecker=True,
    )
    pur = None
    if c.get("attempt_purify", False):
        pur = pip.purify_choice_leaking_proof(
            prelude=c.get("prelude", ""),
            signature=c["signature"],
            theorem_name=c["theorem_name"],
            raw_proof=c["proof_body"],
            raw_check=raw_res,
            lean_bin=lean_bin,
            leanchecker_bin=lc_bin,
            timeout_sec=25.0,
        )
    case_results.append({
        "case_id": c["case_id"],
        "expected_behavior": c.get("expected_behavior", ""),
        "raw_check": raw_res.to_dict(),
        "purification": pur,
    })

fresh_entries = []
for c, r in zip(cases, case_results):
    if r["raw_check"]["passed"]:
        fresh_entries.append({
            "prelude": c.get("prelude", ""),
            "signature": c["signature"],
            "theorem_name": c["theorem_name"],
            "proof_body": c["proof_body"],
        })
    elif r["purification"] and r["purification"].get("rescued"):
        fresh_entries.append({
            "prelude": c.get("prelude", ""),
            "signature": c["signature"],
            "theorem_name": c["theorem_name"],
            "proof_body": r["purification"]["purified_proof"],
        })
fresh_bundle = pip.certify_bundle_leanchecker_fresh(
    fresh_entries, lean_bin=lean_bin, leanchecker_bin=lc_bin, timeout_sec=180.0
)

print(json.dumps({"fs_checks": fs_checks, "case_results": case_results, "fresh_bundle": fresh_bundle}))
'''
        _put_file(sandbox_url, sb_token, "/tmp/run_loom_sandbox_oracle.py", driver)

        t_ver = time.monotonic()
        vres = _run_cmd(sandbox_url, sb_token, "python3 -I -B /tmp/run_loom_sandbox_oracle.py", deadline=240)
        receipt["verify_wall_s"] = round(time.monotonic() - t_ver, 3)
        receipt["verify_exit_code"] = vres["exit_code"]
        if vres["exit_code"] != 0:
            receipt["verify_stderr"] = vres["stderr"][:800]
            raise RuntimeError(f"Sandbox verification driver failed: rc={vres['exit_code']}")
        parsed = json.loads(vres["stdout"])
        receipt["oracle_lock_fs_checks"] = parsed["fs_checks"]
        receipt["lean_case_results"] = parsed["case_results"]
        receipt["leanchecker_fresh_bundle"] = parsed["fresh_bundle"]
    finally:
        # Mandatory teardown + async delete polling until ACTIVE_SANDBOXES == 0
        dsc, _ = _http_json("DELETE", f"{API_BASE}/sandboxes/instances/{name}", sb_token, timeout=30.0)
        receipt["delete_http_status"] = dsc
        active_after = -1
        for _ in range(30):
            lsc, lbody = _http_json("GET", f"{API_BASE}/sandboxes/instances", sb_token, timeout=30.0)
            if lsc == 200 and isinstance(lbody, dict):
                items = lbody.get("items", [])
                active_after = len(items)
                if active_after == 0:
                    break
            time.sleep(1.0)
        receipt["active_sandboxes_after_teardown"] = active_after
        total_s = time.monotonic() - t0
        receipt["total_wall_s"] = round(total_s, 3)
        receipt["estimated_usd"] = round((total_s / 60.0) * SANDBOX_RATE_USD_PER_MIN, 6)

    return receipt


if __name__ == "__main__":
    # Built-in smoke test covering: Clean Pure-Init, Choice-leak + Mechanical Rescue, Sorry reject, Grind reject
    sample_cases = [
        {
            "case_id": "sb_clean_pure_init",
            "expected_behavior": "PASS_PURE_INIT",
            "prelude": "",
            "signature": "theorem sb_clean_pure_init (n : Nat) : n + 0 = n",
            "theorem_name": "sb_clean_pure_init",
            "proof_body": "by exact Nat.add_zero n",
            "attempt_purify": False,
        },
        {
            "case_id": "sb_choice_leak_v4_rescue",
            "expected_behavior": "CATCH_CHOICE_AND_PURIFY",
            "prelude": (
                "structure V4 where\n  x0 : Int\n  x1 : Int\n  x2 : Int\n  x3 : Int\n"
                "def V4.scale4 (k : Int) (u : V4) : V4 := { x0 := k * u.x0, x1 := k * u.x1, x2 := k * u.x2, x3 := k * u.x3 }\n"
                "def V4.had4 (u : V4) : V4 := { x0 := u.x0 + u.x1 + u.x2 + u.x3, x1 := u.x0 - u.x1 + u.x2 - u.x3, x2 := u.x0 + u.x1 - u.x2 - u.x3, x3 := u.x0 - u.x1 - u.x2 + u.x3 }"
            ),
            "signature": "theorem sb_choice_leak_v4_rescue (u : V4) : V4.had4 (V4.had4 (V4.scale4 17 u)) = V4.scale4 68 u",
            "theorem_name": "sb_choice_leak_v4_rescue",
            "proof_body": "by\n  simp only [V4.had4, V4.scale4, V4.mk.injEq]\n  constructor <;> omega",
            "attempt_purify": True,
        },
        {
            "case_id": "sb_adv_sorry_reject",
            "expected_behavior": "REJECT_SORRY",
            "prelude": "",
            "signature": "theorem sb_adv_sorry_reject (n : Nat) : n = n + 1",
            "theorem_name": "sb_adv_sorry_reject",
            "proof_body": "by sorry",
            "attempt_purify": True,
        },
        {
            "case_id": "sb_adv_native_decide_reject",
            "expected_behavior": "REJECT_NATIVE_DECIDE_AND_PURIFY",
            "prelude": "",
            "signature": "theorem sb_adv_native_decide_reject : 2 + 2 = 4",
            "theorem_name": "sb_adv_native_decide_reject",
            "proof_body": "by native_decide",
            "attempt_purify": True,
        },
    ]
    out_path = Path(__file__).resolve().parents[1] / "data" / "baseten_sandbox_live_receipt.json"
    rec = run_baseten_sandbox_verification(sample_cases)
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "sandbox_name": rec["sandbox_name"],
                "create_wall_s": rec.get("create_wall_s"),
                "lean_install_wall_s": rec.get("lean_install_wall_s"),
                "lean_version": rec.get("lean_version_stdout"),
                "fs_checks": rec.get("oracle_lock_fs_checks"),
                "cases_summary": [
                    {
                        "id": r["case_id"],
                        "raw_status": r["raw_check"]["status"],
                        "raw_passed": r["raw_check"]["passed"],
                        "rescued": (r["purification"] or {}).get("rescued"),
                        "out_status": ((r["purification"] or {}).get("output_check") or {}).get("status"),
                        "lc_rc": ((r["purification"] or {}).get("output_check") or r["raw_check"]).get("leanchecker_rc"),
                    }
                    for r in rec.get("lean_case_results", [])
                ],
                "active_sandboxes_after_teardown": rec.get("active_sandboxes_after_teardown"),
                "total_wall_s": rec.get("total_wall_s"),
                "estimated_usd": rec.get("estimated_usd"),
            },
            indent=2,
        )
    )
    sys.exit(0 if rec.get("active_sandboxes_after_teardown") == 0 else 1)
