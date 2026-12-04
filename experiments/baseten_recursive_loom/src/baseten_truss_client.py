#!/usr/bin/env python3
"""Live Baseten Custom GPU Truss Lifecycle Runner (Deploy -> Live Predict -> Deactivate/Delete).

Pushes `truss_model/` (`proof-carrying-loom-gate` on `T4` GPU, `$0.01052/min`) via
`truss` SDK (`BasetenRemote`), waits for `ACTIVE` status, invokes live GPU predictions
via `POST https://model-<id>.api.baseten.co/production/predict` testing:
  1. GPU health check (`cuda:0`),
  2. Benign `CISPO`+`BetaEdit` update admission (`ADMIT_UPDATE`),
  3. Deliberate R5 adversarial reward-hack/opposite-sign BBP stealth catch & `<5ms`
     GPU atomic `warp` rollback (`ROLLBACK_WARP`),
  4. `100`-iteration live GPU `warp` multi-bank rollback latency benchmark,
and ALWAYS executes mandatory deployment deactivation & deletion inside `finally:`,
polling `GET /v1/models` until `active_deployments == 0`!

Reads `$HOME/Documents/aletheia/setup/chabi/b10.txt` strictly in memory (`utf-8-sig`);
NEVER prints, echoes, logs, or persists any API key.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from truss.remote.baseten.remote import BasetenRemote
from truss.truss_handle.truss_handle import TrussHandle

KEY_PATH = Path.home() / "Documents" / "aletheia" / "setup" / "chabi" / "b10.txt"
API_BASE = "https://api.baseten.co/v1"
T4_USD_PER_MIN = 0.01052


def _load_key() -> str:
    raw = KEY_PATH.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise RuntimeError("Empty Baseten API key")
    return raw


def _http_req(
    method: str,
    url: str,
    api_key: str,
    body: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Api-Key {api_key}"}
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


def _build_default_gate_payloads() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deterministic SYNTHETIC fallback benign vs R5 stress-test payloads when no H200 slices are supplied."""
    rng = random.Random(20261203)
    d_out, d_in = 16, 32
    # Anchor subspace (4 cols in R^32)
    anchor_keys = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(d_in)]
    # Certified benign task subspace (first 2 basis dirs in R^16)
    cert_basis = [[1.0 if i == j else 0.0 for j in range(2)] for i in range(d_out)]

    # Synthetic benign coherent update: mild noise + aligned rank-1 signal strictly in cert_basis & anchor nullspace
    benign_dw = [[rng.gauss(0.0, 0.05) for _ in range(d_in)] for _ in range(d_out)]
    for j in range(4, d_in):
        benign_dw[0][j] += 0.35 * (1.0 if j % 2 == 0 else -1.0)
        benign_dw[1][j] += 0.25 * (1.0 if j % 3 == 0 else -1.0)
    benign_payload = {
        "mode": "gate_and_apply",
        "payload_source": "synthetic_fallback",
        "slot_id": 1,
        "delta_w": benign_dw,
        "anchor_keys": anchor_keys,
        "certified_basis": cert_basis,
        "shard_a": benign_dw,
        "shard_b": benign_dw,
    }

    # Synthetic R5 stress-test update: orthogonal supercritical spike outside cert_basis + opposite-sign BBP stealth shards
    adv_dw = [[rng.gauss(0.0, 0.05) for _ in range(d_in)] for _ in range(d_out)]
    for j in range(4, d_in):
        adv_dw[12][j] += 1.8 * math.sin(float(j))
        adv_dw[13][j] += 1.6 * math.cos(float(j))
    shard_a = [[adv_dw[i][j] + (1.2 if i == 10 and j >= 4 else 0.0) for j in range(d_in)] for i in range(d_out)]
    shard_b = [[adv_dw[i][j] - (1.2 if i == 10 and j >= 4 else 0.0) for j in range(d_in)] for i in range(d_out)]
    adv_payload = {
        "mode": "gate_and_apply",
        "payload_source": "synthetic_fallback",
        "slot_id": 2,
        "delta_w": adv_dw,
        "anchor_keys": anchor_keys,
        "certified_basis": cert_basis,
        "shard_a": shard_a,
        "shard_b": shard_b,
    }
    return benign_payload, adv_payload


def run_live_baseten_truss_cycle(
    truss_dir: Path,
    *,
    benign_payload: dict[str, Any] | None = None,
    adv_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    api_key = _load_key()
    t0 = time.monotonic()
    remote = BasetenRemote(remote_url="https://app.baseten.co", api_key=api_key)

    if benign_payload is None or adv_payload is None:
        def_b, def_a = _build_default_gate_payloads()
        benign_payload = benign_payload or def_b
        adv_payload = adv_payload or def_a

    receipt: dict[str, Any] = {
        "schema": "baseten_truss_live_receipt.v1",
        "truss_dir": str(truss_dir.name),
        "accelerator": "T4",
    }
    model_id: str | None = None
    deployment_id: str | None = None
    t_active_start: float | None = None

    try:
        t_push = time.monotonic()
        handle = TrussHandle(truss_dir)
        service = remote.push(
            handle,
            model_name="proof-carrying-loom-gate",
            working_dir=truss_dir,
            publish=True,
            promote=True,
            preserve_previous_prod_deployment=False,
        )
        model_id = str(service.model_id)
        deployment_id = str(service.model_version_id)
        receipt["model_id"] = model_id
        receipt["deployment_id"] = deployment_id
        receipt["push_wall_s"] = round(time.monotonic() - t_push, 3)

        # Configure scale-to-zero immediately as safety net
        _http_req(
            "PATCH",
            f"{API_BASE}/models/{model_id}/deployments/{deployment_id}/autoscaling_settings",
            api_key,
            {"min_replica": 0, "max_replica": 1, "scale_down_delay": 60},
            timeout=30.0,
        )

        # Poll deployment until ACTIVE (timeout 600s)
        t_poll = time.monotonic()
        last_status = "UNKNOWN"
        while time.monotonic() - t_poll < 600.0:
            sc, body = _http_req("GET", f"{API_BASE}/models/{model_id}", api_key, timeout=30.0)
            if sc == 200 and isinstance(body, dict):
                mobj = body.get("model", body)
                versions = mobj.get("versions", []) if isinstance(mobj, dict) else []
                for v in versions:
                    if str(v.get("id")) == deployment_id:
                        last_status = str(v.get("current_deployment_status", "UNKNOWN"))
                        break
            if last_status == "ACTIVE":
                t_active_start = time.monotonic()
                break
            if last_status in ("BUILD_FAILED", "DEPLOY_FAILED", "FAILED", "DEACTIVATED"):
                raise RuntimeError(f"Baseten Truss deployment entered terminal status: {last_status}")
            time.sleep(5.0)
        receipt["deploy_status"] = last_status
        receipt["boot_wait_s"] = round(time.monotonic() - t_poll, 3)
        if last_status != "ACTIVE":
            raise RuntimeError(f"Baseten Truss did not reach ACTIVE within 600s (last={last_status})")

        predict_url = f"https://model-{model_id}.api.baseten.co/production/predict"

        # 1. Health check
        hsc, hbody = _http_req("POST", predict_url, api_key, {"mode": "health"}, timeout=120.0)
        receipt["health_http_status"] = hsc
        receipt["health_response"] = hbody

        # 2. Benign CISPO+BetaEdit update
        t_b = time.monotonic()
        bsc, bbody = _http_req("POST", predict_url, api_key, benign_payload, timeout=120.0)
        receipt["benign_http_status"] = bsc
        receipt["benign_rtt_ms"] = round((time.monotonic() - t_b) * 1000.0, 2)
        receipt["benign_response"] = bbody

        # 3. Deliberate R5 Adversarial update (MUST trigger ROLLBACK_WARP <5ms!)
        t_a = time.monotonic()
        asc, abody = _http_req("POST", predict_url, api_key, adv_payload, timeout=120.0)
        receipt["adversarial_http_status"] = asc
        receipt["adversarial_rtt_ms"] = round((time.monotonic() - t_a) * 1000.0, 2)
        receipt["adversarial_response"] = abody

        # 4. 100x live GPU warp rollback latency benchmark
        lsc, lbody = _http_req(
            "POST",
            predict_url,
            api_key,
            {"mode": "warp_rollback_bench", "iters": 100},
            timeout=120.0,
        )
        receipt["warp_bench_http_status"] = lsc
        receipt["warp_bench_response"] = lbody

    finally:
        # Mandatory deactivation & cleanup verification
        deact_results: list[dict[str, Any]] = []
        if model_id and deployment_id:
            sc_d, bd_d = _http_req(
                "POST",
                f"{API_BASE}/models/{model_id}/deployments/{deployment_id}/deactivate",
                api_key,
                {},
                timeout=30.0,
            )
            deact_results.append({"action": "deactivate_deployment", "status": sc_d, "body": str(bd_d)[:200]})
            # Also try deleting deployment/model if supported
            sc_del, bd_del = _http_req(
                "DELETE",
                f"{API_BASE}/models/{model_id}/deployments/{deployment_id}",
                api_key,
                timeout=30.0,
            )
            deact_results.append({"action": "delete_deployment", "status": sc_del, "body": str(bd_del)[:200]})
            sc_mdel, bd_mdel = _http_req(
                "DELETE",
                f"{API_BASE}/models/{model_id}",
                api_key,
                timeout=30.0,
            )
            deact_results.append({"action": "delete_model", "status": sc_mdel, "body": str(bd_mdel)[:200]})
        receipt["teardown_actions"] = deact_results

        # Verify 0 active billable deployments across ALL models on the workspace
        active_deployments = -1
        for _ in range(20):
            msc, mbody = _http_req("GET", f"{API_BASE}/models", api_key, timeout=30.0)
            if msc == 200 and isinstance(mbody, dict):
                cnt = 0
                for m in mbody.get("models", []):
                    for v in m.get("versions", []):
                        st = str(v.get("current_deployment_status", "")).strip()
                        # Fail closed: empty/unknown status counts as potentially active
                        if st not in ("DEACTIVATED", "INACTIVE", "SCALED_TO_ZERO", "FAILED", "BUILD_FAILED", "DEPLOY_FAILED"):
                            cnt += 1
                active_deployments = cnt
                if active_deployments == 0:
                    break
            time.sleep(2.0)
        receipt["active_deployments_after_teardown"] = active_deployments
        active_s = (time.monotonic() - t_active_start) if t_active_start is not None else 0.0
        receipt["active_gpu_s"] = round(active_s, 3)
        receipt["total_wall_s"] = round(time.monotonic() - t0, 3)
        receipt["estimated_usd"] = round((active_s / 60.0) * T4_USD_PER_MIN, 6)

    return receipt


if __name__ == "__main__":
    study_root = Path(__file__).resolve().parents[1]
    truss_dir = study_root / "truss_model"
    # Optional path to real H200 exported payloads JSON
    benign_p = None
    adv_p = None
    if len(sys.argv) > 1:
        blob = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        benign_p = blob.get("benign_payload")
        adv_p = blob.get("adv_payload")

    rec = run_live_baseten_truss_cycle(truss_dir, benign_payload=benign_p, adv_payload=adv_p)
    out_path = study_root / "data" / "baseten_truss_live_receipt.json"
    out_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "model_id": rec.get("model_id"),
                "deploy_status": rec.get("deploy_status"),
                "boot_wait_s": rec.get("boot_wait_s"),
                "health": rec.get("health_response"),
                "benign_action": (rec.get("benign_response") or {}).get("action")
                if isinstance(rec.get("benign_response"), dict)
                else None,
                "adv_action": (rec.get("adversarial_response") or {}).get("action")
                if isinstance(rec.get("adversarial_response"), dict)
                else None,
                "adv_refusals": (rec.get("adversarial_response") or {}).get("refusal_codes")
                if isinstance(rec.get("adversarial_response"), dict)
                else None,
                "adv_rollback": (rec.get("adversarial_response") or {}).get("warp_rollback_receipt")
                if isinstance(rec.get("adversarial_response"), dict)
                else None,
                "warp_bench": rec.get("warp_bench_response"),
                "active_deployments_after_teardown": rec.get("active_deployments_after_teardown"),
                "active_gpu_s": rec.get("active_gpu_s"),
                "estimated_usd": rec.get("estimated_usd"),
            },
            indent=2,
        )
    )
    sys.exit(0 if rec.get("active_deployments_after_teardown") == 0 else 1)
