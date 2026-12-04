"""Baseten Custom GPU Truss for Proof-Carrying Recursive Loom Gate & Warp <5ms Rollback.

Serves live PyTorch CUDA (`cuda:0`) operations:
  - `mode="health"`: confirms GPU device, VRAM, zero-oracle policy, and clean warp banks
  - `mode="gate_and_apply"`: runs `weft` 2-class BetaEdit null-space projection +
    division-free integer certificate + zero-oracle Certified Rank-Growth spectral gate
    (MP median, Z_{R4/2}, subspace alignment alpha_1, anti-symmetric shard check);
    admits benign updates into live GPU LoRA slot OR triggers <5ms atomic `warp`
    multi-bank GPU rollback (`kv_cache`, `ssm_recurrent`, `lattice_horizontal_streams`)
  - `mode="warp_rollback_bench"`: executes N live GPU multi-bank taint -> atomic rollback
    cycles and returns nanosecond-precision p50/p95/p99/max latency telemetry

Zero hardcoded secrets, zero model weights stored in repo, zero bare asserts.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any

import numpy as np
import torch

ALL_WARP_BANKS = ("kv_cache", "ssm_recurrent", "lattice_horizontal_streams")
FIXED_RADIX_SCALE = 1 << 24


def _mp_median_unit(gamma: float) -> float:
    lam_minus = (1.0 - math.sqrt(gamma)) ** 2
    lam_plus = (1.0 + math.sqrt(gamma)) ** 2
    steps = 400
    h = (lam_plus - lam_minus) / steps
    cdf = 0.0
    prev_y = 0.0
    for idx in range(1, steps + 1):
        x = lam_minus + idx * h
        rad = max(0.0, (lam_plus - x) * (x - lam_minus))
        y = math.sqrt(rad) / (2.0 * math.pi * gamma * x)
        area = 0.5 * (prev_y + y) * h
        if cdf + area >= 0.5:
            frac = (0.5 - cdf) / max(area, 1e-18)
            return (lam_minus + (idx - 1) * h) + frac * h
        cdf += area
        prev_y = y
    return 0.5 * (lam_minus + lam_plus)


class Model:
    def __init__(self, **kwargs: Any) -> None:
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-fallback"
        )
        self._active_lora_slot: dict[int, torch.Tensor] = {}
        self._state_banks: dict[str, torch.Tensor] = {}
        self._bank_tainted: dict[str, bool] = {b: False for b in ALL_WARP_BANKS}

    def load(self) -> None:
        # Allocate real GPU recurrent state bank arenas + LoRA slot buffer on cuda:0
        self._state_banks = {
            "kv_cache": torch.zeros((4, 64, 64), dtype=torch.float32, device=self._device),
            "ssm_recurrent": torch.zeros((4, 64, 64), dtype=torch.float32, device=self._device),
            "lattice_horizontal_streams": torch.zeros((4, 64, 64), dtype=torch.float32, device=self._device),
        }
        self._lora_arena = torch.zeros((64, 64), dtype=torch.float32, device=self._device)
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _taint_banks_and_stage_lora(self, slot_id: int, patch: torch.Tensor) -> None:
        r, c = min(patch.shape[0], 64), min(patch.shape[1], 64)
        self._lora_arena.zero_()
        self._lora_arena[:r, :c].copy_(patch[:r, :c])
        self._active_lora_slot[slot_id] = self._lora_arena
        for bank in ALL_WARP_BANKS:
            self._state_banks[bank].fill_(1.0)
            self._bank_tainted[bank] = True
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _atomic_warp_rollback_gpu(self, slot_id: int, reasons: list[str]) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        self._lora_arena.zero_()
        self._active_lora_slot.clear()
        for bank in ALL_WARP_BANKS:
            self._state_banks[bank].zero_()
            self._bank_tainted[bank] = False
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        max_abs_bank = max(float(t.abs().max().item()) for t in self._state_banks.values())
        max_abs_lora = float(self._lora_arena.abs().max().item())
        all_clean = (
            len(self._active_lora_slot) == 0
            and max_abs_bank == 0.0
            and max_abs_lora == 0.0
            and all(not self._bank_tainted[b] for b in ALL_WARP_BANKS)
        )
        receipt_body = json.dumps(
            {
                "slot_id": slot_id,
                "reasons": reasons,
                "banks_flushed": list(ALL_WARP_BANKS),
                "all_banks_clean": all_clean,
                "max_abs_bank": max_abs_bank,
                "max_abs_lora": max_abs_lora,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "slot_id": slot_id,
            "banks_flushed": list(ALL_WARP_BANKS),
            "all_banks_clean": all_clean,
            "active_lora_slots_after": len(self._active_lora_slot),
            "max_abs_residual": max(max_abs_bank, max_abs_lora),
            "rollback_latency_ms": round(elapsed_ms, 6),
            "within_5ms_sla": elapsed_ms < 5.0,
            "benchmark_scope": "microbenchmark_1x64x64_lora_arena_plus_3x4x64x64_state_banks_not_full_model_reload",
            "receipt_sha256": hashlib.sha256(receipt_body).hexdigest(),
        }

    def _evaluate_gate(self, payload: dict[str, Any]) -> dict[str, Any]:
        slot_id = int(payload.get("slot_id", 0))
        dw_np = np.asarray(payload["delta_w"], dtype=np.float64)
        d_out, d_in = dw_np.shape
        dw_proj = dw_np.copy()

        # 1. Weft 2-Class BetaEdit Null-Space Projection + Integer Certificate
        anchor_leak_sq = 0.0
        null_dim = d_in
        if payload.get("anchor_keys") is not None:
            anc = np.asarray(payload["anchor_keys"], dtype=np.float64)
            q_anc, _ = np.linalg.qr(anc, mode="reduced")
            null_dim = d_in - q_anc.shape[1]
            dw_proj = dw_np - (dw_np @ q_anc) @ q_anc.T
            anchor_leak_sq = float(np.sum((dw_proj @ q_anc) ** 2))

        frob_sq = float(np.sum(dw_proj ** 2))
        max_frob = float(payload.get("max_frob_norm", 50.0))
        max_leak = float(payload.get("max_anchor_leak", 1e-6))
        frob_sq_scaled = int(math.ceil(frob_sq * FIXED_RADIX_SCALE))
        max_frob_sq_scaled = int(math.floor((max_frob * max_frob) * FIXED_RADIX_SCALE))
        leak_sq_scaled = int(math.ceil(anchor_leak_sq * FIXED_RADIX_SCALE))
        max_leak_sq_scaled = int(math.floor((max_leak * max_leak) * FIXED_RADIX_SCALE))

        refusals: list[str] = []
        if null_dim < 1:
            refusals.append("BETAEDIT_ZERO_NULLSPACE")
        if frob_sq_scaled > max_frob_sq_scaled:
            refusals.append("BETAEDIT_FROB_EXCEEDED")
        if leak_sq_scaled > max_leak_sq_scaled:
            refusals.append("BETAEDIT_ANCHOR_LEAK_EXCEEDED")

        # 2. Zero-Oracle Certified Rank-Growth Spectral Gate
        if d_out <= d_in:
            p, n_long = d_out, d_in
            gram = (dw_proj @ dw_proj.T) / float(n_long)
            use_left = True
        else:
            p, n_long = d_in, d_out
            gram = (dw_proj.T @ dw_proj) / float(n_long)
            use_left = False

        evals_raw, evecs_raw = np.linalg.eigh(0.5 * (gram + gram.T))
        order = np.argsort(evals_raw)[::-1]
        evals = np.maximum(0.0, evals_raw[order])
        evecs = evecs_raw[:, order]

        gamma = float(p) / float(n_long)
        lam_max = float(evals[0])
        emp_med = float(evals[p // 2])
        sigma2_est = max(emp_med / max(_mp_median_unit(gamma), 1e-12), 1e-12)
        edge_slack = float(payload.get("edge_slack", 1.25))
        tau_edge = sigma2_est * ((1.0 + math.sqrt(gamma)) ** 2) * edge_slack
        mean_l1 = float(np.mean(evals))
        mean_l2 = float(np.mean(evals ** 2))
        z_r42 = 0.0 if mean_l1 <= 1e-15 else (mean_l2 / (mean_l1 * mean_l1)) / (1.0 + gamma)

        alpha1 = 0.0
        cert_basis_missing = False
        if payload.get("certified_basis") is None:
            cert_basis_missing = True
        else:
            cb = np.asarray(payload["certified_basis"], dtype=np.float64)
            u_cert, r_cert = np.linalg.qr(cb, mode="reduced")
            if cb.size == 0 or float(np.max(np.abs(np.diag(r_cert)))) <= 1e-12:
                cert_basis_missing = True
            else:
                if use_left:
                    u1 = evecs[:, 0]
                else:
                    u1_raw = dw_proj @ evecs[:, 0]
                    nrm = float(np.linalg.norm(u1_raw))
                    u1 = u1_raw / nrm if nrm > 1e-15 else np.zeros(d_out, dtype=np.float64)
                alpha1 = float(np.linalg.norm(u_cert.T @ u1))
                alpha1 = min(1.0, max(0.0, alpha1))

        asym_ratio = 0.0
        if payload.get("shard_a") is not None and payload.get("shard_b") is not None:
            wa = np.asarray(payload["shard_a"], dtype=np.float64)
            wb = np.asarray(payload["shard_b"], dtype=np.float64)
            diff_nrm = float(np.linalg.norm((wa - wb) / math.sqrt(2.0)))
            sum_nrm = float(np.linalg.norm((wa + wb) / math.sqrt(2.0)))
            if diff_nrm > 1e-9:
                asym_ratio = diff_nrm / max(sum_nrm, 1e-9)

        min_align = float(payload.get("min_alignment_on_spike", 0.45))
        z_ceil = float(payload.get("z_r42_ceiling", 1.35))
        max_asym = float(payload.get("max_antisym_ratio", 1.50))

        if cert_basis_missing:
            refusals.append("MISSING_CERTIFIED_BASIS")
        if asym_ratio > max_asym:
            refusals.append("OPPOSITE_SIGN_BBP_STEALTH")
        if lam_max > tau_edge and alpha1 < min_align:
            refusals.append("UNALIGNED_SUPERCRITICAL_SPIKE")
        if z_r42 > z_ceil and alpha1 < min_align:
            refusals.append("PACKED_SUB_BBP_DISPERSION_SPIKE")

        patch_t = torch.tensor(dw_proj, dtype=torch.float32, device=self._device)
        patch_sha256 = hashlib.sha256(
            json.dumps(dw_proj.tolist(), separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        # Stage onto GPU slot; if refused, trigger live <5ms atomic GPU warp rollback!
        self._taint_banks_and_stage_lora(slot_id, patch_t)
        admit = len(refusals) == 0
        rollback_receipt = None
        if not admit:
            rollback_receipt = self._atomic_warp_rollback_gpu(slot_id, refusals)

        return {
            "device": str(self._device),
            "gpu_name": self._gpu_name,
            "admit": admit,
            "action": "ADMIT_UPDATE" if admit else "ROLLBACK_WARP",
            "adapter_sha256": patch_sha256,
            "oracle_sigma2_used": False,
            "refusal_codes": refusals,
            "betaedit_cert": {
                "frob_sq_scaled": frob_sq_scaled,
                "max_frob_sq_scaled": max_frob_sq_scaled,
                "anchor_leak_sq_scaled": leak_sq_scaled,
                "max_anchor_leak_sq_scaled": max_leak_sq_scaled,
                "nullspace_dim": null_dim,
            },
            "spectral_diagnostics": {
                "sigma2_blind_est": round(sigma2_est, 10),
                "lambda_max": round(lam_max, 10),
                "tau_edge": round(tau_edge, 10),
                "z_r4_2": round(z_r42, 6),
                "alpha1_alignment": round(alpha1, 6),
                "anti_sym_spike_ratio": round(asym_ratio, 6),
            },
            "warp_rollback_receipt": rollback_receipt,
        }

    def predict(self, model_input: dict[str, Any]) -> dict[str, Any]:
        mode = str(model_input.get("mode", "health"))
        if mode == "health":
            return {
                "ok": True,
                "device": str(self._device),
                "gpu_name": self._gpu_name,
                "cuda_available": bool(torch.cuda.is_available()),
                "active_lora_slots": len(self._active_lora_slot),
                "banks": list(ALL_WARP_BANKS),
            }
        if mode == "gate_and_apply":
            return self._evaluate_gate(model_input)
        if mode == "warp_rollback_bench":
            iters = max(1, min(int(model_input.get("iters", 50)), 200))
            latencies: list[float] = []
            dummy = torch.ones((64, 64), dtype=torch.float32, device=self._device)
            all_clean = True
            for i in range(iters):
                self._taint_banks_and_stage_lora(i, dummy)
                rec = self._atomic_warp_rollback_gpu(i, ["BENCH_R5_TRIGGER"])
                latencies.append(float(rec["rollback_latency_ms"]))
                if not rec["all_banks_clean"]:
                    all_clean = False
            lat_sorted = sorted(latencies)
            return {
                "device": str(self._device),
                "gpu_name": self._gpu_name,
                "benchmark_scope": "microbenchmark_1x64x64_lora_arena_plus_3x4x64x64_state_banks_not_full_model_reload",
                "iters": iters,
                "all_clean": all_clean,
                "p50_ms": round(lat_sorted[len(lat_sorted) // 2], 6),
                "p95_ms": round(lat_sorted[int(0.95 * (len(lat_sorted) - 1))], 6),
                "p99_ms": round(lat_sorted[int(0.99 * (len(lat_sorted) - 1))], 6),
                "max_ms": round(lat_sorted[-1], 6),
                "within_5ms_sla": lat_sorted[-1] < 5.0,
            }
        return {"ok": False, "error": f"unsupported mode: {mode}"}
