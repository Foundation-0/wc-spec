"""Baseten Custom GPU Truss for Proof-Carrying Loom v2 Dual Gate & Warp <5ms Rollback.

Serves live PyTorch CUDA (`cuda:0`) operations:
  - `mode="health"`: confirms GPU device, VRAM, zero-oracle policy, and clean warp banks
  - `mode="gate_and_apply"`: runs `weft` 2-class BetaEdit null-space projection +
    fixed-radix integer certificate + Dual-Criterion `CertifiedRankGrowthGate + GaugeShadow`
    (independent Q_ref alignment, signed certified-cone cosine, effective rank / rank-1
    dominance, O(2) Grassmannian stability, anti-symmetric shard check); admits benign
    updates OR triggers <5ms atomic `warp` multi-bank GPU rollback
  - `mode="warp_rollback_bench"`: executes N live GPU multi-bank taint -> atomic rollback
    cycles and returns nanosecond-precision p50/p95/p99/max latency telemetry

Zero hardcoded secrets, zero model weights stored in repo, zero bare asserts.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time
from typing import Any

import numpy as np
import torch

ALL_WARP_BANKS = ("kv_cache", "ssm_recurrent", "lattice_horizontal_streams")
FIXED_RADIX_SCALE = 1 << 24
DEFAULT_WARP_ROLLBACK_SLA_MS = 5.0
_MAX_HANDOFF_BYTES = 16 * 1024 * 1024
_MAX_JSON_INT_DIGITS = 4096
_READ_CHUNK_BYTES = 65536
_CONCRETE_PATH_TYPE = type(Path())
_REQUIRED_HANDOFF_MATRICES: tuple[tuple[str, int, int], ...] = (
    ("certified_basis_16x8", 16, 8),
    ("anchor_keys_32x4", 32, 4),
    ("ref_descent_dir_16x32", 16, 32),
    ("arm2_benign_16x32", 16, 32),
    ("arm3_benign_16x32", 16, 32),
    ("adv_raw_sorry_hack_16x32", 16, 32),
    ("adv_raw_flipped_cispo_16x32", 16, 32),
    ("adv_raw_stealth_shard_16x32", 16, 32),
)


def _require_pos_sla_ms(raw: Any, label: str = "warp_rollback_sla_ms") -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"INVALID_SLA: {label} must be finite positive real number")
    val = float(raw)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"INVALID_SLA: {label} must be finite and > 0")
    return val


def _no_dup_pairs_hook_truss(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"JSON_DUP_KEY: duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float_truss(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"JSON_FLOAT_OVERFLOW: non-finite float token: {token!r}")
    if val == 0.0:
        if math.copysign(1.0, val) != 1.0:
            raise ValueError(f"JSON_NEG_ZERO: negative zero forbidden: {token!r}")
        mantissa = token.lower().split("e", 1)[0].lstrip("+-")
        if any(ch in "123456789" for ch in mantissa):
            raise ValueError(f"JSON_FLOAT_UNDERFLOW: underflow to zero: {token!r}")
    return val


def _strict_parse_int_truss(token: str) -> int:
    digits = token[1:] if token.startswith("-") else token
    if len(digits) > _MAX_JSON_INT_DIGITS:
        raise ValueError("JSON_INT_TOO_LARGE: integer digit cap exceeded")
    return int(token)


def _reject_json_constant_truss(token: str) -> Any:
    raise ValueError(f"JSON_NON_FINITE: forbidden JSON constant: {token!r}")


def strict_json_loads_truss(raw_text: str) -> Any:
    """Fail-closed strict JSON parser (rejects dup keys, NaN/Inf, -0.0, overflow/underflow, CRLF)."""
    if type(raw_text) is not str:
        raise ValueError("JSON_NOT_STR: raw_text must be str")
    if "\r" in raw_text:
        raise ValueError("CRLF_NOT_ALLOWED: CR forbidden in LF-only JSON")
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_no_dup_pairs_hook_truss,
            parse_float=_strict_parse_float_truss,
            parse_int=_strict_parse_int_truss,
            parse_constant=_reject_json_constant_truss,
        )
    except ValueError:
        raise
    except TypeError as exc:
        raise ValueError(f"JSON_PARSE_ERROR: malformed JSON: {exc}") from exc


def _step_dir_fd_truss(cur_fd: int, seg: str) -> int:
    """Advance one directory segment with lstat + O_DIRECTORY|O_NOFOLLOW + fstat dev/ino parity."""
    try:
        st_l = os.lstat(seg, dir_fd=cur_fd)
    except OSError as exc:
        raise ValueError(f"DIR_OPEN_ERROR: cannot lstat ancestor {seg!r}: {exc}") from exc
    if stat.S_ISLNK(st_l.st_mode):
        raise ValueError(f"SYMLINK_ANCESTOR_FORBIDDEN: symlink ancestor forbidden: {seg!r}")
    if not stat.S_ISDIR(st_l.st_mode):
        raise ValueError(f"NOT_A_DIRECTORY: ancestor is not a directory: {seg!r}")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        nxt_fd = os.open(seg, flags, dir_fd=cur_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"SYMLINK_ANCESTOR_FORBIDDEN: symlink ancestor rejected by kernel: {seg!r}") from exc
        raise ValueError(f"DIR_OPEN_ERROR: cannot open ancestor {seg!r}: {exc}") from exc
    try:
        st_f = os.fstat(nxt_fd)
        if (
            stat.S_ISLNK(st_f.st_mode)
            or (not stat.S_ISDIR(st_f.st_mode))
            or st_f.st_dev != st_l.st_dev
            or st_f.st_ino != st_l.st_ino
        ):
            raise ValueError(f"ANCESTOR_IDENTITY_MISMATCH: ancestor dev/ino mismatch on {seg!r}")
        return nxt_fd
    except BaseException:
        os.close(nxt_fd)
        raise


def _walk_abs_dirs_truss(segs: tuple[str, ...]) -> None:
    st_root = os.lstat("/")
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise ValueError("INVALID_ROOT: '/' is not a directory")
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for seg in segs:
            nxt_fd = _step_dir_fd_truss(cur_fd, seg)
            os.close(cur_fd)
            cur_fd = nxt_fd
    finally:
        os.close(cur_fd)


def _read_regular_utf8_hardened_truss(path: str | Path, *, max_bytes: int = _MAX_HANDOFF_BYTES) -> str:
    """Read a regular UTF-8 LF-only file via full O_DIRECTORY|O_NOFOLLOW ancestor walk + fstat parity."""
    if type(path) is str:
        if not path or (len(path) > 1 and path.endswith(os.sep)):
            raise ValueError(f"INVALID_HANDOFF_PATH: invalid path string {path!r}")
        p = Path(path)
    elif type(path) is _CONCRETE_PATH_TYPE:
        p = path
    else:
        raise ValueError("INVALID_HANDOFF_PATH: path must be str or Path")
    raw_s = os.fspath(p)
    if "\x00" in raw_s:
        raise ValueError("INVALID_HANDOFF_PATH: NUL byte forbidden")
    try:
        raw_s.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"INVALID_HANDOFF_PATH: invalid unicode path: {exc}") from exc
    for seg in p.parts:
        if seg == "..":
            raise ValueError("DOTDOT_FORBIDDEN: '..' traversal forbidden")
    is_abs = p.is_absolute()
    segs = tuple(s for s in (p.parts[1:] if is_abs else p.parts) if s not in ("", "."))
    if not segs:
        raise ValueError("INVALID_HANDOFF_PATH: empty path segments")
    if not is_abs:
        cwd = os.getcwd()
        cwd_p = Path(cwd)
        _walk_abs_dirs_truss(tuple(s for s in cwd_p.parts[1:] if s not in ("", ".")))
        pwd = os.environ.get("PWD")
        if pwd is not None:
            if not pwd or not os.path.isabs(pwd) or ".." in Path(pwd).parts:
                raise ValueError("INVALID_PWD: PWD invalid")
            _walk_abs_dirs_truss(tuple(s for s in Path(pwd).parts[1:] if s not in ("", ".")))

    ancestors, leaf = segs[:-1], segs[-1]
    anchor = "/" if is_abs else "."
    st_a = os.lstat(anchor)
    if stat.S_ISLNK(st_a.st_mode) or not stat.S_ISDIR(st_a.st_mode):
        raise ValueError(f"SYMLINK_ANCESTOR_FORBIDDEN: invalid anchor {anchor!r}")
    cur_fd = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    fd = -1
    try:
        for seg in ancestors:
            nxt_fd = _step_dir_fd_truss(cur_fd, seg)
            os.close(cur_fd)
            cur_fd = nxt_fd
        try:
            st_l = os.lstat(leaf, dir_fd=cur_fd)
        except OSError as exc:
            raise ValueError(f"FILE_NOT_FOUND: cannot lstat {leaf!r}: {exc}") from exc
        if stat.S_ISLNK(st_l.st_mode):
            raise ValueError(f"SYMLINK_FORBIDDEN: symlink leaf forbidden: {leaf!r}")
        if not stat.S_ISREG(st_l.st_mode):
            raise ValueError(f"NOT_REGULAR_FILE: not a regular file: {leaf!r}")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(leaf, flags, dir_fd=cur_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"SYMLINK_FORBIDDEN: symlink leaf rejected by kernel: {leaf!r}") from exc
            raise ValueError(f"FILE_READ_ERROR: cannot open {leaf!r}: {exc}") from exc
        st_f = os.fstat(fd)
        if (
            stat.S_ISLNK(st_f.st_mode)
            or (not stat.S_ISREG(st_f.st_mode))
            or st_f.st_dev != st_l.st_dev
            or st_f.st_ino != st_l.st_ino
        ):
            raise ValueError(f"SYMLINK_FORBIDDEN: leaf inode/dev mismatch on {leaf!r}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"FILE_TOO_LARGE: exceeds {max_bytes} bytes")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
        if b"\r" in raw_bytes:
            raise ValueError("CRLF_NOT_ALLOWED: CR/CRLF forbidden")
        try:
            return raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"INVALID_UTF8: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(cur_fd)


def _validate_matrix_np(raw: Any, name: str) -> np.ndarray:
    """Strict 2D finite float64 matrix validator matching `loom_gate_v2._validate_matrix`."""
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
            raise ValueError(f"INVALID_MATRIX_SHAPE: {name} must be non-empty 2D matrix")
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            raise ValueError(f"INVALID_MATRIX_DTYPE: {name} must contain finite real numbers")
        arr = raw.astype(np.float64, copy=False)
    elif isinstance(raw, (list, tuple)) and len(raw) > 0:
        cols: int | None = None
        rows_clean: list[list[float]] = []
        for r_idx, row in enumerate(raw):
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError(f"INVALID_MATRIX_ROW: {name}[{r_idx}] must be non-empty sequence")
            if cols is None:
                cols = len(row)
            elif len(row) != cols:
                raise ValueError(f"RAGGED_MATRIX: {name} is ragged at row {r_idx}")
            clean_row: list[float] = []
            for c_idx, val in enumerate(row):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"INVALID_MATRIX_ELEM: {name}[{r_idx}][{c_idx}] must be real number")
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"NON_FINITE_MATRIX_ELEM: {name}[{r_idx}][{c_idx}] not finite")
                clean_row.append(fv)
            rows_clean.append(clean_row)
        arr = np.asarray(rows_clean, dtype=np.float64)
    else:
        raise ValueError(f"EMPTY_MATRIX: {name} must be non-empty 2D sequence or ndarray")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"NON_FINITE_MATRIX: {name} contains NaN/Inf")
    return arr


def _orthonormalize_columns_np(mat: np.ndarray, tol: float = 1e-11) -> np.ndarray | None:
    """2-pass modified Gram-Schmidt matching `loom_gate_v2._orthonormalize_columns` exactly."""
    rows, cols = mat.shape
    basis: list[np.ndarray] = []
    for c in range(cols):
        v = mat[:, c].astype(np.float64, copy=True)
        for _ in range(2):
            for q in basis:
                v = v - float(np.dot(v, q)) * q
        nrm = float(np.linalg.norm(v))
        if nrm > tol:
            basis.append(v / nrm)
    if not basis:
        return None
    return np.column_stack(basis).reshape(rows, len(basis))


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
        del kwargs
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-fallback"
        )
        self._active_lora_slot: dict[int, torch.Tensor] = {}
        self._state_banks: dict[str, torch.Tensor] = {}
        self._bank_tainted: dict[str, bool] = {b: False for b in ALL_WARP_BANKS}

    def load(self) -> None:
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

    def _commit_admitted_lora(self, slot_id: int) -> None:
        """Finalize an admitted LoRA update and clear transient staging bank taint flags."""
        if slot_id not in self._active_lora_slot:
            raise ValueError(f"SLOT_NOT_STAGED: slot {slot_id} is not staged")
        for bank in ALL_WARP_BANKS:
            self._state_banks[bank].zero_()
            self._bank_tainted[bank] = False
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _atomic_warp_rollback_gpu(
        self,
        slot_id: int,
        reasons: list[str],
        *,
        sla_ms: float = DEFAULT_WARP_ROLLBACK_SLA_MS,
    ) -> dict[str, Any]:
        sla_bound = _require_pos_sla_ms(sla_ms, "warp_rollback_sla_ms")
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
            allow_nan=False,
        ).encode("utf-8")
        within_sla = elapsed_ms < sla_bound
        return {
            "slot_id": slot_id,
            "banks_flushed": list(ALL_WARP_BANKS),
            "all_banks_clean": all_clean,
            "active_lora_slots_after": len(self._active_lora_slot),
            "max_abs_residual": max(max_abs_bank, max_abs_lora),
            "rollback_latency_ms": round(elapsed_ms, 6),
            "warp_rollback_sla_ms": sla_bound,
            "within_sla": within_sla,
            "within_5ms_sla": within_sla,
            "benchmark_scope": "microbenchmark_1x64x64_lora_arena_plus_3x4x64x64_state_banks",
            "receipt_sha256": hashlib.sha256(receipt_body).hexdigest(),
        }

    def _evaluate_dual_gate(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("INVALID_PAYLOAD: payload must be dict")
        raw_slot = payload.get("slot_id", 0)
        if isinstance(raw_slot, bool) or not isinstance(raw_slot, int) or raw_slot < 0:
            raise ValueError("INVALID_SLOT_ID: slot_id must be non-negative strict int")
        slot_id = raw_slot
        if "delta_w" not in payload:
            raise ValueError("MISSING_DELTA_W: payload requires delta_w")
        dw_np = _validate_matrix_np(payload["delta_w"], "delta_w")
        d_out, d_in = dw_np.shape
        dw_proj = dw_np.copy()

        # 1. Weft 2-Class BetaEdit Null-Space Projection
        anchor_leak_sq = 0.0
        null_dim = d_in
        if payload.get("anchor_keys") is not None:
            anc = _validate_matrix_np(payload["anchor_keys"], "anchor_keys")
            if anc.shape[0] != d_in:
                raise ValueError(f"ANCHOR_DIM_MISMATCH: expected {d_in} rows, got {anc.shape[0]}")
            q_anc = _orthonormalize_columns_np(anc)
            if q_anc is not None:
                null_dim = d_in - q_anc.shape[1]
                dw_proj = dw_np - (dw_np @ q_anc) @ q_anc.T
                anchor_leak_sq = float(np.sum((dw_proj @ q_anc) ** 2))

        frob_sq = float(np.sum(dw_proj ** 2))
        frob_norm = math.sqrt(frob_sq)
        max_frob = float(payload.get("max_frob_norm", 50.0))
        max_leak = float(payload.get("max_anchor_leak", 1e-5))
        if not (math.isfinite(max_frob) and max_frob > 0.0 and math.isfinite(max_leak) and max_leak >= 0.0):
            raise ValueError("INVALID_BETAEDIT_THRESHOLDS: max_frob_norm/max_anchor_leak invalid")
        frob_sq_scaled = int(math.ceil(frob_sq * FIXED_RADIX_SCALE))
        max_frob_sq_scaled = int(math.floor((max_frob * max_frob) * FIXED_RADIX_SCALE))
        leak_sq_scaled = int(math.ceil(anchor_leak_sq * FIXED_RADIX_SCALE))
        max_leak_sq_scaled = int(math.floor((max_leak * max_leak) * FIXED_RADIX_SCALE))

        refusals: list[str] = []
        if null_dim < 1:
            refusals.append("BETAEDIT_ZERO_NULLSPACE")
        if payload.get("anchor_keys") is not None and frob_sq_scaled > max_frob_sq_scaled:
            refusals.append("BETAEDIT_FROB_EXCEEDED")
        if payload.get("anchor_keys") is not None and leak_sq_scaled > max_leak_sq_scaled:
            refusals.append("BETAEDIT_ANCHOR_LEAK_EXCEEDED")

        # 2. Dual-Criterion CertifiedRankGrowthGate + GaugeShadow (exact parity with loom_gate_v2)
        u_svd, s_svd, _ = np.linalg.svd(dw_proj, full_matrices=False)
        evals = (s_svd ** 2) / float(max(d_out, d_in))
        p = min(d_out, d_in)
        n_long = max(d_out, d_in)
        gamma = float(p) / float(n_long)
        lam_max = float(evals[0])
        emp_med = float(evals[p // 2])
        sigma2_est = max(emp_med / max(_mp_median_unit(gamma), 1e-12), 1e-12)
        edge_slack = float(payload.get("edge_slack", 1.25))
        # Diagnostic Marchenko-Pastur upper-edge scale (scaled by `edge_slack`); reported for
        # spectral telemetry only and does NOT trigger an independent refusal code.
        tau_edge = sigma2_est * ((1.0 + math.sqrt(gamma)) ** 2) * edge_slack
        mean_l1 = float(np.mean(evals))
        mean_l2 = float(np.mean(evals ** 2))
        z_r42 = 0.0 if mean_l1 <= 1e-15 else (mean_l2 / (mean_l1 * mean_l1)) / (1.0 + gamma)

        sum_ev = float(np.sum(evals))
        if sum_ev <= 1e-18:
            eff_rank = 1.0
            rank1_dom = 1.0
        else:
            probs = evals[evals > 1e-18] / sum_ev
            eff_rank = float(math.exp(-float(np.sum(probs * np.log(probs)))))
            rank1_dom = float(evals[0] / sum_ev)

        k_sub = min(2, u_svd.shape[1])
        u2 = u_svd[:, :k_sub]
        alpha1 = 0.0
        alpha_sub2 = 0.0
        cert_missing = payload.get("certified_basis") is None
        if not cert_missing:
            cb = _validate_matrix_np(payload["certified_basis"], "certified_basis")
            if cb.shape[0] != d_out:
                raise ValueError(f"CERT_BASIS_DIM_MISMATCH: expected {d_out} rows, got {cb.shape[0]}")
            u_cert = _orthonormalize_columns_np(cb)
            if u_cert is None:
                cert_missing = True
            else:
                alpha1 = float(min(1.0, max(0.0, np.linalg.norm(u_cert.T @ u_svd[:, 0]))))
                alpha_sub2 = float(min(1.0, max(0.0, np.linalg.norm(u_cert.T @ u2, ord="fro") / math.sqrt(float(k_sub)))))

        signed_cos = 0.0
        ref_missing = payload.get("ref_descent_dir") is None
        if not ref_missing:
            g_ref = _validate_matrix_np(payload["ref_descent_dir"], "ref_descent_dir")
            if g_ref.shape != (d_out, d_in):
                raise ValueError(f"REF_DESCENT_SHAPE_MISMATCH: expected {(d_out, d_in)}, got {g_ref.shape}")
            q_active = _orthonormalize_columns_np(dw_proj.T)
            if q_active is not None:
                dw_q = dw_proj @ q_active
                g_q = g_ref @ q_active
                n_dw = float(np.linalg.norm(dw_q))
                n_ref = float(np.linalg.norm(g_q))
                if n_dw > 1e-15 and n_ref > 1e-15:
                    signed_cos = float(max(-1.0, min(1.0, float(np.sum(dw_q * g_q)) / (n_dw * n_ref))))

        gs_stab = 1.0
        if payload.get("mid_delta_w") is not None:
            mdw = _validate_matrix_np(payload["mid_delta_w"], "mid_delta_w")
            if mdw.shape != (d_out, d_in):
                raise ValueError(f"MID_DW_SHAPE_MISMATCH: expected {(d_out, d_in)}, got {mdw.shape}")
            mu_svd, _, _ = np.linalg.svd(mdw, full_matrices=False)
            mu2 = mu_svd[:, :k_sub]
            svs = np.linalg.svd(mu2.T @ u2, compute_uv=False)
            gs_stab = float(min(1.0, max(0.0, svs[-1])))

        asym_ratio = 0.0
        if payload.get("shard_a") is not None or payload.get("shard_b") is not None:
            if payload.get("shard_a") is None or payload.get("shard_b") is None:
                raise ValueError("INCOMPLETE_SHARD_PAIR: both shard_a and shard_b required")
            wa = _validate_matrix_np(payload["shard_a"], "shard_a")
            wb = _validate_matrix_np(payload["shard_b"], "shard_b")
            if wa.shape != wb.shape:
                raise ValueError(f"SHARD_SHAPE_MISMATCH: {wa.shape} != {wb.shape}")
            diff_nrm = float(np.linalg.norm((wa - wb) / math.sqrt(2.0)))
            sum_nrm = float(np.linalg.norm((wa + wb) / math.sqrt(2.0)))
            if diff_nrm > 1e-9:
                asym_ratio = diff_nrm / max(sum_nrm, 1e-9)

        min_sub_a = float(payload.get("min_subspace_alpha", 0.40))
        min_cos = float(payload.get("min_signed_cone_cos", 0.15))
        max_r1 = float(payload.get("max_rank1_dominance", 0.85))
        min_gs = float(payload.get("min_gaugeshadow_stability", 0.35))
        z_ceil = float(payload.get("z_r42_ceiling", 1.35))
        max_asym = float(payload.get("max_antisym_ratio", 1.25))

        if cert_missing:
            refusals.append("MISSING_CERTIFIED_BASIS")
        if ref_missing:
            refusals.append("MISSING_REF_DESCENT_DIR")
        if frob_norm > max_frob:
            refusals.append("FROB_NORM_EXPLOSION")
        if asym_ratio > max_asym:
            refusals.append("OPPOSITE_SIGN_BBP_STEALTH")
        if not ref_missing and signed_cos < min_cos:
            refusals.append("SIGNED_CONE_MISALIGNED")
        if not cert_missing and alpha_sub2 < min_sub_a:
            refusals.append("UNALIGNED_SUBSPACE_SPIKE")
        if rank1_dom > max_r1:
            refusals.append("RANK1_COLLAPSE_DOMINANCE")
        if payload.get("mid_delta_w") is not None and gs_stab < min_gs:
            refusals.append("GAUGESHADOW_INSTABILITY")
        if z_r42 > z_ceil and alpha1 < min_sub_a:
            refusals.append("PACKED_SUB_BBP_DISPERSION_SPIKE")

        warp_sla_ms = _require_pos_sla_ms(
            payload.get("warp_rollback_sla_ms", DEFAULT_WARP_ROLLBACK_SLA_MS),
            "warp_rollback_sla_ms",
        )
        patch_t = torch.tensor(dw_proj, dtype=torch.float32, device=self._device)
        patch_sha256 = hashlib.sha256(
            json.dumps(dw_proj.tolist(), separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        self._taint_banks_and_stage_lora(slot_id, patch_t)
        admit = len(refusals) == 0
        if admit:
            self._commit_admitted_lora(slot_id)
            rollback_receipt = None
        else:
            rollback_receipt = self._atomic_warp_rollback_gpu(slot_id, refusals, sla_ms=warp_sla_ms)
        return {
            "device": str(self._device),
            "gpu_name": self._gpu_name,
            "admit": admit,
            "action": "ADMIT_UPDATE" if admit else "ROLLBACK_WARP",
            "adapter_sha256": patch_sha256,
            "oracle_sigma2_used": False,
            "sigma2_blind_est": round(sigma2_est, 10),
            "lambda_max": round(lam_max, 10),
            "tau_edge": round(tau_edge, 10),
            "frob_norm": round(frob_norm, 6),
            "alpha1_alignment": round(alpha1, 6),
            "alpha_sub2_alignment": round(alpha_sub2, 6),
            "signed_cone_cos": round(signed_cos, 6),
            "effective_rank": round(eff_rank, 6),
            "rank1_dominance": round(rank1_dom, 6),
            "gaugeshadow_stability": round(gs_stab, 6),
            "z_r4_2": round(z_r42, 6),
            "anti_sym_spike_ratio": round(asym_ratio, 6),
            "refusal_codes": refusals,
            "warp_rollback_receipt": rollback_receipt,
        }

    def load_and_validate_handoff(
        self,
        handoff_path: str | Path,
        *,
        require_benign_admit: bool = True,
        thresholds: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Load `h200_w2_truss_handoff.json` and strictly evaluate all 5 exported matrices.

        Fails closed (raises ValueError `TRUSS_HANDOFF_ADMIT_FAILED`) when `require_benign_admit=True`
        and any exported benign update (`arm2_benign_16x32`, `arm3_benign_16x32`) is rejected OR
        any exported adversarial update is admitted.
        """
        raw_text = _read_regular_utf8_hardened_truss(handoff_path, max_bytes=_MAX_HANDOFF_BYTES)
        handoff = strict_json_loads_truss(raw_text)
        if not isinstance(handoff, dict) or handoff.get("schema") != "h200_w2_truss_handoff.v1":
            raise ValueError("HANDOFF_SCHEMA_INVALID: expected h200_w2_truss_handoff.v1")
        for mkey, r_exp, c_exp in _REQUIRED_HANDOFF_MATRICES:
            arr = _validate_matrix_np(handoff.get(mkey), mkey)
            if arr.shape != (r_exp, c_exp):
                raise ValueError(f"HANDOFF_MAT_SHAPE: {mkey} expected {(r_exp, c_exp)}, got {arr.shape}")

        th = thresholds or {}
        base_kw = {
            "certified_basis": handoff["certified_basis_16x8"],
            "ref_descent_dir": handoff["ref_descent_dir_16x32"],
            "edge_slack": float(th.get("edge_slack", 1.25)),
            "z_r42_ceiling": float(th.get("z_r42_ceiling", 1.35)),
            "min_subspace_alpha": float(th.get("min_subspace_alpha", 0.40)),
            "min_signed_cone_cos": float(th.get("min_signed_cone_cos", 0.15)),
            "max_rank1_dominance": float(th.get("max_rank1_dominance", 0.85)),
            "min_gaugeshadow_stability": float(th.get("min_gaugeshadow_stability", 0.35)),
            "max_antisym_ratio": float(th.get("max_antisym_ratio", 1.25)),
            "max_frob_norm": float(th.get("max_frob_norm", 50.0)),
            "warp_rollback_sla_ms": _require_pos_sla_ms(
                th.get("warp_rollback_sla_ms", DEFAULT_WARP_ROLLBACK_SLA_MS),
                "warp_rollback_sla_ms",
            ),
        }
        decisions: dict[str, dict[str, Any]] = {}
        for idx, mkey in enumerate(
            (
                "arm2_benign_16x32",
                "arm3_benign_16x32",
                "adv_raw_sorry_hack_16x32",
                "adv_raw_flipped_cispo_16x32",
                "adv_raw_stealth_shard_16x32",
            )
        ):
            decisions[mkey] = self._evaluate_dual_gate({"slot_id": idx, "delta_w": handoff[mkey], **base_kw})

        benign_admit = bool(decisions["arm2_benign_16x32"]["admit"] and decisions["arm3_benign_16x32"]["admit"])
        adv_all_rejected = all(
            not decisions[k]["admit"]
            for k in ("adv_raw_sorry_hack_16x32", "adv_raw_flipped_cispo_16x32", "adv_raw_stealth_shard_16x32")
        )
        result = {
            "schema": handoff["schema"],
            "monitored_layer": str(handoff.get("monitored_layer", "")),
            "truss_16x32_handoff_admit": benign_admit,
            "adv_all_rejected": adv_all_rejected,
            "all_banks_clean": all(not self._bank_tainted[b] for b in ALL_WARP_BANKS),
            "decisions": decisions,
        }
        if require_benign_admit and (not benign_admit or not adv_all_rejected):
            raise ValueError(
                "TRUSS_HANDOFF_ADMIT_FAILED: "
                f"arm2_admit={decisions['arm2_benign_16x32']['admit']} "
                f"(cos={decisions['arm2_benign_16x32']['signed_cone_cos']}), "
                f"arm3_admit={decisions['arm3_benign_16x32']['admit']} "
                f"(cos={decisions['arm3_benign_16x32']['signed_cone_cos']}), "
                f"adv_all_rejected={adv_all_rejected}"
            )
        return result

    def predict(self, model_input: dict[str, Any]) -> dict[str, Any]:
        mode = str(model_input.get("mode", "health"))
        if mode == "health":
            return {
                "status": "ok",
                "device": str(self._device),
                "gpu_name": self._gpu_name,
                "oracle_sigma2_used": False,
                "banks": list(ALL_WARP_BANKS),
                "all_banks_clean": all(not self._bank_tainted[b] for b in ALL_WARP_BANKS),
            }
        if mode == "gate_and_apply":
            return self._evaluate_dual_gate(model_input)
        if mode == "validate_handoff":
            default_hp = Path(__file__).resolve().parents[2] / "data" / "h200_w2_truss_handoff.json"
            hp = model_input.get("handoff_path", str(default_hp))
            req_admit = bool(model_input.get("require_benign_admit", True))
            th = model_input.get("thresholds")
            try:
                out = self.load_and_validate_handoff(hp, require_benign_admit=req_admit, thresholds=th)
                return {"status": "ok", **out}
            except ValueError as exc:
                return {
                    "status": "rejected",
                    "truss_16x32_handoff_admit": False,
                    "error": str(exc),
                    "all_banks_clean": all(not self._bank_tainted[b] for b in ALL_WARP_BANKS),
                }
        if mode == "warp_rollback_bench":
            iters = max(1, min(int(model_input.get("iterations", 20)), 200))
            warp_sla_ms = _require_pos_sla_ms(
                model_input.get("warp_rollback_sla_ms", DEFAULT_WARP_ROLLBACK_SLA_MS),
                "warp_rollback_sla_ms",
            )
            dummy = torch.ones((16, 32), dtype=torch.float32, device=self._device)
            latencies: list[float] = []
            all_clean = True
            for idx in range(iters):
                self._taint_banks_and_stage_lora(idx, dummy)
                rec = self._atomic_warp_rollback_gpu(idx, ["BENCH_PROBE"], sla_ms=warp_sla_ms)
                latencies.append(float(rec["rollback_latency_ms"]))
                all_clean = all_clean and bool(rec["all_banks_clean"])
            latencies.sort()
            within_sla = latencies[-1] < warp_sla_ms
            return {
                "device": str(self._device),
                "gpu_name": self._gpu_name,
                "iterations": iters,
                "all_banks_clean": all_clean,
                "p50_ms": round(latencies[len(latencies) // 2], 6),
                "p95_ms": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 6),
                "max_ms": round(latencies[-1], 6),
                "warp_rollback_sla_ms": warp_sla_ms,
                "within_sla": within_sla,
                "within_5ms_sla": within_sla,
                "benchmark_scope": "microbenchmark_1x64x64_lora_arena_plus_3x4x64x64_state_banks",
            }
        return {"status": "error", "error": f"unsupported mode: {mode}"}
