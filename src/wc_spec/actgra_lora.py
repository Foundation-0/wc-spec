"""Gauge-Whitened ActGRA + 4-bit RoundingRemainder fused with P4 Tangent-Nullspace LoRA.

Clean-room Apache-2.0 fusion of PocketRL ActGRA (`arXiv:2611.37942v1`) activation-fitted
gradient projection + nibble-packed 4-bit stochastic RoundingRemainder with P4 ZCA `W_white`,
POST-NS Double-GS QR, and Weft RMSNorm radial clamp.
"""
from __future__ import annotations
import math
from typing import Any
import torch
import torch.nn as nn
from wc_spec.gauge_whitened_lora import compute_zca_whitener, double_gs_qr, newton_schulz_quintic_bf16, project_post_ns_double_gs, weft_rmsnorm_radial_clamp
_BF16_MIN_ULP = float(2.0 ** -126)

def bf16_ulp(w_bf16: torch.Tensor) -> torch.Tensor:
    wa = w_bf16.detach().abs()
    return (torch.nextafter(wa, torch.full_like(wa, float("inf"))).float() - wa.float()).clamp(min=_BF16_MIN_ULP)

def pack_signed_int4(q_int8: torch.Tensor) -> torch.Tensor:
    flat = q_int8.detach().reshape(-1).clamp(-8, 7).to(torch.int16) + 8
    if flat.numel() % 2 == 1:
        flat = torch.cat((flat, torch.zeros(1, dtype=torch.int16, device=flat.device)))
    p = flat.reshape(-1, 2)
    return (p[:, 0] | (p[:, 1] << 4)).to(torch.uint8)

def unpack_signed_int4(packed: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    p = packed.detach().to(torch.int16)
    return (torch.stack((p & 0x0F, (p >> 4) & 0x0F), dim=-1).reshape(-1)[: math.prod(shape)] - 8).to(torch.int8).reshape(shape)

def quantize_act_4bit(x: torch.Tensor, *, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    xf = x.detach().float(); shape = tuple(int(s) for s in xf.shape); rows = xf.reshape(-1, shape[-1])
    scale = (rows.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-12)
    q_real = (rows / scale).clamp(-7.0, 7.0); q_lo = torch.floor(q_real)
    u = torch.rand(q_real.shape, dtype=torch.float32, device=q_real.device, generator=generator)
    return pack_signed_int4((q_lo + (u < (q_real - q_lo)).to(torch.float32)).clamp(-7.0, 7.0).to(torch.int8)), scale.squeeze(-1), shape

def dequantize_act_4bit(packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    return (unpack_signed_int4(packed, shape).float().reshape(-1, shape[-1]) * scale.unsqueeze(-1)).reshape(shape)

class RoundingRemainder4Bit:
    """BF16 (`2 B`) + nibble-packed 4-bit stochastic carry remainder (`0.5 B`) = `2.5 B/weight`."""
    def __init__(self, init_fp32: torch.Tensor, *, generator: torch.Generator | None = None) -> None:
        self.shape = tuple(int(s) for s in init_fp32.shape)
        self.w_bf16 = torch.zeros(self.shape, dtype=torch.bfloat16, device=init_fp32.device)
        self.rem_packed = pack_signed_int4(torch.zeros(self.shape, dtype=torch.int8, device=init_fp32.device))
        self.update_stochastic(init_fp32.detach().float(), generator=generator)

    @property
    def nbytes(self) -> int:
        return int(self.w_bf16.numel() * self.w_bf16.element_size() + self.rem_packed.numel())

    def reconstruct(self) -> torch.Tensor:
        return self.w_bf16.float() + unpack_signed_int4(self.rem_packed, self.shape).float() * (bf16_ulp(self.w_bf16) / 16.0)

    @torch.no_grad()
    def update_stochastic(self, target_fp32: torch.Tensor, *, generator: torch.Generator | None = None) -> None:
        t = target_fp32.detach().float(); w_new = t.to(torch.bfloat16); step = bf16_ulp(w_new) / 16.0
        q_real = ((t - w_new.float()) / step).clamp(-8.0, 8.0); q_lo = torch.floor(q_real)
        u = torch.rand(q_real.shape, dtype=torch.float32, device=t.device, generator=generator)
        q_int = (q_lo + (u < (q_real - q_lo)).to(torch.float32)).to(torch.int8); carry = q_int >= 8
        if bool(carry.any().item()):
            w_up = torch.nextafter(w_new, torch.full_like(w_new, float("inf")))
            q_up = torch.round((8.0 * step - (w_up.float() - w_new.float())) / (bf16_ulp(w_up) / 16.0)).clamp(-8.0, 7.0).to(torch.int8)
            w_new, q_int = torch.where(carry, w_up, w_new), torch.where(carry, q_up, q_int)
        self.w_bf16, self.rem_packed = w_new, pack_signed_int4(q_int.clamp(-8, 7))

def fit_gauge_whitened_actgra_basis(x_keep: torch.Tensor, x_task: torch.Tensor, rank: int, *, eps: float = 1e-4, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Halko QR activation basis `Q [d_in, r]` in `ker(Q_keep^T)` via `W_white` + Double-GS QR."""
    d_in = int(x_keep.shape[1])
    if type(rank) is not int or not (1 <= rank <= d_in):
        raise ValueError(f"rank must be int in [1, {d_in}], got {rank!r}")
    q_keep, w_white = double_gs_qr(x_keep.T), compute_zca_whitener(x_keep, eps=eps)
    proj = torch.eye(d_in, dtype=torch.float32, device=x_keep.device) - (q_keep @ q_keep.T)
    x_null = x_task.detach().float() @ w_white @ proj
    n_rows, sr = int(x_null.shape[0]), min(d_in, rank + 8)
    omega = torch.randn((sr, n_rows), dtype=torch.float32, device=x_keep.device, generator=generator)
    rad = torch.randint(0, 2, (sr, d_in), device=x_keep.device, generator=generator).float() * 2.0 - 1.0
    sketch = (omega @ x_null) / math.sqrt(float(max(1, n_rows))) + (1e-3 * float(x_null.norm(dim=-1).mean().item()) / math.sqrt(float(d_in))) * rad
    _, _, vh = torch.linalg.svd(sketch @ proj, full_matrices=False)
    return double_gs_qr(project_post_ns_double_gs(vh[:rank, :].contiguous(), q_keep).T), q_keep, w_white

class _ActGRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lora_b: torch.Tensor, q_basis: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
        x_proj = x.float() @ q_basis.float(); packed, scale, shape = quantize_act_4bit(x_proj, generator=gen)
        ctx.save_for_backward(packed, scale, lora_b, q_basis); ctx.x_proj_shape = shape
        return (x_proj @ lora_b.float().T).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        packed, scale, lora_b, q_basis = ctx.saved_tensors
        x_hat = dequantize_act_4bit(packed, scale, ctx.x_proj_shape).reshape(-1, q_basis.shape[1])
        gy = grad_y.float().reshape(-1, lora_b.shape[0])
        grad_x = ((gy @ lora_b.float()) @ q_basis.float().T).reshape(*grad_y.shape[:-1], q_basis.shape[0])
        return grad_x.to(dtype=grad_y.dtype), (gy.T @ x_hat).to(dtype=lora_b.dtype), None, None

class GaugeWhitenedActGRA(nn.Module):
    """P4 Tangent-Nullspace ActGRA module with 4-bit RoundingRemainder & RowAdam transport."""
    def __init__(self, x_keep: torch.Tensor, x_task: torch.Tensor, rank: int, out_dim: int, h0_anchor: torch.Tensor, *, eta_max: float = 0.04, num_layers: int = 1, eps: float = 1e-4, generator: torch.Generator | None = None) -> None:
        super().__init__()
        q_basis, q_keep, w_white = fit_gauge_whitened_actgra_basis(x_keep, x_task, rank, eps=eps, generator=generator)
        self.register_buffer("q_basis", q_basis); self.register_buffer("q_keep", q_keep); self.register_buffer("w_white", w_white)
        self.register_buffer("h0_anchor", h0_anchor.detach().float().clone().reshape(-1))
        self.lora_b = nn.Parameter(torch.zeros((out_dim, q_basis.shape[1]), dtype=torch.float32, device=x_keep.device))
        self.b_rem = RoundingRemainder4Bit(self.lora_b.data, generator=generator)
        self.register_buffer("m_bf16", torch.zeros_like(self.lora_b, dtype=torch.bfloat16))
        self.register_buffer("v_row", torch.zeros((out_dim,), dtype=torch.float32, device=x_keep.device))
        self.eta_max, self.num_layers, self.step_count, self._gen = float(eta_max), int(num_layers), 0, generator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ActGRALinearFn.apply(x, self.lora_b, self.q_basis, self._gen)

    @torch.no_grad()
    def refit_basis(self, x_task: torch.Tensor, *, generator: torch.Generator | None = None) -> float:
        q_old, d_in, rank = self.q_basis.clone(), int(self.q_basis.shape[0]), int(self.q_basis.shape[1])
        proj = torch.eye(d_in, dtype=torch.float32, device=q_old.device) - (self.q_keep @ self.q_keep.T)
        x_null = x_task.detach().float() @ self.w_white @ proj
        omega = torch.randn((min(d_in, rank + 8), int(x_null.shape[0])), device=q_old.device, generator=generator)
        _, _, vh = torch.linalg.svd((omega @ x_null) @ proj, full_matrices=False)
        q_new = double_gs_qr(project_post_ns_double_gs(vh[:rank, :].contiguous(), self.q_keep).T)
        self.m_bf16.copy_((self.m_bf16.float() @ (q_old.T @ q_new)).to(torch.bfloat16)); self.q_basis.copy_(q_new)
        return float(torch.linalg.matrix_norm(self.q_basis.double().T @ self.q_keep.double()).item())

    @torch.no_grad()
    def post_step(self, x_probe: torch.Tensor, *, lr: float = 1e-2, beta1: float = 0.9, beta2: float = 0.999, use_muon_ns: bool = False, generator: torch.Generator | None = None) -> dict[str, float]:
        cand = self.b_rem.reconstruct()
        if self.lora_b.grad is not None:
            self.step_count += 1; g = newton_schulz_quintic_bf16(self.lora_b.grad) if use_muon_ns else self.lora_b.grad.detach().float()
            self.m_bf16.copy_((beta1 * self.m_bf16.float() + (1.0 - beta1) * g).to(torch.bfloat16))
            self.v_row.mul_(beta2).add_((1.0 - beta2) * g.pow(2).mean(dim=-1))
            cand = cand - lr * ((self.m_bf16.float() / (1.0 - beta1 ** self.step_count)) / ((self.v_row / (1.0 - beta2 ** self.step_count)).sqrt().unsqueeze(-1) + 1e-8))
        self.q_basis.copy_(double_gs_qr(project_post_ns_double_gs(self.q_basis.T, self.q_keep).T))
        self.b_rem.update_stochastic(cand, generator=generator)
        b_clamped, eta_post, s_eta = weft_rmsnorm_radial_clamp(self.b_rem.reconstruct(), self.q_basis.T, x_probe, self.h0_anchor, eta_max=self.eta_max, num_layers=self.num_layers)
        self.lora_b.copy_(b_clamped)
        eye_r = torch.eye(self.q_basis.shape[1], dtype=torch.float64, device=self.q_basis.device)
        qr_err = float(torch.linalg.matrix_norm(self.q_basis.double().T @ self.q_basis.double() - eye_r).item())
        leak = float(torch.linalg.matrix_norm(self.q_basis.double().T @ self.q_keep.double()).item()) / max(float(self.q_basis.double().norm().item()), 1e-12)
        u0 = self.h0_anchor.double() / float(torch.linalg.vector_norm(self.h0_anchor.double()).item())
        rad_cos = float(torch.linalg.vector_norm(u0 @ self.lora_b.double()).item()) / max(float(torch.linalg.matrix_norm(self.lora_b.double()).item()), 1e-12)
        return {"qr_orth_err": qr_err, "nullspace_leak": leak, "radial_cos": rad_cos, "eta_post": eta_post, "s_eta": s_eta}

    def memory_footprint_bytes(self, batch_tokens: int) -> dict[str, Any]:
        d_in, rank, d_out = int(self.q_basis.shape[0]), int(self.q_basis.shape[1]), int(self.lora_b.shape[0])
        da, aa = batch_tokens * d_in * 2, ((batch_tokens * rank + 1) // 2) + batch_tokens * 4
        ds, ags = d_out * d_in * 16, int(math.ceil(d_out * d_in * 2.5)) + d_in * rank * 2 + d_out * rank * 2 + d_out * 4 + self.b_rem.nbytes
        dt, at = da + ds, aa + ags
        return {"dense_act_bytes": da, "actgra_act_bytes": aa, "dense_state_bytes": ds, "actgra_state_bytes": ags, "dense_total_bytes": dt, "actgra_total_bytes": at, "activation_reduction_pct": round(100.0 * (1.0 - aa / max(1, da)), 2), "total_reduction_pct": round(100.0 * (1.0 - at / max(1, dt)), 2)}
