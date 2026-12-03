"""P4: Gauge-Whitened Tangent-Nullspace LoRA Inside `halo launch`."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

MUON_NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def henrici_target_modules(model_family: str, num_layers: int) -> dict[int, tuple[str, ...]]:
    """Return `L15` Henrici-conditioned LoRA targets (excluding KV-sharing `k/v` on `L15+`)."""
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError(f"num_layers must be int >= 1, got {num_layers!r}")
    fam = model_family.lower()
    if "gemma" in fam:
        pre = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        post = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        return {li: (pre if li < 15 else post) for li in range(num_layers)}
    if "inkling" in fam:
        return {li: (() if li < 6 else ("o_proj", "gate_up_proj", "down_proj")) for li in range(num_layers)}
    raise ValueError(f"unsupported model_family for Henrici conditioning: {model_family!r}")


def double_gs_qr(basis: torch.Tensor, *, eps: float = 1e-10) -> torch.Tensor:
    """Two-pass Modified Gram-Schmidt QR on columns of `basis [d, k]` (`||Q^T Q - I||_F < 1e-6`)."""
    if basis.ndim != 2 or basis.shape[0] == 0:
        raise ValueError(f"basis must be 2D non-empty [d, k], got {tuple(basis.shape)}")
    mat = basis.detach().to(dtype=torch.float64)
    cols: list[torch.Tensor] = []
    for j in range(mat.shape[1]):
        v = mat[:, j].clone()
        for _ in range(2):
            for q in cols:
                v = v - torch.dot(q, v) * q
        nrm = float(torch.linalg.vector_norm(v).item())
        if nrm > eps:
            cols.append(v / nrm)
    if not cols:
        return torch.zeros((mat.shape[0], 0), dtype=torch.float32, device=basis.device)
    return torch.stack(cols, dim=1).to(dtype=torch.float32, device=basis.device)


def compute_zca_whitener(x_keep: torch.Tensor, *, eps: float = 1e-4) -> torch.Tensor:
    """Compute symmetric ZCA whitening operator `W_white = (Cov(x_keep) + eps * I)^(-1/2)`."""
    if x_keep.ndim != 2 or x_keep.shape[0] < 1 or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("x_keep must be 2D non-empty and eps must be finite > 0")
    x64 = x_keep.detach().to(dtype=torch.float64)
    centered = x64 - x64.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(x64.shape[0])
    evals, evecs = torch.linalg.eigh(cov + eps * torch.eye(x64.shape[1], dtype=torch.float64, device=x64.device))
    return ((evecs * torch.rsqrt(torch.clamp(evals, min=eps)).unsqueeze(0)) @ evecs.T).to(dtype=torch.float32, device=x_keep.device)


def newton_schulz_quintic_bf16(grad: torch.Tensor, *, steps: int = 5) -> torch.Tensor:
    """Reproduce Halo `muon.py` 5-step BF16 quintic Newton-Schulz orthogonalization."""
    if grad.ndim != 2:
        raise ValueError(f"grad must be 2D, got {tuple(grad.shape)}")
    a_c, b_c, c_c = MUON_NS_COEFFS
    x = grad.to(dtype=torch.bfloat16)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a_c * x + (b_c * gram + c_c * (gram @ gram)) @ x
    return (x.T if transposed else x).to(dtype=torch.float32)


def project_post_ns_double_gs(lora_a: torch.Tensor, q_keep: torch.Tensor) -> torch.Tensor:
    """Two-pass Double-GS nullspace projection in FP64/FP32 strictly AFTER Newton-Schulz."""
    if q_keep.shape[1] == 0:
        return lora_a.clone()
    a64, q64 = lora_a.detach().to(dtype=torch.float64), q_keep.detach().to(dtype=torch.float64)
    for _ in range(2):
        a64 = a64 - (a64 @ q64) @ q64.T
    return a64.to(dtype=lora_a.dtype, device=lora_a.device)


def weft_rmsnorm_radial_clamp(
    lora_b: torch.Tensor, lora_a: torch.Tensor, x_probe: torch.Tensor, h0_anchor: torch.Tensor,
    *, eta_max: float = 0.04, num_layers: int = 1, eps: float = 1e-6,
) -> tuple[torch.Tensor, float, float]:
    """Suppress radial component along `h0_anchor` and clamp `eta <= eta_max / num_layers`."""
    if num_layers < 1 or eta_max <= 0.0:
        raise ValueError("num_layers >= 1 and eta_max > 0 required")
    b64, a64 = lora_b.detach().to(dtype=torch.float64), lora_a.detach().to(dtype=torch.float64)
    x64, h64 = x_probe.detach().to(dtype=torch.float64), h0_anchor.detach().to(dtype=torch.float64).reshape(-1)
    h_norm = float(torch.linalg.vector_norm(h64).item())
    if h_norm <= 1e-12:
        raise ValueError("h0_anchor must be non-zero")
    u0 = h64 / h_norm
    b_tan = b64 - torch.outer(u0, u0 @ b64)
    delta_h = (x64 @ a64.T) @ b_tan.T
    r0_sq = h_norm * h_norm + float(h64.numel()) * eps
    eta_raw = float((delta_h.pow(2).sum(dim=-1).max().item()) / r0_sq) if delta_h.numel() else 0.0
    eta_cap = eta_max / float(num_layers)
    eta_post = eta_cap if (eta_raw > eta_cap and eta_raw > 0.0) else eta_raw
    if eta_raw > eta_cap and eta_raw > 0.0:
        b_tan = b_tan * math.sqrt(eta_cap / eta_raw)
    s1 = math.sqrt(1.0 + eta_post)
    return b_tan.to(dtype=lora_b.dtype, device=lora_b.device), eta_post, eta_post / (s1 * (1.0 + s1))


def init_gauge_whitened_lora(
    x_keep: torch.Tensor, x_task: torch.Tensor, rank: int, out_dim: int, *, eps: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initialize `(A0, B0=0, Q_keep, W_white)` in `ker(Q_keep^T)` with exact step-0 parity."""
    d_in = x_keep.shape[1]
    if rank < 1 or rank > d_in:
        raise ValueError(f"rank must lie in [1, {d_in}], got {rank}")
    q_keep = double_gs_qr(x_keep.T)
    w_white = compute_zca_whitener(x_keep, eps=eps)
    proj = torch.eye(d_in, dtype=torch.float32, device=x_keep.device) - (q_keep @ q_keep.T)
    _, _, vh = torch.linalg.svd(x_task.detach().to(dtype=torch.float32) @ w_white @ proj, full_matrices=False)
    a0 = project_post_ns_double_gs(vh[:rank, :].contiguous(), q_keep)
    return a0, torch.zeros((out_dim, rank), dtype=torch.float32, device=x_keep.device), q_keep, w_white


class GaugeWhitenedLoRAHook(nn.Module):
    """Drop-in PyTorch tangent-nullspace LoRA module/hook for `halo launch`."""

    def __init__(
        self, a0: torch.Tensor, b0: torch.Tensor, q_keep: torch.Tensor, h0_anchor: torch.Tensor,
        *, eta_max: float = 0.04, num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.lora_a, self.lora_b = nn.Parameter(a0.clone()), nn.Parameter(b0.clone())
        self.register_buffer("q_keep", q_keep.clone())
        self.register_buffer("h0_anchor", h0_anchor.detach().clone().reshape(-1))
        self.eta_max, self.num_layers = float(eta_max), int(num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.lora_a.T) @ self.lora_b.T

    @torch.no_grad()
    def post_step(self, x_probe: torch.Tensor, *, lr: float = 1e-2, use_muon_ns: bool = False) -> dict[str, float]:
        """Apply optional Muon BF16 NS step + POST-NS Double-GS QR + Weft RMSNorm radial clamp."""
        if use_muon_ns and self.lora_a.grad is not None:
            self.lora_a.sub_(lr * newton_schulz_quintic_bf16(self.lora_a.grad))
        self.lora_a.copy_(project_post_ns_double_gs(self.lora_a, self.q_keep))
        b_clamped, eta_post, s_eta = weft_rmsnorm_radial_clamp(
            self.lora_b, self.lora_a, x_probe, self.h0_anchor, eta_max=self.eta_max, num_layers=self.num_layers
        )
        self.lora_b.copy_(b_clamped)
        a_norm = float(torch.linalg.matrix_norm(self.lora_a).item())
        leak = float(torch.linalg.matrix_norm(self.lora_a @ self.q_keep).item()) / max(a_norm, 1e-12)
        return {"nullspace_leak": leak, "eta_post": eta_post, "s_eta": s_eta}
