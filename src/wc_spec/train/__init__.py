"""HALO v1.3.0 post-training guards (`BOS=2`, `#340` loop sampler, `#327/#322` WhiteCircle gate, spectral LoRA)."""

from __future__ import annotations

from wc_spec.train.halo_guards import (
    BOSCheckResult,
    BOSContract,
    BOSGuard,
    GEMMA4_BOS_CONTRACT,
    INKLING2_MINI_CONTRACT,
    PacedWhiteCircleGate,
    SUPPORTED_HALO_GPUS,
    SpectralLoRAPlan,
    WeightedLoopDepthSampler,
    WhiteCircleGateVerdict,
    build_spectral_lora_plan,
    validate_submission_yaml,
)

__all__ = [
    "BOSCheckResult",
    "BOSContract",
    "BOSGuard",
    "GEMMA4_BOS_CONTRACT",
    "INKLING2_MINI_CONTRACT",
    "PacedWhiteCircleGate",
    "SUPPORTED_HALO_GPUS",
    "SpectralLoRAPlan",
    "WeightedLoopDepthSampler",
    "WhiteCircleGateVerdict",
    "build_spectral_lora_plan",
    "validate_submission_yaml",
]
