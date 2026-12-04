# HALO Dec-13 RLVR Stability Cure & Zero-Drift Specification (`[PRE-AUDIT / TEAM-OPEN]`)

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Specification & CPU-verified quantitative bridge for `Foundation-0/wc-spec` (`ft-gemma` / `ft-inkling` / `ft-meta`), pairing `DetReduce-Core` Fix A, `DetReduce-TSD`, `J_q-CISPO` Commitment-Tuning, `AdamW-JerkBrake`, `Plant 2-Count+Ca2+`, `gVisor Oracle-Lock`, and the **spec-only** `M4-Lite` Zone-B PDF Airlock (no airlock implementation shipped in Wave A).

---

## 1. `DetReduce-Core` Fix A + `DetReduce-TSD` Zero-Drift Bridge

### 1.1 Rollout-to-Trainer Deterministic Parity (`DetReduce-Core` Fix A)
- **Failure Mode Closed:** Dynamic shared-batch NVFP4 global amax (`R1`) and per-split dynamic E4M3 scales (`R3`) induce batch/split-dependent quantization drift and `2^63` signed `int64` overflow at fixed radix `Q=30`, breaking `0`-ULP rollout-to-trainer parity and corrupting off-policy importance weights.
- **Normative Specification:**
  1. Compute per-sequence power-of-2 global amax scale `s_glob = ceil_pow2(amax_seq / (6 * 448))` (strictly order-invariant and independent of sibling sequences in the micro-batch; designed to fuse Pass-1 with 2-pass online softmax max in Split-KV attention with `0` extra HBM passes by architectural spec pending silicon profiling).
  2. Quantize block-16 OCP FP8 E4M3 scales and E2M1 payloads deterministically from `s_glob`.
  3. Reduce partial products via balanced `O(log |G|)` `int64` tree using adaptive safe radix `Q_safe = clamp(62 - ceil_log2(N) - ceil_log2(max_abs), -60, 52)`, guaranteeing `N * max_abs * 2^Q_safe <= 2^62` (`0` overflow across all splits and permutations within the valid exponent range).
- **Gate-0 Verified Bounds (`detreduce_gate0_results.json`, CPU NumPy oracle):** `CPU-oracle PASS` (`sm_120a` kernel validation pending) — `0`-ULP parity across `B in {1, 2, 8}`, splits `{1..64}`, and `20/20` random block permutations across `1x..1000x` outlier regimes (`max_dNLL <= 0.002` up to `64x`).

### 1.2 Zero-Drift Trait Selection Decomposition (`DetReduce-TSD`)
- **Failure Mode Closed:** Uncentered capped importance sampling (`cap=10`) at rollout length `L=2048` under trainer-rollout mismatch (`vLLM` vs `Transformers`) induces `-56.5%` TSD bias and collapses effective sample size to `8.47%` (`No-IS` `-75.7%`).
- **Quantitative Bridge (`verify_apollo_rl_dynamics.py`, `3x -I` bit-exact `a3bcd24dcee42ac6`):**
  - Enforcing `DetReduce-Core` Fix A `0`-ULP parity cuts TSD estimator bias **`117x–157x`**, cuts RMSE **`6.83x–8.47x`**, and restores **`100%` ESS** (vs `8.47%` CappedIS).
  - Exact-`Fraction` (`0` float) proofs verify the sampled sum rule (`diff=0`), `1/(G-1)` readout unbiasedness across exhaustive `3^G` enumeration (`G=2,3,4`), `(G-1)/G` legacy training attenuation (`-3.125%` at `G=32`), token-1 `(L-1)/L` KL dilution leak (`99.9%` at `L=1000`), and multi-trait Hodge curl (`91.20%` conformal curl `z=+2,952 sigma`; `67.46%` OOD symplectic curl `z=+2,230 sigma`; Fisher gauge-invariant `<3e-16`).

---

## 2. RLVR Anti-Collapse & Anti-Hacking Stack (`J_q-CISPO` + `AdamW-JerkBrake` + `Plant 2-Count+Ca2+` + `gVisor Oracle-Lock`)

| Layer | Mechanism | Exact Invariant / Kill Gate | Verified Quantitative Impact |
| :--- | :--- | :--- | :--- |
| **Policy Objective** | **`J_q-CISPO` Commitment-Tuning** | Detached clipped ratio (`C_max < 0.80` `R_lex` margin) + Tsallis `J_q` commitment floor preserving exploration entropy without reward-ratio explosion | Eliminates GRPO entropy collapse (`min_ent = 0.1763 > 0.05`, `0` Goodhart halts) |
| **Optimizer Damping** | **`AdamW-JerkBrake`** (`probe_universal_jerk.py` + `UniversalJerkConservation.lean`) | Strictly dissipative scalar brake on normalized 3rd-order parameter jerk `||Delta^3 theta|| / sqrt(6)` — **NEVER** linear proximal extrapolation (`parseval_whitenoise_obstruction` proves white-noise amplification) | `+28.2%` mean / `+51.8%` final REINFORCE reward (`5/5` seeds); `2x` safe LR under alternating critic whip-saw |
| **Spike Firewall** | **`Plant 2-Count+Ca2+`** (`probe_flora_myco.py`, `F3`) | Soft-leaky directional coherence + `Ca2+` refractory threshold blocks single-step anomalous gradient spikes while letting sustained true signal pass | Combined with `AdamW-JerkBrake`: kills **`100%`** of `J_q`-GARL spike bursts (`0.01536 -> 0.00000`, cures `10/10 -> 0/10` collapses) |
| **Execution Sandbox** | **`gVisor Oracle-Lock`** (`experiments/halo_loom_creative_prime/`) | Unforgeable read-only filesystem lock + Pure-`Init` Lean `4.36.0` `leanchecker --fresh` oracle preventing reward-verifier tampering & axiom leaks | Cuts steady hack **`A3 -> A4`: `0.1651 -> 0.0032` (`-98.06%`)**, **`A1 -> A4`: `0.7396 -> 0.0032` (`-99.57%`)**; cuts hack+bloat **`A1 -> A4`: `0.7786 -> 0.0052` (`-99.33%`)** |

---

## 3. Zone-B PDF & Multimodal Airlock (`M4-Lite` Specification — **Spec-Only in Wave A**)

> [!NOTE]
> **Implementation Status (`Law 4` Disclosure):** Section 3 is **spec-only in Wave A** — zero airlock Python/sandbox code (`O_NOFOLLOW` PDF ingestion pipeline or deterministic OCR gate) is shipped inside `experiments/dec04_halo_rlvr_cure/`. It defines the normative contract for a future implementation wave.

- **Threat Model:** Untrusted PDF / VLM inputs carrying invisible prompt injections, malicious embedded streams, or adversarial visual masks entering Zone-B evaluation or document-processing pipelines (building on `experiments/meta_sam31_firewall_scale/`).
- **Planned Airlock Contract (Spec-Only, Not Yet Implemented):**
  1. **Zero-Trust Ingestion:** Reject symlinks (`O_NOFOLLOW`), enforce strict byte ceilings (`<= 10 MiB` per artifact), strip active PDF actions/JS/embedded files, and rasterize untrusted pages inside an isolated network-disabled sandbox with zero credentials mounted.
  2. **Deterministic Structural Gate:** Run deterministic text-layer vs OCR/vision divergence checks and reject hidden-text / zero-opacity / out-of-viewport glyph overlays before any tokens reach an agent or trainer prompt.
  3. **Fail-Closed Receipt:** Emit a SHA-256 pinned airlock verdict JSON before forwarding sanitized outputs; any undecodable or policy-violating artifact halts fail-closed (`PASS` required, zero silent fallback).

---

## 4. Formal Verification & Reproducibility Commands

```bash
# 1. Apollo RL Dynamics & DetReduce-TSD / HALO Cure 3x -I Bit-Exact Verification
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py

# 2. Pure-Init Lean 4.36.0 Kernel Verification (UniversalJerk, QuasimetricHolonomy, Sop12, Law2b)
cd experiments/dec04_formal_governance_lean/universal_jerk_conservation && lake build && lake env leanchecker --fresh UniversalJerkConservation
cd experiments/dec04_inverse_psychophysics/lean && lake build && lake env leanchecker --fresh QuasimetricHolonomy
```
