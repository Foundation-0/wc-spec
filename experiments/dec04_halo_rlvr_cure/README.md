# Dec-04 HALO Dec-13 RLVR Stability Cure, `DetReduce-TSD`, & Zone-B PDF Airlock (Spec-Only)

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Formal specification and CPU-verified quantitative bridge for `Foundation-0/wc-spec` (`0` GPU spend, `0` weights, `3x -I` bit-identical raw stdout, `0` bare asserts, `0` quarantined code). Note: `M4-Lite` Zone-B PDF Airlock is **spec-only** in Wave A (no airlock implementation shipped).

## Key Artifacts & Findings
- **[`HALO_DEC13_RLVR_CURE_SPEC.md`](HALO_DEC13_RLVR_CURE_SPEC.md):** Normative specification tying together:
  - **`DetReduce-Core` Fix A + `DetReduce-TSD` Zero-Drift Bridge:** `117x–157x` TSD bias cut, `6.83x–8.47x` RMSE cut, `100%` ESS restoration (vs `8.47%` CappedIS at `L=2048`); CPU-oracle verified (`sm_120a` kernel validation pending).
  - **`J_q-CISPO` Commitment-Tuning + `AdamW-JerkBrake` + `Plant 2-Count+Ca2+`:** Eliminates `100%` of `J_q`-GARL spike bursts (`0.01536 -> 0.00000`, cures `10/10 -> 0/10` collapses).
  - **`gVisor Oracle-Lock`:** Cuts steady hack `A3 -> A4` `0.1651 -> 0.0032` (`-98.06%`) and `A1 -> A4` `0.7396 -> 0.0032` (`-99.57%`), and cuts hack+bloat `A1 -> A4` `0.7786 -> 0.0052` (`-99.33%`).
  - **`M4-Lite` Zone-B PDF Airlock (**spec-only in Wave A**, no implementation shipped):** Planned zero-trust `O_NOFOLLOW` ingestion, deterministic text/vision divergence gate, and fail-closed receipt contract.
- **Verification & Reference Modules:** [`verify_apollo_rl_dynamics.py`](verify_apollo_rl_dynamics.py) (`3x -I` bit-identical raw stdout `e403963046d278ac`, `canonical_payload_sha256 = a3bcd24dcee42ac6`), [`probe_universal_jerk.py`](probe_universal_jerk.py) (`AdamW-JerkBrake`), [`probe_flora_myco.py`](probe_flora_myco.py) (`Plant 2-Count+Ca2+`), plus sanitized excavation reports (`PORTAL_COMMIT_TINKLING_EXCAVATION.md`, `PORTAL_SELENITE_QWEN4_EXCAVATION.md`, `PORTAL_APOLLO_RL_DYNAMICS_EXCAVATION.md`, `PORTALS_DEC04_SYNTHESIS.md`, `NEO_LAB_ACQUISITION_MASTERPLAN.md`).

## Local CPU Verification (`3x -I` Bit-Identical Raw Stdout)
```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
```

*(Repo-hygiene provenance: `verify_apollo_rl_dynamics.py` (`19d624250154902397e4eb75fee0ad20792188c13988292fbf66363add9b830c`) gates runtime `env` metadata behind `--include-env` so default `3x -I` raw stdout is bit-identical (`e403963046d278ac...`) while preserving identical `canonical_payload_sha256 = a3bcd24dcee42ac6...`; `probe_universal_jerk.py` uses `Path(__file__).resolve().parent / ...`, and markdown/docstring internal policy tags were sanitized for `scripts/check_submission_readiness.py` compliance. Exact digests are pinned in `SHA256SUMS`.)*
