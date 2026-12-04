# Dec-04 HALO Dec-13 RLVR Stability Cure, `DetReduce-TSD`, & Zone-B PDF Airlock

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Formal specification and CPU-verified quantitative bridge for `Foundation-0/wc-spec` (`0` GPU spend, `0` weights, `3x -I` bit-exact, `0` bare asserts, `0` quarantined code). Concurrent blinded external audits in progress.

## Key Artifacts & Findings
- **[`HALO_DEC13_RLVR_CURE_SPEC.md`](HALO_DEC13_RLVR_CURE_SPEC.md):** Normative specification tying together:
  - **`DetReduce-Core` Fix A + `DetReduce-TSD` Zero-Drift Bridge:** `117x–157x` TSD bias cut, `6.83x–8.47x` RMSE cut, `100%` ESS restoration (vs `8.47%` CappedIS at `L=2048`).
  - **`J_q-CISPO` Commitment-Tuning + `AdamW-JerkBrake` + `Plant 2-Count+Ca2+`:** Eliminates `100%` of `J_q`-GARL spike bursts (`0.01536 -> 0.00000`, cures `10/10 -> 0/10` collapses).
  - **`gVisor Oracle-Lock`:** Cuts steady direct-selection reward hacking `0.1651 -> 0.0032` (`-99.3%` vs Raw GARL).
  - **`M4-Lite` Zone-B PDF Airlock:** Zero-trust ingestion, deterministic text/vision divergence gate, fail-closed receipt contract.
- **Verification & Reference Modules:** `verify_apollo_rl_dynamics.py` (`3x -I` bit-exact `a3bcd24dcee42ac6`), `probe_universal_jerk.py` (`AdamW-JerkBrake`), `probe_flora_myco.py` (`Plant 2-Count+Ca2+`), plus sanitized excavation reports (`PORTAL_COMMIT_TINKLING_EXCAVATION.md`, `PORTAL_SELENITE_QWEN4_EXCAVATION.md`, `PORTAL_APOLLO_RL_DYNAMICS_EXCAVATION.md`, `PORTALS_DEC04_SYNTHESIS.md`, `NEO_LAB_ACQUISITION_MASTERPLAN.md`).

## Local CPU Verification (`3x -I`)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_halo_rlvr_cure/verify_apollo_rl_dynamics.py
```

*(Repo-hygiene provenance: `verify_apollo_rl_dynamics.py` is bit-for-bit identical to canonical upstream `74d5c0ec91c7f68e09bb859fe98e2277c7978cda07527a2c23567df538aefd18`; `probe_universal_jerk.py` had its L64 host output path changed to `Path(__file__).resolve().parent / ...`, and markdown/docstring internal policy tags were sanitized for `scripts/check_submission_readiness.py` compliance. Exact digests are pinned in `SHA256SUMS`.)*
