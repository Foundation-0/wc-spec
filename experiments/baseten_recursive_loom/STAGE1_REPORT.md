# STAGE 1 Verified Study Report — `EXP-BASETEN-RECURSIVE-LOOM` (R1 Honest Offline Closure)

- **Study Scientific Verdict:** `PARTIAL_PROMOTE_SCOPED` | **Receipt Integrity Pass:** `True` (`6/6` receipt gates `G1..G6`)
- **Verdict Payload SHA-256:** `7256dfbdb5eabd16266594f694ab825d0ca6908213c98271d1ec4b54df6d6836`
- **Estimated Rate x Wall Spend (NOT cloud invoices):** `$2.624129` (Baseten `$0.004029` + Modal `$2.6201`, `$0.00` commodity LLM, `ACTIVE_CONTAINERS=0`)

## 1. Promoted Empirical Findings vs Honest `PARTIAL` / `FALSIFIED` Boundaries

| Component | Verdict | Honest Empirical Basis & Scope |
|---|---|---|
| **Wave 2 Closed-Loop Pure-`Init` Lift (`:= by`)** | **`PROMOTE`** | `1/48 -> 17/48` raw (`p=0.00014496`), `19/48` purified (`p=0.00004005`); scoped to `12` shared parameterized templates (`0` name/sig/13-gram overlap across `eval_48`, `harvest_48`, and `15` `wcspec` seeds) |
| **Wave 1 Bare `:=` Framing** | **`PARTIAL_HOLD_FALLBACK`** | `0/48 -> 4/48` (`p=0.125000 > 0.05`, honestly held) |
| **Cross-Cloud Baseten `leanchecker --fresh` & `oracle_lock_fs`** | **`PROMOTE`** | `20/20` W2 + `4/4` W1 `leanchecker --fresh RC=0` (`0` bad axioms, `20/20` `decl_sha256` parity), `4/4` live `oracle_lock_fs` attacks blocked |
| **Spectral Gate on Unperturbed H200 `dw_adv_raw` (Initial `alpha1>=0.45`)** | **`FALSIFIED_INITIAL_GATE`** | Unperturbed 6-step H200 `dw_adv_raw` was **ADMITTED** (`admit=True`, `alpha1=0.620498`, `z_r4_2=8.095067`); `3/3` `ROLLBACK_WARP` (`OPPOSITE_SIGN_BBP_STEALTH, UNALIGNED_SUPERCRITICAL_SPIKE, PACKED_SUB_BBP_DISPERSION_SPIKE`) was an injected **synthetic R5 stress-test** (`sin/cos` + `-dw_adv_raw`). Post-hoc diagnostic (`preregistered=False`, `alpha1>=0.85`): benign `0.999980` (`admit=True`) vs raw `0.620498` (`admit=False`); Wave 2 `eye(16,4)` SVD basis is self-referential (`NEXT_WAVE_SCOPE` for independent basis) |
| **`BetaEdit` Retention & Layer Scope** | **`PARTIAL`** | `in_sample_retention` on same `8` anchor prompts (`W2 Δ=-0.089804`, `W1 Δ=-0.239151`, `held_out_retention_split_evaluated=False`); `4/45 LoRA layers (4/225 target modules; inline float check, matrices not persisted)`; full `45/45L` gated-in-the-loop is `NEXT_WAVE_SCOPE` |
| **`warp` Rollback Latency** | **`PARTIAL`** | `gpu_tensor_swap_microbenchmark_1L_lora_zero_plus_3x4x64x64_dummy_arena_flush`: H200 W2 `0.057935 ms` (W1 `0.048644 ms`), Truss CPU dry-bench `p50=0.004357 ms` / `max=0.006582 ms`; full `45L` restore & live KV eviction are `NEXT_WAVE_SCOPE` |
| **Template Generalization & Purifier Rules (`T5a..T5e`)** | **`PARTIAL`** | `eval_48` vs `harvest_48` & `15` `wcspec` seeds: `0/0/0` overlap, but `shared_12_parameterized_families_disjoint_constants`; `T5a..T5e` are benchmark-coupled templates (`2/2` W2 `T2` rescues via `T5a`, `0` live harvest rescues); CISPO penalty uses `0.5 * (log_pi_theta - log_pi_ref)^2 (squared log-ratio surrogate, not exact token KL)`; novel unseen Lean families are `NEXT_WAVE_SCOPE` |

## 2. Cryptographic Cross-Cloud Parity & Spend Accounting

- **Wave 1 Bundle SHA-256 (`4` proofs):** `d44e0ed7ec490340dee07e0aa5eb8c5d6c775f7f75f3ccdfb7007dc760578ab3`
- **Wave 2 H200 Bundle SHA-256 (`20` proofs):** `568bb9ee24760236cca81c940602a9883fbc546ac9722df261dbedc00333bd51`
- **Wave 2 Baseten Bundle SHA-256 (`20` proofs):** `07a9d1ae7603017312dfa004ecb988a962791109cab5991af988c7f3ea50b1c6` (identical 20 proofs/signatures; only the 2 rescued theorems use `after_pur_` in H200 bundle vs `after_choice_` in Baseten bundle)
- **Rate x Wall Estimates:** Modal W1 `$1.2825` + W2 `$1.3376` + Baseten `$0.004029` = `$2.624129` (`wall_s * published_rate estimates, NOT cloud invoice exports`).
