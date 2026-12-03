# Convergence Wave (`P393–P400`): Pure-`Init` Axiom Tomography, `CISPO`, & `G10_BBP` Early Stopping

> **Status:** **`[PUSH-FIRST TEAM COLLAB | BLINDED R2 AUDITS CONCURRENT]`** — CPU-only / exact-$\mathbb{Q}$ / Pure-`Init` Lean `4.36.0` formalization (`253` theorems across 3 studies: `84 + 87 + 82`, `0` `Classical.choice`, `0` `sorryAx`, `0` external Lake packages). `p400` already passed Blinded R2 (`0 P0 | 0 P1 | 4 P2`); `p393_p395` (`432637d`) and `p396` (`ef16aab`) have all R1 findings closed and are queued for blinded R2 co-audit.
> **Live Upstream Pipeline Note:** Stage-4 Nebius verified `QRat` / nonlinear `T2 + T3 + K=2` training corpus generation is running live concurrently for `wc-spec` Round 05; these drop-in modules are pushed now so teammates can inspect, test, and integrate immediately.

---

## Studies Included

| Subdirectory | Upstream Source (`HEAD`) | Pure-`Init` Lean `4.36.0` | Key Result for `wc-spec` Round 05 | Audit Status |
|---|---|---|---|---|
| [`p393_p395_grind_omega_tomography/`](p393_p395_grind_omega_tomography/) | `p393_p395_cgls_grind` (`432637d`) | **`84/84`** (`9 []`, `75 [propext]`) | `30×4 = 120` live tomography: **`grind` = 100% (`25/25`) `Classical.choice` leak** (`Classical.byContradiction` + `CommRing.Stepwise.imp_1eq`); bare **`omega` leaks `6/12` (`∧`-goals via `Classical.propDecidable`) -> `constructor <;> omega` clears `6/6` to choice-free `[propext, Quot.sound]`**; `20/20` R5, `189/189` (`100%`) mutate | R1 remediated (`432637d`), R2 concurrent |
| [`p396_cispo_anti_collapse/`](p396_cispo_anti_collapse/) | `p396_cispo_muon_exact` (`ef16aab`) | **`87/87`** (`4 []`, `14 [propext]`, `69 [propext, Quot.sound]`) | Drop-in **[`cispo_objective.py`](p396_cispo_anti_collapse/cispo_objective.py)** preventing Round 03 `G6` `HALT_GOODHART`: `50`-step Lean RL **`CISPO` (`ent = 1.5026`, `95.14%` pivot acc, `0` halts, `50/50` rescued)** vs **`GRPO` (`ent = 0.0180`, step-`7` halt, `0.16%`)**; enforces `C_max < 0.80` `R_lex` margin; `20/20` R5, `49/49` + `37/37` (`100%`) mutate | R1 remediated (`ef16aab`), R2 concurrent |
| [`p400_bbp_early_stopping/`](p400_bbp_early_stopping/) | `p400_beckmann_bbp_exact` (`9e961d4`) | **`82/82`** (`11 []`, `5 [propext]`, `66 [propext, Quot.sound]`) | Drop-in zero-dep **[`bbp_early_stop.py`](p400_bbp_early_stopping/bbp_early_stop.py) (`G10_BBP`)**: synthetic `149`-step LoRA benchmark stops Gaussian & Student-`t_6` at `t_stop = 40` (`t_peak = 35`, **`45.6x / 46.4x` lower val MSE** vs step `149`), **`0/5` false stops** across matched nulls (live H200 SFT spectrum calibration required before autonomous halting); `24/24` R5, `90/90` + `59/59` (`100%`) mutate | **Blinded R2 PASS** (`0 P0 \| 0 P1 \| 4 P2`) |

*(Repo-hygiene note: `p396` and `p400` `PREREGISTRATION.md` had their single internal policy tag scrubbed for `scripts/check_submission_readiness.py` compliance, with both the sanitized SHA-256 and canonical upstream pre-sanitization SHA-256 documented in each study's `REPORT.md`.)*

---

## Drop-In `wc-spec` Round 05 Snippets

### 1. Strict `0`-`Classical.choice` Tactic Rules (from `p393_p395_grind_omega_tomography`)
- **NEVER emit `grind`** in strict `0`-`Classical.choice` Pure-`Init` templates (`25/25 = 100%` of solved goals emit `Classical.choice`, including `True` and `1 + 1 = 2`, and `grind` fails `4` nonlinear inequalities).
- **NEVER emit bare `omega` on conjunctive goals `P ∧ Q`** (`6/12` silent `Classical.choice` leak via `Classical.propDecidable`); always rewrite to:
  ```lean
  constructor <;> omega
  ```
  (clears `6/6` conjunction leaks to choice-free `[propext, Quot.sound]`; closed decidable ground goals use `decide` for zero axioms `[]`).

### 2. Drop-In `CISPO` Detached-Ratio Objective (`cispo_objective.py`)
```python
import sys; sys.path.insert(0, ".")  # if running from repo root under `python3 -I`
from experiments.convergence_wave_p393_p400.p396_cispo_anti_collapse.cispo_objective import (
    CISPOConfig,
    apply_turn_quantile_penalties,
    cispo_torch_loss,
)

cfg = CISPOConfig(eps_low=0.20, eps_high=0.20, c_max=0.50, strict_r_lex_margin=True)
loss, metrics = cispo_torch_loss(
    logp_new, logp_old, advantages, completion_mask,
    eps_low=cfg.eps_low, eps_high=cfg.eps_high, kl_beta=cfg.kl_beta, ref_logp=ref_logp,
)
pen = apply_turn_quantile_penalties(rewards, turn_counts, token_counts, cfg)
```

### 3. Drop-In `G10_BBP` Spectral Overfitting Gate (`bbp_early_stop.py`)
```python
import sys; sys.path.insert(0, ".")  # if running from repo root under `python3 -I`
import torch
from experiments.convergence_wave_p393_p400.p400_bbp_early_stopping.bbp_early_stop import (
    BBPGateConfig,
    BBPEarlyStoppingGate,
)

gate = BBPEarlyStoppingGate(BBPGateConfig())  # z_tw=3.5, arm_min_signal_fraction=0.08, stop_rel_drop=0.08
svs = torch.linalg.svdvals(delta_w.float()).tolist()
m, n = min(delta_w.shape), max(delta_w.shape)
tel = gate.update_from_singular_values(step=global_step, singular_values=svs, m=m, n=n, require_sorted=True)
if tel.should_stop:
    ...  # log / trigger checkpoint selection at tel.peak_step after R05 calibration
```

---

## Local CPU Verification Commands

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p393_p395_grind_omega_tomography/verify_p393_p395.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p393_p395_grind_omega_tomography/test_p393_p395.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p396_cispo_anti_collapse/verify_p396.py --check-results
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p396_cispo_anti_collapse/test_p396.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p400_bbp_early_stopping/verify_p400.py --check-report experiments/convergence_wave_p393_p400/p400_bbp_early_stopping/REPORT.md
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p400_bbp_early_stopping/test_p400.py
```
