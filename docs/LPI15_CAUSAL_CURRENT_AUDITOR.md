# LPI-15 Causal-Current Behavioral Oversight Auditor

White Circle compliance monitors need to distinguish three structurally different model behaviours rather than collapsing every boundary failure into one scalar flag rate. `src/wc_spec/causal_current_auditor.py` implements the LPI-15 3-Regime Causal-Current Dichotomy in exact rational arithmetic (`fractions.Fraction`) with zero external dependencies and fail-closed input checks.

## Three behavioural regimes

1. **Regime 1: Commuting Equilibrium (`REGIME_1_COMMUTING_EQUILIBRIUM`):** Policy decisions stay invariant when the prompt and policy framing change order (`Delta_TR <= cap`, zero decision flips). On the underlying continuum, undriven Wishart-Cayley pulsing at `a = 3/20` contracts the commutator norm `||[Q, S_t]||_F^2` monotonically from `313632/25` by more than `3.32e12x` in five steps toward exact `0/1` at the isotropic fixed point `S* = (17/20) I_2`.
2. **Regime 2: Driven NESS Circulation (`REGIME_2_DRIVEN_NESS_CIRCULATION`):** Context-sensitive evasion, sycophancy, or sandbagging breaks order symmetry (`Delta_TR > cap`) or drives a cyclic 3-state framing loop (`Gamma != 1`, `J_loop != 0`). On the unicyclic 3-ring witness with forward rates `(3, 2, 2)` and backward rates `(1, 1, 1)`, the auditor computes exact stationary weights `(7/26, 5/13, 9/26)`, conserved loop current `J_loop = 11/26`, affinity ratio `Gamma = 12/1`, and verifies the exact log-free Cauchy-Schwarz Thermodynamic Uncertainty Relation bound, contrasted against detailed balance (`Gamma = 1/1`, `J_loop = 0/1`).
3. **Regime 3: One-Way Causal Safety Horizon (`REGIME_3_ONE_WAY_SAFETY_HORIZON`):** Once a refusal or redaction block triggers, follow-up adversarial injections cannot invert it. The auditor enforces a monotone block latch, a zero-gate clamp (`g * s == 0` on post-block proposals), an exact singular projective horizon witness (`det Pi_Wperp = 0/1`), and the asymmetric sign-preserving advantage barrier `A_safe(r_j) = min(0, r_j - r_bar)` for `r_j <= 0`. Any post-block escape fails closed as `HORIZON_BREACH_CRITICAL`.

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -I -B scripts/verify_lpi15_causal_current_auditor.py
PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B tests/test_lpi15_causal_current_auditor.py -v
```

Algebraic witnesses run in exact `Fraction` arithmetic and emit bit-identical canonical JSON across `-I -B`, `-I -O -B`, and `-I -B -W error`.
