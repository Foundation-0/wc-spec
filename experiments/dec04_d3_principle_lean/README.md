# Dec-04 Third-Derivative (`D³`) Principle — Pure-`Init` Lean `4.36.0` Package (`13/13` Literal `[]` Axioms)

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Standalone Pure-`Init` Lean `4.36.0` formalization of the Third-Derivative (`D³`) Principle (`13/13` public theorems, **literal `[]` axioms** — `0` `Classical.choice`, `0` `propext`, `0` `Quot.sound`, `0` `funext`, `0` `sorry`/`axiom`/`native_decide`/`grind`/`omega`/`simp`/`decide`, `0` external Lake packages, `0` `.lake` directories committed, `leanchecker --fresh RC=0`).

## Theorems Certified (`ThirdOrderPrinciple.lean`, `13/13` Literal `[]`)

| # | Public Declaration (`ThirdOrderPrinciple.*`) | Mathematical & Algorithmic Scope | `#print axioms` |
| :-: | :--- | :--- | :---: |
| 1 | `discrete_diff_variance_table` | Exact white-noise finite-difference variance gains `varAmp 0..4 = [1, 2, 6, 20, 70]` + binomial stencils `binomCoeffs 3 = [1, 3, 3, 1]` & `binomCoeffs 4 = [1, 4, 6, 4, 1]` | `[]` |
| 2 | `snap_vs_jerk_noise_wall` | Exact `2 * varAmp 4 = 7 * varAmp 3` (`3.5x` Snap-vs-Jerk variance wall) & strict chain `varAmp 0 < 1 < 2 < 3 < 4` | `[]` |
| 3 | `nyquist_power_gain_table` | Exact Nyquist power gains `nyquistGain 0..4 = [1, 4, 16, 64, 256]` & `nyquistGain 4 = 4 * nyquistGain 3` (`4x` wall) | `[]` |
| 4 | `d3_annihilates_quadratic` | `∀ a b c t : Z`, `Δ³(a·s² + b·s + c)(t) = 0` | `[]` |
| 5 | `d3_recovers_cubic_leading` | `∀ d a b c t : Z`, `Δ³(d·s³ + a·s² + b·s + c)(t) = 6·d` | `[]` |
| 6 | `d4_annihilates_cubic` | `∀ d a b c t : Z`, `Δ⁴(d·s³ + a·s² + b·s + c)(t) = 0` (`D⁴` cubic blindness) | `[]` |
| 7 | `d3_stencil_exact` | `∀ u t`, `d3 u t = u(t+3) - 3u(t+2) + 3u(t+1) - u(t)` | `[]` |
| 8 | `antipodal_sum_cubic_zero` | `∀ xs : List Z`, `∑_{v ∈ xs ∪ (-xs)} v³ = 0` (spherical `3`-design cubic cancellation) | `[]` |
| 9 | `asymmetric_int4_cubic_nonzero` | Asymmetric `INT4 [-8..7]` `∑ q³ = -512 ≠ 0` vs symmetric `[-7..7]` `∑ q³ = 0` | `[]` |
| 10 | `self_concordant_damping_bounds` | `0 < d + m`, `ηd ≤ η(d + m)` (strict `<` for `m > 0`), and `q(d + m) ≤ ηd → qd ≤ ηd` (`<` if `q, m > 0`) | `[]` |
| 11 | `schwarzian_mobius_num_zero` | Cleared-denominator Möbius Schwarzian `2 M' M''' - 3 (M'')² = 0` over `Z` | `[]` |
| 12 | `frenet_planar_zero_and_helix_nonzero` | Discrete Frenet torsion determinant `= 0` for all planar curves `(rx(t), ry(t), z0)` and `= 12` for helix `(s, s², s³)` | `[]` |
| 13 | `holonomy3_gradient_zero` | Minimal 3-cycle simplicial holonomy `(φ y - φ x) + (φ z - φ y) + (φ x - φ z) = 0` | `[]` |

*(Constructive Grothendieck integer ring `Z := Nat × Nat` is used throughout so not even Lean 4.36.0 `Init.Data.Int`'s internal `[propext]` enters any theorem's axiom footprint.)*

## Isolated Local Lean `4.36.0` Verification (Keep `.lake=0` in Repo)

Run inside an isolated temporary copy so build artifacts never enter the git tree:

```bash
cp -r experiments/dec04_d3_principle_lean /tmp/d3_lean_check
lake --dir /tmp/d3_lean_check build
lake --dir /tmp/d3_lean_check env leanchecker --fresh ThirdOrderPrinciple
lake --dir /tmp/d3_lean_check env lean -DwarningAsError=true /tmp/d3_lean_check/VerifyAxioms.lean
```

*(Pinned digests are recorded in `SHA256SUMS`; companion CPU numerical probes and `T1–T3` synthesis live in `wc-opti/experiments/dec04_d3_and_super_convergence/`.)*
