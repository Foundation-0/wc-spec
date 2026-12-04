# Dec-04 Inverse Psychophysics: Hodge-Curl, Snowflake `beta=0.55`, & `QuasimetricHolonomy.lean`

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Pure-`Init` Lean `4.36.0` formalization (`25` public theorems: `18` domain theorems + `7` `listSum_*` algebraic lemmas, `373` LOC, `0` `Classical.choice`, `0` `sorry`/`axiom`/`native_decide`/`funext`, `leanchecker --fresh RC=0`) plus open-corpus human psychophysics empirical receipts (`0` GPU, `0` proprietary/NC datasets).

## Key Verified Findings
- **Pure-`Init` Lean `4.36.0` Package ([`lean/QuasimetricHolonomy.lean`](lean/QuasimetricHolonomy.lean)):**
  - Proves exact additive-prominence / Tversky holonomy obstruction (`delta1_delta0_eq_zero`, `tversky_holonomy_zero`, `nonzero_holonomy_obstructs_tversky`), canonical symplectic 2-form exact triangle-area law (`sympForm_holonomy_eq_twice_area`, `sympForm_not_tversky`), exact finite discrete Helmholtz-Hodge orthogonality on `K_n` (`scaledCurl_div_free`, `scaledCurl_delta1`, `hodge_grad_curl_orthogonal`), cooperative bilinear synergy obstruction (`coopBilinear_obstructs_additive`), and 1D non-Riemannian strict sub-additivity obstruction (`strict_subadditive_obstructs_riemannian_1d`). *(Note: the set-theoretic Tversky formula and Frobenius cycle-energy identity are verified analytically/numerically in `probe_psychophysics_residual.py`, not claimed as Lean theorems.)*
  - Standalone Pure-`Init` package (`funext` eliminated via private constructive `listSum_congr`): `1 []` + `1 [propext]` + `23 [propext, Quot.sound]`, **`0` `Classical.choice`**, `leanchecker --fresh RC=0`.
- **Empirical Receipts ([`psychophysics_residual_results.json`](psychophysics_residual_results.json)):**
  - Rothkopf (1957) Morse confusion (`N=150` nominal): **`83.01%`** discrete Hodge curl (`Wilson-Hilferty z_chi2 = +23.47 sigma`, `exact log10(p) = -124.42`, Tversky+Bin null `z = +33.27 sigma`).
  - Wish (1967) (`N=100` conservative nominal, restored orig. `D[T][V]=0.03`): **`73.62%`** curl (`Tversky+Bin null z = +41.49 sigma`, `WH z_chi2 = +23.00 sigma`, `log10(p) = -120.12`).
  - LANL color Snowflake distortion: **`beta = 0.55`** (`z = +36.85 sigma`, LRT `+1,357.64` vs nonparametric 41-knot Riemannian).
  - Snitz (2013) raw zero-overlap buckets: `(1,1)=38.44` (`n=77`), `(1,20)=24.88` (`n=8`), `(30,30)=54.74` (`n=4`); centroid-angle `R^2 = 0.3292` (`6.60x` additive).
  - Module-5 **specification-matched synthetic benchmark check** (decoupled non-Arm-4 cyclic transport, empirical `beta = 0.55`): Arm 4 `MSE = 0.4585` beats all 3 baselines `5/5` (`Arm 1 = 3.5921`, `Arm 2 = 4.7624`, `Arm 3 = 5.6152`); on symmetric control, `Arm 1 = 0.0032` and `Arm 2 = 0.1760` beat `Arm 4 = 0.4272` (`0/5`), while `Arm 4` beats `Arm 3 = 8.9253` (`5/5`).

## Local CPU & Lean `4.36.0` Verification
```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_inverse_psychophysics/verify_inverse_psychophysics.py --live-lean --self-test
# Optional probe replay against cached datasets (fail-closed SHA-256 verified):
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_inverse_psychophysics/probe_psychophysics_residual.py --data-dir <DATA_DIR>
```

*(Repo-hygiene provenance: `QuasimetricHolonomy.lean` is bit-for-bit identical to permanent study `888410dcf874dbdfcc1d5902bfd179fd283616a4052542ef67a397a34c803285`; `probe_psychophysics_residual.py` verifies all 8 input datasets against pinned SHA-256 digests and produces deterministic `allow_nan=False`, `-0.0`-free `psychophysics_residual_results.json` (`5b8dd11da4ea505ad2752cb87d00b26e25c189cb3237013ba3a5d44541b70cc8`); `--live-lean` compiles in an isolated temp directory leaving zero `.lake/` artifacts. Exact digests are pinned in `SHA256SUMS`.)*
