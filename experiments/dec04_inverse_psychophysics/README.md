# Dec-04 Inverse Psychophysics: Hodge-Curl, Snowflake `beta=0.55`, & `QuasimetricHolonomy.lean`

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Pure-`Init` Lean `4.36.0` formalization (`25` public theorems: `19` domain theorems + `6` listSum algebraic lemmas, `0` `Classical.choice`, `0` `sorry`/`axiom`/`native_decide`/`funext`, `leanchecker --fresh RC=0`) plus open-corpus human psychophysics empirical receipts (`0` GPU, `0` proprietary/NC datasets).

## Key Verified Findings
- **Pure-`Init` Lean `4.36.0` Package ([`lean/QuasimetricHolonomy.lean`](lean/QuasimetricHolonomy.lean)):**
  - Proves exact Tversky contrast-model holonomy obstruction (`tversky_holonomy_zero`, `nonzero_holonomy_obstructs_tversky`), canonical symplectic 2-form exact triangle-area law (`sympForm_holonomy_eq_twice_area`, `sympForm_not_tversky`), exact finite discrete Helmholtz-Hodge orthogonality on `K_n` (`scaledCurl_div_free`, `hodge_grad_curl_orthogonal`), cooperative bilinear synergy obstruction (`coopBilinear_obstructs_additive`), and 1D non-Riemannian strict sub-additivity obstruction (`strict_subadditive_obstructs_riemannian_1d`).
  - Rescued from volatile `/tmp` storage and purified (`funext` eliminated via constructive `listSum_congr`): `1 []` + `1 [propext]` + `23 [propext, Quot.sound]`, **`0` `Classical.choice`**, `leanchecker --fresh RC=0`.
- **Empirical Receipts (`psychophysics_residual_results.json`):**
  - Rothkopf (1957) Morse confusion: **`83.01%`** discrete Hodge curl (`z_chi2 = +35.69 sigma`); Wish (1967): **`73.62%`** curl (`z = +41.49 sigma`); LANL color Snowflake distortion `beta = 0.55` (`z = +36.85 sigma`); neural transfer pilot `3.57x–20.6x`.

## Local CPU & Lean `4.36.0` Verification
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_inverse_psychophysics/verify_inverse_psychophysics.py
cd experiments/dec04_inverse_psychophysics/lean && lake build && lake env leanchecker --fresh QuasimetricHolonomy && lake env lean VerifyAxioms.lean
```

*(Repo-hygiene provenance: `psychophysics_residual_results.json` is bit-for-bit identical to canonical upstream `ffd64612cd5579ac84c09d414ad69b2bb902d50b5ed4d4776c7ee1ea1088caff`; `probe_psychophysics_residual.py` L53 host path was replaced with `Path(__file__).resolve().parent / "psychophysics_residual_results.json"`; `QuasimetricHolonomy.lean` is bit-for-bit identical to rescued permanent study `888410dcf874dbdfcc1d5902bfd179fd283616a4052542ef67a397a34c803285`. Exact digests are pinned in `SHA256SUMS`.)*
