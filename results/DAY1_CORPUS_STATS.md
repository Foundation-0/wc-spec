# Day-1 Zero-Leak `ground0` Pure-`Init` Lean 4.36.0 Corpus Stats

Generated strictly from verified **public** repositories (`Foundation-0/continuum` wave packages indexed in `Foundation-0/ground0`, `Foundation-0/math0`, `Moissanite-Labs/transverse-interp`, `Moissanite-Labs/holoemit`) with zero private paths, zero forbidden axioms, and strict AST + 13-gram disjointness against all 3 fresh evaluation seeds.

## Headline Corpus Metrics

| Metric | Value |
|---|---:|
| Public Repositories Scanned | `4` (Foundation-0/continuum, Foundation-0/math0, Moissanite-Labs/holoemit, Moissanite-Labs/transverse-interp) |
| Unique Lean Packages | `28` |
| Unique `.lean` Source Files | `165` |
| Total Lean Declarations Seen (`theorem`/`lemma`/`def`/`structure`/`inductive`) | `8975` |
| Pure Deduplicated `(theorem_statement, context, verified_proof)` Pairs | **`4266`** |
| Exact AST Duplicates Dropped Across Waves | `1740` |
| Impure Declarations Rejected (`sorry`/`Classical`/etc.) | `0` |
| Mean Proof+Statement Length (Lean Tokens) | `212.1` (p50=`78`, p90=`492`, max=`8231`) |
| Eval Disjointness (`3` seeds x `40` = `120` fresh tasks) | **`0` exact AST / `0` 13-gram (`zero_leak_pass=True`)** |
| Corpus Fingerprint (`SHA-256`) | `9c246472e1733822...` |

## Breakdown by Public Repository

| Repository | Pure Verified Pairs |
|---|---:|
| `Foundation-0/continuum` | `3806` |
| `Foundation-0/math0` | `193` |
| `Moissanite-Labs/holoemit` | `66` |
| `Moissanite-Labs/transverse-interp` | `201` |

## Difficulty / Domain Tier Balance

| Tier Tag | Pure Verified Pairs | Share |
|---|---:|---:|
| `T1_arith_mod` | `282` | `6.6%` |
| `T2_algebra_qrat` | `1230` | `28.8%` |
| `T3_inductive_struct` | `1014` | `23.8%` |
| `T4_matrix_gauge_spectral` | `1740` | `40.8%` |

## Token Length Distribution (Lean Lexer Tokens)

| Segment | min | p25 | p50 | p75 | p90 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Total (statement + proof) | `7` | `43` | `78` | `197` | `492` | `2055` | `8231` |
| Statement only | `4` | `21` | `31` | `47` | `77` | `182` | `493` |
| Verified proof only | `1` | `14` | `39` | `141` | `421` | `2002` | `8173` |

## Top Packages Included

| Package | Pure Verified Pairs |
|---|---:|
| `trig-creal` | `628` |
| `lattice-isotropy-upgrade` | `569` |
| `pure-init-physics-pack` | `316` |
| `isp-pure-init` | `305` |
| `kahler-schur-ptkrein` | `266` |
| `coxeter-pi-dichotomy-nonade` | `248` |
| `continuum-core` | `228` |
| `nimbus-sheaf-lean` | `227` |
| `schur-steklov-galois` | `227` |
| `pi-packing-covering-dichotomy` | `219` |
| `transverse-interp/polymer-lean` | `201` |
| `gl-gauge-theory` | `148` |
| `transverse-dag-theory` | `113` |
| `sm86-workqueue-verifier` | `89` |
| `wall-breaker-adelic` | `89` |
| `holoemit/lean` | `66` |
| `affine-zpoly-counterexample` | `61` |
| `taylor-tower-ad-schur-inertia` | `55` |
| `schur-omitted-gauge-invariance` | `39` |
| `integer-mult` | `34` |
| `ultrametric-tensor-rank-witnesses` | `24` |
| `s76-circular-pc-loop-schur-holonomy` | `21` |
| `exact-bareiss-diagdom-psd` | `20` |
| `galactic-shadow-duality` | `20` |
| `s75-vp-vnp-mechanism-tomography` | `15` |
