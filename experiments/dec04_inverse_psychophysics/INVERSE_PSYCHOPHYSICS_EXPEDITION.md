# Bottom-Up Inverse-Psychophysics Cave Expedition — Organism Response Residuals ($\Delta_{\text{math}}$) $\to$ New Math & Neural Network Operators

**Excavator:** `psychophysics-cave` (`portal-inverse-psychophysics`)  
**Audit Date (UTC):** `2026-12-04`  
**PI Hypothesis (`Protocol-12` Auto-Dispatched — Bottom-Up Discovery Arrow):**  
> *Patterns that invoke reproducible responses in biological organisms do not always map cleanly onto existing textbook mathematical structures — yet when captured formulaically from empirical response residuals ($\Delta_{\text{math}} = R_{\text{organism}} - f_{\text{textbook}}$), they can uncover genuinely new mathematical axioms/operators AND transfer unexpected gains into neural network architectures.*

**Execution Artifacts:**
- **Empirical Residual Script (CPU-only, stdlib + `scipy.stats.chi2.logsf`, `python3 -W error -I -B` clean, `0` warnings, `0` bare asserts, fail-closed SHA-256 dataset verification via `--data-dir` / `$PSYCHOPHYSICS_DATA_DIR` / `./data`):** [`probe_psychophysics_residual.py`](probe_psychophysics_residual.py) (`sha256: 19e0bb6fd2ae103e894fc41057a6b82670e4556e25b4c7455872086bf90f8782`)
- **Raw Machine-Readable Probe Output (deterministic, `allow_nan=False`, zero `-0.0`, zero wall-clock fields):** [`psychophysics_residual_results.json`](psychophysics_residual_results.json) (`sha256: 5b8dd11da4ea505ad2752cb87d00b26e25c189cb3237013ba3a5d44541b70cc8`, `0` GPU touch)
- **Independent Verifier (`3x -I` bit-exact, `--live-lean --self-test` with `24` R5 negative controls):** [`verify_inverse_psychophysics.py`](verify_inverse_psychophysics.py)
- **Turn-0 Domain-Stripped Interposition Receipt (`Protocol-19`/`Gate-28`):** archived expedition receipt `INTERPOSE_INVERSE_PSYCHOPHYSICS.json` (`6/7` pillars hit, `8/8` `EXACT_OPERATOR_VERIFIED` RAG hits, Law-5 filtered in Section 5)
- **Live-Compiled Pure-`Init` Lean `4.36.0` Formalization Receipt:** [`lean/QuasimetricHolonomy.lean`](lean/QuasimetricHolonomy.lean) + [`lean/VerifyAxioms.lean`](lean/VerifyAxioms.lean) (`25` public theorems = `18` domain theorems + `7` `listSum_*` algebraic lemmas, `373` LOC, `lake build` + `leanchecker --fresh RC=0`, `0` `Classical.choice`, `0` `funext`, `0` `sorry`/`axiom`/`admit`/`partial`/`unsafe`/`native_decide`, `sha256: 888410dcf874dbdfcc1d5902bfd179fd283616a4052542ef67a397a34c803285`; theorem inventory in Section 3.2)

**Protocol Compliance:** Aletheia Laws 1–5 + `Protocol-9`, `Protocol-10`, `Protocol-16`, `Protocol-18`, `Protocol-19`/`Gate-28`, `Protocol-22`, `Protocol-23`; strict zero-GPU (`CUDA_VISIBLE_DEVICES=""`, `K-06`); zero edits to `frontier_portals.md`, `EXPERIMENTATION_QUEUE.md`, or `AUDIT_LOG.md`; strict zero-copy quarantine of all non-commercial / proprietary / unlicensed datasets.

---

## Executive Verdict & Summary Matrix

We excavated **18 public psychophysical portals/datasets** across olfaction, audition, color/luminance vision, and gustatory receptor kinetics, strictly quarantined **10 non-commercial / scraped / `license: null` sources**, and extracted empirical organism-response residuals $\Delta_{\text{math}} = R_{\text{organism}} - f_{\text{textbook}}$ from **5 verified open-licensed (`CC-BY-4.0`, `BSD-3-Clause`, `GPL-2.0`/`GPL-3`) primary human psychophysics corpora** (>1.52 million raw human judgments) plus primary published `hT1R1/T1R3` umami receptor kinetics.

**Headline Discovery (Bottom-Up Arrow Confirmed with Surgical Law-3 Falsification):**  
The sharpest, highest-significance surviving non-textbook mathematical structure is **NOT** naive hyperbolic olfaction (which **failed** our controlled Law-3 shuffled-null check on `keller_2016`), but rather **Quasimetric Signed 3-Cycle Holonomy (Irreducible Discrete Helmholtz-Hodge Curl $\delta_1 A \neq 0$)** paired with **Non-Riemannian Strictly Concave Snowflake Sub-Additivity ($d = |g(a) - g(b)|^\beta, \beta \approx 0.55$)** and **Rank-1 Cooperative Bilinear Synergy ($R = u + \gamma u v$)**:

| Candidate Non-Textbook Axiom | Verified Primary Open Dataset(s) | Textbook Baseline ($f_{\text{textbook}}$) | Empirical Residual $\Delta_{\text{math}}$ | Law-3 Null Control Verdict | Status |
|---|---|---|---|---|---|
| **Ax 1: Hyperbolic Curvature ($\kappa < 0$)** | `pyrfume-data/keller_2016` (`CC-BY-4.0`, 480 odorants $\times$ 20 descriptors) | Flat Euclidean $\mathbb{R}^3$ MDS (`Stress = 0.1217`) | $\mathbb{H}^3(\kappa=-0.25)$ `Stress = 0.1198` (**`+1.59%`**); Gromov $\delta_{\text{mean}}/\text{diam} = 0.0391$ | **Column-shuffled 20D null gains `+14.18%`** in $\mathbb{H}^3$ (`R³=0.2314`); Gromov `z = -1.33` | **PARTIAL FALSIFICATION** (High-D equidistance mirage on 20D behavioral space; see Sec. 2.1) |
| **Ax 2a: Quasimetric Signed 3-Cycle Holonomy (Discrete Hodge Curl)** | `smacof::morse2` (`GPL-3`, Rothkopf 1957, 36$\times$36, 598 subjects) & `fechner::wish` (`GPL-2.0`, Wish 1967, 32$\times$32, orig. $p_{TV}=0.03$) | Symmetric metric AND **Tversky Contrast Model** ($A_{\text{grad}} = \delta_0 \phi$, $\delta_1 \equiv 0$) AND **Unconstrained Nonlinear Logistic-Tversky MLE** | `83.01%` (Rothkopf) & `73.62%` (Wish) of skew variance is **orthogonal curl**; iso-duration 3-cycle **`H(-..., .-.., ...-) = +0.700`**! Post-Logistic-Tversky $\chi^2/\text{df} = 3.069$ & $3.391$ | Exact Bernoulli Tversky null **`z = +33.27σ` / `+41.49σ`**; post-LogTversky Wilson-Hilferty **`z = +23.47σ`** (`log10 p = -124.42`) / **`+23.00σ`** (`log10 p = -120.12`); rank-2 symplectic plane **`z = +5.84σ` (raw) / `+2.16σ` (post-LogTversky $Z$)** | **SURVIVES STRONGLY** $\to$ Formalized in Pure-`Init` Lean `4.36.0` + synthetic benchmark check |
| **Ax 2b: Non-Riemannian Snowflake Sub-Additivity** | `lanl/color` (`BSD-3-Clause`, Bujack et al. 2022 *PNAS*, `91,896` human gray triads) | Completely nonparametric 41-knot 1D Riemannian metric ($d = |g(a) - g(b)|$, $\beta=1$) | Snowflake metric $d = |g(a)-g(b)|^{0.55}$ drops NLL `58,749.7` $\to$ `58,070.88` (**`LRT 2ΔlogL = +1,357.64`**, `df=1`) | Parametric Riemannian null LRT max **`-690.0`** (obs **`z = +36.85σ`**, $>2{,}000$ LRT separation!) | **SURVIVES STRONGLY** $\to$ Formalized in Lean `4.36.0` + embedded in NN Arm 4 ($\beta=0.55$) |
| **Ax 3: Non-Additive Mixture Collapse & Rank-1 Cooperative Synergy** | `pyrfume-data/snitz_2013` (`CC-BY-4.0`, 360 raw / 350 descriptor-matched pairs, 257 raw / 250 matched zero-overlap) + Zhang et al. (2008 *PNAS*) `hT1R1/T1R3` | Additive pairwise superposition $-\bar{d}_{\text{pair}}$ (`R²=0.0499`); additive receptor $R(u,0)+R(0,v)$ | Snitz centroid-angle **`R² = 0.3292` (`6.6×`)**; raw disjoint buckets `(1,1)=38.44` (`n=77`), `(1,20)=24.88` (`n=8`), `(30,30)=54.74` (`n=4`) (`min(|A|,|B|)` $r=+0.3462$); Umami WT `EC50` `1.3→0.02 mM` (**`65×`**, `8.06×` additive, **`98.76%` rank-1**) | Snitz permutation null **`z = +9.91σ`** (all) & **`z = +5.85σ`** (disjoint); Umami bilinear obstruction proved in Lean `4.36.0` | **SURVIVES STRONGLY** (Dual regimes: olfactory centroid contraction + umami allosteric clamp) |
| **Ax 4: Bi-Lipschitz Structural Discontinuities** | `pyrfume-data/keller_2016` (`CC-BY-4.0`, 461 smelled molecules, `106,030` pairs) | Smooth 2D chemical-graph Tanimoto distance (multiset 3-grams) | Global $r = +0.1020$ (**`R² = 0.0104`**); `59` extreme activity cliffs; `192` disjoint twins; `DL-` vs `L-Phenylalanine` `3.0×` noise floor | Split-half human noise floor `d_cos = 0.0727`; Top-12 `MUSKY` class **`z_chem = -0.21`** (random!) vs **`z_perc = -4.24σ`** | **SURVIVES STRONGLY** (Two-sided bi-Lipschitz breakdown beyond human noise floor) |
| **Mod 5: Synthetic Benchmark Check (`36` params/arm, `5` seeds)** | Decoupled non-Arm-4 synthetic cyclic transport (`log1p` radial + `tanh` drift + damped rank-4 curl) + symmetric Euclidean control (`0` GPU) | `Arm 1` Sym Metric (`3.5921` cyclic / **`0.0032`** sym), `Arm 2` Tversky Grad (`4.7624` / **`0.1760`**), `Arm 3` Std Bilinear $QK^\top$ (`5.6152` / `8.9253`) | **`Arm 4` (Hodge-Curl + Snowflake, empirical $\beta=0.55$)** achieves **`MSE = 0.4585`** on cyclic transport (`7.83×` vs Arm 1, `10.39×` vs Arm 2, `12.25×` vs Arm 3); on symmetric control `Arm 4` (`0.4272`) beats `Arm 3` (`8.9253`) but loses to `Arm 1` (`0.0032`) & `Arm 2` (`0.1760`) | Cyclic: `5/5` seeds win vs Arm 1, Arm 2, & Arm 3; Symmetric control: `0/5` vs Arm 1, `0/5` vs Arm 2, `5/5` vs Arm 3 (honest frozen-$\beta=0.55$ trade-off) | **SPECIFICATION-MATCHED SYNTHETIC BENCHMARK CHECK** (Real Transformer benchmark `EXP-PSYCHOPHYSICS-NN-TRANSFER` pending) |

---

## 1. Public Portal Excavation & Strict License/Quarantine DAG (`Protocol-9`, `Protocol-10`, `Protocol-18`)

All repositories and datasets were queried strictly via public read-only GitHub REST APIs and public raw endpoints (`private == false`, zero CAPTCHA, zero authentication bypass). **Critical Protocol-18 Provenance Finding:** Wrapper repositories with permissive SPDX licenses (notably `pyrfume/pyrfume-data` under `MIT`) bundle heterogeneous upstream datasets whose individual licenses range from `CC-BY-4.0` to `CC-BY-NC-SA-3.0` and scraped proprietary commercial websites. Furthermore, `goodscents` and `leffingwell` reference a `LICENSE` file in `manifest.toml` that returns `HTTP 404` in the repository! Accordingly, every dataset is audited at its **primary upstream license**, and all non-commercial, proprietary, or unlicensed corpora are placed under **strict zero-copy quarantine**.

### 1.1 Portal A — Olfactory Psychophysics & Chemosensory Receptors

| Portal / Dataset | Repo / DOI | Visibility & Branches | Wrapper vs Upstream License | Content & Empirical Role | Quarantine / Ingest Verdict |
|---|---|---|---|---|---|
| **`pyrfume/pyrfume`** | `github.com/pyrfume/pyrfume` | Public (`private==false`), `80★`, `5` branches (`main`, `gh-pages`, 3 dependabot) | **`MIT`** | Python library for olfactory psychophysics data loading/featurization | **CLEAN OPEN** (reference metadata only; probe uses stdlib-only) |
| **`pyrfume/pyrfume-data`** | `github.com/pyrfume/pyrfume-data` | Public (`private==false`), `107★`, `2` branches (`main`, `TravisGould-patch-1`) | **`MIT` wrapper** (upstream varies!) | Unified archive of `~55` olfactory datasets; must audit per-folder | **PER-FOLDER AUDIT REQUIRED** |
| $\hookrightarrow$ **`keller_2016`** | `DOI:10.1186/s12868-016-0287-2` (*BMC Neuroscience* 2016) | Public inside `pyrfume-data/main` | **`CC-BY-4.0`** (verified BMC Open Access) | `480` odorants $\times$ `55` human panelists $\times$ `2` dilutions $\times$ `26` measures (`1.43M` rows) | **APPROVED & PROBED** (Ax 1 & Ax 4) |
| $\hookrightarrow$ **`snitz_2013`** | `DOI:10.1371/journal.pcbi.1003184` (*PLOS Comput. Biol.* 2013) | Public inside `pyrfume-data/main` | **`CC-BY-4.0`** (verified PLOS Open Access) | `360` human similarity pairs of single molecules & mixtures (`1..43` components) + Dragon descriptors | **APPROVED & PROBED** (Ax 3) |
| $\hookrightarrow$ **`mainland_2015`** | `DOI:10.1038/sdata.2015.2` (*Scientific Data* 2015) | Public inside `pyrfume-data/main` | **`CC-BY-4.0`** (Nature Scientific Data OA) | `50,016` human olfactory receptor (OR) luciferase screening rows + `EC50` curves | **APPROVED** (cataloged for Stage-2 receptor geometry) |
| $\hookrightarrow$ **`burton_2022`** | `DOI:10.7554/eLife.80470` (*eLife* 2022) | Public inside `pyrfume-data/main` | **`CC-BY-4.0`** (eLife OA) | Mouse olfactory bulb glomerular $\Delta F$ response matrices + ROI coordinates | **APPROVED** (cataloged for Stage-2 neural encoding) |
| $\hookrightarrow$ **`keller_2012`** | `DOI:10.1186/1471-2202-13-122` (*BMC Neurosci.* 2012) | Public inside `pyrfume-data/main` | **`CC-BY-2.0/4.0`** (BMC OA) | Human thresholds, intensity, pleasantness across `134` odorants | **APPROVED** (cataloged) |
| $\hookrightarrow$ **`dravnieks_1985`** | `DOI:10.1520/DS61-EB` (ASTM Atlas) | Public inside `pyrfume-data/main` | **ASTM Copyrighted / Unclear OA** | `146` descriptors $\times$ `~144` odorants digitized by Bensafi/Sobel labs | **ZERO-COPY QUARANTINE** (upstream copyright unverified) |
| $\hookrightarrow$ **`bushdid_2014`**, **`ravia_2020`**, **`weiss_2012`** | *Science* 2014 (`1249168`), *Nature* 2020 (`s41586-020-2891-7`), *PNAS* 2012 (`1208110109`) | Public inside `pyrfume-data/main` | **Publisher-restricted / non-CC-BY** | Human mixture discrimination, olfactory metamers, olfactory white | **ZERO-COPY QUARANTINE** (cite published findings only; use CC-BY `snitz_2013` for computation) |
| $\hookrightarrow$ **`snitz_2019`** | `DOI:10.1093/chemse/bjz014` | Public inside `pyrfume-data/main` | **`CC-BY-NC-4.0`** (explicit in `manifest.toml`) | SmellSpace social-network odor ratings | **ZERO-COPY QUARANTINE** (Non-Commercial) |
| $\hookrightarrow$ **`goodscents`**, **`leffingwell`**, **`sisson_2024`** | Scraped TGSC / Leffingwell (`zenodo.4085098`) / `arXiv:2312.16124` | Public inside `pyrfume-data/main` | **Proprietary TGSC/Leffingwell** (`LICENSE` file 404 in `goodscents`/`leffingwell`; `sisson_2024` has `MIT` wrapper over crawled GoodScents) | Large odor-label & blend dumps | **ZERO-COPY QUARANTINE** (proprietary / crawled upstream provenance risk!) |
| **`BioMachineLearning/openpom`** | `github.com/BioMachineLearning/openpom` (replicates Lee et al. *Science* 2023 POM) | Public (`private==false`), `198★`, `main` | **`MIT`** (code); note GS-LF dataset inherits upstream restrictions | Open Principal Odor Map MPNN architecture (`256`-D perceptual embedding) | **CODE APPROVED / DATA QUARANTINED** |
| **`chemcognition-lab/pom-mix`** | `github.com/chemcognition-lab/pom-mix` | Public (`private==false`), `16★`, `main` | **`MIT`** (code; wraps `snitz_2013`, `ravia_2020`, `gs-lf`) | Principal Odor Map mixture benchmark (`POM-Mix`) | **CODE APPROVED / MIXED UPSTREAM DATA** |
| **Zhou, Smith & Sharpee (2018)** | *Science Advances* `10.1126/sciadv.aaq1458` + `gyrheart/gsne` | Public OA paper (`CC-BY-NC` *Sci. Adv.* / author GitHub) | **Primary paper cited** (`CC-BY-NC` OA) | Natural fruit/berry co-occurrence & human perceptual $\mathbb{H}^3$ embedding | **CITED ONLY** (tested independently on `CC-BY-4.0` `keller_2016`) |

*Provenance Note (`Law 4`):* The brief mentions `Snell` alongside `Keller 2016, Dravnieks, Bushdid`; live inventory of all `55` directories in `pyrfume/pyrfume-data` confirms **no `snell` directory exists** — the matching primary human mixture-similarity corpus in `pyrfume-data` is **`snitz_2013`** (Snitz et al., *PLOS Comput. Biol.* 2013, `CC-BY-4.0`), which we verified and probed directly.

### 1.2 Portal B — Perceptual Asymmetry, Non-Riemannian Color, Cooperative Gustation & Cross-Modal Holonomy

| Portal / Dataset | Repo / Source | Visibility & License | Primary Scientific Content | Quarantine / Ingest Verdict |
|---|---|---|---|---|
| **`cran/smacof` (`morse2.rda`)** | `github.com/cran/smacof` (Rothkopf 1957 *J. Exp. Psychol.*) | Public (`private==false`), `DESCRIPTION` **`GPL-3`** (GitHub API reports `license:null` on CRAN mirror) | **Unmodified** $36\times 36$ human auditory Morse confusion matrix (`598` subjects, `~150` obs/ordered pair, exact dot-dash strings) | **APPROVED & PROBED** (Ax 2a) |
| **`cran/fechner` (`morse.rda`, `wish.rda`)** | `github.com/cran/fechner` (Dzhafarov & Colonius; Rothkopf 1957; Wish 1967) | Public (`private==false`), **`GPL-2.0`** | $36\times 36$ Rothkopf (`p_BX` modified `84→83` for regular maximality — **caught & cross-checked!**) and $32\times 32$ Wish 1967 (`p_TV` modified `0.03→0.07` — **restored to unmodified `0.03`!**) | **APPROVED & PROBED** (Ax 2a, unmodified matrices restored) |
| **`zdealveindy/anadat-r`** | `github.com/zdealveindy/anadat-r` | Public (`private==false`), **`license: null`** (NO LICENSE!) | Symmetrized Morse distance mirror | **ZERO-COPY QUARANTINE** (`license:null` + loses asymmetry!) |
| **`lanl/color`** | `github.com/lanl/color` (Bujack et al. 2022 *PNAS*, LANL `C20137`) | Public (`private==false`), `33★`, **`BSD-3-Clause`** | `91,896` real human gray-luminance triad comparisons (`320` unique `(Ls,Lt1,Lt2)` triads) + color & in-person replications | **APPROVED & PROBED** (Ax 2b) |
| **`chemosim-lab/SweetenersDB`** | `github.com/chemosim-lab/SweetenersDB` | Public (`private==false`), **`MIT`** | Curated sweetener structures & relative sweetness (`T1R2/T1R3`) | **APPROVED** (cataloged) |
| **`FlavorDB` / `BitterDB`** | IIIT-Delhi (`nar/gkx957`, also in `pyrfume-data/flavordb`) / Hebrew Univ. | Public web/papers, **`CC-BY-NC-SA-3.0`** / **`CC-BY-NC`** | Flavor & bitter molecule-receptor databases | **ZERO-COPY QUARANTINE** (Non-Commercial) |
| **Umami `hT1R1/T1R3` Primary Kinetics** | Yamaguchi (1967 *J. Food Sci.* 32:473–478); Zhang et al. (2008 *PNAS*, `PMC2743232`); Shigemura/Chen (2009 *PLOS ONE*, `PMC2725562`, `CC-BY`) | Primary published empirical `EC50` values & synergy law | `hT1R1/T1R3` Venus-flytrap clamp: chimeric `EC50` `3.2→0.9→0.2 mM` (`0, 0.1, 1 mM IMP`), WT `1.3→0.02 mM` (`65×`); Yamaguchi $y = u + 1218\,uv$ ($\text{g/100 mL}$; **note:** OCR often corrupts $1.218\times 10^3$ to $10^8$ — flagged via dimensional audit!) | **PUBLISHED PARAMETERS PROBED** (Ax 3) |
| **Shepard-Risset Pitch / *Physarum* / Echolocation** | `andymilne/Music-Perception-Toolbox` (`Zenodo:8038753`, open); *Physarum* 24-dish OME-Zarr (`CC-BY-4.0`, Zenodo) | Public open archives | Pitch-class circular monodromy (`S^1` pitch chroma vs `R` pitch height fiber bundle $\mathbb{R} \to S^1$) & slime-mold foraging network transport | **CATALOGED** (conceptual cross-modal DAG; geometric monodromy unifies cleanly with Ax 2a holonomy) |

### 1.3 Portal-to-Operator Discovery DAG

```mermaid
flowchart TD
    P1["Portal A: pyrfume-data (MIT) -> keller_2016 & snitz_2013 (CC-BY-4.0)"]
    P2["Portal B1: cran/smacof (GPL-3) & cran/fechner (GPL-2.0) -> Rothkopf 57 & Wish 67"]
    P3["Portal B2: lanl/color (BSD-3) -> Bujack 2022 PNAS (91,896 triads)"]
    P4["Portal B3: Umami T1R1/T1R3 (Zhang 2008 PNAS & Yamaguchi 1967)"]
    Q["Zero-Copy Quarantine: FlavorDB, BitterDB, Snitz 19 (CC-BY-NC), GoodScents, Leffingwell, anadat-r (null)"]

    P1 -->|"Ax1: Homotopy R3 vs H3"| R1["FALSIFIED MIRAGE: H3 +1.59% vs Shuffled Null +14.18%"]
    P1 -->|"Ax4: Multiset 3-gram vs Percept"| R4["SURVIVES: R2=0.0104, 59 Cliffs, 192 Twins, MUSKY z_perc=-4.24"]
    P1 -->|"Ax3a: Disjoint Mixtures"| R3a["SURVIVES: 6.6x R2 Centroid Collapse, Disjoint z=+5.85"]
    P2 -->|"Ax2a: Hodge Split + LogTversky MLE"| R2a["SURVIVES (WH +23.47s/+23.00s): Irreducible 3-Cycle Curl & Symplectic 2-Form"]
    P3 -->|"Ax2b: 41-Knot Riem vs Snowflake"| R2b["SURVIVES (+36.85s): LRT=+1,357.64 at beta=0.55"]
    P4 -->|"Ax3b: Allosteric Clamp Kinetics"| R3b["SURVIVES: 65x EC50 Shift, 8.06x Additive, 98.76% Rank-1"]

    R2a --> L["Pure-Init Lean 4.36.0 (25 public thms: 18 domain + 7 listSum, leanchecker RC=0)"]
    R2b --> L
    R3b --> L
    R2a --> NN["Synthetic Benchmark Check: Hodge-Curl + Snowflake (beta=0.55, 5/5 cyclic wins)"]
    R2b --> NN
    R3b --> NN
```

---

## 2. Empirical Organism-Response Residuals ($\Delta_{\text{math}}$) vs Law-3 Null Controls

All metrics below are reproduced deterministically by [`probe_psychophysics_residual.py`](probe_psychophysics_residual.py) (`CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -W error -I -B probe_psychophysics_residual.py --data-dir <DATA_DIR>`, exit `0`, zero warnings, zero bare asserts) and saved verbatim in [`psychophysics_residual_results.json`](psychophysics_residual_results.json). Every input file is fail-closed verified against pinned SHA-256 digests (`ensure_data()` accepts `--data-dir` or `$PSYCHOPHYSICS_DATA_DIR`, defaulting to repo-relative `./data` with offline fail-closed behavior unless `--allow-download` is explicitly passed).

**Pinned Open-Licensed Input File SHA-256 Receipts (`--data-dir` / `$PSYCHOPHYSICS_DATA_DIR` / `./data`):**
- `smacof_morse2.rda` (`2,320 B`, `GPL-3`): `4c19c884caac229dae621d0a345e15750b1ad1aa7e2ee8337f77285e315ee06b`
- `fechner_wish.rda` (`2,041 B`, `GPL-2.0`): `b87adb109b2dc0ead5cf5c108e75f797be0d38daa88fb22a41bad87e066e6926`
- `lanl_gray_complete.csv` (`1,443,362 B`, `BSD-3-Clause`): `397d4cf297c818809eb075d1d236d6feb0fb4e796ab47a31a029e30016d969b9`
- `keller_behavior.csv` (`68,163,172 B`, `CC-BY-4.0`): `ab31c17c475c8b471706822f89aaf9e148bebe5f50f33ff03ebc42b32ac94df8`
- `keller_molecules.csv` (`35,670 B`, `CC-BY-4.0`): `5f862b6ea62dd3ee0a15138605ea2567d06a527263284348a5982844f9bec81f`
- `keller_stimuli.csv` (`59,481 B`, `CC-BY-4.0`): `49c1a6bfb8c1665a31e13f515add95a95291f29416be1bb0b54d3317efb6665b`
- `snitz_behavior.csv` (`51,335 B`, `CC-BY-4.0`): `24b2006a0541c6b7ddd77e503136785dbdcfdfd7ac13b3d427871292e3dc5904`
- `snitz_physics.csv` (`9,173,185 B`, `CC-BY-4.0`): `cb4166e410639d8494e8db72809dcc2b081b54abae5a720582731372aeb8d3af`

### 2.1 Axiom 1 — Hyperbolic Curvature ($\kappa < 0$) on `keller_2016`: **A Law-3 Partial Falsification!**

To avoid local-minimum initialization bias when comparing flat $\mathbb{R}^3$ ($\kappa=0$) against hyperbolic $\mathbb{H}^3(\kappa = -s^2)$ on Keller & Vosshall's `20`-descriptor human odor profiles (`1 - r` correlation distance, top `60` strongest smelled odorants), we used **exact Lorentz hyperboloid homotopy continuation** initialized at $u_i = s \cdot p_i^{\mathbb{R}^3}$ (which recovers Euclidean distance identically as $s \to 0^+$) alongside **Gromov $\delta$-hyperbolicity** (`n=150`, `25,000` 4-tuples) against **column-shuffled nulls** preserving every descriptor's exact marginal distribution:

| Metric (`keller_2016`, `CC-BY-4.0`) | Observed Human Data | Matched Column-Shuffled Null | Interpretation (`Law 3`) |
|---|---|---|---|
| **Gromov $\delta_{\text{mean}} / \text{diam}$ (`n=150`, angular)** | `0.0391` (`p95 = 0.1045`) | `0.0408 ± 0.0013` (`z = -1.33`) | Indistinguishable from marginal-matched independent columns (`|z| < 2`) |
| **3D Euclidean MDS Stress-1 ($\kappa = 0$, `n=60`)** | **`0.1217`** | `0.2314` | Human odor space is far *lower-dimensional* than shuffled 20D vectors |
| **Best $\mathbb{H}^3$ Stress-1 ($\kappa \in \{-0.25, -1, -4, -16\}$)** | `0.1198` (at $\kappa = -0.25$) | `0.1986` (at strong curvature) | Real Keller curve: `0.1217 → 0.1198 → 0.1218 → 0.1294 → 0.1618` |
| **Relative $\mathbb{H}^3$ Stress Gain over $\mathbb{R}^3$** | **`+1.59%`** | **`+14.18%`** | **HIGH-D EQUIDISTANCE MIRAGE CAUGHT!** |

> [!WARNING]
> **Law-3 Discovery (Why Uncontrolled $\mathbb{H}^3$ Fits Can Mislead):** On `keller_2016`'s `20`-descriptor perceptual profiles, a naive comparison without a shuffled null would note `Stress(H³) < Stress(R³)` (`0.1198 < 0.1217`). Yet **shuffling the columns destroys all biological hierarchy while boosting $\mathbb{H}^3$'s relative gain nearly `9×` (`+14.18%` vs `+1.59%`)**, because exponentially expanding hyperbolic balls accommodate mutually equidistant high-dimensional noise clouds better than flat $\mathbb{R}^3$. Genuine negative curvature reported by Zhou, Smith & Sharpee (2018) on *natural fruit/berry chemical co-occurrence* (a sparse heavy-tailed biosynthetic graph) does **not** strongly survive null control in dense `20`-descriptor single-molecule semantic ratings (`keller_2016`). We therefore **do NOT promote** hyperbolic attention from `keller_2016` and focus our operator extraction on residuals that decisively crush matched nulls.

### 2.2 Axiom 2a — Quasimetric Asymmetry & Irreducible Signed 3-Cycle Holonomy (Discrete Hodge Curl)

Let $D \in \mathbb{R}^{n \times n}$ be an empirical human dissimilarity matrix ($D_{ij} = \mathbb{P}(\text{"different"} \mid i \text{ then } j)$) and decompose its antisymmetric (skew) 1-cochain $A_{ij} = \frac{1}{2}(D_{ij} - D_{ji})$ orthogonally on the complete graph $K_n$:
$$A = A_{\text{grad}} + A_{\text{curl}}, \qquad (A_{\text{grad}})_{ij} = (\delta_0 \phi)_{ij} = \phi_j - \phi_i, \qquad \phi_i = -\frac{1}{n}\sum_{k=1}^n A_{ik}, \qquad \langle A_{\text{grad}}, A_{\text{curl}} \rangle_F = 0.$$
**Key Mathematical Fact (core algebraic theorems proved in Pure-`Init` Lean `4.36.0`, Sec. 3.2):** Under Tversky's Contrast Model $S(a,b) = \theta f(A\cap B) - \alpha f(A\setminus B) - \beta f(B\setminus A)$, the antisymmetric component takes the additive prominence form $A_S(a,b) = \frac{\beta-\alpha}{2}(f(A) - f(B)) = (\delta_0 \phi)_{ab}$, placing any additive-prominence dissimilarity in the class $D(x,y) = S(x,y) + (\delta_0 \phi)(x,y)$ with symmetric $S$. What [`lean/QuasimetricHolonomy.lean`](lean/QuasimetricHolonomy.lean) formally proves in Lean `4.36.0` is that $\delta_1(\delta_0 \phi) = 0$ (`delta1_delta0_eq_zero`), that every dissimilarity of the form $S + \delta_0 \phi$ has identically zero signed 3-cycle holonomy (`tversky_holonomy_zero`, contrapositive `nonzero_holonomy_obstructs_tversky`), and that the scaled gradient and curl components are strictly orthogonal on every finite complete graph (`hodge_grad_curl_orthogonal`, with `scaledCurl_div_free` and `scaledCurl_delta1`). Note that the set-theoretic Tversky formula itself and the Frobenius norm identity $\sum_{i<j<k} (\delta_1 A)_{ijk}^2 = \frac{n}{2}\,\|A_{\text{curl}}\|_F^2$ are analytical derivations verified numerically to `1e-6` in [`probe_psychophysics_residual.py`](probe_psychophysics_residual.py) rather than Lean theorems. For every triple,
$$H(i, j, k) := \bigl(D_{ij} + D_{jk} + D_{ki}\bigr) - \bigl(D_{ik} + D_{kj} + D_{ji}\bigr) = 2\bigl(A_{ij} + A_{jk} + A_{ki}\bigr) = 2(\delta_1 A)_{ijk}$$
lives **exclusively** in the orthogonal divergence-free **discrete Hodge curl subspace** $A_{\text{curl}}$.

To guard against **nonlinear link artifacts** (since a probabilistic Tversky model $D_{ij} = \sigma(S_{ij} + \phi_j - \phi_i)$ creates a *conformal 1-form* $\sigma'(S_{ij})\,\delta_0\phi$ with nonzero curl!), we **also** fit the **unconstrained Nonlinear Logistic-Tversky Maximum-Likelihood Estimator** ($\binom{n}{2} + (n-1)$ free parameters: `665` params on Rothkopf, `527` on Wish!) and evaluate the residual curl $R_{ij}$ and variance-standardized residual $Z_{ij}$ using **Wilson-Hilferty cube-root normal $z_{\chi^2}$** plus exact $\chi^2$ tail log-$p$-values (`scipy.stats.chi2.logsf`) alongside exact binomial and entry-permutation nulls. *Trial-count & matrix provenance disclosure (`Law 4`):* `smacof::morse2` and `fechner::wish` store rounded cell proportions without per-cell trial counts, so uniform nominal denominators $N=150$/cell (Rothkopf 1957: 598 subjects, ~150 obs/ordered pair) and conservative $N=100$/cell (Wish 1967; lower $N$ yields smaller $\chi^2$/$z$) are used and logged explicitly in JSON; furthermore, `fechner::wish` edited Wish's original $D_{\text{wish}}[T][V]=0.03$ to `0.07` to enforce regular maximality, so `probe_psychophysics_residual.py` restores Wish's published `0.03` inline and logs the patch in `matrix_patch_note`.

| Metric | **Rothkopf (1957)** (`smacof::morse2`, `n=36`, nominal `N=150`/cell, unmodified) | **Wish (1967)** (`fechner::wish`, `n=32`, conservative nominal `N=100`/cell, restored orig. $p_{TV}=0.03$) |
|---|---|---|
| Asymmetry Ratio $\|D - D^\top\|_F / \|D\|_F$ | **`0.11009`** (sym bin. null `0.04823`, **`z = +39.52σ`**) | **`0.18977`** (sym bin. null `0.06958`, **`z = +40.58σ`**) |
| Tversky Gradient Variance ($\|A_{\text{grad}}\|_F^2 / \|A\|_F^2$) | **`16.99%`** ($\|A_{\text{grad}}\|_F = 0.6751$; $\phi$ vs duration $r = -0.360$) | **`26.38%`** ($\|A_{\text{grad}}\|_F = 1.1903$) |
| **Irreducible Hodge Curl Variance ($\|A_{\text{curl}}\|_F^2 / \|A\|_F^2$)** | **`83.01%`** ($\|A_{\text{curl}}\|_F = 1.4921$, $\langle g,c\rangle = -2.5\times 10^{-18}$) | **`73.62%`** ($\|A_{\text{curl}}\|_F = 1.9885$, $\langle g,c\rangle = -3.0\times 10^{-17}$) |
| Numerical Identity $\sum_{i<j<k} (\delta_1 A)^2 / \|A_{\text{curl}}\|_F^2$ | **`18.000000`** ($= n/2$ exact) | **`16.000000`** ($= n/2$ exact) |
| $\|A_{\text{curl}}\|_F$ vs **Exact Bernoulli Tversky+Binomial Null** | Null `0.6968 ± 0.0239` $\implies$ **`z = +33.27σ`** | Null `0.8394 ± 0.0277` $\implies$ **`z = +41.49σ`** |
| Conformal Curl Explained by **Nonlinear Logistic-Tversky MLE** | `0.3417` (**only `5.24%`** of curl energy!) | `0.8898` (`20.03%` of curl energy!) |
| **Residual Curl BEYOND Unconstrained Nonlinear Logistic-Tversky MLE** | $\|R_{\text{curl}}\|_F = 1.3648$; **$\chi^2 = 1826.23$ (`df=595`, $\chi^2/\text{df}=3.069$, Wilson-Hilferty `z = +23.47σ`, exact $\log_{10} p = -124.42$)** | $\|R_{\text{curl}}\|_F = 1.6592$; **$\chi^2 = 1577.00$ (`df=465`, $\chi^2/\text{df}=3.391$, Wilson-Hilferty `z = +23.00σ`, exact $\log_{10} p = -120.12$)** |
| **Low-Rank Symplectic 2-Form Plane** (`rank-2` skew-SVD vs entry-perm null) | Raw curl: `28.09%` vs `20.26 ± 1.34%` (**`z = +5.84σ`**)<br>Post-LogTversky $Z$: `22.67%` vs `18.93 ± 1.73%` (**`z = +2.16σ`**) | Raw curl: `32.32%` vs `22.98 ± 2.05%` (**`z = +4.55σ`**)<br>Post-LogTversky $Z$: `21.08%` vs `22.45 ± 1.95%` (`z = -0.70`) |

> [!IMPORTANT]
> **Smoking-Gun Iso-Duration Cyclic Witness in Rothkopf (1957):**  
> The single largest signed 3-cycle in Rothkopf (1957) — surviving virtually unchanged even after removing the 665-parameter Nonlinear Logistic-Tversky model (`H_raw = +0.700`, `H_post_LogTversky = +0.6943`!) — is the **iso-duration, iso-weight, cyclic temporal permutation triad**:
> $$\mathbf{B} = \texttt{-...}, \qquad \mathbf{L} = \texttt{.-..}, \qquad \mathbf{V} = \texttt{...-}$$
> All three signals have **identical length (`4`), identical dot count (`3`), identical dash count (`1`), and identical temporal duration (`9` units)** — differing *solely* by shifting the single dash through time (`pos 1 → pos 2 → pos 4`). Yet human discrimination obeys:
> - **Forward cycle ($B \to L \to V \to B$):** $D(B,L)+D(L,V)+D(V,B) = 0.60 + 0.81 + 0.83 = \mathbf{2.24}$
> - **Reverse cycle ($B \to V \to L \to B$):** $D(B,V)+D(V,L)+D(L,B) = 0.66 + 0.57 + 0.31 = \mathbf{1.54}$
> - **Signed 3-Cycle Holonomy:** $H(B, L, V) = 2.24 - 1.54 = \mathbf{+0.700}$!!
>
> **Mechanistic Synthesis across BOTH Datasets:** Real human perceptual asymmetry breaks into **two distinct non-Tversky curl mechanisms**: (1) **Conformal 1-Form Curl** $\delta_1(\sigma'(S)\,\delta_0\phi) = \delta_1\sigma'(S) \cup \delta_0\phi \neq 0$ (which explains Wish 1967's rank-2 plane: `z = +4.55 → -0.70`, while leaving `80%` high-rank pairwise directional curl at Wilson-Hilferty `+23.00σ`, `log10 p = -120.12`), and (2) **Intrinsic Low-Rank Symplectic Curl** $\omega(u_i, u_j) = u_i^\top J u_j$ surviving *beyond* Nonlinear Logistic-Tversky on variable-structure temporal sequences (Rothkopf 1957: Wilson-Hilferty `+23.47σ`, `log10 p = -124.42` total residual, `z = +2.16σ` coherent rank-2 symplectic plane, iso-duration witness `H(B,L,V) = +0.700`).

### 2.3 Axiom 2b — Non-Riemannian Snowflake Sub-Additivity (`lanl/color`, `91,896` Human Trials)

In Bujack et al.'s (2022, *PNAS*, `BSD-3-Clause`) human gray-luminance triad experiment (`320` unique `(Ls, Lt1, Lt2)` triads across `41` luminance levels `0.0, 2.5, ..., 100.0`, `91,896` total human responses), **any** 1D Riemannian metric $ds = g'(L)\,dL$ induces an exact geodesic-additive distance $d_{\text{Riem}}(a, b) = |g(a) - g(b)|$ satisfying $d(x, z) = d(x, y) + d(y, z)$ for all $x < y < z$. We fit the **most general nonparametric 41-knot monotone 1D Riemannian metric** ($\beta = 1$, 40 free parameters) via exact binomial maximum likelihood and compared against adding **one single concave snowflake distortion exponent** $d(a, b) = |g(a) - g(b)|^\beta$ ($\beta \in (0, 1)$, violating geodesic additivity via strict sub-additivity):

| Snowflake Exponent $\beta$ | Exact Binomial NLL (`91,896` human trials) | Likelihood-Ratio Statistic $2\Delta\log\mathcal{L}$ vs Nonparametric Riemannian ($\beta=1$) |
|---|---|---|
| `1.00` (**Nonparametric 41-knot Riemannian**) | `58,749.70` | `0.00` (baseline) |
| `0.85` | `58,467.75` | `+563.90` |
| `0.70` | `58,163.28` | `+1,172.83` |
| `0.60` | `58,087.05` | `+1,325.29` |
| **`0.55` (Empirical Optimum)** | **`58,070.88`** | **`+1,357.64` ($\chi^2_1 \implies z = +36.85\sigma$, $p < 10^{-290}$!)** |
| `0.50` | `58,089.48` | `+1,320.43` |
| `0.40` | `58,259.66` | `+980.06` |

- **Parametric Riemannian Null Control (`5` synthetic `91,896`-trial datasets drawn from the fitted $\beta=1$ Riemannian MLE):** Testing $\beta=0.55$ vs $\beta=1.0$ yields mean LRT **`-775.58`** (max **`-690.00`**) — i.e., when ground truth is Riemannian, the snowflake distortion is **catastrophically worse** (`-690` log-likelihood points), whereas on real human data it is **`+1,357.64` points BETTER** (a **`>2,000`-point LRT gap**)! Human perceptual distance is fundamentally a **strictly sub-additive snowflake metric** ($\beta \approx 0.55$), NOT a Riemannian arc-length metric.

### 2.4 Axiom 3 — Non-Additive Mixture Composition & Rank-1 Cooperative Synergy

Organism mixture perception violates textbook linear additive superposition in **both** directions across two sensory modalities:

1. **Olfactory Mean-Field Centroid Collapse (`snitz_2013`, `CC-BY-4.0`, `n=360` raw pairs [`257` raw zero-overlap] / `n=350` Dragon-descriptor-matched pairs [`250` zero-overlap]):**
   - **Textbook Linear Additive Pairwise Baseline** ($-\bar{d}_{\text{pair}}(A,B) = -\frac{1}{|A||B|}\sum_{a\in A,b\in B}\|z_a - z_b\|_2$ over standardized Dragon physicochemical descriptors): **`r = +0.2234` (`R² = 0.0499`, `z = +3.98`)** across all 350 descriptor-matched pairs — and collapses to pure noise on the **250 zero-overlap chemically disjoint mixtures** (**`r = +0.0773`, `z = +1.08`, N.S.**).
   - **Non-Additive Centroid / Angular Collapse Operator** ($-\angle(\bar{z}_A, \bar{z}_B)$): leaps **`6.60×` in $R^2$** to **`r = +0.5737` (`R² = 0.3292`, `z = +9.91σ`)**!
   - **Zero-Overlap Olfactory-White Convergence Signature (persisted in `raw_disjoint_cardinality_buckets` of `psychophysics_residual_results.json`):** Across the `257` raw zero-overlap pairs of `snitz_behavior.csv` (using exact experimental mixture cardinalities before descriptor filtering), mean human similarity drops from **`38.44 ± 15.72`** for `(1,1)` (`n=77`) to **`24.88 ± 7.60`** for unbalanced `(1,20)` (`n=8`) and then **surges to `54.74 ± 5.89` for `(30,30)` (`n=4`)** (with intermediate `(10,10)=30.98`, `(20,20)=40.64`, `(40,40)=53.37`) — matching **`r = +0.3462` (`z = +5.85σ`)** for pure minimum-cardinality $\min(|A|,|B|)$ across the `250` descriptor-matched zero-overlap pairs!
2. **Umami Cooperative Allosteric Clamp (`hT1R1/T1R3` — Zhang et al. 2008 *PNAS* Fig. 2C & 5E + Yamaguchi 1967):**
   - IMP alone elicits near-zero receptor response ($R(0, v) \approx 0$), so any additive model predicts $R_{\text{add}}(u,v) = R(u,0)$.
   - Empirical human receptor kinetics show IMP acts as a **Venus-flytrap conformational clamp** shifting glutamate $\text{EC}_{50}$ from **`3.2 → 0.9 → 0.2 mM`** at `0, 0.1, 1.0 mM IMP` (`16×` boost in chimeric `hT1R1-2/rT1R3`) and **`1.3 → 0.02 mM`** (**`65×` affinity boost**) in wild-type `hT1R1/T1R3`!
   - The resulting super-additive residual $\Delta_{\text{syn}}(u,v) = R(u,v) - R(u,0) - R(0,v)$ peaks at **`+0.7793`** (at $u^* = \sqrt{1.3 \times 0.02} = 0.1612\text{ mM}$: **`8.06×` the additive prediction!**), and **`98.76%` (`0.9876`)** of the chimeric synergy matrix variance is captured by a **rank-1 bilinear outer product** $\gamma\,\psi_1(u)\psi_2(v)$ (mirroring Yamaguchi's empirical $y = u + 1218\,uv$ in $\text{g/100 mL}$)!

### 2.5 Axiom 4 — Two-Sided Bi-Lipschitz Structural Discontinuities (`keller_2016`, `CC-BY-4.0`)

Across all **`106,030` molecule pairs** among `461` strongly smelled Keller odorants (`intensity >= 25`), using **count-weighted multiset 3-gram Tanimoto distance** $d_{\text{chem}}$ (preventing set-deduplication artifacts such as sorbitol vs glycerol) versus human 20-descriptor cosine distance $d_{\text{perc}}$:

- **Smooth Structure-Odor Baseline Failure:** Global Pearson $r(d_{\text{chem}}, d_{\text{perc}}) = \mathbf{+0.1020}$ (**`R² = 0.0104`** — smooth 2D molecular distance misses `99%` of perceptual distance variance!).
- **Empirical Human Noise Floor (Odd- vs Even-Subject Split-Half across all 480 molecules):** Split-half median `d_cos = 0.1453` (`mean = 0.1710`) $\implies$ estimated full-sample noise floor **`d_cos ≈ 0.0727`**.
- **Upper Lipschitz Blow-Up (Exact 2D Stereoisomers & Activity Cliffs):**
  - Among the 4 exact 2D-identical stereoisomer pairs (`d_chem_2D = 0.0`): **`DL-Phenylalanine` vs `L-Phenylalanine`** jumps by `d_cos = 0.2182` (**`3.00×`** the full-sample noise floor!) and **`geranyl acetate` vs `Neryl acetate`** by `0.1165` (`1.60×`), whereas `geraniol/Nerol` (`0.0628`, `0.86×`) and `D-Camphor/Camphor` (`0.0552`, `0.76×`) sit inside the panel noise floor (honest Law-3 discrimination!).
  - **`59` extreme structural activity cliffs** ($d_{\text{chem}} \le 0.25, d_{\text{perc}} \ge 0.45$, >`6×` noise floor!): led by `Methyl caprylate / Octanoic acid` (`d_chem=0.083, d_perc=0.627`), `Methyl heptanoate / Heptanoic Acid` (`0.091, 0.624`), and `methyl caproate / caproic acid` (`0.100, 0.572`) — a single methyl esterification flips fruity ester to rancid/sweaty acid!
- **Lower Co-Lipschitz Collapse (Disjoint Metamers & `MUSKY` Equivalence Class):**
  - **`192` completely chemically disjoint perceptual twins** ($d_{\text{chem}} \ge 0.85, d_{\text{perc}} \le 0.04$ — *below* the human noise floor despite zero shared 3-grams!), led by `anisole / 3-pentanol` (`d_chem=1.000, d_perc=0.011`), `anisole / Iodoform` (`1.000, 0.016`), and `Benzyl ether / delta-Decalactone` (`1.000, 0.018`).
  - **Top-12 `MUSKY` Perceptual Equivalence Class** vs 200 random 12-molecule draws: mean chemical distance **`0.8290`** vs random null `0.8371 ± 0.0391` (**`z_chem = -0.21`**, chemically indistinguishable from completely unrelated molecules!), while perceptual cosine distance collapses from `0.3077 ± 0.0433` down to **`0.1241`** (**`z_perc = -4.24σ`**)!

---

## 3. Formulaic Capture $\to$ Coordinate-Free Axiom System & Live Pure-`Init` Lean `4.36.0` Formalization

### 3.1 Minimal Coordinate-Free Axiom System: **Hodge-Snowflake-Synergy Perceptual Space**

Distilling the three statistically surviving non-textbook residuals (`Ax 2a`, `Ax 2b`, `Ax 3`) into a minimal, coordinate-free algebraic structure over a stimulus space $V$ and an ordered commutative ring $R$:

1. **Hodge-Quasimetric Dissimilarity $(V, D)$:** Any directed dissimilarity $D : V \times V \to R$ splits uniquely (up to factor 2) into a symmetric metric kernel $S(x,y) = D(x,y) + D(y,x)$ and a skew-symmetric 1-cochain $A(x,y) = D(x,y) - D(y,x)$, with **signed 3-cycle holonomy** $H_D(x,y,z) := (\delta_1 A)(x,y,z) = A(x,y) + A(y,z) + A(z,x)$.
   - **Axiom HQ-1 (Gauge Invariance of Holonomy / Tversky Kernel):** $\delta_1(\delta_0 \phi) \equiv 0$, so $H_{D + \delta_0 \phi} = H_D$. Any Tversky prominence shift is a pure gauge transformation with zero holonomy.
   - **Axiom HQ-2 (Non-Integrable Cyclic Transport):** $\exists (x, y, z) \in V^3,\; H_D(x, y, z) \neq 0$, generated canonically by a skew-symmetric **symplectic 2-form** $\omega(u, v) = u^\top J v$ ($J^\top = -J$) whose 3-cycle holonomy equals $2 \cdot \text{Area}_{\text{signed}}(\triangle uvw)$.
   - **Axiom HQ-3 (Finite Discrete Helmholtz-Hodge Splitting on $K_n$):** $n A = n A_{\text{grad}} \oplus C$ where $n A_{\text{grad}} = \delta_0(n\phi)$, $\sum_y C(x,y) = 0$ (divergence-free), $\langle n A_{\text{grad}}, C \rangle_F = 0$, and $\delta_1 C = n\,\delta_1 A$.
2. **Snowflake Sub-Additivity Axiom (Non-Riemannian Metric Compression):** The symmetric kernel obeys strict concavity along ordered geodesics: $d_{\text{sym}}(x, z) = f(|g(z) - g(x)|)$ with $f(p+q) < f(p) + f(q)$ for $p,q > 0$ (canonically $f(t) = t^\beta, \beta \in (0,1)$), strictly obstructing every 1D Riemannian arc-length metric.
3. **Cooperative Bilinear Synergy Axiom (Allosteric Clamp):** Composition of orthogonal agonist/modulator channels $(u, v)$ carries a non-vanishing discrete mixed curvature $\Delta_{11} R := R(1,1) - R(1,0) - R(0,1) + R(0,0) = \gamma \neq 0$ (canonically $R(u,v) = u + \gamma u v$ or $u / (K_u/(1+\alpha v/K_v) + u)$), obstructing every additive separable law $f(u) + g(v)$.

### 3.2 Live-Verified Pure-`Init` Lean `4.36.0` Certificate (`25` Public Theorems = `18` Domain + `7` `listSum_*`, `373` LOC, `leanchecker --fresh RC=0`)

Shipped standalone Pure-`Init` Lean `4.36.0` package in [`lean/QuasimetricHolonomy.lean`](lean/QuasimetricHolonomy.lean) (`373` LOC, `sha256: 888410dcf874dbdfcc1d5902bfd179fd283616a4052542ef67a397a34c803285`) paired with [`lean/VerifyAxioms.lean`](lean/VerifyAxioms.lean) (`25/25` 1:1 `#print axioms` parity), [`lean/lakefile.toml`](lean/lakefile.toml), [`lean/lake-manifest.json`](lean/lake-manifest.json) (`packages: []`), and [`lean/lean-toolchain`](lean/lean-toolchain) (`leanprover/lean4:v4.36.0`). Verified live via `verify_inverse_psychophysics.py --live-lean --self-test` in an isolated temporary directory (`lake build` `RC=0`, `leanchecker --fresh QuasimetricHolonomy` `RC=0`, `leanchecker --fresh VerifyAxioms` `RC=0`, `0` warnings, `0` `sorry`/`admit`/`axiom`/`opaque`/`unsafe`/`partial`/`native_decide`/`funext`/`grind`/`Classical.choice`):

- **Exact Kernel Axiom Profile (`VerifyAxioms.lean`):** `1` literal `[]` (`listSum_zero`), `1` `[propext]` (`listSum_mul_left`), and `23` `[propext, Quot.sound]` — **`0` `Classical.choice`**, **`0` `funext`** (eliminated via private constructive lemma `listSum_congr`).
- **Complete Public Theorem Inventory (`25` Public Theorems = `18` Domain + `7` `listSum_*` Lemmas):**
  1. **Quasimetric Splitting & Tversky Holonomy Obstruction (`8` domain):** `skewPart_antisym`, `skewPart_diag`, `symPart_comm`, `decompose_twice`, `holonomy3_eq_delta1_skew`, `delta1_delta0_eq_zero`, `tversky_holonomy_zero`, `nonzero_holonomy_obstructs_tversky`.
  2. **Canonical Symplectic 2-Form Witness (`2` domain):** `sympForm_holonomy_eq_twice_area`, `sympForm_not_tversky`.
  3. **Finite-List Algebraic Helper Lemmas (`7` `listSum_*` + `1` private `listSum_congr`):** `listSum_add`, `listSum_sub`, `listSum_const`, `listSum_mul_left`, `listSum_zero`, `listSum_swap`, `listSum_neg`.
  4. **Finite Discrete Helmholtz-Hodge Decomposition on $K_n$ (`5` domain):** `skew_double_sum_zero`, `scaledCurl_div_free`, `scaledCurl_antisym`, `scaledCurl_delta1`, `hodge_grad_curl_orthogonal`.
  5. **Cooperative Bilinear Synergy & 1D Sub-Additive Metric Obstructions (`3` domain):** `coopBilinear_mixed_diff`, `coopBilinear_obstructs_additive`, `strict_subadditive_obstructs_riemannian_1d`.

*(Complete verbatim source lives in [`lean/QuasimetricHolonomy.lean`](lean/QuasimetricHolonomy.lean), with all `25` public statement signatures statically pinned and live kernel-checked by [`verify_inverse_psychophysics.py`](verify_inverse_psychophysics.py).)*

---

## 4. Neural Network Transfer Test (`EXP-PSYCHOPHYSICS-NN-TRANSFER`) & Live CPU Micro-Pilot

### 4.1 Organism-Discovered Drop-In Attention Operator: **Hodge-Curl + Snowflake Attention**

Standard Transformer attention computes unconstrained bilinear logits $L_{ij} = \frac{1}{\sqrt{d}} q_i^\top k_j$, conflating symmetric similarity, scalar token-salience bias, and directional transport while lacking explicit sub-additive distance compression; conversely, metric/RoPE-symmetric kernels force $\delta_1 A \equiv 0$ (mathematically obstructed from cyclic state tracking!). Translating our three surviving psychophysical axioms yields a **drop-in, parameter-matched orthogonal decomposition head**:

$$L^{\text{Hodge-Snow}}_{ij} = \underbrace{-\alpha\,\bigl\|W_m(x_i - x_j)\bigr\|_2^{\beta}}_{\substack{\text{Bujack Snowflake Metric} \\ \beta \in (0, 1] \text{ (empirical init } 0.55)}} + \underbrace{\bigl(\phi(x_j) - \phi(x_i)\bigr)}_{\substack{\text{Tversky 0-Coboundary} \\ \delta_0 \phi,\; \delta_1 = 0}} + \underbrace{\frac{1}{\sqrt{2r}}\,(U x_i)^\top J_{2r}\,(U x_j)}_{\substack{\text{Rothkopf Symplectic Curl} \\ J_{2r} = \text{diag}\binom{0\;\;\,1}{-1\;\,0},\; \delta_1 \neq 0}}$$

where $J_{2r}^\top = -J_{2r}$ is the fixed canonical symplectic matrix (costing **zero** extra parameters!) guaranteeing pure skew-symmetry ($L_{\text{curl}}^\top = -L_{\text{curl}}$) and non-zero 3-cycle holonomy proportional to signed triangle area in the $2r$-dimensional phase plane. For feed-forward / cross-channel mixing, the **T1R1/T1R3 Allosteric Clamp Gate** complements SwiGLU with explicit agonist-modulator affinity scaling:
$$\text{AllostericGate}(x) = \frac{u(x)\,\bigl(1 + \gamma\,\text{softplus}(v(x))\bigr)}{K + |u(x)|\,\bigl(1 + \gamma\,\text{softplus}(v(x))\bigr)}, \qquad u(x) = W_u x,\; v(x) = W_v x.$$

### 4.2 Live 5-Seed Parameter-Matched Synthetic Benchmark Check (Decoupled Non-Arm-4 Generator, `0` GPU)

Inside Module 5 of [`probe_psychophysics_residual.py`](probe_psychophysics_residual.py), we executed a controlled **5-seed (`seeds = 0..4`), exact `36`-parameter (`0.0%` param mismatch)** CPU synthetic benchmark check comparing 4 operator heads on two non-biological tasks (`d=6`, `n_train=180`, `n_test=120`, identical SGD schedule):
- **Task A (Decoupled Cyclic Phase-Transport — Non-Arm-4 Generator):** To avoid functional-form circularity with Arm 4, none of the three target components belongs to Arm 4's parametric class: radial decay uses a non-power-law concave logarithmic law $-1.5 \ln(1 + \|x-y\|_2)$, drift uses nonlinear saturating $1.5 \tanh(0.6\,w^\top(y-x))$, and cyclic transport uses a radially damped rank-4 skew-symmetric rotational field $(x^\top J_4 y)/(1 + 0.15\|x-y\|_2)$ (while Arm 4 has only rank-2 symplectic capacity and freezes $\beta=0.55$ directly from LANL/Color Module 2b).
- **Task B (Symmetric Euclidean Control):** Pure symmetric distance $-\|x_i - x_j\|_2$ (zero gradient, zero curl — explicitly testing the frozen-$\beta=0.55$ trade-off against symmetric baselines).

| Operator Arm (Exact `36` Params Each, `d=6`) | Param Split | Task A: Decoupled Cyclic Transport Test MSE (`mean ± sd`, 5 seeds) | Task B: Symmetric Control Test MSE (`mean ± sd`, 5 seeds) | Arm 4 Paired Wins (vs Arm) |
|---|---|---|---|---|
| **Arm 1:** Symmetric Metric ($-\|W(x-y)\|_2$) | $6\times 6 = 36$ | `3.5921 ± 2.3732` (obstructed: $\delta_1 \equiv 0$) | **`0.0032 ± 0.0002`** (oracle match) | Task A: **`5/5`** (`7.83×`), Task B: **`0/5`** (`0.0075×`) |
| **Arm 2:** Metric + Tversky Gradient ($-\|W_5(x-y)\|_2 + g^\top(y-x)$) | $5\times 6 + 6 = 36$ | `4.7624 ± 4.9407` (obstructed: $\delta_1 \equiv 0$) | `0.1760 ± 0.0226` | Task A: **`5/5`** (`10.39×`), Task B: **`0/5`** (`0.412×`) |
| **Arm 3:** Standard Bilinear Attention ($x^\top W_q^\top W_k y$) | $3\times 6 + 3\times 6 = 36$ | `5.6152 ± 0.8686` | `8.9253 ± 1.1639` (fails radial geometry) | Task A: **`5/5`** (`12.25×`), Task B: **`5/5`** (`20.89×`) |
| **Arm 4 (Organism-Discovered):** **Hodge-Curl + Snowflake ($\beta=0.55$)** | $3\times 6 + 6 + 2\times 6 = 36$ | **`0.4585 ± 0.3131`** (`[0.3096, 0.4132, 0.2084, 1.0710, 0.2900]`) | `0.4272 ± 0.0512` (beats Arm 3; trails Arm 1 & Arm 2) | **Specification-matched synthetic check** |

*Honest Law-3 Scope Disclosure:* Module 5 is a **specification-matched synthetic benchmark check** (not a claim of full Transformer transfer). Even with all three target components decoupled from Arm 4's parametric form and $\beta=0.55$ imported without tuning from Module 2b, Arm 4 beats all three baselines on `5/5` seeds on cyclic transport (`0.4585` vs `3.5921` / `4.7624` / `5.6152`). Conversely, on pure Euclidean symmetric control (`Task B`), Arm 1 (`0.0032`) and Arm 2 (`0.1760`) both beat Arm 4 (`0.4272`, `0/5` wins) because Arm 4 freezes $\beta=0.55$ rather than learning $\beta \in (0,1]$; Arm 4 outperforms only bilinear `Arm 3` (`8.9253`) on Task B. Full neural transfer requires running the preregistered Transformer benchmark (`EXP-PSYCHOPHYSICS-NN-TRANSFER`) below with learnable $\beta_h \in (0,1]$.

### 4.3 Full-Scale Transformer Benchmark Specification (`EXP-PSYCHOPHYSICS-NN-TRANSFER`)

- **Target Non-Biological Benchmarks (Zero Biological Leakage):**
  1. **Directed Non-Transitive Graph & Tournament Reasoning** (cyclic dominance / rock-paper-scissors / directed shortest-path holonomy on synthetic Erdos-Renyi & Cayley digraphs, $N \in \{32, 64\}$),
  2. **Algorithmic Group / Finite-State Automaton Tracking** ($S_5$ / $A_5$ permutation composition & non-commutative modular state tracking, where cyclic order matters and $\delta_1 A \neq 0$ tracks non-commutativity),
  3. **Standard Autoregressive Language Modeling Control** (WikiText-2 / TinyStories `~15M`-param Transformer, exact parameter budget $\le \pm 0.5\%$, `seeds=0..7`, measuring BPB + held-out long-range copying accuracy).
- **Controlled Parameter-Matched Arms (`4` layers, `d_model=256`, `8` heads):**
  - **Baseline 1:** Standard Multi-Head Softmax $QK^\top$ + RoPE + SwiGLU.
  - **Baseline 2:** Metric + Tversky Gradient Attention ($\delta_1 \equiv 0$, negative control isolating curl!).
  - **Treatment A:** **Hodge-Curl + Snowflake Attention** (4 standard heads + 4 Hodge-Snowflake heads with learnable $\beta_h \in (0,1]$ and explicit $U_h J U_h^\top$ symplectic curl, matched exact parameter count via reduced `d_m` per head).
  - **Treatment B:** Treatment A + **T1R1/T1R3 Allosteric Clamp Gate** replacing half of SwiGLU channels.
- **Pass/Fail Falsification Gate (`Law 3`):** Treatment A must beat **both** Baseline 1 and Baseline 2 on $\ge 7/8$ seeds on Tasks 1–2 (exact two-sided Wilcoxon $p < 0.05$ requires $n \ge 6$, since the $n=5$ floor is $2/2^5 = 0.0625$) with **$\le 0.5\%$ BPB regression** (or net win!) on Task 3 control.

---

## 5. Turn-0 Domain-Stripped Interposition Audit (`Protocol-19` / `Gate-28` + `Protocol-16`)

Executed via `python3 -I -B tools/portal_ingest_interpose.py` on domain-stripped mathematical primitives, producing archived expedition interposition receipt `INTERPOSE_INVERSE_PSYCHOPHYSICS.json` (**`6/7` active pillars hit**, **`8/8` `EXACT_OPERATOR_VERIFIED` RAG hits**). Applying **Law 5** rigorously separates verified algebraic/operator isomorphisms from lexical false bridges:

| Candidate Bridge Target | Interposition Pillar / RAG Node | Exact Mathematical Operator / Obstruction | Law-5 Verdict |
|---|---|---|---|
| **`Hodge-MoE` & Study S43 (`$S^2$ Discrete Hodge`, `portal:P055`) + `Foundation-0/math0`** | `pure_math_formal` (`score=7`: `hodge`, `coboundaries`, `cocycle`, `cohomology`, `lean 4`) | **EXACT ISOMORPHISM:** Simplicial cochain complex $C^0 \xrightarrow{\delta_0} C^1 \xrightarrow{\delta_1} C^2$, $\delta_1 \circ \delta_0 = 0$, orthogonal splitting $A = A_{\text{grad}} \oplus A_{\text{curl}}$ formally proved in Pure-`Init` Lean `4.36.0` (`hodge_grad_curl_orthogonal`). Directly grounds curl-routed Mixture-of-Experts / attention heads! | **EXACT-OPERATOR BRIDGE (ACCEPT)** |
| **`GaugeShadow` / Study S76 (`Loop-Schur Holonomy`) / Study S26 (`Counterfactual World-Model Holonomy`) / `HoloSphere` (`SU(2)` Holonomy) / Study S129 (`Gate-09 Rewrite Holonomy`)** | `architecture_silicon` (`holonomy`) + RAG #1, #2, #4, #6 (`EXACT_OPERATOR_VERIFIED`) | **EXACT ISOMORPHISM:** Discrete gauge curvature $\delta_1 A$ is **strictly gauge-invariant** under arbitrary scalar node-potential re-gauging $A \mapsto A + \delta_0 \psi$ (`delta1_delta0_eq_zero`), measuring exact non-integrable loop transport around closed 3-cycles (abelian $\mathbb{R}$-bundle counterpart of `HoloSphere`'s non-abelian `SU(2)` holonomy!). | **EXACT-OPERATOR BRIDGE (ACCEPT)** |
| **`Study S102` / `portal:P109` (`Drosophila MaleCNS v1.0` Signed Connectome Triads & Pfaffian)** | `bio_connectome` (`score=2`: `signed_connectome_topology`) | **EXACT ISOMORPHISM:** Directed reciprocity breakdown $A_{ij} = \frac{1}{2}(W_{ij} - W_{ji})$, signed 3-node triad curl $\delta_1 A$, and low-rank skew-symmetric symplectic/Pfaffian decomposition $U J U^\top$ (paired singular values $\sigma_{2k-1} = \sigma_{2k}$) share the identical linear-algebraic operator on directed organism graphs! | **EXACT-OPERATOR BRIDGE (ACCEPT)** |
| **`Foundation-0/bayt-al-hikma` (`Protocol-16` Historical Heritage)** | `historical_heritage` (`score=0` on stripped text; explicit `Protocol-16` primary check) | **PARTIAL EXACT PRECURSOR / MIXED:** (a) **Al-Kindi** (*De Gradibus*, 9th c.) derived the multiplicative-to-additive psychophysical homomorphism $S \propto \log(C/C_0)$ — our `Ax 2b` snowflake metric ($t^{0.55}$) and `Ax 3` bilinear clamp ($u + \gamma uv$) provide exact **obstructions** showing where organism perception breaks Al-Kindi/Weber-Fechner log-additivity; (b) **Ibn al-Haytham** (*Kitab al-Manazir*, 1021) originated comparative triad luminance judgments (experimental lineage of LANL/Bujack triads). **REJECT** any claim equating humoral compounding with T1R1/T1R3 GPCR kinetics (analogy only). | **PRECURSOR OBSTRUCTION ONLY (GUARDED)** |
| **`Foundation-0/incentre-lattices` (`E_8` Sphere Packing & Coprime Divisors)** | `pure_math_formal` archive anchor | **NO OPERATOR ISOMORPHISM:** Perceptual equivalence-class collapse (`MUSKY` twins) shares only informal "codebook/packing" language with exact integer lattice sphere packing ($E_8$/incentre). | **LAW-5 FALSE-BRIDGE REJECT** |
| **`Moissanite-Labs/siliquant` & `weft` (`convex_covering_packing`)** | `optimization_quantization` (`score=3`) | **NO OPERATOR ISOMORPHISM:** Bi-Lipschitz failure in `keller_2016` does not map onto weight-quantization codebooks or John-ellipsoid whitening. | **LAW-5 FALSE-BRIDGE REJECT** |
| **`Study S113`, `Study S120` ($\mathbb{Q}(\sqrt{5})$), `Study S138` (Fractals), `Study S147` (Universal Invariants), `physical_engineering` (`optifab`)** | RAG #3, #5, #7, #8 & `physical_engineering` (`score=1`) | Surfaced solely by lexical overlap on `symplectic` / `concave` / `holonomy`; zero shared operator structure with psychophysical response matrices. | **LAW-5 FALSE-BRIDGE REJECT** |
| **Uncontrolled Hyperbolic $\mathbb{H}^3$ Attention from `keller_2016`** | N/A (self-audit) | Falsified by Law-3 column-shuffled null (`+1.59%` real vs `+14.18%` shuffled null). | **LAW-3 + LAW-5 REJECT** |

---

## 6. Verification & Constraint Compliance Receipt

- **Zero GPU Touch (`K-06`):** Every command ran with `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1` on CPU.
- **Data Integrity & Reproducibility:** [`probe_psychophysics_residual.py`](probe_psychophysics_residual.py) resolves datasets via `--data-dir` / `$PSYCHOPHYSICS_DATA_DIR` / `./data`, fail-closed verifies all 8 pinned SHA-256 digests (`O_NOFOLLOW`), and writes deterministic `allow_nan=False`, `-0.0`-free [`psychophysics_residual_results.json`](psychophysics_residual_results.json) cleanly under `python3 -W error -I -B` (`0` warnings, `0` bare `assert`s, exit `0`).
- **Independent Verification (`3x -I` + Live Lean `4.36.0`):** [`verify_inverse_psychophysics.py`](verify_inverse_psychophysics.py) `--live-lean --self-test` verifies `24/24` R5 negative controls, exact `25/25` statement signatures + `VerifyAxioms.lean` 1:1 parity, isolated temp-dir `lake build` + `leanchecker --fresh RC=0` (`0` `.lake/` left in repo, `0` `Classical.choice`, `0` `funext`), deep 6-module JSON invariants, `SHA256SUMS`, and repo hygiene.
