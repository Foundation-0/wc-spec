# Study Report: `EXP-PURE-INIT-AXIOM-TOMOGRAPHY`

- **Study Directory:** `studies/pure_init_axiom_tomography/`
- **Toolchain:** `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` (`lean/lake-manifest.json` `"packages": []`, `0` Mathlib, `0` external deps)
- **Execution Envelope:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` local GPU, `0` writes in sibling `wc-spec` / `wc-opti` repos — read-only inspection only)
- **Portal 395 MIT Provenance:** Captured from public repo `lluiseriksson/nonabelian-su2-ade-ricci-curvature-chasms` at commit `007cf43d62244a113d215aadece0b5ced63dab90` (`private=false`, `license=MIT` verified via `gh api` at snapshot capture time via `src/run_rewriter_benchmarks.py --fetch-p395-gh`); verbatim local snapshots `data/p395_mit_LICENSE.txt` (`sha256:8d3e798f...`) and `data/p395_mit_source_snapshot.txt` (`sha256:f241d483...`) are shipped and re-verified offline by `src/verify_study.py --check` (no network calls during offline `--check`)
- **Overall Verdict:** **`PASS` (`5/5` Kill Gates `KG1..KG5` PASS in `STAGE1_VERDICT.json` under `--live-lean`)**

---

## 1. Headline Kernel Discoveries (Arm A: `180` Live Lean `4.36.0` Probes Across `18` Families)

All **`180/180`** distinct probes compiled cleanly (`RC=0`), passed isolated per-probe `leanchecker` (`180/180 RC=0`), passed single-pass from-scratch **`leanchecker --fresh TomoAllFreshCert` (`179/179` non-sorry probes `RC=0`, `100%` isolated-vs-batch `#print axioms` parity)**, had `0` static forbidden tokens on all `125` clean probes, and caught **`10/10 (100%)`** R5 adversarial controls (`0` escapes). Exact axiom-set histogram (`data/axiom_tomography_matrix.json`):
- **`125` Pure-`Init` clean:** `48` literal zero-axiom (`[]`), `18` `[propext]`-only, `58` `[propext, Quot.sound]`, and `1` `[Quot.sound]`-only (`p17_08_funext`).
- **`49` `Classical.choice` leaks:** `48` `[propext, Classical.choice, Quot.sound]` and `1` `[Classical.choice]`-only (`p18_01_r5_classical_choose`).
- **`5` `native_decide` compiler-trust leaks** (each emitting `<thm>._native.native_decide.ax_1_1`) and **`1` `sorryAx` R5 control** (`p18_08_r5_sorry_escape`).

### Five Kernel-Level Choice-Contagion Mechanisms Uncovered Live in Lean `4.36.0`

1. **`grind` Unconditional Choice Contamination (`10/10 = 100%`):** Every `grind` proof — even `True`, `1 + 1 = 2`, `(!(!b)) = b`, linear `Nat`/`Int`, and `BitVec 8` — emits `[propext, Classical.choice, Quot.sound]` (`Lean.Grind.CommRing.Stepwise.imp_1eq` + `@Classical.byContradiction`).
2. **`omega` Non-Atomic & `n`-ary Structure `injEq` Trap (Real `wc-spec` Discovery!):**
   - Atomic `Nat`/`Int`/`Fin` linear goals, `∨`, `¬`, `→`, `ite`, `Nat.div`/`mod`, `Int.ediv`, `Int.natAbs`, and `min`/`max` stay **100% choice-free** (`[propext, Quot.sound]`).
   - Bare `omega` on **any** `∧`, `↔` (in goal OR in hypothesis!), `¬(P → Q)`, or inner `∧` inside `∨` silently injects `Classical.choice`.
   - **Critical New Finding (`n ≥ 3`-field Struct Trap):** While `constructor <;> omega` fixes binary `P ∧ Q`, it **STILL leaks `Classical.choice` 100%** on `n ≥ 3`-way right-associated conjunctions such as 4-field `V4.mk.injEq` (`A ∧ B ∧ C ∧ D`), because one `constructor` splits only the outermost `∧` and leaves `B ∧ C ∧ D` for `omega`. **Exact Fix:** `repeat' constructor; all_goals omega` or `refine ⟨?_, ?_, ?_, ?_⟩ <;> omega` -> `[propext, Quot.sound]`.
3. **Core `Init` `Nat.instLawfulEqOrd`, `Int.instLawfulEqOrd` & `Int.instLinearOrderPackage` Choice Contagion:**
   - Live `#print axioms` inside `TomoAllFreshCert` (certified with `leanchecker --fresh RC=0` and recorded in `data/axiom_tomography_matrix.json` `init_choice_contagion_roots`, `8` roots total) confirmed **`Nat.instLawfulEqOrd`**, **`Int.instLawfulEqOrd`**, **`Int.instLinearOrderPackage`**, **`init_beq_int_type_rfl`** (`theorem init_beq_int_type_rfl (x : Int) : (x == x) = (x == x) := rfl`), **`List.filter_eq_nil_iff`**, and **`Lean.Grind.CommRing.Stepwise.imp_1eq`** all depend on `[propext, Classical.choice, Quot.sound]` (while `List.instDecidableMemOfLawfulBEq` and `Nat.beq_refl` depend only on `[propext]`).
   - Consequences:
     - **`by decide` on `2 ∈ [1, 2, 3]` (`List Nat`) and `(2 : Int) ∈ [1, 2, 3]` (`List Int`) silently leaks `Classical.choice`** (via `List.instDecidableMemOfLawfulBEq` -> `Nat/Int.instLawfulEqOrd`), whereas `by simp` (`List.mem_cons`) stays clean `[propext]` and `List.Mem` constructors yield `[]`. Meanwhile `true ∈ [false, true] := by decide` (`List Bool`) is clean `[propext]`.
     - **`by simp` on `(n == n) = true`, `[1,2,3,4].filter (· % 2 == 0) = [2,4]`, `(#[1,2,3,4].filter ...).size = 2`, and `xs.filter (fun _ => false) = []` silently leaks `Classical.choice`**. Concrete filters are cured to **zero axioms `[]`** by `rfl`/`decide`; `(n == n) = true` is cured to `[propext]` by `Nat.beq_refl n`; symbolic `filter (fun _ => false)` is cured to `[propext]` by structural `induction`.
     - **Statement-Level `BEq Int` Obstruction:** Verified directly by `init_beq_int_type_rfl`: in Lean `4.36.0`, `BEq Int` (`==` on `Int`) synthesizes via `Int.instLinearOrderPackage`, embedding `Classical.choice` into the **theorem type signature itself** even for a `rfl` proof. Pure-`Init` benchmarks must use `@decide (x = y) (Int.decEq x y)` or `x = y` instead of `(x == y)` on `Int`.
4. **`by_cases` & `simp` Non-Decidable Fallback:** `by_cases h : P` stays choice-free whenever Lean synthesizes `Decidable P` (`a ≤ b`, `0 ≤ x`, `n = 0`), leaking `Classical.choice` only when falling back to `Classical.propDecidable` (`P : Prop`, `f = g`, unbounded `∃`). Likewise, `simp` on `¬¬(a = b) ↔ a = b` is clean `[propext]`, whereas `¬¬P ↔ P` leaks `Classical.not_not`.
5. **`native_decide` Compiler Trust (`5/5` Flagged):** In Lean `4.36.0`, `native_decide` emits a per-theorem trusted-compiler axiom `<thm>._native.native_decide.ax_*` (classified `LEAK_NATIVE_DECIDE` alongside `Lean.ofReduceBool` / `Lean.trustCompiler`); replacing with `decide` yields literal **zero axioms `[]`**.

### Complete 18-Family Tomography Summary (`data/axiom_tomography_matrix.json`)

| Family | Probes | Pure-`Init` Clean | Zero-Axiom `[]` | `Classical.choice` | `native_decide` | `sorryAx` | `leanchecker` RC=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `omega_atomic_linear` | 10 | 10 | 0 | 0 | 0 | 0 | 10/10 |
| `omega_conjunction` | 10 | 4 | 1 | 6 | 0 | 0 | 10/10 |
| `omega_disjunction_iff_neg` | 10 | 6 | 1 | 4 | 0 | 0 | 10/10 |
| `omega_existential_ite` | 10 | 8 | 0 | 2 | 0 | 0 | 10/10 |
| `omega_div_mod_abs` | 10 | 8 | 0 | 2 | 0 | 0 | 10/10 |
| `grind_all_classes` | 10 | 0 | 0 | 10 | 0 | 0 | 10/10 |
| `decide_vs_native_decide` | 10 | 6 | 5 | 2 | 2 | 0 | 10/10 |
| `simp_vs_simp_only` | 10 | 7 | 0 | 3 | 0 | 0 | 10/10 |
| `split_and_cases` | 10 | 10 | 6 | 0 | 0 | 0 | 10/10 |
| `by_cases_vs_decidable_em` | 10 | 7 | 3 | 3 | 0 | 0 | 10/10 |
| `rcases_obtain_exfalso` | 10 | 9 | 7 | 1 | 0 | 0 | 10/10 |
| `list_and_filter` | 10 | 8 | 3 | 2 | 0 | 0 | 10/10 |
| `array_ops` | 10 | 9 | 7 | 1 | 0 | 0 | 10/10 |
| `qrat_arithmetic` | 10 | 8 | 1 | 2 | 0 | 0 | 10/10 |
| `fin_and_bv` | 10 | 8 | 4 | 2 | 0 | 0 | 10/10 |
| `prod_sigma_struct` | 10 | 7 | 4 | 3 | 0 | 0 | 10/10 |
| `core_term_and_ac_tactics` | 10 | 10 | 6 | 0 | 0 | 0 | 10/10 |
| `r5_adversarial_controls` | 10 | 0 (10/10 caught) | 0 | 6 | 3 | 1 | 10/10 |
| **TOTAL** | **180** | **125** | **48** | **49** | **5** | **1** | **180/180** |

---

## 2. Deterministic Zero-LLM `TAU`-Ladder Choice-Eliminator (Arm B)

`src/pure_init_rewriter.py` implements an ordered zero-LLM rewrite ladder (`T1` `omega`/n-ary `repeat' constructor`/ground `decide`; `T2` `by_cases`/`Classical.*` -> `Decidable`; `T3` `grind` -> `decide`/`rfl`/`omega` + **deterministic terminating Ordered-Monomial Ring Normalizer** via `Int.mul_add`/`add_mul`/`mul_sub`/`sub_mul`/`mul_assoc` + strictly oriented `mul_comm`/`mul_left_comm` + `omega`; `T4` `simp`/`decide` core-`Init` contagion fixes; `T5` `native_decide` -> `decide`) gated by strict lexer-based **Statement-Invariance** (`verify_statement_preserved` supporting depth-0 `let`/`have :=` inside theorem types and rejecting multi-declaration smuggling), static escape-hatch scan (`Classical.*`, `native_decide`, `sorry`, `axiom`, etc., including `s!"{...}"` interpolations), live `#print axioms`, and `leanchecker` (`--fresh` batch certified).

| Live Benchmark | Dataset / Scope | Infected Inputs | Rescued (Zero-LLM) | Upgraded to `[]` | Honest Refusals / Scope Notes | `leanchecker --fresh` |
|---|---|---:|---:|---:|---|---|
| **Held-Out 60** (`data/heldout_60_benchmark.json`) | 15 hazard families + 3 non-constructive controls | 60 (`57` tagged constructive + `3` NC) | **`56/57` (`98.2%`)** (`56/56 = 100%` proof-level) | **19** | `3/3` NC refused + `1` statement-level `Classical.propDecidable` (`h14_03`) refused (`0` stmt tampering) | **`RC=0`** (`56/56`) |
| **`wc-spec` Rounds 01–04** (`data/wcspec_live_rescue.json`) | Read-only scan of all 5 `round_01..04/results.json` (`17` aggregate histograms) + programmatic scan of `120` unseen eval signatures (`fresh_lean_gen.py`) | **`0`** recorded choice-only | **`0/0`** (honest) | 0 | All `120` eval signatures have `0 ∧ / 0 ∨ / 0 ↔`; `R1_FORBIDDEN_AXIOM <= R4_LEAN_COMPILE_ERROR` in all `17/17` histograms (`results.json` stores aggregate histograms rather than per-attempt proof texts) | N/A |
| **`wc-spec` Stage-4 Rollouts** (`data/wcspec_live_rescue.json`) | Read-only scan of `3,788` live DeepSeek/GLM verdicts (`_lean_verdict_cache.jsonl`) | **`15`** distinct compiling choice-only rollouts (`13` unique `V4.had4` tasks) | **`15/15` (`100.0%`)** | 0 | `15/15` (across `13` unique `V4.had4` tasks; `2` tasks had `2` distinct rollout proofs) had single `constructor <;> omega`; cured by `T1b` `repeat' constructor; all_goals omega` | **`RC=0`** (`15/15`) |
| **Portal 395 `MIT` Sample** (`data/p395_mit_sample_audit.json`) | `15` self-contained lemmas from verbatim MIT snapshot `data/p395_mit_source_snapshot.txt` (`lluiseriksson/nonabelian-su2-ade-ricci-curvature-chasms@007cf43d`) | `12` infected (`3` clean baseline) | **`12/12` (`100.0%`)** -> **`15/15` (`100.0%`)** Pure-`Init` | **6** | Fixing depth-0 `let :=` header splitting (`P1-10`) enabled `T3c_prefix_int_ring_norm` rescue of the 9-var deg-6 `3×3` determinant `su2_two_axis_det_zero` (`6` depth-0 `let` bindings in statement type) alongside `quad_form_schur_identity`, `k3_qa2_sos`, and `k3_lt_3_witness_certificate` | **`RC=0`** (`15/15`) |

---

## 3. Pure-`Init` Lean `4.36.0` Formalization (Arm C)

- **Files:** `lean/PureInitTomo.lean` (`91` theorems, `0` imports, `0` Mathlib, `0` `Classical.choice`, `0` `sorry`, `0` `native_decide`), `lean/VerifyAxioms.lean` (`#print axioms` on all `91/91` theorems), `lean/lakefile.toml`, `lean/lean-toolchain`, `lean/lake-manifest.json` (`"packages": []`), plus per-theorem live axiom snapshot `data/lean_formalization_axioms.json`.
- **Live Verification (`--live-lean`):** `lake build RC=0`, `lean -DwarningAsError=true RC=0`, `VerifyAxioms.lean RC=0`, **`leanchecker --fresh PureInitTomo RC=0`**, **`leanchecker --fresh VerifyAxioms RC=0`**.
- **Exact 4-Bucket Axiom Distribution Across All `91/91` Theorems (`data/lean_formalization_axioms.json`):** **`28` zero-axiom (`[]`)**, **`32` `[propext]`-only**, **`0` `[Quot.sound]`-only**, **`31` `[propext, Quot.sound]`**, **`0` forbidden axioms**.
- **Coverage & Honest Scope Disclosure:**
  1. **Section 1 (`30` thms):** Constructive `Decidable` closure algebra (`¬`, `∧`, `∨`, `→`, `↔`, `ite`, bounded `∀ i < n` / `∃ i < n`, constructive bounded De Morgan, `Nat`/`Int` trichotomy).
  2. **Section 2 (`27` thms — Abstract Model Scope):** Abstract finite-state / algebraic rank-lattice model of `AxiomKind`, `ProbeStatus`, and `runTauLadder` (termination, monotone rank decrease, `600`-unit lexicographic cliff, idempotence) together with propositional equality transport (`statement_invariance_soundness := h_inv ▸ h_cert` and `tau_rescue_cert_sound` bundling `Eq` transport with `isPureInitAxioms` list exclusion). **Scope note:** Section 2 formalizes the abstract rank algebra and `Eq` transport; it does **not** mechanize the Python syntax checker (`verify_statement_preserved`), `src/pure_init_rewriter.py`, `#print axioms`, or the `leanchecker` binary (those are verified empirically via live Lean `4.36.0`, unit/R5 tests, and mutation testing).
  3. **Section 3 (`34` thms):** `wc-spec` Round 06 Pure-`Init` arithmetic, `intAbs`, constructive `int_sq_nonneg`/`int_am_gm_two`, `Nat.div`/`Int.ediv`/`emod`, `QRat` trichotomy, 4-field `V4` extensionality & symbolic `v4_had4_involution_scale`, bounded `rangeSum`, and choice-free `Nat.beq_refl`/`Int.decEq`/`List.filter` fuel.

---

## 4. Drop-In `wc-spec` Round 06 Integration Hook

In `wc-spec`'s `lean_oracle.py` / `Riccati K=2` verifier loop, invoke `rescue_pure_init_proof` strictly as a **zero-LLM Stage-0 post-processor** whenever a candidate compiles (`lean_rc == 0`, `"sorryAx" not in observed_axioms`) and fails R1 solely due to `Classical.choice` or `native_decide`:

```python
from pure_init_rewriter import rescue_pure_init_proof

# Trigger only on compiling proofs failing R1 solely on forbidden axioms (0 LLM cost):
if verdict.compiled and "sorryAx" not in verdict.observed_axioms and verdict.forbidden_axioms:
    rescued = rescue_pure_init_proof(
        lean_decl=f"{task.theorem_signature} :=\n{candidate_proof}",
        prelude=task.prelude_code,
        prefer_zero_axioms=False,  # fast-stop on first leanchecker-verified Pure-Init fix
    )
    if rescued.rescued and rescued.statement_preserved and rescued.leanchecker_rc == 0:
        candidate_proof = rescued.rewritten_proof  # re-score through canonical R1-R5 oracle
```

Also enforce two Round 06 Stage-5 training/benchmark rules derived from Arm A:
1. Replace single `constructor <;> omega` with `repeat' constructor; all_goals omega` in all multi-field structure (`V4`, `Mat2`, `QRat`) teacher templates.
2. Ban `(x == y)` on `Int` inside Pure-`Init` theorem signatures (avoids `Int.instLinearOrderPackage` type-level `Classical.choice` contamination); use `Int.decEq` or propositional equality `=` instead.

---

## 5. Verification Gates & Complete Artifact SHA-256 Anchors (Arm D)

- **`3x -I` Parity:** `python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error` bit-identical PASS on `tests/test_pure_init_tomo.py` (`13/13` tests, `0` bare `assert`s, including live Lean `#print axioms` parsing and R5 tamper controls for every closed finding) and `src/verify_study.py --check` (offline static parity + full on-disk verdict self-consistency, explicitly disclosing `live_lean_executed=False`).
- **Live-Lean Verifier Parity:** `python3 -I -B src/verify_study.py --live-lean --check` executes isolated `lake build`, `-DwarningAsError=true`, `VerifyAxioms.lean`, and `leanchecker --fresh` on BOTH `PureInitTomo` and `VerifyAxioms`, confirming `strict_json_eq` parity with `STAGE1_VERDICT.json` (`KG1..KG5 = True`, `overall_pass = True`).
- **Mutation Testing (`aletheia mutate`):** `src/verify_study.py` killed **`255 / 255 = 100.0%`** (`0` survivors, `truncated=False`, `null_mutant=passed`).
- **Audit Check (`aletheia audit-check --safety-scan --lean-audit --allow-project-import PureInitTomo`):** **`PASS` (`0` findings across all `20` shipped files: `0` host paths, `0` secrets, `0` CRLF, `0` pycache/artifacts, `0` Lean static findings)**.
- **Shipped Artifact SHA-256 Digests (`STAGE1_VERDICT.json` anchors all `19/19` non-self files including `STUDY_REPORT.md`):**
  - `data/axiom_tomography_matrix.json`: `511909395b159d0044661f28383de5f0432c3a6360f571c86dc72fd3b5cb8420`
  - `data/heldout_60_benchmark.json`: `bf2893599e19509dec71cc4ed2dab498085ff3bf9dd43750924185a3d9c4fc78`
  - `data/lean_formalization_axioms.json`: `d323b265da74458a6839fd6f9690bc8ae6b48674b02d9ad3399ae129103d160f`
  - `data/p395_mit_LICENSE.txt`: `8d3e798f4830466f0423a0da6de27a3dc984ced874a609149e379e1d4dd69ca0`
  - `data/p395_mit_sample_audit.json`: `97631f3532e1ea19138ca1a41dc68fa7b4d36d8d943718651567c97f6ed0503b`
  - `data/p395_mit_source_snapshot.txt`: `f241d4833564741c8eb32c75cd404ee4e7d51b093721c67ae493703cbac968ba`
  - `data/wcspec_live_rescue.json`: `58c3af5a9f4555200b2753610111bd760e28d69b304d2fdd4c42af5c769fe362`
  - `lean/PureInitTomo.lean`: `8e5a905bde97113394848ee5008a9015e924b19af2161f80aeb8df69cd67bcf6`
  - `lean/VerifyAxioms.lean`: `c6db38fa939e3c3f8ecf01936ac984125b3507c34e8b9536cca09b64aa5c2f83`
  - `lean/lake-manifest.json`: `bba5bf67ce7cd51f8bf4450509066fff4c8f9815518eaf96e2ba2b0956e252d2`
  - `lean/lakefile.toml`: `af1b54b44293b5530b2cff1a741e8ceb1e7fb7022558ec036ae5dd7e41fa238c`
  - `lean/lean-toolchain`: `582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a`
  - `src/axiom_tomography.py`: `0b15faca709d7106ab37fb9fbef8a2fa3f388532178ae92c59794cc545f0c163`
  - `src/lean_kernel_utils.py`: `7762189558626d4d8f7b6cc5c9cd494d85592f06cbf6c75b14351a22a7b61094`
  - `src/pure_init_rewriter.py`: `ef7d7427d860eb7ca2e4e315f21a3c334515a5a748fecf6b391019127cee18d7`
  - `src/run_rewriter_benchmarks.py`: `49a4c0520718cec46aa8f7b33c0c57f47aec389703c3ac124df87c3d15f3d9be`
  - `src/verify_study.py`: `7799f9a80bf3907be09ab383b4b9faf681216585e3de52ee7e1980fb630ab5fb`
  - `tests/test_pure_init_tomo.py`: `55fea5a744fe3522194e9e781a79acc3a3e4671a40cf6cd31c760c19f536b82f`
