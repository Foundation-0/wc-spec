# Dec-04 Pure-`Init` Lean `4.36.0` Formal Governance & Minimum-Jerk Packages

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Three standalone Pure-`Init` Lean `4.36.0` formal proof packages (`30` theorems here + `25` in `dec04_inverse_psychophysics` = `55` total public theorems [`48` domain theorems + `7` `listSum_*` lemmas], `0` external Lake packages, `0` `Classical.choice`, `0` `sorry`/`axiom`/`native_decide`, `leanchecker --fresh RC=0`).

## Packages Included

| Subdirectory | Lean Module | Public Theorems | Kernel Axiom Profile (`#print axioms`) | Verifier |
| :--- | :--- | :---: | :--- | :--- |
| [`universal_jerk_conservation/`](universal_jerk_conservation/) | `UniversalJerkConservation.lean` | **`8`** | `1 []`, `7 [propext, Quot.sound]`, **`0` `Classical.choice`** (`grind` eliminated!) | `VerifyAxioms.lean` + `leanchecker --fresh` |
| [`sop12_zero_drop/`](sop12_zero_drop/) | `Sop12ZeroDrop.lean` | **`11`** | **`11/11` literal `[]`** (`0` `Classical.choice`, `0` `propext`, `0` `Quot.sound`) | `verify_sop12_formal.py --live-lean` |
| [`law2b_transform_rescue/`](law2b_transform_rescue/) | `Law2bTransformRescue.lean` | **`11`** | **`11/11` literal `[]`** (`0` `Classical.choice`, `0` `propext`, `0` `Quot.sound`) | `verify_law2b_formal.py --live-lean` |

## Local Live Lean `4.36.0` Verification
```bash
cd experiments/dec04_formal_governance_lean/universal_jerk_conservation && lake build && lake env leanchecker --fresh UniversalJerkConservation && lake env lean VerifyAxioms.lean
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_formal_governance_lean/sop12_zero_drop/verify_sop12_formal.py --live-lean --self-test
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_formal_governance_lean/law2b_transform_rescue/verify_law2b_formal.py --live-lean --self-test
```

*(Repo-hygiene provenance: `UniversalJerkConservation.lean` is bit-for-bit identical to permanent rescued study `1eb0640394b4433d7b4ca91e4b8be6dc075284f8ab860e0bf4ef06cf00b41975` [extracted from `UNIVERSAL_JERK_PROBE.md` L206-286 and upgraded to `0` `grind` / `0` `Classical.choice`]. `Sop12ZeroDrop.lean`, `Law2bTransformRescue.lean`, and their Python verifiers had comment-only internal policy tags sanitized for `scripts/check_submission_readiness.py` compliance with zero changes to Lean code, theorem statements, or proofs; canonical upstream SHAs are `a53e7d341087c4e2af2ebdf518eb40a797ec643ed638d80ad84443627d674885` and `1f23e61b1ad05390d05744d4d1b2684ead0a973ecded4e70b8164467e8786d63`. Exact staged digests are pinned in `SHA256SUMS`.)*
