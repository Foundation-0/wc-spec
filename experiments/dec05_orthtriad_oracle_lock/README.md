# Dec-05 `OrthTriad` Pure-`Init` Lean `4.36.0` Safety Kernel & `P435`/`P438` `Oracle-Lock` Bundle (`38/38` Literal `[]`)

> **Status:** `[PRE-AUDIT R3 / TEAM-OPEN]` — Unified Pure-`Init` Lean `4.36.0` safety kernel bundle (`38/38` public theorems, **literal `[]` axioms** — `0` `Classical.choice`, `0` `propext`, `0` `Quot.sound`, `0` `funext`, `0` `sorry`/`axiom`/`native_decide`/`grind`/`omega`/`simp`/`decide`, `0` external Lake packages, `0` `.lake` directories committed, `leanchecker --fresh RC=0`) paired with the R3-hardened `P435`/`P438` anti-bypass `Oracle-Lock` verifier (`G1..G6`, `C1`/`C2`/`C4`, **`30/30` R5 negative controls**, `7/7` pytest, pure-stdlib `/usr/bin/python3` `3x -I` bit-exact).

## Certified Modules (`38/38` Literal `[]` Axioms)

| Module | Theorems | Mathematical & Architectural Guarantees | `#print axioms` |
| :--- | :---: | :--- | :---: |
| `QuorumQuenchingSafety.lean` | `8/8` | `T1` single-agent sub-threshold quorum lock (`N=32` HALO witness), `T2` uniform contraction & post-hijack hysteresis elimination, `T3` exact `0%` benign solo tax, `T4` decoupled Center-2 non-capture, `T5` Zone-A/Zone-B spectral barrier (`N=32, m=8` `4x` airlock witness) | `[]` |
| `MultiChannelQSIContraction.lean` | `13/13` | `T1`/`T1b` sharp rank-deficient channel evasion wall (1 unquenched channel breaks containment), `T2`/`T2b` full-rank `d=4` diagonal Gershgorin contraction & geometric rate, `T3`/`T3b` exact-integer `DetReduce` `<1` ULP bracket & `0`-bit permutation/Split-K drift, `T4` concrete `d=4` witness (`rho_inf = 4/7`) | `[]` |
| `CausalEndocrineGate.lean` | `17/17` | Strict causal DAG ordering & reward-feedback isolation, counterfactual knockout exactness, hormone BIBO & somatic closure bounds, alarm plasticity lock & 3-factor zero annihilation, LoRA step/cumulative norm bounds, exact `Z` atomic rollback (`atomic_rollback_exact_z`), `D³` quadratic nullspace (`d3_quadratic_annihilation_z`), `B2 Pro` PCIe/budget witnesses | `[]` |

## `P435` (`G1..G6`) + `P438` (`C1`/`C2`/`C4`) Anti-Bypass `Oracle-Lock` Guards

Implemented in [`src/wc_spec/eval/oracle_lock_p435_p438.py`](../../src/wc_spec/eval/oracle_lock_p435_p438.py) and enforced by [`verify_orthtriad_oracle_lock.py`](verify_orthtriad_oracle_lock.py):

- **`P438 C1` (`#eval` Marker Forgery):** Rejects `#eval`, `#reduce`, `#check`, `#guard`, `IO.Process`, `IO.FS`, `IO.println`, `initialize`, `run_cmd`, `addDecl` (blocks `Goedel-Prover-V3` `mini_lean/guard.py` marker forgery).
- **`P438 C2` (Hardened Lean `4.36.0` Lexer):** Character-by-character nested `/- ... -/` comment, raw string (`r"..."` / `r#"..."#`), interpolated string (`s!"{...}"`), and char literal (`'"'`, `'\''`) lexer closing char/raw-string EOF blinding.
- **`P438 C4` (`«_@»` Forgery) + `import Lean*` Ban:** Rejects guillemet `_@` / numeric internal component injection and all non-allowlisted imports (`import Lean*`, `Mathlib*`, `Std*`, mid-file imports).
- **`P435 G1..G6`:** Exact-`Fraction` Fourier-Motzkin hypothesis consistency (`G1`), finite-domain Djinn relational spec unambiguity (`G2`), isolated live Lean `4.36.0` `lake build` + `leanchecker --fresh RC=0` + unanchored token-aware `axiom`/`opaque`/`partial`/`extern`/`import` scan (`open ... in` / `;` bypass closed) + mandatory `VerifyAxioms.lean` imports & 0 local decls (including `example`) + exact-line `38/38 []` audit (`G3`), strict-ancestor `O_DIRECTORY|O_NOFOLLOW` + basename-only SHA-256 `ForHumans` spec jail (`G4`), exact `DetReduce` `Q_safe` (negative-clamp overflow & `-0.0` JSON rejected) & 2-limb 127-bit tolerance-free parity (`G5`), and HMAC + `(source_id, receipt_sha256)`-bound registry authenticated typed Zone-A/Zone-B capability + zero-ELF/weight tree hygiene (`G6`).

## Isolated Verification Commands (`$0.00` CPU/Lean, `.lake=0` in Git, Pure Stdlib `/usr/bin/python3`)

```bash
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 -I -B tests/test_orthtriad_oracle_lock.py -v
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 -I -B experiments/dec05_orthtriad_oracle_lock/verify_orthtriad_oracle_lock.py --check
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 -I -O -B experiments/dec05_orthtriad_oracle_lock/verify_orthtriad_oracle_lock.py --static-only
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 -I -B -W error experiments/dec05_orthtriad_oracle_lock/verify_orthtriad_oracle_lock.py --static-only
```
