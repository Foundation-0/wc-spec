# Submission (Simulated Staging Template — Round 03 Stage-3)

<!-- Keep <= 1 page and strictly synchronized with `simulated_submission/submission_ft_lean.yaml`.
Port 1:1 into `competition/SUBMISSION.md` + `competition/submission.yaml` on `<lead>/halo-private`. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-31B-it` (`extra.model`)
- Category (optimization tracks): `n/a`
- Reference row (optimization tracks): `n/a`
- Best-use tracks: `modal`, `nebius`, `white-circle`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-gemma` (descended from `2e91de0e3aab1387d608845ecc3ec119c7924775`)

## What changed and why

We specialize `google/gemma-4-31B-it` (`31.27B` dense BF16, `89.91M` = `0.2867%` LM-only LoRA trainable on `L10..L59`, `L0..9` frozen, `0` vision/audio) for contamination-proof Pure-`Init` Lean `4.36.0` theorem proving using our converged Stage-3 stack: zero-leak `/corpus_stage3/` (`8/8` shards verified, `0` AST / `0` 13-gram overlap across `9,026` trained statements), `GaugeWhitenedActGRA` post-NS Double-GS QR + `Weft` RMSNorm radial clamp, `rstation_p40` + `graph_init_guard` structured `K=2` diagnostic repair, hardened `AntiGoodhartGate` + `moduleData` zero-escape `#print axioms` audit (`153/153` passing proofs audited, `0` forbidden axioms), non-destructive `AntiDoomTacticGuard`, and server-free `R_lex` `OfflineGRPO` (`ReferenceMode.ADAPTERS_OFF`).

## Result

- Primary metric (`unseen Pure-Init Lean 4.36.0 pass@4`, percent, Round-03 `1` training run `seed=42` evaluated across `3` held-out benchmark-generation seeds `[42, 1337, 2026]`): **`12.50%` -> `36.67%`** (`15/120` -> `44/120`, `+24.17 pp`, unpaired Fisher `p = 1.0e-5`).
- Matched 1-turn greedy `pass@1`: **`5.83%` -> `33.33%`** (`7/120` -> `40/120`, `+27.50 pp`, `p < 1e-6`; Stage-3A SFT-only diag `42/120 = 35.0%`).
- 2-turn compiler-feedback `Riccati K=2 REPL`: **`16.67%` -> `44.17%`** (`20/120` -> `53/120`, `+27.50 pp`, `p = 3.0e-6`; combined `p@4 | K=2 = 55/120 = 45.83%`). Frontier reference `DeepSeek-V4.1-Flash` scores `50/120` (`41.7%`) in **1-turn direct `pass@1`** (unmatched turn/feedback budget vs `53/120` 2-turn `K=2 REPL`; matched 1-turn `pass@1` is `40/120` [SFT diag `42/120`]).
- General-capability retention (`12` neutral prompts, `477` tokens): **`0.00 pp`** top-1 drop (`60.59% -> 60.59%`, NLL `4.0316 -> 3.6016`).
- Per-tier `pass@4` (`30` tasks each, vs R02b zero-shot `pass@4`):
  - `T1 Nat/mod arithmetic`: `6.67%` -> `46.67%` (`2/30 -> 14/30`; `K=2 = 16/30`)
  - `T2 Constructive Int/QRat`: `16.67%` -> `0.00%` (`5/30 -> 0/30` regression; `K=2 = 1/30`)
  - `T3 List/tree/state induction`: `23.33%` -> `80.00%` (`7/30 -> 24/30`; `K=2 = 24/30`)
  - `T4 2x2 matrix/gauge lemmas`: `3.33%` -> `20.00%` (`1/30 -> 6/30`; `K=2 = 12/30`)

## How to reproduce

```bash
halo launch grpo/offline --config simulated_submission/recipes/ft_gemma_lean_offline_grpo.yaml --seed 42 --report_to=none
```

Target AWS training stage: `1` `H200` (`141GB`, `54.039 GB` free allocated VRAM headroom), SFT training `27.3 min` (`1,638.62s`), `0` external servers, `0` `pip` installs. Verify Round-03 ledger locally on CPU: `python3 -I -B experiments/round_03_gemma31b_stage3/verify.py`.

## What it builds on

- `https://github.com/whitecircle/halo` (`competition` branch `2e91de0e3aab1387d608845ecc3ec119c7924775`)
- `https://github.com/Foundation-0/ground0` (zero-leak Pure-`Init` Lean `4.36.0` corpus)

## Limits

- Round 03 reflects `1` SFT+GRPO training run (`seed=42`) evaluated across `3` held-out benchmark-generation seeds `[42, 1337, 2026]` (independent `3`-seed AWS training rerun pending before `final_review: true`).
- `G6` `AntiGoodhartGate` safely halted Stage-3B off-policy `OfflineGRPO` at Step 3 (`entropy = 0.0` on post-SFT memorized teacher rollouts; `42 -> 40` `pass@1`); `T2` regressed (`5 -> 0` `p@4`, `6 -> 1` `K=2`); Arm-2 Uniform LoRA control (`actgra_superiority_claimed = false`) and `G7` unguarded anti-doom control (`>= 3.0 pp` drop test) remain deferred to Round 04.

## AWS Top-5 3-Seed Retrain Checklist

- [x] `0` new `pip` / `uv pip` installs (`pyproject.toml` pinned; `--report_to=none`)
- [x] `< 10 MB` per file, `< 100 MB` total diff, `WEIGHTS=0` in git, `0` symlinks, `0` secrets, `final_review: false`
- [ ] Independent `3`-seed AWS retrain (`< 30 min` target per seed) + Round-04 on-policy GRPO + Arm-2 control before setting `final_review: true`
- [ ] Branch descended directly from `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`)

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
