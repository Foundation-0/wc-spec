# Submission (Simulated Staging Template)

<!-- Keep <= 1 page and strictly synchronized with `simulated_submission/submission_ft_lean.yaml`.
Port 1:1 into `competition/SUBMISSION.md` + `competition/submission.yaml` on `<lead>/halo-private`. -->

## Track

- Track: `ft-gemma` (candidate ablation: `ft-inkling`)
- Model: `google/gemma-4-E4B-it` (`extra.model`)
- Category (optimization tracks): `n/a`
- Reference row (optimization tracks): `n/a`
- Best-use tracks: `modal`, `nebius`, `white-circle`
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `ft-gemma` (descended from `2e91de0e3aab1387d608845ecc3ec119c7924775`)

## What changed and why

We specialize `google/gemma-4-E4B-it` inside `halo launch` for contamination-proof Pure-`Init` Lean `4.36.0` theorem proving using four modular, zero-dependency operators: `RLexOracle` (lexicographic `[0.05, 0.20]` partial compile tie-break strictly below `1.0` kernel-verified proofs, `14/14` `R1–R5` anti-cheat caught at `0.0`), server-free `OfflineGRPO` rollout packs (`ReferenceMode.ADAPTERS_OFF`), `ft`-only `PrefixHoistCache` on frozen early layers (`Δ = 0.0`), and `GaugeWhitenedLoRAHook` (`W_white` + `L15` Henrici + post-Newton-Schulz Double-GS QR + `Weft` RMSNorm radial clamp) paired with `Riccati` (`< phi^-1`) `K=2` adaptive halting.

## Result

- Headline (`unseen Pure-Init Lean 4.36.0 pass@4`, percent, Day-1 staging baseline): **`0.0%` -> `0.83%`** (`1/120`, `1x H100`, `seed=42`, `120` unseen tasks across seeds `42/1337/2026`; full `3`-seed `OfflineGRPO` numbers will update this block in the same commit as `submission_ft_lean.yaml`).
- `T1 Nat/mod arithmetic (30 tasks)`: `0.0%` -> `3.33%`
- `T2 Constructive Int/QRat (30 tasks)`: `0.0%` -> `0.0%`
- `T3 List/tree/state induction (30 tasks)`: `0.0%` -> `0.0%`
- `T4 2x2 matrix/gauge lemmas (30 tasks)`: `0.0%` -> `0.0%`

## How to reproduce

```bash
halo launch grpo/offline --config simulated_submission/recipes/ft_gemma_lean_offline_grpo.yaml --seed 42 --report_to=none
```

Needs `1` `H100` GPU and runs in `25` minutes with `0` external servers and `0` `pip` installs.

## What it builds on

- `https://github.com/whitecircle/halo` (`competition` branch `2e91de0e3aab1387d608845ecc3ec119c7924775`)
- `https://github.com/Foundation-0/ground0` (zero-leak Pure-`Init` Lean `4.36.0` corpus)

## Limits

Current manifest values reflect the Day-1 70-step open-loop SFT smoke run (`1` seed); full `3`-seed `OfflineGRPO`, 2-turn diagnostic repair lift, and general-capability retention checks must complete before setting `final_review: true`.

## AWS Top-5 3-Seed Retrain Checklist

- [ ] `0` new `pip` / `uv pip` installs (`pyproject.toml` pinned; `--report_to=none`)
- [ ] `< 30 min` cold setup + server-free `OfflineGRPO` (`0` live Lean/API servers during AWS retrain)
- [ ] `< 10 MB` per file, `< 100 MB` total diff, `0` symlinks, `0` secrets, `final_review: false` until final public push
- [ ] Branch descended directly from `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`)

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
