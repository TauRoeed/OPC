# P0-A2 — Equal data accounting (scaling path)

**Date.** 2026-11-23 (Europe/Rome).  
**Gate.** Must pass before Phase 1.

## Locked CLI pins (match legacy confirmatory)

```
--reward-data train --crossfit-folds 5
--val-size 20000 --shared-regression-size 50000
--nested-train-prefixes
--sampler random --select-weights clip:10 --learn-logit-scale
--slim --policy-transform linear
```

With `reward_data=train` + `crossfit_folds=5`, q-hat is fit on each size’s own training rows (K-fold), so DR does **not** get a fixed extra 50k `reg_data` subsidy. The `shared_regression_size` slice still exists in the logged pool for the external/baseline path but is not the Phase-1 q-hat source under these pins.

## Nested invariants (A1)

| Check | Requirement |
|---|---|
| One pool per `(seed, world)` | `reg + N_max + val` simulated once |
| Fixed val | identical `val_idx` across all N |
| Fixed reg partition | identical `reg_idx` across N (unused for q-hat under train+cf) |
| Nested train | `train_idx @ N_k` = prefix of `train_idx @ N_{k+1}` |
| Methods share splits | nll / opc / hybrid_seq_f0.5 read the same `LazyRegressionSplitCache` keys |

Unit tests: `tests/test_nested_train_prefixes.py` (3 passed).

## Hash dump (Phase 1 smoke)

On first Phase-1 seed, write to `run_meta.json`:

- `nested_train_prefixes: true`
- SHA1 of `train_idx` / `val_idx` / `reg_idx` per N
- `reward_data`, `crossfit_folds`, `code_commit`

**Smoke (2026-11-23).** `pytest tests/test_nested_train_prefixes.py` → **3/3 pass**.  
Offline A1 smoke on Phase‑1 settings (ml, seed=100, N∈{25k,100k,400k}, val=20k, reg=50k, R*γ=2): nested prefixes + fixed val/reg **OK**. Artifact: `phase0_a2_smoke_seed100.json`.

## Pass / fail

- **Pass.** Pins above + nested tests green + smoke hashes (`phase0_a2_smoke_seed100.json`).  
- **Fail.** Any method sees a different train/val set, or q-hat uses a larger private pool than N.
