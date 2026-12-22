# PROTOCOL DRAFT — DM soft-optimism correction (OPC vs DM triage)

**Status:** ran — **FAIL keep hyb002** (2026-12-12 Asia/Jerusalem)  
**Date:** 2026-12-12 (Asia/Jerusalem)  
**Goal:** Fix soft-SNIPS overrating of DM (root of OPC→DM misses), then evaluate **out-of-sample** across misspec (F) and noise (N).

## Locked menu

`{opc, dm}` only. NLL out of the OPE duel.

## Base triage (control)

`hybrid_ess_002`: per-arm use unclipped greedy SNIPS if ESS/N ≥ 0.02 else soft SNIPS (clip:10); argmax.

## Correction family (treatment)

DM soft optimism ≈ `max(0, soft − greedy)`. Fixes under test (observables only at deploy time):

1. **`hyb_dm_opt(λ)`** — when DM falls back to soft, replace score with `soft − λ·max(0, soft−ginf)`.
2. **`boot_lcb(c)`** — paired bootstrap on the (hybrid) score difference Δ = score_DM − score_OPC; ship DM iff `mean(Δ) − c·se(Δ) > 0`.
3. **`boot_p10`** — ship DM iff 10th percentile of bootstrap Δ > 0 (distribution-free one-sided).

## Primary estimand

Mean regret vs 3-arm oracle `{nll,opc,dm}` in pp: `100·(V★ − V_pick)`.

## Secondary

- hit2% vs best of `{opc,dm}`
- OPC→DM miss count / DM→OPC miss count
- Panel slices F (bias=none misspec) vs N (bias=high noise)

## Robustness (no peeking)

1. **Leave-one-cell-out:** tune `(λ)` or `(c)` on the other 11 cells by mean reg3; evaluate on held cell; pool OOS.
2. **Seed bootstrap CI:** 2000 resamples of the 120 rows (stratify by cell when possible) for mean reg3 of the locked rule.
3. **Pre-registered winner:** argmin OOS mean reg3 among `{hyb002, hyb_dm_opt, boot_lcb, boot_p10}`; soft SNIPS as reference.

## Grid

Same 12 cells × locked seeds as `run_snips_ship_rule.py` (120 runs). Retrain OPC+DM only.

## Decision rule for “works”

OOS mean reg3 ≤ hyb002 + 0.05 pp **and** OPC→DM misses strictly fewer than hyb002, else report tradeoff and keep hyb002.
