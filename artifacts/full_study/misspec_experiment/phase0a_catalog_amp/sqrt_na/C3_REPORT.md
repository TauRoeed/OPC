# C3 catalog-amp Phase-0a report (`sqrt_na`)

**Status:** complete 2026-11-01. **Adopt `sqrt_na` as default: NO.**

## Decision gates

| ID | Result | Detail |
|---|---|---|
| A1 anime gap | **PASS** | ddp@0.5 2.69 → **5.14** (Δ=+2.45; ≥5.0) |
| A2 kuai unlock | **FAIL** | neither kuairand nor kuairec `pass_gates` |
| A3 ml sanity | **PASS** | ddp@0.5 identical 6.53 (amp=1) |
| A4 NC1 @ GO | **PASS** on ml; kuairec NC1 max‖ddp‖=0.75 at γ=0.5 | |

Strict analyzer `adopt_C3=false` (A2 fail + all-ds NC1). Mechanism still supported.

## R\* ddp / drift @ γ=0.5

| dataset | amp | full ddp | camp ddp | Δ | drift_max | G2 | G4 |
|---|---:|---:|---:|---:|---:|---|---|
| ml | 1.00 | 6.53 | 6.53 | 0 | 0.91 | Y | Y |
| anime | 1.75 | 2.69 | **5.14** | +2.45 | **1.56** | Y | N |
| kuairand | 1.46 | 3.31 | 4.92 | +1.61 | **1.63** | Y | N |
| kuairec | 1.73 | 5.19 | 8.99 | +3.80 | **3.07** | Y | N |

All non-ml cells: G1–G3 pass at γ≥0.5; **G4 logger drift** is the blocker.

## vs mlsize (C1)

| dataset | camp ddp / drift | mlsize ddp / drift |
|---|---|---|
| anime | 5.14 / **1.56** | 5.80 / **0.49** |
| kuairand | 4.92 / 1.63 | 4.39 / 0.91 |
| kuairec | 8.99 / 3.07 | 5.63 / 1.38 |

Shrinking the catalog recovers gap **without** G4 blow-up. Amplifying φ recovers gap but moves logger CTR.

## Reading

1. Global unit-sd dilution is real — louder φ restores projectable ΔΔ_proj.
2. `sqrt_na` (~1.5–1.75×) is too loud for G4 on large catalogs.
3. Next: `na_025` once (anime amp≈1.32); if G4 still fails → C2 (φ SD on logging support).
