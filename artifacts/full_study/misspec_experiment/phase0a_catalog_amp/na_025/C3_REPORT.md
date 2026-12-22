# C3 catalog-amp Phase-0a report (`na_025`)

**Status:** complete 2026-11-01. **Adopt `na_025`: NO.**  
**Next per protocol:** **C2** (normalize φ SD on logging support, not full catalog).

## Decision gates

| ID | Result | Detail |
|---|---|---|
| A1 anime gap | **FAIL** | ddp@0.5 2.69 → 3.86 (Δ=+1.17; need ≥5.0 or +≥2.0) |
| A2 kuai unlock | **FAIL** | both abort on G4 |
| A3 ml sanity | **PASS** | ddp@0.5 = 6.53 |
| A4 NC1 | ml OK; kuairec max‖ddp‖=0.55 at γ=0.5 | |

`adopt_C3=false`.

## R\* @ γ=0.5 (true amps: \((n_A/3533)^{1/4}\))

| dataset | amp | full ddp | na_025 ddp | Δ | drift_max | G2 | G4 |
|---|---:|---:|---:|---:|---:|---|---|
| ml | 1.00 | 6.53 | 6.53 | 0 | 0.91 | Y | Y |
| anime | 1.32 | 2.69 | 3.86 | +1.17 | **1.04** | Y | N |
| kuairand | 1.21 | 3.31 | 3.84 | +0.52 | **1.16** | Y | N |
| kuairec | 1.32 | 5.19 | 7.13 | +1.94 | **2.42** | Y | N |

## vs `sqrt_na` (prior C3 mode)

| dataset | sqrt_na ddp / drift | na_025 ddp / drift |
|---|---|---|
| anime | 5.14 / 1.56 | 3.86 / 1.04 |
| kuairand | 4.92 / 1.63 | 3.84 / 1.16 |
| kuairec | 8.99 / 3.07 | 7.13 / 2.42 |

Softer amp trades gap for less drift, but **neither** clears A1∧G4 together. No sweet spot on this axis.

## C3 family conclusion

Catalog-aware **global** φ loudness cannot unlock multi-ds Phase-0a:
- Loud (`sqrt_na`): recovers anime ddp≥5 but G4 fails hard.
- Soft (`na_025`): G4 still fails (barely on anime) and A1 fails.

**mlsize (C1)** remains the only probe that jointly lifts ddp and keeps drift (anime 5.80 / 0.49).

**Next:** C2 — unit-sd φ on logger support / observed pairs rather than full \(n_U\times n_A\) grid.
