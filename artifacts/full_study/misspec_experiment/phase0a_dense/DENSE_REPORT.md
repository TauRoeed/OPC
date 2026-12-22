# Competitive-mass densify — Phase-0a decision

**Date:** 2026-11-02 (Asia/Jerusalem)  
**Protocol:** `PROTOCOL_DRAFT_competitive_mass.md`

## Results @ rstar γ=0.5

| catalog | anime ddp | anime drift | ml ddp | ml drift |
|---|---:|---:|---:|---:|
| full | 2.69 | 0.73 | 6.53 | 0.91 |
| mlsize_random | 5.80 | 0.49 | 6.53 | 0.91 |
| **dense_mlsize** | **7.28** | 0.84 | **6.57** | 0.91 |
| head650 | 8.18 | 0.96 | 5.47 | 0.75 |

## Gates

| ID | Result | Notes |
|---|---|---|
| D1 dense_mlsize | **PASS** | anime 7.28 ≥ 5.0 and ≥ random−0.5 |
| D2 head650 | PASS anime / soft ml | anime OK; ml −1.0 vs mlsize |
| D3 ml sanity | **PASS** for dense_mlsize | 6.57 ≈ 6.53 |
| D4 full pass_gates | partial | ml `pass_gates=true`; anime fails **G5** (nc1 s200 ddp=0.62 > 0.5) |

## Decision

**ADOPT `dense_mlsize` as working catalog geometry** (activity/score head → 6038×3533).  
Reject `head650` as sole fix (ml regression; overshoots K50).

Anime G5 is a near-miss (one seed 0.62); keep monitoring on kuai. Density ranking beats random mlsize by ~+1.5 ddp on anime.

## Kuai @ dense_mlsize (rstar γ=0.5, 3 seeds)

| ds | mean ddp | min | max drift | G2 | G4 |
|---|---:|---:|---:|---|---|
| kuairand | 4.19 | 3.35 | 1.19 | Y | **N** |
| kuairec | 5.15 | 4.86 | **4.03** | Y | **N** |

ddp recovers vs full (esp. kuairand 3.3→4.2); **logger drift remains failed and seed-unstable** (kuairec s202 drift 4.03). Dense geometry is not sufficient for multi-ds G4.

Note: **random mlsize beats dense on kuai G4** (kuairand drift 0.91 vs 1.19; kuairec 1.38 vs 4.03). Prefer random mlsize when attacking logger drift.

## Next

Finish remaining γ cells; then pivot to a **logger-drift–specific** method (residual orthogonalization to logger scores / softer γ / ESS-aware φ).
