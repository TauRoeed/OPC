# Mild damp axis (uniform `catalog_amp` on random-mlsize) — FAIL

**Date:** 2026-11-02

Uniform φ damp cannot clear **both** kuai datasets at γ=0.5:

| amp | kuairand G2 (min ddp) | kuairec G4 (max drift) |
|---:|---|---|
| 0.70 | **FAIL** 2.24 | PASS 0.84 |
| 0.75 | **FAIL** 2.498 (s201) | PASS 0.93 |
| 0.80 | PASS 2.88 | **FAIL** 1.02 |

No shared amp. Gap between “enough kuairand gap” and “enough kuairec drift cut” is empty under min-seed G2∧G4.

## Practical recipe (per-dataset)

| dataset | emb | residual amp | notes |
|---|---|---|---|
| ml | full / mlsize / dense | 1.0 | already passes |
| anime | **dense_mlsize** (or mlsize) | 1.0 | dense best ddp |
| kuairand | **mlsize random** | **1.0** | undamped passes G2∧G4 |
| kuairec | **mlsize random** | **~0.75** | undamped drift 1.38; 0.75 → ~0.93 |

## Next

Lock per-ds Phase-0a confirmation (esp. kuairec@0.75 × 3 seeds alone; kuairand@1.0 already known). Do not chase finer uniform amp.
