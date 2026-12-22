# DRAFT — P1 items-only subsample (full users)

**Status:** LOCKED 2026-11-02 after P3/P4 falsification.

## Context

- **P3** (match ml head σ): FAIL by measure — anime head σ *higher* than ml.
- **P4** (score temperature for K50): FAIL by math — after re-standardize + best/mean calib, τ is absorbed into α; K50 unchanged.

Remaining steerable lever that keeps **all users**: cut **\(n_A\)** to 3533 (random, stable seed). Isolates catalog width vs user count.

## Design

- Emb: `BPR/embeddings_items_ml` — all users, `nA=3533` random items (hash-stable per ds).
- ml: identity copy.
- Phase-0a: full protocol, seeds 200–202, γ∈{0,0.25,0.5,0.6,1}, rstar+nc1, bias=high.
- Datasets: ml, anime, kuairand, kuairec.

## Gates

| ID | Rule |
|---|---|
| I1 | ml sanity: ddp@0.5 within ±1.5 of ~6.5 |
| I2 | anime G2∧G4 @0.5 |
| I3 | kuairand G2∧G4 @0.5 |
| I4 | kuairec G2∧G4 @0.5 (else +amp0.75 only on kuairec) |

**ADOPT** if I1∧I2∧I3. Interprets: failure was **item-catalog width / competitive geometry**, not user count or φ head σ.
