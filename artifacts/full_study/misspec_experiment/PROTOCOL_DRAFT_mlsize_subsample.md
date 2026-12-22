# DRAFT — ML-sized catalog subsample probe

**Status:** LOCKED for execution 2026-10-31.  
**Question:** If we draw a MovieLens-sized user×item submatrix from larger catalogs, do oracle gaps / gates look more like ml?

## Design

- **Target size:** \(n_U=6038\), \(n_A=3533\) (exact ml shapes).
- **Datasets:** anime, myket, kuairand, kuairec (+ ml copy as regression).
- **Sampling:** without replacement; seed `derive`-style fixed: `hash(ds)+9001` for reproducibility. Same user/item index set for all γ/seeds within a dataset.
- **World:** unchanged otherwise (`logging_spread=0.5`, `best_ctr=0.3`, `lgs=0.8`, R\* `s=1,m=4,psi=tanh`, bias=high).
- **Phase-0a:** seeds 200–202, γ∈{0,0.25,0.5,0.6,1.0}, kinds rstar+nc1.
- **Emb dir:** `BPR/embeddings_mlsize/` (factors only; prior is seed-drawn).

## Decision (descriptive, not adopt)

| Observation | Reading |
|---|---|
| Subsample ddp@0.5 rises toward ml (~6.5) and/or aborts unlock | Catalog **size/geometry** was a major confound |
| Subsample still weak ddp / still abort | Problem is **embedding geometry** (concentration, ESS), not raw nU×nA |
| ml copy matches existing phase0a within noise | Sanity OK |

No learner DiD in this probe (oracle-only). Follow-up lean DiD only if gates newly unlock.
