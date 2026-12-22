# DRAFT — Competitive-mass densify (positive-sparsity / q\* bulk)

**Status:** LOCKED for Phase-0a 2026-11-02.  
**Premise:** Under `best_ctr≈0.3` + mean≈0.05, large catalogs are not zero-sparse — they are **diffuse**: ~50% of q\* mass needs ~2000 items (ml: ~650). Random mlsize helped; φ amp/support-norm did not. Hypothesis: **restrict to a dense competitive head** so peak-vs-bulk looks like ml.

## Design

Keep **highest-activity** users and **highest-count** items (interaction counts; fallback: mean clean score).

| Variant | nU | nA | Intent |
|---|---:|---:|---|
| `dense_mlsize` | 6038 | 3533 | C1 size, but density-ranked (not random) |
| `head650` | 6038 | 650 | Match ml \(K_{50}\) scale — aggressive head |

- **Datasets:** ml (regression copy), anime (primary), kuairand, kuairec.
- **World:** same as Phase-0a lock (`spread=0.5`, `best=0.3`, `lgs=0.8`, R\*).
- **Phase-0a:** seeds 200–202, γ∈{0,0.25,0.5,0.6,1.0}, rstar+nc1, bias=high.
- **Emb:** `BPR/embeddings_dense/{variant}/`.
- **CPU OK** (catalogs small enough).

## Gates

| ID | Rule |
|---|---|
| D1 | anime `dense_mlsize` ddp@0.5 ≥ 5.0 **or** ≥ random-mlsize − 0.5 |
| D2 | anime `head650` ddp@0.5 ≥ 5.0 **and** drift_max ≤ 1.0 |
| D3 | ml stays within ±1.5 of full (~6.5) on both variants |
| D4 | Prefer variant that also `pass_gates` on anime |

**Adopt** if D3 ∧ (D1 ∨ D2). Else FAIL this axis → revisit embedding concentration / third CTR moment.
