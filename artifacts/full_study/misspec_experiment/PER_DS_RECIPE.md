# Per-dataset Phase-0a recipe (post damp-axis FAIL)

**Locked working hypothesis:** one global residual loudness cannot serve both kuai datasets. Use catalog geometry + per-ds amp.

| dataset | embeddings | `catalog_amp` | γ\* target | Evidence |
|---|---|---|---|---|
| ml | full (or mlsize) | 1.0 | 0.5 | full passes |
| anime | `BPR/embeddings_dense/dense_mlsize` | 1.0 | 0.5 | dense ddp 7.28 / drift 0.84 |
| kuairand | `BPR/embeddings_mlsize` | **1.0** | 0.5 | random-mlsize ddp≥3.95 / drift≤0.91 |
| kuairec | `BPR/embeddings_mlsize` | **0.75** | 0.5 | **LOCKED** amp0.75 n=3: min ddp 4.02 / max drift 0.93 |

Residual family: R\* `s=1,m=4,psi=tanh`. Bias: high. Seeds: 200–202.

**Do not use:** dense_mlsize on kuai (worsens G4); uniform amp across kuairand+kuairec; logger-null/center.
