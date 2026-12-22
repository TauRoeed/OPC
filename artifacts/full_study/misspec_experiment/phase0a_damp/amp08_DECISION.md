# amp=0.8 — FAIL at γ=0.5 (3 seeds)

| ds | min ddp | max drift | G2 | G4 |
|---|---:|---:|---|---|
| ml | 4.65 | 0.68 | Y | Y |
| kuairand | 2.88 | 0.62 | Y | Y |
| kuairec | 4.10 | **1.02** | Y | **N** |

G4 miss is s200 only (1.02); other seeds 0.66/0.81. Stopped after γ0.5 complete to free CPU for amp=0.75.
