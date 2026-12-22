# P1 items-only (full users, nA=3533) — FAIL

@γ=0.5 (seeds 200–201; 202 not needed):

| ds | min ddp | max drift | G2 | G4 |
|---|---:|---:|---|---|
| ml | 6.32 | 0.35 | Y | Y |
| kuairand | **2.39** | 0.49 | **N** | Y |
| kuairec | 2.07 | **2.64** | **N** | **N** |

Cutting items alone does **not** reproduce joint mlsize unlock. High seed variance; kuairec G4 worse than full. Stopped; anime not run.

**Implication:** successful shrink needs **both** nU and nA (or the locked per-ds recipe). P3/P4/P1 all fail as full-catalog / partial-shrink fixes.
