# Multi-dataset Phase-0a gate report

**Completed:** 2026-10-29 (Asia/Jerusalem). Coarse grid + densify.

| dataset | GO | γ* | note |
|---|---|---|---|
| myket | YES | 0.5 | G1–G5 pass on coarse grid |
| anime | YES | 0.6 | unlocked by densify (0.6); G2 fail at 0.5 (ddp_min=2.38), G4 fail at ≥0.75 |
| kuairand | NO | — | G2 fail at 0.5 (ddp_min=2.13); G4 fail at ≥0.6 |
| kuairec | NO | — | G2 fail at 0.25; G4-logger fail at all γ≥0.35 (ddp OK) |

## Passers
`anime` (γ*=0.6), `myket` (γ*=0.5)

## Next
Phase-1 confirmatory + `hybrid_seq_f0.5` running on passers
(`nlres_p1_{anime,myket}_rstar_g{0,γ*}`), seeds 310–319.

## Abort rationale (locked gates)
- **kuairec:** residual moves logger CTR >1 pt before ΔΔ_proj clears 2.5 pt — no feasible γ on {0.25,0.35,0.4,0.5,1}.
- **kuairand:** same G2/G4 sandwich; densify {0.6,0.75} still G4-fail once G2 clears.
