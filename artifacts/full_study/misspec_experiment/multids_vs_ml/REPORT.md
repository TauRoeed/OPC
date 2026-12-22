# Multi-ds vs MovieLens — why DiD collapsed

**Date:** 2026-10-29 (Asia/Jerusalem)

## Punchline

Gates can pass while the **identifying projectable gap is ~half of ml**, especially on anime. Learners are not at the oracle ceiling (still ~4–6 pt below V_lik). Absolute-spread did not unlock the aborts.

## Catalog / concentration (softT1 top10)

- ml 0.25 · anime **0.25** (same) · myket 0.12 · kuairec 0.09 · kuairand 0.06
- Anime is **not** a dilution story; myket/kuai* are more diffuse.

## Oracle R* gap at γ*

| dataset | γ* | ddp_mean | base_ddp | ESS |
|---|---:|---:|---:|---:|
| ml | 0.5 | **6.53** | 5.10 | 98 |
| myket | 0.5 | 5.10 | 4.65 | 137 |
| anime | 0.6 | **3.39** | **3.20** | 66 |
| kuairand | abort | 3.31 | 6.02 | 133 |
| kuairec | abort | 5.19 | 5.26 | **14** |

## Learner DiD (greedy CTR pt)

| dataset | OPC DiD | NLL DiD | OPC−NLL |
|---|---:|---:|---:|
| ml | +0.57 | −0.19 | **+0.76** (10/10) |
| anime | +0.07 | +0.03 | +0.04 (4/10) |
| myket | +0.09 | −0.32 | +0.40 (5/10) |

## Ranked hypotheses

1. **Weak projectable gap (anime)** — ddp 3.4 vs ml 6.5; base already low.
2. **Diffuse catalogs (myket/kuai)** — low top-K mass; matches G2/G4 sandwich.
3. **ESS pathology (kuairec)** — ESS≈14; absolute-spread fixed ESS but worsened G4.
4. Level ceiling — unlikely (gap to V_lik still large).
5. γ mismatch — secondary.

## Tier-0 CausE/BLOB

- BLOB selection-swap (DR vs NLL select): **ΔV ≈ −0.5 to −0.6 pt** (DR select hurts).
- CausE NLL-select vs best-trial greedy gap: γ=0 ~0; γ=0.5 ~0.5–0.6 pt (C head).
