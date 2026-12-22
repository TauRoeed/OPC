# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 100% | 50% | 0% | 100% | 0% | +0.00 | +4.78 | +8.65 | +0.00 | +0.06 |
| F1_g0_n25k | none | 100% | 0% | 0% | 100% | 0% | +0.00 | +9.90 | +9.90 | +0.00 | +0.73 |
| F1_g0_n100k | none | 50% | 50% | 0% | 100% | 0% | +0.47 | +0.47 | +1.87 | +0.00 | +0.84 |
| F2_st_g0.5 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.14 | +1.14 | +0.94 | +0.00 |
| F2_rstar_g1.0 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.75 | +1.75 | +2.96 | +0.00 |
| F3_softand_g0.5 | none | 100% | 50% | 0% | 0% | 100% | +0.00 | +1.11 | +1.30 | +0.62 | +0.00 |
| F3_rstar_g0.75 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.37 | +1.37 | +1.96 | +0.00 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 92.9%
- **greedy SNIPS match oracle: 21.4%**
- always-DM / OPC / NLL: 42.9% / 57.1% / 0.0%
- mean regret pp: soft=+0.067, greedy-SNIPS=+2.933, DM=+0.926, OPC=+0.232, NLL=+3.711

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 8 | 0 |
| dm | 0 | 1 | 5 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 7 | 1 | 0 |
| dm | 3 | 1 | 2 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
