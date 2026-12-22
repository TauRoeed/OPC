# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 0% | 33% | 0% | 0% | 100% | +1.14 | +5.73 | +10.18 | +1.14 | +0.00 |
| F1_g0_n25k | none | 67% | 0% | 0% | 67% | 33% | +0.03 | +10.51 | +10.51 | +0.03 | +0.48 |
| F1_g0_n100k | none | 0% | 0% | 0% | 100% | 0% | +0.74 | +1.63 | +2.19 | +0.00 | +0.74 |
| F2_st_g0.5 | none | 67% | 67% | 33% | 0% | 67% | +0.23 | +0.26 | +0.61 | +2.02 | +0.23 |
| F2_rstar_g1.0 | none | 100% | 33% | 0% | 0% | 100% | +0.00 | +1.90 | +2.50 | +3.30 | +0.00 |
| F3_softand_g0.5 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +0.96 | +0.96 | +1.52 | +0.00 |
| F3_rstar_g0.75 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +2.06 | +2.06 | +1.99 | +0.00 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 61.9%
- **greedy SNIPS match oracle: 19.0%**
- always-DM / OPC / NLL: 23.8% / 71.4% / 4.8%
- mean regret pp: soft=+0.307, greedy-SNIPS=+3.292, DM=+1.429, OPC=+0.207, NLL=+4.145

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 1 | 0 |
| opc | 0 | 11 | 4 |
| dm | 0 | 3 | 2 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 1 | 0 | 0 |
| opc | 12 | 3 | 0 |
| dm | 3 | 2 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
