# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 67% | 100% | 33% | 67% | 0% | +0.29 | +0.00 | +1.03 | +0.29 | +0.84 |
| N2_high_sa_g0.5 | high | 33% | 100% | 67% | 33% | 0% | +0.27 | +0.00 | +0.67 | +0.53 | +0.76 |
| N3_high_st_g0.5 | high | 33% | 67% | 67% | 33% | 0% | +0.91 | +0.15 | +0.15 | +0.91 | +1.01 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 44.4%
- **greedy SNIPS match oracle: 88.9%**
- always-DM / OPC / NLL: 44.4% / 0.0% / 55.6%
- mean regret pp: soft=+0.493, greedy-SNIPS=+0.048, DM=+0.579, OPC=+0.872, NLL=+0.615

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 1 | 4 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 4 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 5 | 0 | 0 |
| opc | 0 | 0 | 0 |
| dm | 1 | 0 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
