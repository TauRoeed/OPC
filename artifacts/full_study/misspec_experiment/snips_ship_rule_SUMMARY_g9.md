# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 67% | 67% | 33% | 67% | 0% | +0.33 | +0.02 | +0.10 | +0.33 | +1.00 |
| N5_high_rstar_g0.5 | high | 33% | 67% | 67% | 33% | 0% | +0.37 | +0.05 | +0.05 | +0.37 | +0.62 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 50.0%
- **greedy SNIPS match oracle: 66.7%**
- always-DM / OPC / NLL: 50.0% / 0.0% / 50.0%
- mean regret pp: soft=+0.351, greedy-SNIPS=+0.035, DM=+0.351, OPC=+0.808, NLL=+0.075

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 3 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 3 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 3 | 0 | 0 |
| opc | 0 | 0 | 0 |
| dm | 2 | 0 | 1 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
