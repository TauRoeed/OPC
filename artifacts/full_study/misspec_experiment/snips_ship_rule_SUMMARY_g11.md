# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 0% | 50% | 50% | 0% | 50% | +1.03 | +0.02 | +0.05 | +1.03 | +0.95 |
| N5_high_rstar_g0.5 | high | 50% | 50% | 50% | 50% | 0% | +1.03 | +0.09 | +0.09 | +1.03 | +1.66 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 25.0%
- **greedy SNIPS match oracle: 50.0%**
- always-DM / OPC / NLL: 25.0% / 25.0% / 50.0%
- mean regret pp: soft=+1.032, greedy-SNIPS=+0.054, DM=+1.032, OPC=+1.307, NLL=+0.071

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 2 |
| opc | 0 | 0 | 1 |
| dm | 0 | 0 | 1 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 2 | 0 | 0 |
| opc | 0 | 0 | 1 |
| dm | 1 | 0 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
