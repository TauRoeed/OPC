# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 50% | 0% | 50% | 50% | 0% | +0.69 | +0.73 | +0.04 | +0.69 | +1.31 |
| N2_high_sa_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.17 | +0.00 | +0.00 | +1.17 | +1.16 |
| N3_high_st_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.38 | +0.00 | +0.00 | +1.38 | +1.89 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 16.7%
- **greedy SNIPS match oracle: 66.7%**
- always-DM / OPC / NLL: 16.7% / 0.0% / 83.3%
- mean regret pp: soft=+1.079, greedy-SNIPS=+0.242, DM=+1.079, OPC=+1.454, NLL=+0.012

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 5 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 1 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 4 | 0 | 1 |
| opc | 0 | 0 | 0 |
| dm | 1 | 0 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
