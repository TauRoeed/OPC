# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 0% | 100% | 100% | 0% | 0% | +1.29 | +0.00 | +0.00 | +1.29 | +1.95 |
| N2_high_sa_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.83 | +0.00 | +0.00 | +2.19 | +1.50 |
| N3_high_st_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +0.44 | +0.00 | +0.00 | +0.44 | +1.10 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 0.0%
- **greedy SNIPS match oracle: 100.0%**
- always-DM / OPC / NLL: 0.0% / 0.0% / 100.0%
- mean regret pp: soft=+1.184, greedy-SNIPS=+0.000, DM=+1.305, OPC=+1.517, NLL=+0.000

## soft SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 1 | 5 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

## greedy SNIPS pick | oracle (counts)

| oracle \ pick | nll | opc | dm |
|---|---|---|---|
| nll | 6 | 0 | 0 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
