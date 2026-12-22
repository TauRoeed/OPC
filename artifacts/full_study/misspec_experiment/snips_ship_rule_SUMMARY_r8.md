# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 33% | 0% | 67% | 33% | 0% | +0.83 | +0.27 | +0.83 | +0.79 |
| N5_high_rstar_g0.5 | high | 100000 | 0% | 0% | 67% | 33% | 0% | +0.64 | +0.40 | +0.52 | +0.63 |

## Overall (all cells × seeds)

- SNIPS match oracle: 16.7%
- IPS match oracle: 0.0%
- always-DM match: 33.3%
- always-OPC match: 0.0%
- always-NLL match: 66.7%
- mean regret pp: SNIPS=+0.735, DM=+0.674, OPC=+0.711, NLL=+0.335

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 4 |
| opc | 0 | 0 | 0 |
| dm | 0 | 1 | 1 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
