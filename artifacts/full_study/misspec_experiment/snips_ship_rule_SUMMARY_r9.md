# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 67% | 0% | 33% | 67% | 0% | +0.33 | +0.10 | +0.33 | +1.00 |
| N5_high_rstar_g0.5 | high | 100000 | 33% | 0% | 67% | 33% | 0% | +0.37 | +0.05 | +0.37 | +0.62 |

## Overall (all cells × seeds)

- SNIPS match oracle: 50.0%
- IPS match oracle: 0.0%
- always-DM match: 50.0%
- always-OPC match: 0.0%
- always-NLL match: 50.0%
- mean regret pp: SNIPS=+0.351, DM=+0.351, OPC=+0.808, NLL=+0.075

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 3 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
