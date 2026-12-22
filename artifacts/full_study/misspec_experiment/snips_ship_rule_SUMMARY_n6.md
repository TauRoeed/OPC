# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 100% | 0% | 0% | 100% | 0% | +0.00 | +7.36 | +0.00 | +0.37 |
| N5_high_rstar_g0.5 | high | 100000 | 50% | 50% | 0% | 50% | 50% | +0.05 | +6.99 | +0.05 | +0.31 |

## Overall (all cells × seeds)

- SNIPS match oracle: 75.0%
- IPS match oracle: 25.0%
- always-DM match: 75.0%
- always-OPC match: 25.0%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.025, DM=+0.025, OPC=+0.341, NLL=+7.175

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 0 | 1 |
| dm | 0 | 0 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
