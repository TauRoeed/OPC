# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 0% | 50% | 50% | 0% | 50% | +1.03 | +0.05 | +1.03 | +0.95 |
| N5_high_rstar_g0.5 | high | 100000 | 50% | 0% | 50% | 50% | 0% | +1.03 | +0.09 | +1.03 | +1.66 |

## Overall (all cells × seeds)

- SNIPS match oracle: 25.0%
- IPS match oracle: 25.0%
- always-DM match: 25.0%
- always-OPC match: 25.0%
- always-NLL match: 50.0%
- mean regret pp: SNIPS=+1.032, DM=+1.032, OPC=+1.307, NLL=+0.071

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 2 |
| opc | 0 | 0 | 1 |
| dm | 0 | 0 | 1 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
