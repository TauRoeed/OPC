# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.10 | +0.00 | +1.10 | +1.64 |

## Overall (all cells × seeds)

- SNIPS match oracle: 0.0%
- IPS match oracle: 0.0%
- always-DM match: 0.0%
- always-OPC match: 0.0%
- always-NLL match: 100.0%
- mean regret pp: SNIPS=+1.104, DM=+1.104, OPC=+1.642, NLL=+0.000

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 1 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
