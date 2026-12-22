# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 67% | 33% | 0% | 67% | 33% | +0.11 | +8.10 | +0.11 | +0.59 |
| N5_high_rstar_g0.5 | high | 100000 | 33% | 67% | 0% | 33% | 67% | +0.15 | +8.19 | +0.15 | +0.56 |

## Overall (all cells × seeds)

- SNIPS match oracle: 50.0%
- IPS match oracle: 50.0%
- always-DM match: 50.0%
- always-OPC match: 50.0%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.131, DM=+0.131, OPC=+0.574, NLL=+8.143

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 0 | 3 |
| dm | 0 | 0 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
