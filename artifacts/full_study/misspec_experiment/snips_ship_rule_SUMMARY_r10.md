# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.11 | +0.00 | +1.11 | +1.33 |
| N5_high_rstar_g0.5 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.13 | +0.00 | +1.13 | +1.52 |

## Overall (all cells × seeds)

- SNIPS match oracle: 0.0%
- IPS match oracle: 0.0%
- always-DM match: 0.0%
- always-OPC match: 0.0%
- always-NLL match: 100.0%
- mean regret pp: SNIPS=+1.117, DM=+1.117, OPC=+1.425, NLL=+0.000

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 4 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
