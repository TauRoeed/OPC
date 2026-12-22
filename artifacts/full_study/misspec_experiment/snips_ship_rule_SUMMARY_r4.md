# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.24 | +0.00 | +1.24 | +1.57 |
| N2_high_sa_g0.5 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.57 | +0.00 | +1.57 | +1.70 |
| N3_high_st_g0.5 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +2.13 | +0.00 | +2.13 | +1.78 |

## Overall (all cells × seeds)

- SNIPS match oracle: 0.0%
- IPS match oracle: 0.0%
- always-DM match: 0.0%
- always-OPC match: 0.0%
- always-NLL match: 100.0%
- mean regret pp: SNIPS=+1.648, DM=+1.648, OPC=+1.686, NLL=+0.000

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 9 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
