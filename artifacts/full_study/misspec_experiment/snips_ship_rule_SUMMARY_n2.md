# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 100% | 0% | 0% | 100% | 0% | +0.00 | +1.48 | +0.00 | +0.55 |
| N2_high_sa_g0.5 | high | 100000 | 0% | 100% | 0% | 0% | 100% | +0.83 | +1.41 | +0.83 | +0.00 |
| N3_high_st_g0.5 | high | 100000 | 50% | 50% | 0% | 50% | 50% | +0.01 | +1.78 | +0.01 | +0.29 |

## Overall (all cells × seeds)

- SNIPS match oracle: 50.0%
- IPS match oracle: 50.0%
- always-DM match: 50.0%
- always-OPC match: 50.0%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.282, DM=+0.282, OPC=+0.280, NLL=+1.559

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 0 | 3 |
| dm | 0 | 0 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
