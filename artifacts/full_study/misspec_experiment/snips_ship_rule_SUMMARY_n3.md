# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 50% | 50% | 0% | 50% | 50% | +0.14 | +4.99 | +0.14 | +0.75 |
| N2_high_sa_g0.5 | high | 100000 | 50% | 50% | 0% | 50% | 50% | +0.47 | +4.65 | +0.47 | +0.83 |
| N3_high_st_g0.5 | high | 100000 | 50% | 50% | 0% | 50% | 50% | +0.26 | +4.65 | +0.26 | +0.76 |

## Overall (all cells × seeds)

- SNIPS match oracle: 50.0%
- IPS match oracle: 50.0%
- always-DM match: 50.0%
- always-OPC match: 50.0%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.293, DM=+0.293, OPC=+0.778, NLL=+4.761

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 0 | 3 |
| dm | 0 | 0 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
