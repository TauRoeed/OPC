# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 67% | 0% | 33% | 67% | 0% | +0.29 | +1.03 | +0.29 | +0.84 |
| N2_high_sa_g0.5 | high | 100000 | 33% | 0% | 67% | 33% | 0% | +0.27 | +0.67 | +0.53 | +0.76 |
| N3_high_st_g0.5 | high | 100000 | 33% | 0% | 67% | 33% | 0% | +0.91 | +0.15 | +0.91 | +1.01 |

## Overall (all cells × seeds)

- SNIPS match oracle: 44.4%
- IPS match oracle: 0.0%
- always-DM match: 44.4%
- always-OPC match: 0.0%
- always-NLL match: 55.6%
- mean regret pp: SNIPS=+0.493, DM=+0.579, OPC=+0.872, NLL=+0.615

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 1 | 4 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 4 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
