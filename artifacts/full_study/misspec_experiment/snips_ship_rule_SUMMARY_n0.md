# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 67% | 33% | 0% | 67% | 33% | +0.14 | +2.74 | +0.14 | +0.75 |
| N2_high_sa_g0.5 | high | 100000 | 33% | 67% | 0% | 33% | 67% | +0.31 | +2.26 | +0.31 | +0.42 |
| N3_high_st_g0.5 | high | 100000 | 33% | 33% | 33% | 33% | 33% | +0.77 | +1.10 | +0.77 | +0.43 |

## Overall (all cells × seeds)

- SNIPS match oracle: 44.4%
- IPS match oracle: 44.4%
- always-DM match: 44.4%
- always-OPC match: 44.4%
- always-NLL match: 11.1%
- mean regret pp: SNIPS=+0.407, DM=+0.407, OPC=+0.536, NLL=+2.033

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 1 |
| opc | 0 | 0 | 4 |
| dm | 0 | 0 | 4 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
