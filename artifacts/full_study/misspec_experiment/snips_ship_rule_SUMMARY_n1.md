# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 67% | 33% | 0% | 67% | 33% | +0.18 | +9.26 | +0.18 | +0.90 |
| N2_high_sa_g0.5 | high | 100000 | 100% | 33% | 0% | 67% | 33% | +0.00 | +8.77 | +0.10 | +0.54 |
| N3_high_st_g0.5 | high | 100000 | 67% | 33% | 0% | 67% | 33% | +0.49 | +10.15 | +0.49 | +0.61 |

## Overall (all cells × seeds)

- SNIPS match oracle: 77.8%
- IPS match oracle: 33.3%
- always-DM match: 66.7%
- always-OPC match: 33.3%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.224, DM=+0.257, OPC=+0.684, NLL=+9.394

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 1 | 2 |
| dm | 0 | 0 | 6 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
