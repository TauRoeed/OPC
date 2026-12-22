# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 100000 | 50% | 0% | 50% | 50% | 0% | +0.69 | +0.04 | +0.69 | +1.31 |
| N2_high_sa_g0.5 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.17 | +0.00 | +1.17 | +1.16 |
| N3_high_st_g0.5 | high | 100000 | 0% | 0% | 100% | 0% | 0% | +1.38 | +0.00 | +1.38 | +1.89 |

## Overall (all cells × seeds)

- SNIPS match oracle: 16.7%
- IPS match oracle: 0.0%
- always-DM match: 16.7%
- always-OPC match: 0.0%
- always-NLL match: 83.3%
- mean regret pp: SNIPS=+1.079, DM=+1.079, OPC=+1.454, NLL=+0.012

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 5 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 1 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
