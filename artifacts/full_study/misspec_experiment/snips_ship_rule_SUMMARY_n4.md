# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 100000 | 67% | 33% | 0% | 67% | 33% | +0.22 | +2.83 | +0.22 | +0.34 |
| N5_high_rstar_g0.5 | high | 100000 | 33% | 33% | 0% | 67% | 33% | +0.18 | +3.19 | +0.07 | +0.11 |

## Overall (all cells × seeds)

- SNIPS match oracle: 50.0%
- IPS match oracle: 33.3%
- always-DM match: 66.7%
- always-OPC match: 33.3%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.200, DM=+0.143, OPC=+0.228, NLL=+3.010

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 0 | 2 |
| dm | 0 | 1 | 3 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
