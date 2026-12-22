# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 6250 | 0% | 100% | 0% | 0% | 100% | +0.97 | +9.95 | +0.97 | +0.00 |
| F1_g0_n25k | none | 25000 | 67% | 100% | 0% | 100% | 0% | +0.30 | +9.14 | +0.00 | +0.49 |
| F1_g0_n100k | none | 100000 | 0% | 67% | 0% | 100% | 0% | +0.56 | +2.41 | +0.00 | +0.56 |
| F2_st_g0.5 | none | 100000 | 100% | 67% | 0% | 0% | 100% | +0.00 | +1.01 | +0.89 | +0.00 |
| F2_rstar_g1.0 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +2.71 | +2.94 | +0.00 |
| F3_softand_g0.5 | none | 100000 | 100% | 33% | 0% | 0% | 100% | +0.00 | +1.90 | +0.98 | +0.00 |
| F3_rstar_g0.75 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +2.55 | +1.98 | +0.00 |

## Overall (all cells × seeds)

- SNIPS match oracle: 66.7%
- IPS match oracle: 81.0%
- always-DM match: 28.6%
- always-OPC match: 71.4%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.262, DM=+1.111, OPC=+0.149, NLL=+4.239

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 12 | 3 |
| dm | 0 | 4 | 2 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
