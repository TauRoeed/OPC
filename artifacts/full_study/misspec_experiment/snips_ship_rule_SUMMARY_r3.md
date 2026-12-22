# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 6250 | 0% | 50% | 0% | 0% | 100% | +0.87 | +10.07 | +0.87 | +0.00 |
| F1_g0_n25k | none | 25000 | 100% | 50% | 0% | 100% | 0% | +0.00 | +8.63 | +0.00 | +0.40 |
| F1_g0_n100k | none | 100000 | 0% | 50% | 0% | 100% | 0% | +0.52 | +2.23 | +0.00 | +0.52 |
| F2_st_g0.5 | none | 100000 | 100% | 50% | 0% | 0% | 100% | +0.00 | +0.90 | +1.74 | +0.00 |
| F2_rstar_g1.0 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +3.06 | +3.44 | +0.00 |
| F3_softand_g0.5 | none | 100000 | 0% | 0% | 50% | 50% | 0% | +0.52 | +0.37 | +0.50 | +0.08 |
| F3_rstar_g0.75 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +2.44 | +2.24 | +0.00 |

## Overall (all cells × seeds)

- SNIPS match oracle: 57.1%
- IPS match oracle: 57.1%
- always-DM match: 35.7%
- always-OPC match: 57.1%
- always-NLL match: 7.1%
- mean regret pp: SNIPS=+0.273, DM=+1.256, OPC=+0.142, NLL=+3.957

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 1 |
| opc | 0 | 6 | 2 |
| dm | 0 | 3 | 2 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
