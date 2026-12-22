# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | n | SNIPS hit% | IPS hit% | always-NLL% | always-DM% | always-OPC% | mean regret SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 6250 | 100% | 0% | 0% | 100% | 0% | +0.00 | +8.65 | +0.00 | +0.06 |
| F1_g0_n25k | none | 25000 | 100% | 100% | 0% | 100% | 0% | +0.00 | +9.90 | +0.00 | +0.73 |
| F1_g0_n100k | none | 100000 | 50% | 100% | 0% | 100% | 0% | +0.47 | +1.87 | +0.00 | +0.84 |
| F2_st_g0.5 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +1.14 | +0.94 | +0.00 |
| F2_rstar_g1.0 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +1.75 | +2.96 | +0.00 |
| F3_softand_g0.5 | none | 100000 | 100% | 50% | 0% | 0% | 100% | +0.00 | +1.30 | +0.62 | +0.00 |
| F3_rstar_g0.75 | none | 100000 | 100% | 100% | 0% | 0% | 100% | +0.00 | +1.37 | +1.96 | +0.00 |

## Overall (all cells × seeds)

- SNIPS match oracle: 92.9%
- IPS match oracle: 78.6%
- always-DM match: 42.9%
- always-OPC match: 57.1%
- always-NLL match: 0.0%
- mean regret pp: SNIPS=+0.067, DM=+0.926, OPC=+0.232, NLL=+3.711

## SNIPS pick | oracle (counts)

| oracle \ snips | nll | opc | dm |
|---|---|---|---|
| nll | 0 | 0 | 0 |
| opc | 0 | 8 | 0 |
| dm | 0 | 1 | 5 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
