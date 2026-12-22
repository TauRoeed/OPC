# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 0% | 50% | 0% | 0% | 100% | +0.87 | +0.15 | +10.07 | +0.87 | +0.00 |
| F1_g0_n25k | none | 100% | 0% | 0% | 100% | 0% | +0.00 | +8.63 | +8.63 | +0.00 | +0.40 |
| F1_g0_n100k | none | 0% | 0% | 0% | 100% | 0% | +0.52 | +0.52 | +2.23 | +0.00 | +0.52 |
| F2_st_g0.5 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +0.90 | +0.90 | +1.74 | +0.00 |
| F2_rstar_g1.0 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +3.06 | +3.06 | +3.44 | +0.00 |
| F3_softand_g0.5 | none | 0% | 50% | 50% | 50% | 0% | +0.52 | +0.37 | +0.37 | +0.50 | +0.08 |
| F3_rstar_g0.75 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +2.44 | +2.44 | +2.24 | +0.00 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 57.1%
- **greedy SNIPS match oracle: 14.3%**
- always-DM / OPC / NLL: 35.7% / 57.1% / 7.1%
- mean regret pp: soft=+0.273, greedy-SNIPS=+2.296, DM=+1.256, OPC=+0.142, NLL=+3.957

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 7.1% | +3.104 |
| 2 | 7.1% | +3.104 |
| 5 | 7.1% | +2.400 |
| 10 | 14.3% | +2.296 |
| inf | 57.1% | +0.170 |
| soft (softmax, clip 10) | 57.1% | +0.273 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 1 | 1 |
| opc | 0 | 6 | 2 | 8 |
| dm | 0 | 3 | 2 | 5 |
| **total** | 0 | 9 | 5 | 14 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 1 | 0 | 0 | 1 |
| opc | 7 | 0 | 1 | 8 |
| dm | 4 | 1 | 0 | 5 |
| **total** | 12 | 1 | 1 | 14 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 1 | 0 | 0 | 1 |
| opc | 7 | 0 | 1 | 8 |
| dm | 4 | 1 | 0 | 5 |
| **total** | 12 | 1 | 1 | 14 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 1 | 0 | 0 | 1 |
| opc | 6 | 0 | 2 | 8 |
| dm | 3 | 2 | 0 | 5 |
| **total** | 10 | 2 | 2 | 14 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 1 | 0 | 0 | 1 |
| opc | 6 | 1 | 1 | 8 |
| dm | 3 | 2 | 0 | 5 |
| **total** | 10 | 3 | 1 | 14 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 1 | 0 | 1 |
| opc | 1 | 6 | 1 | 8 |
| dm | 0 | 3 | 2 | 5 |
| **total** | 1 | 10 | 3 | 14 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
