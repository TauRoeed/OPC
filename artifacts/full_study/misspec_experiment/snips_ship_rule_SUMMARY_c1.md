# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 0% | 0% | 0% | 0% | 100% | +0.97 | +9.95 | +9.95 | +0.97 | +0.00 |
| F1_g0_n25k | none | 67% | 33% | 0% | 100% | 0% | +0.30 | +6.23 | +9.14 | +0.00 | +0.49 |
| F1_g0_n100k | none | 0% | 0% | 0% | 100% | 0% | +0.56 | +1.52 | +2.41 | +0.00 | +0.56 |
| F2_st_g0.5 | none | 100% | 33% | 0% | 0% | 100% | +0.00 | +0.40 | +1.01 | +0.89 | +0.00 |
| F2_rstar_g1.0 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +2.71 | +2.71 | +2.94 | +0.00 |
| F3_softand_g0.5 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.90 | +1.90 | +0.98 | +0.00 |
| F3_rstar_g0.75 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +2.55 | +2.55 | +1.98 | +0.00 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 66.7%
- **greedy SNIPS match oracle: 9.5%**
- always-DM / OPC / NLL: 28.6% / 71.4% / 0.0%
- mean regret pp: soft=+0.262, greedy-SNIPS=+3.608, DM=+1.111, OPC=+0.149, NLL=+4.239

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 4.8% | +3.637 |
| 2 | 4.8% | +3.637 |
| 5 | 4.8% | +3.695 |
| 10 | 9.5% | +3.608 |
| inf | 57.1% | +0.455 |
| soft (softmax, clip 10) | 66.7% | +0.262 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 0 | 12 | 3 | 15 |
| dm | 0 | 4 | 2 | 6 |
| **total** | 0 | 16 | 5 | 21 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 14 | 1 | 0 | 15 |
| dm | 6 | 0 | 0 | 6 |
| **total** | 20 | 1 | 0 | 21 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 14 | 1 | 0 | 15 |
| dm | 6 | 0 | 0 | 6 |
| **total** | 20 | 1 | 0 | 21 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 15 | 0 | 0 | 15 |
| dm | 3 | 2 | 1 | 6 |
| **total** | 18 | 2 | 1 | 21 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 14 | 1 | 0 | 15 |
| dm | 3 | 2 | 1 | 6 |
| **total** | 17 | 3 | 1 | 21 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 5 | 9 | 1 | 15 |
| dm | 0 | 3 | 3 | 6 |
| **total** | 5 | 12 | 4 | 21 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
