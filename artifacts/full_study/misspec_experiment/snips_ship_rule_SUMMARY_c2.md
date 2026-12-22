# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | none | 100% | 50% | 0% | 100% | 0% | +0.00 | +4.78 | +8.65 | +0.00 | +0.06 |
| F1_g0_n25k | none | 100% | 0% | 0% | 100% | 0% | +0.00 | +9.90 | +9.90 | +0.00 | +0.73 |
| F1_g0_n100k | none | 50% | 50% | 0% | 100% | 0% | +0.47 | +0.47 | +1.87 | +0.00 | +0.84 |
| F2_st_g0.5 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.14 | +1.14 | +0.94 | +0.00 |
| F2_rstar_g1.0 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.75 | +1.75 | +2.96 | +0.00 |
| F3_softand_g0.5 | none | 100% | 50% | 0% | 0% | 100% | +0.00 | +1.11 | +1.30 | +0.62 | +0.00 |
| F3_rstar_g0.75 | none | 100% | 0% | 0% | 0% | 100% | +0.00 | +1.37 | +1.37 | +1.96 | +0.00 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 92.9%
- **greedy SNIPS match oracle: 21.4%**
- always-DM / OPC / NLL: 42.9% / 57.1% / 0.0%
- mean regret pp: soft=+0.067, greedy-SNIPS=+2.933, DM=+0.926, OPC=+0.232, NLL=+3.711

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 7.1% | +3.111 |
| 2 | 7.1% | +3.111 |
| 5 | 14.3% | +2.959 |
| 10 | 21.4% | +2.933 |
| inf | 85.7% | +0.135 |
| soft (softmax, clip 10) | 92.9% | +0.067 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 0 | 8 | 0 | 8 |
| dm | 0 | 1 | 5 | 6 |
| **total** | 0 | 9 | 5 | 14 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 8 | 0 | 0 | 8 |
| dm | 4 | 1 | 1 | 6 |
| **total** | 12 | 1 | 1 | 14 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 8 | 0 | 0 | 8 |
| dm | 4 | 1 | 1 | 6 |
| **total** | 12 | 1 | 1 | 14 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 8 | 0 | 0 | 8 |
| dm | 3 | 1 | 2 | 6 |
| **total** | 11 | 1 | 2 | 14 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 7 | 1 | 0 | 8 |
| dm | 3 | 1 | 2 | 6 |
| **total** | 10 | 2 | 2 | 14 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 0 | 0 |
| opc | 1 | 7 | 0 | 8 |
| dm | 0 | 1 | 5 | 6 |
| **total** | 1 | 8 | 5 | 14 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
