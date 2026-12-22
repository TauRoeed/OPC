# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 0% | 100% | 100% | 0% | 0% | +1.24 | +0.00 | +0.00 | +1.24 | +1.57 |
| N2_high_sa_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.57 | +0.00 | +0.00 | +1.57 | +1.70 |
| N3_high_st_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +2.13 | +0.00 | +0.00 | +2.13 | +1.78 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 0.0%
- **greedy SNIPS match oracle: 100.0%**
- always-DM / OPC / NLL: 0.0% / 0.0% / 100.0%
- mean regret pp: soft=+1.648, greedy-SNIPS=+0.000, DM=+1.648, OPC=+1.686, NLL=+0.000

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 100.0% | +0.000 |
| 2 | 100.0% | +0.000 |
| 5 | 100.0% | +0.000 |
| 10 | 100.0% | +0.000 |
| inf | 44.4% | +0.797 |
| soft (softmax, clip 10) | 0.0% | +1.648 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 9 | 9 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 0 | 0 | 9 | 9 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 9 | 0 | 0 | 9 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 9 | 0 | 0 | 9 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 9 | 0 | 0 | 9 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 9 | 0 | 0 | 9 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 9 | 0 | 0 | 9 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 9 | 0 | 0 | 9 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 9 | 0 | 0 | 9 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 9 | 0 | 0 | 9 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 4 | 3 | 2 | 9 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 4 | 3 | 2 | 9 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
