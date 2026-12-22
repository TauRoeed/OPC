# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 67% | 100% | 33% | 67% | 0% | +0.29 | +0.00 | +1.03 | +0.29 | +0.84 |
| N2_high_sa_g0.5 | high | 33% | 100% | 67% | 33% | 0% | +0.27 | +0.00 | +0.67 | +0.53 | +0.76 |
| N3_high_st_g0.5 | high | 33% | 67% | 67% | 33% | 0% | +0.91 | +0.15 | +0.15 | +0.91 | +1.01 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 44.4%
- **greedy SNIPS match oracle: 88.9%**
- always-DM / OPC / NLL: 44.4% / 0.0% / 55.6%
- mean regret pp: soft=+0.493, greedy-SNIPS=+0.048, DM=+0.579, OPC=+0.872, NLL=+0.615

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 66.7% | +0.563 |
| 2 | 66.7% | +0.563 |
| 5 | 77.8% | +0.272 |
| 10 | 88.9% | +0.048 |
| inf | 33.3% | +0.680 |
| soft (softmax, clip 10) | 44.4% | +0.493 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 1 | 4 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 4 | 4 |
| **total** | 0 | 1 | 8 | 9 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 3 | 0 | 1 | 4 |
| **total** | 8 | 0 | 1 | 9 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 3 | 0 | 1 | 4 |
| **total** | 8 | 0 | 1 | 9 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 2 | 4 |
| **total** | 7 | 0 | 2 | 9 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 3 | 4 |
| **total** | 6 | 0 | 3 | 9 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 2 | 1 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 1 | 1 | 4 |
| **total** | 4 | 3 | 2 | 9 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
