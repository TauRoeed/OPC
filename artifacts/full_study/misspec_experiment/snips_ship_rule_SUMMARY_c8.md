# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 33% | 67% | 67% | 33% | 0% | +0.83 | +0.27 | +0.27 | +0.83 | +0.79 |
| N5_high_rstar_g0.5 | high | 0% | 67% | 67% | 33% | 0% | +0.64 | +0.40 | +0.40 | +0.52 | +0.63 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 16.7%
- **greedy SNIPS match oracle: 66.7%**
- always-DM / OPC / NLL: 33.3% / 0.0% / 66.7%
- mean regret pp: soft=+0.735, greedy-SNIPS=+0.333, DM=+0.674, OPC=+0.711, NLL=+0.335

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 50.0% | +0.470 |
| 2 | 50.0% | +0.470 |
| 5 | 66.7% | +0.333 |
| 10 | 66.7% | +0.333 |
| inf | 16.7% | +0.819 |
| soft (softmax, clip 10) | 16.7% | +0.735 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 4 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 1 | 1 | 2 |
| **total** | 0 | 1 | 5 | 6 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 1 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 0 | 2 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 1 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 0 | 2 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 1 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 1 | 2 |
| **total** | 4 | 0 | 2 | 6 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 1 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 1 | 2 |
| **total** | 4 | 0 | 2 | 6 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 1 | 1 | 2 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 1 | 0 | 2 |
| **total** | 2 | 2 | 2 | 6 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
