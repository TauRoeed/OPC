# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 0% | 50% | 100% | 0% | 0% | +1.11 | +0.42 | +0.00 | +1.11 | +1.33 |
| N5_high_rstar_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.13 | +0.00 | +0.00 | +1.13 | +1.52 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 0.0%
- **greedy SNIPS match oracle: 75.0%**
- always-DM / OPC / NLL: 0.0% / 0.0% / 100.0%
- mean regret pp: soft=+1.117, greedy-SNIPS=+0.212, DM=+1.117, OPC=+1.425, NLL=+0.000

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 100.0% | +0.000 |
| 2 | 100.0% | +0.000 |
| 5 | 75.0% | +0.212 |
| 10 | 75.0% | +0.212 |
| inf | 50.0% | +0.576 |
| soft (softmax, clip 10) | 0.0% | +1.117 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 4 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 0 | 0 | 4 | 4 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 4 | 0 | 0 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 4 | 0 | 0 | 4 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 4 | 0 | 0 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 4 | 0 | 0 | 4 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 1 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 3 | 0 | 1 | 4 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 1 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 3 | 0 | 1 | 4 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 2 | 0 | 4 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 0 | 0 |
| **total** | 2 | 2 | 0 | 4 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
