# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 67% | 67% | 33% | 67% | 0% | +0.33 | +0.02 | +0.10 | +0.33 | +1.00 |
| N5_high_rstar_g0.5 | high | 33% | 67% | 67% | 33% | 0% | +0.37 | +0.05 | +0.05 | +0.37 | +0.62 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 50.0%
- **greedy SNIPS match oracle: 66.7%**
- always-DM / OPC / NLL: 50.0% / 0.0% / 50.0%
- mean regret pp: soft=+0.351, greedy-SNIPS=+0.035, DM=+0.351, OPC=+0.808, NLL=+0.075

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 66.7% | +0.035 |
| 2 | 66.7% | +0.035 |
| 5 | 66.7% | +0.035 |
| 10 | 66.7% | +0.035 |
| inf | 16.7% | +0.765 |
| soft (softmax, clip 10) | 50.0% | +0.351 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 3 | 3 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 3 | 3 |
| **total** | 0 | 0 | 6 | 6 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 0 | 3 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 1 | 3 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 0 | 3 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 1 | 3 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 0 | 3 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 1 | 3 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 3 | 0 | 0 | 3 |
| opc | 0 | 0 | 0 | 0 |
| dm | 2 | 0 | 1 | 3 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 3 | 3 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 2 | 1 | 3 |
| **total** | 0 | 2 | 4 | 6 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
