# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N4_high_rstar_g0 | high | 0% | 50% | 50% | 0% | 50% | +1.03 | +0.02 | +0.05 | +1.03 | +0.95 |
| N5_high_rstar_g0.5 | high | 50% | 50% | 50% | 50% | 0% | +1.03 | +0.09 | +0.09 | +1.03 | +1.66 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 25.0%
- **greedy SNIPS match oracle: 50.0%**
- always-DM / OPC / NLL: 25.0% / 25.0% / 50.0%
- mean regret pp: soft=+1.032, greedy-SNIPS=+0.054, DM=+1.032, OPC=+1.307, NLL=+0.071

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 50.0% | +0.054 |
| 2 | 50.0% | +0.054 |
| 5 | 50.0% | +0.054 |
| 10 | 50.0% | +0.054 |
| inf | 25.0% | +0.571 |
| soft (softmax, clip 10) | 25.0% | +1.032 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 2 | 2 |
| opc | 0 | 0 | 1 | 1 |
| dm | 0 | 0 | 1 | 1 |
| **total** | 0 | 0 | 4 | 4 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 0 | 0 | 2 |
| opc | 0 | 0 | 1 | 1 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 3 | 0 | 1 | 4 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 0 | 0 | 2 |
| opc | 0 | 0 | 1 | 1 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 3 | 0 | 1 | 4 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 0 | 0 | 2 |
| opc | 0 | 0 | 1 | 1 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 3 | 0 | 1 | 4 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 0 | 0 | 2 |
| opc | 0 | 0 | 1 | 1 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 3 | 0 | 1 | 4 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 1 | 0 | 1 | 2 |
| opc | 0 | 0 | 1 | 1 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 2 | 0 | 2 | 4 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
