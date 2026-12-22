# SNIPS ship-rule results

Retrain winning HPO configs; select among {nll,opc,dm} by held-out SNIPS (clip:10).
Soft SNIPS = softmax π; **greedy SNIPS** = deterministic argmax π (matches deploy).
Oracle = argmax true greedy CTR of retrained policies.

| cell | bias | soft hit% | greedy-SNIPS hit% | always-NLL% | always-DM% | always-OPC% | regret soft | greedy-SNIPS | NLL | DM | OPC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N1_high_g0 | high | 50% | 0% | 50% | 50% | 0% | +0.69 | +0.73 | +0.04 | +0.69 | +1.31 |
| N2_high_sa_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.17 | +0.00 | +0.00 | +1.17 | +1.16 |
| N3_high_st_g0.5 | high | 0% | 100% | 100% | 0% | 0% | +1.38 | +0.00 | +0.00 | +1.38 | +1.89 |

## Overall (all cells × seeds)

- soft SNIPS match oracle: 16.7%
- **greedy SNIPS match oracle: 66.7%**
- always-DM / OPC / NLL: 16.7% / 0.0% / 83.3%
- mean regret pp: soft=+1.079, greedy-SNIPS=+0.242, DM=+1.079, OPC=+1.454, NLL=+0.012

## Greedy SNIPS clip ladder

| clip M | hit% | mean regret pp |
|---|---:|---:|
| 1 | 83.3% | +0.012 |
| 2 | 83.3% | +0.012 |
| 5 | 83.3% | +0.012 |
| 10 | 66.7% | +0.242 |
| inf | 33.3% | +0.613 |
| soft (softmax, clip 10) | 16.7% | +1.079 |

## Confusion: soft SNIPS (softmax π, clip 10)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 5 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 0 | 0 | 1 | 1 |
| **total** | 0 | 0 | 6 | 6 |

## Confusion: greedy SNIPS clip:1

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 6 | 0 | 0 | 6 |

## Confusion: greedy SNIPS clip:2

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 6 | 0 | 0 | 6 |

## Confusion: greedy SNIPS clip:5

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 5 | 0 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 6 | 0 | 0 | 6 |

## Confusion: greedy SNIPS clip:10

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 4 | 0 | 1 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 5 | 0 | 1 | 6 |

## Confusion: greedy SNIPS clip:inf

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 2 | 3 | 0 | 5 |
| opc | 0 | 0 | 0 | 0 |
| dm | 1 | 0 | 0 | 1 |
| **total** | 3 | 3 | 0 | 6 |

Wrote `artifacts/full_study/misspec_experiment/snips_ship_rule_long.csv`.
