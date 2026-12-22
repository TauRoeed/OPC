# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400000 | 20000 | 10% | 60% | +1.577 | +0.669 | 42.7 | 0.0021 | 0.0287 | 17 | 11/17 |
| 400000 | 50000 | 10% | 55% | +1.483 | +0.554 | 49.8 | 0.0010 | 0.0290 | 17 | 10/17 |
| 400000 | 100000 | 10% | 40% | +1.483 | +0.845 | 56.6 | 0.0006 | 0.0289 | 17 | 8/17 |
| 400000 | 200000 | 10% | 35% | +1.483 | +1.077 | 71.6 | 0.0004 | 0.0290 | 17 | 5/17 |

## Confusion greedy-inf by val_n (train=100k)
