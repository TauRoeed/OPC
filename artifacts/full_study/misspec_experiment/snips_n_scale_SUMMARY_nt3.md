# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400000 | 20000 | 20% | 30% | +1.466 | +0.947 | 33.8 | 0.0017 | 0.0294 | 7 | 2/7 |
| 400000 | 50000 | 20% | 50% | +1.466 | +0.430 | 60.2 | 0.0012 | 0.0293 | 7 | 4/7 |
| 400000 | 100000 | 20% | 60% | +1.730 | +0.540 | 94.2 | 0.0009 | 0.0292 | 7 | 4/7 |
| 400000 | 200000 | 20% | 60% | +1.730 | +0.283 | 140.9 | 0.0007 | 0.0291 | 7 | 5/7 |

## Confusion greedy-inf by val_n (train=100k)
