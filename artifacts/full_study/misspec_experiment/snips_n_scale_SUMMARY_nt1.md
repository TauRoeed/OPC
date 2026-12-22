# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400000 | 20000 | 10% | 50% | +1.555 | +0.598 | 33.9 | 0.0017 | 0.0287 | 8 | 4/8 |
| 400000 | 50000 | 10% | 30% | +1.436 | +0.970 | 40.9 | 0.0008 | 0.0283 | 8 | 3/8 |
| 400000 | 100000 | 10% | 30% | +1.555 | +0.981 | 46.4 | 0.0005 | 0.0284 | 8 | 3/8 |
| 400000 | 200000 | 10% | 30% | +1.555 | +1.012 | 66.0 | 0.0003 | 0.0284 | 8 | 2/8 |

## Confusion greedy-inf by val_n (train=100k)
