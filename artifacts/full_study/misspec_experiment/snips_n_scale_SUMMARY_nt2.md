# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400000 | 20000 | 0% | 50% | +2.094 | +0.698 | 31.7 | 0.0016 | 0.0292 | 10 | 5/10 |
| 400000 | 50000 | 0% | 50% | +1.950 | +0.675 | 45.7 | 0.0009 | 0.0288 | 10 | 5/10 |
| 400000 | 100000 | 0% | 40% | +1.950 | +0.960 | 54.2 | 0.0005 | 0.0285 | 10 | 4/10 |
| 400000 | 200000 | 0% | 40% | +2.040 | +1.039 | 89.4 | 0.0004 | 0.0286 | 10 | 4/10 |

## Confusion greedy-inf by val_n (train=100k)
