# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 20000 | 20% | 30% | +0.555 | +0.341 | 39.9 | 0.0020 | 0.0292 | 6 | 3/6 |
| 100000 | 50000 | 20% | 40% | +0.555 | +0.481 | 66.2 | 0.0013 | 0.0290 | 6 | 3/6 |
| 100000 | 100000 | 20% | 20% | +0.555 | +0.436 | 74.0 | 0.0007 | 0.0289 | 6 | 2/6 |
| 100000 | 200000 | 20% | 30% | +0.555 | +0.601 | 79.4 | 0.0004 | 0.0289 | 6 | 1/6 |

## Confusion greedy-inf by val_n (train=100k)

### val=20000  hit=3/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 3 | 0 | 3 |
| opc | 0 | 0 | 2 |
| dm | 2 | 0 | 0 |

### val=50000  hit=4/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 3 | 1 | 2 |
| opc | 1 | 0 | 1 |
| dm | 0 | 1 | 1 |

### val=100000  hit=2/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 2 | 1 | 3 |
| opc | 0 | 0 | 2 |
| dm | 1 | 1 | 0 |

### val=200000  hit=3/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 1 | 2 | 3 |
| opc | 0 | 1 | 1 |
| dm | 0 | 1 | 1 |
