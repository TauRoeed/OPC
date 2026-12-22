# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 20000 | 20% | 60% | +1.443 | +0.667 | 22.7 | 0.0011 | 0.0280 | 7 | 5/7 |
| 100000 | 50000 | 20% | 50% | +1.443 | +0.957 | 38.5 | 0.0008 | 0.0282 | 7 | 4/7 |
| 100000 | 100000 | 20% | 40% | +1.216 | +0.517 | 45.5 | 0.0005 | 0.0283 | 7 | 4/7 |
| 100000 | 200000 | 20% | 50% | +1.443 | +0.905 | 74.5 | 0.0004 | 0.0284 | 7 | 4/7 |

## Confusion greedy-inf by val_n (train=100k)

### val=20000  hit=6/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 5 | 2 | 0 |
| opc | 0 | 1 | 0 |
| dm | 0 | 2 | 0 |

### val=50000  hit=5/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 4 | 2 | 1 |
| opc | 0 | 1 | 0 |
| dm | 0 | 2 | 0 |

### val=100000  hit=4/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 4 | 2 | 1 |
| opc | 1 | 0 | 0 |
| dm | 1 | 1 | 0 |

### val=200000  hit=5/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 4 | 1 | 2 |
| opc | 0 | 0 | 1 |
| dm | 0 | 1 | 1 |
