# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 20000 | 20% | 40% | +0.932 | +0.745 | 30.4 | 0.0015 | 0.0283 | 8 | 2/8 |
| 100000 | 50000 | 20% | 40% | +0.932 | +0.679 | 42.2 | 0.0008 | 0.0277 | 8 | 4/8 |
| 100000 | 100000 | 20% | 50% | +0.932 | +0.574 | 63.0 | 0.0006 | 0.0276 | 8 | 4/8 |
| 100000 | 200000 | 20% | 30% | +0.932 | +0.821 | 108.3 | 0.0005 | 0.0275 | 8 | 3/8 |

## Confusion greedy-inf by val_n (train=100k)

### val=20000  hit=4/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 2 | 1 | 5 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 2 |

### val=50000  hit=4/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 4 | 2 | 2 |
| opc | 0 | 0 | 0 |
| dm | 0 | 2 | 0 |

### val=100000  hit=5/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 4 | 3 | 1 |
| opc | 0 | 0 | 0 |
| dm | 0 | 1 | 1 |

### val=200000  hit=3/10
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 3 | 3 | 2 |
| opc | 0 | 0 | 0 |
| dm | 1 | 1 | 0 |
