# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 20000 | 10% | 40% | +1.141 | +0.873 | 21.0 | 0.0011 | 0.0295 | 16 | 7/16 |
| 100000 | 50000 | 10% | 45% | +1.141 | +0.593 | 38.2 | 0.0008 | 0.0298 | 16 | 8/16 |
| 100000 | 100000 | 10% | 35% | +1.141 | +0.800 | 58.2 | 0.0006 | 0.0298 | 16 | 5/16 |
| 100000 | 200000 | 10% | 40% | +1.141 | +0.917 | 73.7 | 0.0004 | 0.0298 | 16 | 5/16 |

## Confusion greedy-inf by val_n (train=100k)

### val=20000  hit=8/20
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 7 | 2 | 7 |
| opc | 1 | 1 | 0 |
| dm | 2 | 0 | 0 |

### val=50000  hit=9/20
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 8 | 3 | 5 |
| opc | 1 | 1 | 0 |
| dm | 1 | 1 | 0 |

### val=100000  hit=7/20
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 5 | 4 | 7 |
| opc | 2 | 0 | 0 |
| dm | 0 | 0 | 2 |

### val=200000  hit=8/20
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 5 | 5 | 6 |
| opc | 1 | 1 | 0 |
| dm | 0 | 0 | 2 |
