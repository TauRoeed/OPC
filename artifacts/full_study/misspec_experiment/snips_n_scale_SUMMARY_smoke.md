# SNIPS N-scale (val prefixes; N-panel)

Train once per (cell, seed, train_n); OPE on val prefixes. HPO knobs from N=100k winners.

| train_n | val_n | soft hit% | ginf hit% | soft regret | ginf regret | NLL abs ESS | NLL ESS/N | NLL match | #oracle=NLL | ginf→NLL when oracle=NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100000 | 20000 | 0% | 0% | +1.449 | +1.449 | 24.4 | 0.0012 | 0.0210 | 1 | 0/1 |
| 100000 | 50000 | 0% | 100% | +1.449 | +0.000 | 77.4 | 0.0015 | 0.0207 | 1 | 1/1 |
| 100000 | 100000 | 0% | 0% | +1.449 | +1.418 | 62.0 | 0.0006 | 0.0208 | 1 | 0/1 |
| 100000 | 200000 | 0% | 0% | +1.449 | +1.418 | 136.6 | 0.0007 | 0.0203 | 1 | 0/1 |

## Confusion greedy-inf by val_n (train=100k)

### val=20000  hit=0/1
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 0 | 0 | 1 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

### val=50000  hit=1/1
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 1 | 0 | 0 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

### val=100000  hit=0/1
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 0 | 1 | 0 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |

### val=200000  hit=0/1
| oracle \ ginf | nll | opc | dm |
|---|---:|---:|---:|
| nll | 0 | 1 | 0 |
| opc | 0 | 0 | 0 |
| dm | 0 | 0 | 0 |
