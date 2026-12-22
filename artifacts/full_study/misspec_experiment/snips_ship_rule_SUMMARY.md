# SNIPS ship-rule + literature gates

Diagnostics/gates from OPE practice: ESS=(∑w)²/∑w² (Owen), relative ESS/N≈10–20% instability rule-of-thumb,
greedy match-frac (deterministic support), mean weight (overlap mass), switch soft↔greedy, pessimistic LCB V̂−c/√ESS.

Regret pp = 100·(V★−V_pick). Rel% = 100·(V★−V_pick)/V★ (fraction of oracle CTR lost).

| selector | hit% | mean regret pp | p50 pp | max pp | mean rel% | p50 rel% |
|---|---:|---:|---:|---:|---:|---:|
| gate_hybrid_ess002 | 55.0 | +0.450 | +0.000 | +4.928 | 2.26 | 0.00 |
| gate_switch_ess005 | 55.0 | +0.456 | +0.000 | +4.928 | 2.29 | 0.00 |
| gate_match015 | 54.2 | +0.471 | +0.000 | +4.928 | 2.37 | 0.00 |
| gate_hybrid_ess005 | 53.3 | +0.474 | +0.000 | +4.928 | 2.35 | 0.00 |
| gate_switch_ess01 | 52.5 | +0.476 | +0.000 | +4.928 | 2.36 | 0.00 |
| gate_ess005 | 53.3 | +0.481 | +0.000 | +4.928 | 2.37 | 0.00 |
| gate_hybrid_ess001 | 54.2 | +0.490 | +0.000 | +4.928 | 2.41 | 0.00 |
| gate_switch_ess002 | 53.3 | +0.491 | +0.000 | +4.928 | 2.47 | 0.00 |
| gate_ess002 | 52.5 | +0.516 | +0.000 | +4.928 | 2.62 | 0.00 |
| gate_wmean005 | 54.2 | +0.520 | +0.000 | +5.984 | 2.35 | 0.00 |
| gate_wmean01 | 54.2 | +0.520 | +0.000 | +5.984 | 2.35 | 0.00 |
| gate_wmean02 | 54.2 | +0.520 | +0.000 | +5.984 | 2.35 | 0.00 |
| gate_wmean05 | 54.2 | +0.520 | +0.000 | +5.984 | 2.35 | 0.00 |
| greedy_inf | 54.2 | +0.520 | +0.000 | +5.984 | 2.35 | 0.00 |
| gate_hybrid_ess01 | 48.3 | +0.522 | +0.036 | +4.928 | 2.51 | 0.20 |
| gate_lcb10 | 49.2 | +0.524 | +0.035 | +3.825 | 2.63 | 0.16 |
| gate_ess015 | 49.2 | +0.535 | +0.029 | +4.928 | 2.56 | 0.13 |
| soft_snips | 48.3 | +0.539 | +0.036 | +4.928 | 2.57 | 0.20 |
| gate_switch_ess001 | 50.8 | +0.552 | +0.000 | +4.928 | 2.72 | 0.00 |
| gate_lcb20 | 48.3 | +0.554 | +0.054 | +3.825 | 2.77 | 0.31 |
| gate_lcb05 | 48.3 | +0.589 | +0.054 | +5.984 | 2.74 | 0.31 |
| gate_ess001 | 48.3 | +0.593 | +0.036 | +4.928 | 2.95 | 0.20 |
| always_opc | 39.2 | +0.613 | +0.314 | +3.825 | 3.02 | 1.21 |
| gate_lcb50 | 44.2 | +0.615 | +0.123 | +3.825 | 3.01 | 0.53 |
| gate_ess01 | 43.3 | +0.622 | +0.295 | +4.928 | 2.84 | 1.02 |
| gate_match01 | 45.0 | +0.652 | +0.156 | +5.984 | 3.11 | 0.55 |
| gate_match02 | 42.5 | +0.703 | +0.345 | +4.928 | 3.11 | 1.18 |
| gate_match005 | 41.7 | +0.712 | +0.295 | +5.984 | 3.35 | 1.02 |
| always_dm | 27.5 | +1.108 | +0.848 | +4.928 | 4.48 | 4.30 |
| greedy_c10 | 42.5 | +1.861 | +0.396 | +13.030 | 6.42 | 1.33 |
| always_nll | 33.3 | +2.431 | +1.083 | +13.367 | 8.39 | 3.79 |

## Confusion matrices

### gate_hybrid_ess002  (hit 55.0%, regret +0.450 pp, rel 2.26%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 4 | 36 | 40 |
| opc | 0 | 43 | 4 | 47 |
| dm | 0 | 10 | 23 | 33 |

### gate_switch_ess005  (hit 55.0%, regret +0.456 pp, rel 2.29%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 4 | 36 | 40 |
| opc | 0 | 43 | 4 | 47 |
| dm | 0 | 10 | 23 | 33 |

### gate_match015  (hit 54.2%, regret +0.471 pp, rel 2.37%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 5 | 35 | 40 |
| opc | 1 | 42 | 4 | 47 |
| dm | 0 | 10 | 23 | 33 |

### gate_hybrid_ess005  (hit 53.3%, regret +0.474 pp, rel 2.35%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 4 | 36 | 40 |
| opc | 0 | 41 | 6 | 47 |
| dm | 0 | 10 | 23 | 33 |

### gate_switch_ess01  (hit 52.5%, regret +0.476 pp, rel 2.36%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 4 | 36 | 40 |
| opc | 0 | 40 | 7 | 47 |
| dm | 0 | 10 | 23 | 33 |

### gate_ess005  (hit 53.3%, regret +0.481 pp, rel 2.37%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 4 | 36 | 40 |
| opc | 0 | 41 | 6 | 47 |
| dm | 0 | 10 | 23 | 33 |

### greedy_inf  (hit 54.2%, regret +0.520 pp, rel 2.35%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 15 | 14 | 11 | 40 |
| opc | 9 | 35 | 3 | 47 |
| dm | 5 | 13 | 15 | 33 |

### soft_snips  (hit 48.3%, regret +0.539 pp, rel 2.57%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 3 | 37 | 40 |
| opc | 0 | 37 | 10 | 47 |
| dm | 0 | 12 | 21 | 33 |

### always_opc  (hit 39.2%, regret +0.613 pp, rel 3.02%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 40 | 0 | 40 |
| opc | 0 | 47 | 0 | 47 |
| dm | 0 | 33 | 0 | 33 |

### always_dm  (hit 27.5%, regret +1.108 pp, rel 4.48%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 0 | 0 | 40 | 40 |
| opc | 0 | 0 | 47 | 47 |
| dm | 0 | 0 | 33 | 33 |

### greedy_c10  (hit 42.5%, regret +1.861 pp, rel 6.42%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 37 | 0 | 3 | 40 |
| opc | 39 | 6 | 2 | 47 |
| dm | 18 | 7 | 8 | 33 |

### always_nll  (hit 33.3%, regret +2.431 pp, rel 8.39%)

| oracle \ pick | nll | opc | dm | total |
|---|---:|---:|---:|---:|
| nll | 40 | 0 | 0 | 40 |
| opc | 47 | 0 | 0 | 47 |
| dm | 33 | 0 | 0 | 33 |

## Greedy unclipped ESS/N & match-frac

- **nll**: ESS/N mean=0.0087 (p50=0.0025); match mean=0.0829 (p50=0.0872)
- **opc**: ESS/N mean=0.0546 (p50=0.0631); match mean=0.1599 (p50=0.1874)
- **dm**: ESS/N mean=0.0582 (p50=0.0706); match mean=0.1421 (p50=0.1907)
