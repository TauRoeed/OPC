# DM vs OPC triage (SNIPS + ESS)

Recipe: fit DM anyway; fit OPC; compare on held-out SNIPS; ESS gates trust. Menu `{dm, opc}` only. If DM wins → capacity-first (“go wild”).

Grid: **120** runs — F misspec (bias=none) + N noise (bias=high).

Regret pp = 100·(V★₃−V_pick) vs 3-arm oracle `{nll,opc,dm}`. hit2% = agreement with best of `{opc,dm}`.

## Selector ranking (all 120)

| selector | hit2% | mean reg3 pp | p50 | max | mean rel% | DM picks | DM prec | OPC prec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle2 | 100.0 | +0.333 | +0.000 | +3.825 | 1.73 | 52/120 | 100 | 100 |
| hybrid_ess_002 | 74.2 | +0.450 | +0.000 | +4.928 | 2.26 | 63/120 | 67 | 82 |
| hybrid_ess_001 | 72.5 | +0.457 | +0.000 | +4.928 | 2.30 | 61/120 | 66 | 80 |
| hybrid_ess_005 | 72.5 | +0.474 | +0.000 | +4.928 | 2.35 | 65/120 | 65 | 82 |
| hybrid_ess_01 | 66.7 | +0.522 | +0.036 | +4.928 | 2.51 | 62/120 | 60 | 74 |
| ess_elig_005 | 67.5 | +0.532 | +0.029 | +4.928 | 2.54 | 67/120 | 60 | 77 |
| soft_snips | 66.7 | +0.539 | +0.036 | +4.928 | 2.57 | 68/120 | 59 | 77 |
| opc_gate_001 | 66.7 | +0.539 | +0.036 | +4.928 | 2.57 | 68/120 | 59 | 77 |
| greedy_inf | 67.5 | +0.540 | +0.036 | +3.825 | 2.74 | 33/120 | 70 | 67 |
| opc_gate_002 | 65.8 | +0.548 | +0.029 | +4.928 | 2.62 | 71/120 | 58 | 78 |
| opc_gate_005 | 64.2 | +0.580 | +0.194 | +4.928 | 2.72 | 73/120 | 56 | 77 |
| ess_elig_002 | 59.2 | +0.605 | +0.194 | +4.928 | 2.93 | 59/120 | 53 | 66 |
| always_opc | 56.7 | +0.613 | +0.314 | +3.825 | 3.02 | 0/120 | nan | 57 |
| ess_elig_01 | 61.7 | +0.627 | +0.314 | +4.928 | 2.86 | 82/120 | 54 | 79 |
| ess_elig_001 | 55.0 | +0.649 | +0.345 | +4.928 | 3.14 | 44/120 | 48 | 59 |
| always_dm | 43.3 | +1.108 | +0.848 | +4.928 | 4.48 | 120/120 | 43 | nan |
| opc_gate_01 | 39.2 | +1.127 | +0.848 | +4.928 | 4.54 | 113/120 | 41 | 14 |

### soft_snips  (hit2 66.7%, reg3 +0.539 pp, rel 2.57%)

| oracle \ pick | opc | dm | total |
|---|---:|---:|---:|
| opc | 40 | 28 | 68 |
| dm | 12 | 40 | 52 |

### hybrid_ess_002  (hit2 74.2%, reg3 +0.450 pp, rel 2.26%)

| oracle \ pick | opc | dm | total |
|---|---:|---:|---:|
| opc | 47 | 21 | 68 |
| dm | 10 | 42 | 52 |

### opc_gate_002  (hit2 65.8%, reg3 +0.548 pp, rel 2.62%)

| oracle \ pick | opc | dm | total |
|---|---:|---:|---:|
| opc | 38 | 30 | 68 |
| dm | 11 | 41 | 52 |

### oracle2  (hit2 100.0%, reg3 +0.333 pp, rel 1.73%)

| oracle \ pick | opc | dm | total |
|---|---:|---:|---:|
| opc | 68 | 0 | 68 |
| dm | 0 | 52 | 52 |

### always_dm  (hit2 43.3%, reg3 +1.108 pp, rel 4.48%)

| oracle \ pick | opc | dm | total |
|---|---:|---:|---:|
| opc | 0 | 68 | 68 |
| dm | 0 | 52 | 52 |

### always_opc  (hit2 56.7%, reg3 +0.613 pp, rel 3.02%)

| oracle \ pick | opc | dm | total |
|---|---:|---:|---:|
| opc | 68 | 0 | 68 |
| dm | 52 | 0 | 52 |

## Across misspec (F) vs noise (N) — hybrid_ess_002

| slice | n | DM% | hit2% | mean reg3 pp | mean rel% |
|---|---:|---:|---:|---:|---:|
| F | 70 | 23 | 82.9 | +0.086 | 0.29 |
| N | 50 | 94 | 62.0 | +0.959 | 5.03 |

## By cell — hybrid_ess_002

| slice | n | DM% | hit2% | mean reg3 pp | mean rel% |
|---|---:|---:|---:|---:|---:|
| F1_g0_n100k | 10 | 30 | 30.0 | +0.400 | 1.33 |
| F1_g0_n25k | 10 | 80 | 90.0 | +0.012 | 0.04 |
| F1_g0_n6250 | 10 | 30 | 90.0 | +0.029 | 0.10 |
| F2_rstar_g1.0 | 10 | 0 | 100.0 | +0.000 | 0.00 |
| F2_st_g0.5 | 10 | 0 | 100.0 | +0.068 | 0.22 |
| F3_rstar_g0.75 | 10 | 0 | 100.0 | +0.000 | 0.00 |
| F3_softand_g0.5 | 10 | 20 | 70.0 | +0.093 | 0.32 |
| N1_high_g0 | 10 | 100 | 70.0 | +0.856 | 4.55 |
| N2_high_sa_g0.5 | 10 | 80 | 60.0 | +1.152 | 6.10 |
| N3_high_st_g0.5 | 10 | 100 | 60.0 | +1.276 | 6.15 |
| N4_high_rstar_g0 | 10 | 100 | 60.0 | +0.775 | 4.23 |
| N5_high_rstar_g0.5 | 10 | 90 | 60.0 | +0.737 | 4.11 |

## By family×bias — hybrid_ess_002

| slice | n | DM% | hit2% | mean reg3 pp | mean rel% |
|---|---:|---:|---:|---:|---:|
| none|bias=high|γ=0.0 | 20 | 100 | 65.0 | +0.816 | 4.39 |
| none|bias=none|γ=0.0 | 30 | 47 | 70.0 | +0.147 | 0.49 |
| rstar|bias=high|γ=0.5 | 10 | 90 | 60.0 | +0.737 | 4.11 |
| rstar|bias=none|γ=0.75 | 10 | 0 | 100.0 | +0.000 | 0.00 |
| rstar|bias=none|γ=1.0 | 10 | 0 | 100.0 | +0.000 | 0.00 |
| softand|bias=high|γ=0.5 | 10 | 80 | 60.0 | +1.152 | 6.10 |
| softand|bias=none|γ=0.5 | 10 | 20 | 70.0 | +0.093 | 0.32 |
| softthresh|bias=high|γ=0.5 | 10 | 100 | 60.0 | +1.276 | 6.15 |
| softthresh|bias=none|γ=0.5 | 10 | 0 | 100.0 | +0.068 | 0.22 |

## soft_snips slices (baseline duel)

| slice | n | DM% | hit2% | mean reg3 pp | mean rel% |
|---|---:|---:|---:|---:|---:|
| F | 70 | 30 | 70.0 | +0.238 | 0.81 |
| N | 50 | 94 | 62.0 | +0.959 | 5.03 |

| slice | n | DM% | hit2% | mean reg3 pp | mean rel% |
|---|---:|---:|---:|---:|---:|
| F1_g0_n100k | 10 | 10 | 10.0 | +0.588 | 1.98 |
| F1_g0_n25k | 10 | 90 | 80.0 | +0.101 | 0.33 |
| F1_g0_n6250 | 10 | 100 | 20.0 | +0.809 | 2.78 |
| F2_rstar_g1.0 | 10 | 0 | 100.0 | +0.000 | 0.00 |
| F2_st_g0.5 | 10 | 0 | 100.0 | +0.068 | 0.22 |
| F3_rstar_g0.75 | 10 | 0 | 100.0 | +0.000 | 0.00 |
| F3_softand_g0.5 | 10 | 10 | 80.0 | +0.103 | 0.36 |
| N1_high_g0 | 10 | 100 | 70.0 | +0.856 | 4.55 |
| N2_high_sa_g0.5 | 10 | 80 | 60.0 | +1.152 | 6.10 |
| N3_high_st_g0.5 | 10 | 100 | 60.0 | +1.276 | 6.15 |
| N4_high_rstar_g0 | 10 | 100 | 60.0 | +0.775 | 4.23 |
| N5_high_rstar_g0.5 | 10 | 90 | 60.0 | +0.737 | 4.11 |

## “DM ⇒ go wild” routing quality

When the selector ships DM, is the 2-arm oracle also DM (capacity path correct) vs OPC better (false capacity signal)?

| selector | DM ships | oracle=DM | false DM (OPC better) | mean reg3 on DM ships |
|---|---:|---:|---:|---:|
| soft_snips | 68 | 40 | 28 | +0.811 |
| hybrid_ess_002 | 63 | 42 | 21 | +0.746 |
| opc_gate_002 | 71 | 41 | 30 | +0.821 |
| oracle2 | 52 | 52 | 0 | +0.384 |
| always_dm | 120 | 52 | 68 | +1.108 |

## Verdict

- Best-of-`{opc,dm}` (oracle2) leaves only **+0.333 pp** vs 3-arm oracle (NLL leftover).
- `hybrid_ess_002` achieves **+0.450 pp** / **74.2%** hit2 — practical triage.
- Soft SNIPS alone: **+0.539 pp**, **66.7%** hit2.
- F (misspec, bias=none): low regret; N (noise, bias=high): DM often wins SNIPS and capacity is the right next spend.

