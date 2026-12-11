# Pessimistic / unclipped C,g follow-up

Clean baseline median g_lcb @ γ=0,N=100k: clip=0.03359, raw=0

## Per-cell means

| cell | D_DM | clip C | clip |C|_lcb | clip g_lcb | raw C | raw |C|_lcb | raw g_lcb | raw w_p99 | raw ess |
|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | +0.83 | -0.004427 | 0 | 0.04279 | -72.67 | 1.07 | 1.987 | 1.503e+04 | 0.003 |
| F1_g0_n25k | -0.27 | +0.005507 | 0 | 0.03352 | +32.5 | 3.969 | 9.365 | 1.504e+04 | 0.001 |
| F1_g0_n100k | -0.66 | +0.0006328 | 0 | 0.03581 | -3.1 | 2.901 | 7.871 | 1.519e+04 | 0.000 |
| F2_st_g0.5 | +1.35 | +0.006248 | 0.0006639 | 0.0451 | -3.101 | 0.3994 | 4.948 | 1.519e+04 | 0.000 |
| F2_rstar_g1.0 | +3.15 | +0.01201 | 0.0003838 | 0.06437 | +13.9 | 0.2762 | 8.095 | 1.519e+04 | 0.000 |
| F3_softand_g0.5 | +0.97 | +0.002853 | 0 | 0.03778 | -8.368 | 2.378 | 8.332 | 1.519e+04 | 0.000 |
| F3_rstar_g0.75 | +2.03 | +0.005277 | 0.001688 | 0.05546 | -0.1767 | 0.4219 | 12.67 | 1.519e+04 | 0.000 |

## Routing rates (ETO-OK specificity on F1; DR-call power on residual)

| rule | weight | F1 ETO-OK% (want high) | resid DR-call% | R* DR-call% | SoftAND DR-call% |
|---|---|---|---|---|---|
| R0_|Cz|<1.96 (ETO-OK) | clip | 100% | 10% power | 15% | 0% |
| R2_|C|_lcb==0 (ETO-OK) | clip | 100% | 10% power | 15% | 0% |
| R3_g_lcb<=base (ETO-OK) | clip | 50% | 82% power | 100% | 60% |
| DR_if_|C|_lcb>0 | clip | 100% (1−falseDR) | 10% | 15% | 0% |
| DR_if_g_lcb>base | clip | 50% (1−falseDR) | 82% | 100% | 60% |
| R4_union | clip | 50% (1−falseDR) | 82% | 100% | 60% |
| R0_|Cz|<1.96 (ETO-OK) | raw | 75% | 20% power | 15% | 30% |
| R2_|C|_lcb==0 (ETO-OK) | raw | 75% | 20% power | 15% | 30% |
| R3_g_lcb<=base (ETO-OK) | raw | 70% | 48% power | 60% | 40% |
| DR_if_|C|_lcb>0 | raw | 75% (1−falseDR) | 20% | 15% | 30% |
| DR_if_g_lcb>base | raw | 70% (1−falseDR) | 48% | 60% | 40% |
| R4_union | raw | 60% (1−falseDR) | 52% | 60% | 50% |

## Matched-B orderings on g_lcb (pessimistic ‖g‖)

- **clip F2:** g_lcb R*=0.06437 vs ST=0.0451 → PASS
- **clip F3:** g_lcb R*=0.05546 vs SoftAND=0.03778 → PASS
- **raw F2:** g_lcb R*=8.095 vs ST=4.948 → PASS
- **raw F3:** g_lcb R*=12.67 vs SoftAND=8.332 → PASS

## Spearman(g_lcb, D_DM)

- clip: ρ=0.509 (p=0.00016, n=50)
- raw: ρ=0.020 (p=0.889, n=50)

Wrote `artifacts/full_study/misspec_experiment/usage_regime_g_pessimistic_long.csv`.
