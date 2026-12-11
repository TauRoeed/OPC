# Usage-regime g summary

Flagship: ||g|| = DR residual score at soft-ETO (locked protocol).
Gaps D, D_DM, Delta_ETO from existing Paper A/B CSVs (pp).
ETO-OK when |C_z|<1.96 (DM over-optimism null). ||g|| ranks matched-B cells.

| cell | γ | N | mean ||g|| | mean g_z | mean C | mean C_z | null% | D_DM | Δ_ETO |
|---|---|---|---|---|---|---|---|---|---|
| F1_g0_n6250 | 0 | 6250 | 0.1964 [0.176,0.2169] | 2.67 | -0.004427 | -0.09 | 100% | +0.83 | +8.73 |
| F1_g0_n25k | 0 | 25000 | 0.12 [0.1043,0.1356] | 2.98 | +0.005507 | 0.17 | 100% | -0.27 | +6.53 |
| F1_g0_n100k | 0 | 100000 | 0.0866 [0.08293,0.09028] | 3.47 | +0.0006328 | 0.03 | 100% | -0.66 | +2.20 |
| F2_st_g0.5 | 0.5 | 100000 | 0.1101 [0.08838,0.1319] | 3.45 | +0.006248 | 0.32 | 90% | +1.35 | -0.52 |
| F2_rstar_g1.0 | 1 | 100000 | 0.1232 [0.1053,0.1412] | 4.36 | +0.01201 | 0.60 | 80% | +3.15 | -0.62 |
| F3_softand_g0.5 | 0.5 | 100000 | 0.09481 [0.08376,0.1059] | 3.50 | +0.002853 | 0.14 | 100% | +0.97 | +0.21 |
| F3_rstar_g0.75 | 0.75 | 100000 | 0.1089 [0.09569,0.1222] | 4.13 | +0.005277 | 0.27 | 90% | +2.03 | +0.12 |

## Falsification

- **F1** `F1_g0_n25k` null-cover=100% (want ≥90% for soft pass; ≥70% early smoke)
- **F1** `F1_g0_n100k` null-cover=100% (want ≥90% for soft pass; ≥70% early smoke)
- **F2** ‖g‖ R*=0.1232 vs ST=0.1101 → PASS; C R*=+0.01201 vs ST=+0.006248 (more negative = more DR need)
- **F3** ‖g‖ R*=0.1089 vs SoftAND=0.09481 → PASS; C R*=+0.005277 vs SoftAND=+0.002853
- Spearman(‖g‖, D_DM) over residual+γ0@100k seed-rows: ρ=0.584 (p=8.63e-06)

Wrote `artifacts/full_study/misspec_experiment/usage_regime_g_long.csv`.
