# Cookbook v1 — linear regression (no GPU)

Applies DM vs OPC hybrid-ESS SNIPS triage on `snips_ship_rule_long.csv`.
MLP capacity ladder (T7/F4) not executed here.

n=120. Mean reg3=+0.450 pp. hit2=74.2%.

## Acceptance

| test | pass | detail |
|---|---|---|
| P1_overall_reg3<=0.50 | PASS | mean=+0.450 |
| P2_Rstar_opc>=80%_reg<=0.15 | PASS | opc_rate=100% reg=+0.000 |
| P3_g0_largeN_falseDR<=20% | FAIL | false_dr=40% n=20 |
| P4_softand_g0.5_reg<=0.25 | PASS | reg=+0.093 |
| T8_N_when_DM_ship_NLL>OPC>=80% | PASS | rate=89% n=47 |
| T1_F1_100k_oracle2_DM>=70% | PASS | oracle2_dm=100% cook_dm=30% |
| hit2_vs_best_dm_opc | PASS | hit2=74.2% |

**6/7 passed.**

## By cell

| cell | n | DM% | hit2% | mean reg3 | oracle regimes |
|---|---:|---:|---:|---:|---|
| F1_g0_n100k | 10 | 30 | 30 | +0.400 | {'ETO': 10} |
| F1_g0_n25k | 10 | 80 | 90 | +0.012 | {'ETO': 9, 'DR': 1} |
| F1_g0_n6250 | 10 | 30 | 90 | +0.029 | {'DR': 8, 'ETO': 2} |
| F2_rstar_g1.0 | 10 | 0 | 100 | +0.000 | {'DR': 10} |
| F2_st_g0.5 | 10 | 0 | 100 | +0.068 | {'DR': 9, 'NLL': 1} |
| F3_rstar_g0.75 | 10 | 0 | 100 | +0.000 | {'DR': 10} |
| F3_softand_g0.5 | 10 | 20 | 70 | +0.093 | {'DR': 8, 'ETO': 1, 'NLL': 1} |
| N1_high_g0 | 10 | 100 | 70 | +0.856 | {'NLL': 7, 'ETO': 3} |
| N2_high_sa_g0.5 | 10 | 80 | 60 | +1.152 | {'NLL': 9, 'ETO': 1} |
| N3_high_st_g0.5 | 10 | 100 | 60 | +1.276 | {'NLL': 9, 'ETO': 1} |
| N4_high_rstar_g0 | 10 | 100 | 60 | +0.775 | {'ETO': 3, 'NLL': 6, 'DR': 1} |
| N5_high_rstar_g0.5 | 10 | 90 | 60 | +0.737 | {'ETO': 3, 'NLL': 7} |

## Regime confusion (cook \ oracle ETO/DR; NLL-oracle rows still get ETO/DR ship)

- oracle ETO → cook ETO: 23
- oracle ETO → cook DR: 10
- oracle DR → cook ETO: 4
- oracle DR → cook DR: 43
- oracle NLL → cook ETO: 36
- oracle NLL → cook DR: 4

