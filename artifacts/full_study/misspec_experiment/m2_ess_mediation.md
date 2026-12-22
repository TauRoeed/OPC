# M2 — ESS mediation

Model (seed-level):  $D = \alpha + \beta_N \log N + \beta_\rho \rho_{\%} + \beta_{N\rho}(\log N)\rho_{\%} + \varepsilon$
where $\rho_{\%}=100\cdot\mathrm{ESS}_{\mathrm{OPC}}/N$.

Source: `ess_everywhere_long.csv` focus tags: SoftAND sm/p5/inf + SoftThresh p2/p2b/inf.

| block | n | α | β_logN | β_ρ% | β_logN×ρ | R² | corr(ρ,D) | mean ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all SoftAND/ST focus tags | 960 | -5.075* | +0.519* | +10.010* | -0.994* | 0.193 | -0.147 | 0.65% |
| SoftAND (sm+p5+inf) | 550 | -2.686* | +0.283* | +7.697* | -0.760* | 0.193 | +0.003 | 0.75% |
| SoftThresh (p2+p2b+inf) | 410 | -6.617* | +0.670* | +11.334* | -1.130* | 0.207 | -0.267 | 0.52% |
| SoftAND γ=0 (sm/p5/inf) | 70 | +5.411* | -0.518* | +4.528* | -0.448* | 0.658 | +0.262 | 0.83% |
| SoftAND γ=0.5 (sm/p5/inf) | 240 | -1.586* | +0.127* | +6.796* | -0.651* | 0.309 | +0.144 | 0.78% |
| SoftAND γ=2 (sm/p5/inf) | 240 | -4.261* | +0.479* | +7.364* | -0.733* | 0.182 | -0.108 | 0.69% |

\* = |t|>1.96. **Prediction from protocol:** β_ρ weak / wrong-signed for explaining OPC wins;
ρ alone should not flip the winner vs D-CI rule.

## ρ tertiles vs mean D

| ρ bin | n | mean D | mean ρ | frac D>0 |
|---|---:|---:|---:|---:|
| lowρ | 317 | +1.252 | 0.14% | 59% |
| midρ | 316 | +0.022 | 0.49% | 43% |
| highρ | 327 | +0.126 | 1.29% | 47% |

**Kill check:** median-ρ→OPC rule disagrees with sign(D) on **56.0%** of cells (protocol kill if >20%).
