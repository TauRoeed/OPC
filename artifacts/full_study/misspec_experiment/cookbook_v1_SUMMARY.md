# Cookbook v1 — MVP trial (PROTOCOL_DRAFT_offpolicy_cookbook §2/§4)

n=80 (cell × seed). SELECT = 20k val (also used by study HPO); CONFIRM = fresh 20k logs.
Duel: hybrid ESS trust rule=frac τ=0.02 E_min=200.0; ABSTAIN |Δ|≤1.0·se (paired boot B=400); HYGIENE κ=0.5.
Regret = true greedy CTR pp vs **post oracle** = best of {nll,dm,opc} ∪ {nll,dm,opc}_mlp64.

## Primary: post-action regret by panel (pp)

| panel | n | cookbook mean | **cookbook q90** | AW mean | AW q90 | stage-1 only q90 | always-OPC q90 | always-DM q90 | always-NLL q90 | best-linear q90 | false-DM (vs lin OPC) | ABSTAIN% | widened% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F | 40 | +0.820 | **+2.260** | +0.789 | +2.260 | +2.260 | +1.512 | +4.199 | +9.842 | +1.512 | 54% (13/24) | 57% | 40% |
| N | 40 | +2.496 | **+5.520** | +2.322 | +5.520 | +5.520 | +3.756 | +5.735 | +3.075 | +2.614 | 44% (17/39) | 35% | 2% |
| all | 80 | +1.658 | **+3.177** | +1.556 | +3.177 | +3.177 | +3.006 | +4.400 | +7.793 | +2.375 | 48% (30/63) | 46% | 21% |

## By cell

| cell | panel | n | regimes | ships | reg_post mean | q90 | AW reg_post mean | reg_lin3 mean | always-OPC | always-DM | ladder lift (widened) | NLL leftover |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W0_smallN | F | 10 | {'ABSTAIN': 8, 'DR': 2} | {'dm': 8, 'opc': 2} | +0.799 | +1.614 | +0.675 | +0.488 | +0.323 | +1.120 | +0.000 (n=2) | +0.000 |
| W0_midN | F | 10 | {'ABSTAIN': 6, 'ABSTAIN_CONFIRM': 1, 'HYGIENE': 1, 'DR': 2} | {'dm': 8, 'opc': 2} | +0.127 | +0.391 | +0.127 | +0.127 | +0.661 | +0.001 | +0.000 (n=2) | +0.000 |
| SA_null | F | 10 | {'DR': 3, 'ABSTAIN': 6, 'ABSTAIN_CONFIRM': 1} | {'opc': 3, 'dm': 7} | +1.366 | +3.218 | +1.366 | +0.471 | +0.911 | +1.871 | +0.000 (n=3) | +0.013 |
| SA_capflip | N | 10 | {'ABSTAIN': 5, 'ABSTAIN_CONFIRM': 2, 'HYGIENE': 2, 'DR': 1} | {'dm': 9, 'opc': 1} | +4.449 | +7.868 | +3.745 | +1.675 | +3.192 | +4.776 | +0.000 (n=1) | +0.377 |
| Rstar_persist | F | 10 | {'ABSTAIN': 1, 'DR': 9} | {'dm': 1, 'opc': 9} | +0.988 | +2.331 | +0.988 | +0.246 | +0.742 | +3.888 | +0.000 (n=9) | +0.000 |
| Rstar_high | N | 10 | {'ABSTAIN': 5, 'HYGIENE': 5} | {'dm': 10} | +1.591 | +2.538 | +1.591 | +0.700 | +1.902 | +1.591 | — | +0.625 |
| Noise_high | N | 10 | {'HYGIENE': 9, 'ABSTAIN': 1} | {'dm': 10} | +1.400 | +2.106 | +1.409 | +0.856 | +1.920 | +1.400 | — | +0.684 |
| ST_lowESS | N | 10 | {'ABSTAIN': 1, 'HYGIENE': 9} | {'dm': 10} | +2.543 | +3.456 | +2.543 | +1.276 | +2.702 | +2.543 | — | +0.934 |

## Pass bars

| bar | primary (§2 node 3) | AW (ABSTAIN still widens) |
|---|---|---|
| P1 mean regret vs 3-arm linear oracle ≤0.50 (MVP, not 120-grid) | FAIL +0.730 | FAIL +0.628 |
| P2 beats always-OPC and always-DM (mean post regret) | FAIL cook +1.658 / OPC +1.544 / DM +2.149 | FAIL cook +1.556 / OPC +1.544 / DM +2.149 |
| P3 R* OPC-family ship ≥80% & reg ≤0.15 | FAIL OPC 90% reg +0.246 | FAIL OPC 90% reg +0.246 |
| P4 SoftAND γ=0.5 reg ≤0.25 | FAIL +0.471 | FAIL +0.471 |
| P5/F4 SoftAND γ=2 ships widened ETO ≥7/10 | FAIL 0/10 (true mlp-ETO>lin-OPC 10/10) | FAIL 0/10 (true mlp-ETO>lin-OPC 10/10) |
| HARD false-DM on residual/N DM-ships ≤15% (vs lin OPC; any-rung OPC) | FAIL 51% (24/47); any-rung 87% | FAIL 55% (24/44); any-rung 86% |

## Diagnostics

- Stage-1 power (F): median |Δ| 0.0118 vs median boot se 0.0119.
- Stage-1 power (N): median |Δ| 0.0229 vs median boot se 0.0146.
- HYGIENE rows where true NLL ≥ DM (Δ_ETO sign wrong; NLL scored by soft SNIPS, T2/T3): 20/26; NLL_mlp64 > shipped DM: 24/26.
- Widened rows where a wide arm was truly better but the re-duel kept the incumbent: 15/17.
- Post oracle arm counts: {'opc_mlp64': 15, 'opc': 6, 'dm': 11, 'dm_mlp64': 2, 'nll_mlp64': 45, 'nll': 1}.

ESS rule sensitivity: Stage-1 point pick differs between ESS/N≥τ and ESS≥E_min on 2% of rows.
mlp params from linear fallback: 0 arm-rows of 240.
Wall: median 18s per cell×seed (setup 4s).

Long table: `artifacts/full_study/misspec_experiment/cookbook_v1_long.csv`.
