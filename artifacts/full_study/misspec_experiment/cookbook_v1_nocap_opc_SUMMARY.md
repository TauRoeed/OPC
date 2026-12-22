# Cookbook v1 — rescore: capacity ⇒ NLL, no OPC

No new GPU. Source `cookbook_v1_long.csv`.

**Redesign:** Stage-1 `{DM,OPC}` on hybrid SNIPS unchanged. DM-win → HYGIENE only if NLL greedy-ESS ≥ 0.02 (else cannot fairly SNIPS-score NLL). CAPACITY → ship **`nll_mlp64`**, never re-invite OPC. OPC-win → DR widen stays.

## v0 — original runner

| panel | n | mean | **q90** | OPC q90 | DM q90 | nll_mlp q90 | regimes | false-DM | SA_capflip nll_mlp | SA true mlpETO>linOPC |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| F | 40 | +0.820 | **+2.260** | +1.512 | +4.199 | +17.583 | {'ABSTAIN': 21, 'DR': 16, 'ABSTAIN_CONFIRM': 2, 'HYGIENE': 1} | 13/24 | 0/0 | 0/0 |
| N | 40 | +2.496 | **+5.520** | +3.756 | +5.735 | +0.013 | {'ABSTAIN': 12, 'ABSTAIN_CONFIRM': 2, 'HYGIENE': 25, 'DR': 1} | 17/39 | 0/10 | 10/10 |
| all | 80 | +1.658 | **+3.177** | +3.006 | +4.400 | +12.593 | {'ABSTAIN': 33, 'DR': 17, 'ABSTAIN_CONFIRM': 4, 'HYGIENE': 26} | 30/63 | 0/10 | 10/10 |

| cell | ships | mean | q90 |
|---|---|---:|---:|
| Noise_high | {'dm': 10} | +1.400 | +2.106 |
| Rstar_high | {'dm': 10} | +1.591 | +2.538 |
| Rstar_persist | {'dm': 1, 'opc': 9} | +0.988 | +2.331 |
| SA_capflip | {'dm': 9, 'opc': 1} | +4.449 | +7.868 |
| SA_null | {'opc': 3, 'dm': 7} | +1.366 | +3.218 |
| ST_lowESS | {'dm': 10} | +2.543 | +3.456 |
| W0_midN | {'dm': 8, 'opc': 2} | +0.127 | +0.391 |
| W0_smallN | {'dm': 8, 'opc': 2} | +0.799 | +1.614 |

- Beat always-* on **mean**: FAIL (cook +1.658 / OPC +1.544 / DM +2.149)
- Beat always-OPC on **q90**: FAIL (cook +3.177 / OPC +3.006)
- SA_capflip ships nll_mlp64: 0/10 (true mlp-ETO>lin-OPC 10/10)
- Rows where nll_mlp64 is post-oracle: 45/80

## v2 — capacity⇒NLL, no OPC (primary)

| panel | n | mean | **q90** | OPC q90 | DM q90 | nll_mlp q90 | regimes | false-DM | SA_capflip nll_mlp | SA true mlpETO>linOPC |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| F | 40 | +0.820 | **+2.260** | +1.512 | +4.199 | +17.583 | {'ABSTAIN': 23, 'DR': 16, 'HYGIENE': 1} | 13/24 | 0/0 | 0/0 |
| N | 40 | +1.149 | **+3.422** | +3.756 | +5.735 | +0.013 | {'ABSTAIN': 14, 'CAPACITY_NLL': 25, 'DR': 1} | 7/14 | 2/10 | 10/10 |
| all | 80 | +0.984 | **+3.117** | +3.006 | +4.400 | +12.593 | {'ABSTAIN': 37, 'DR': 17, 'HYGIENE': 1, 'CAPACITY_NLL': 25} | 20/38 | 2/10 | 10/10 |

| cell | ships | mean | q90 |
|---|---|---:|---:|
| Noise_high | {'nll_mlp64': 9, 'dm': 1} | +0.201 | +0.433 |
| Rstar_high | {'dm': 5, 'nll_mlp64': 5} | +0.732 | +2.116 |
| Rstar_persist | {'dm': 1, 'opc': 9} | +0.988 | +2.331 |
| SA_capflip | {'dm': 7, 'nll_mlp64': 2, 'opc': 1} | +3.025 | +5.732 |
| SA_null | {'opc': 3, 'dm': 7} | +1.366 | +3.218 |
| ST_lowESS | {'dm': 1, 'nll_mlp64': 9} | +0.637 | +0.637 |
| W0_midN | {'dm': 8, 'opc': 2} | +0.127 | +0.391 |
| W0_smallN | {'dm': 8, 'opc': 2} | +0.799 | +1.614 |

- Beat always-* on **mean**: PASS (cook +0.984 / OPC +1.544 / DM +2.149)
- Beat always-OPC on **q90**: FAIL (cook +3.117 / OPC +3.006)
- SA_capflip ships nll_mlp64: 2/10 (true mlp-ETO>lin-OPC 10/10)
- Rows where nll_mlp64 is post-oracle: 45/80

## v3 — v2 + ABSTAIN→nll_mlp64

| panel | n | mean | **q90** | OPC q90 | DM q90 | nll_mlp q90 | regimes | false-DM | SA_capflip nll_mlp | SA true mlpETO>linOPC |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| F | 40 | +3.903 | **+17.189** | +1.512 | +4.199 | +17.583 | {'ABSTAIN_CAPACITY_NLL': 23, 'DR': 16, 'HYGIENE': 1} | 0/1 | 0/0 | 0/0 |
| N | 40 | +0.111 | **+0.144** | +3.756 | +5.735 | +0.013 | {'ABSTAIN_CAPACITY_NLL': 14, 'CAPACITY_NLL': 25, 'DR': 1} | 0/0 | 9/10 | 10/10 |
| all | 80 | +2.007 | **+4.296** | +3.006 | +4.400 | +12.593 | {'ABSTAIN_CAPACITY_NLL': 37, 'DR': 17, 'HYGIENE': 1, 'CAPACITY_NLL': 25} | 0/1 | 9/10 | 10/10 |

| cell | ships | mean | q90 |
|---|---|---:|---:|
| Noise_high | {'nll_mlp64': 10} | +0.043 | +0.146 |
| Rstar_high | {'nll_mlp64': 10} | +0.000 | +0.000 |
| Rstar_persist | {'nll_mlp64': 1, 'opc': 9} | +0.673 | +2.064 |
| SA_capflip | {'nll_mlp64': 9, 'opc': 1} | +0.401 | +0.626 |
| SA_null | {'opc': 3, 'nll_mlp64': 7} | +0.486 | +0.833 |
| ST_lowESS | {'nll_mlp64': 10} | +0.000 | +0.000 |
| W0_midN | {'nll_mlp64': 7, 'dm': 1, 'opc': 2} | +1.408 | +2.003 |
| W0_smallN | {'nll_mlp64': 8, 'opc': 2} | +13.044 | +18.078 |

- Beat always-* on **mean**: FAIL (cook +2.007 / OPC +1.544 / DM +2.149)
- Beat always-OPC on **q90**: FAIL (cook +4.296 / OPC +3.006)
- SA_capflip ships nll_mlp64: 9/10 (true mlp-ETO>lin-OPC 10/10)
- Rows where nll_mlp64 is post-oracle: 45/80

## Takeaway

Compare v2/v3 to v0 on q90 vs always-OPC and on SA_capflip NLL ships.
Production PL-gap still wants held-out BCE (not in this CSV); ESS-gate is the offline proxy.

Long: `cookbook_v1_nocap_opc_long.csv`
