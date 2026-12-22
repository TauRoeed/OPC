# Cookbook v1 — ABSTAIN → one NLL widen + A/B {DM, nll_mlp}

**Date:** 2026-12-12 (Asia/Jerusalem). **No new GPU** — rescore of `cookbook_v1_long.csv`.

## Locked rule set under study

1. **Stage-1:** duel `{DM, OPC}` on hybrid SNIPS; ABSTAIN if inconclusive.
2. **OPC wins:** DR path (OPC may widen); OPC stays in the menu.
3. **DM wins:** HYGIENE (ship DM) only if NLL is greedily ESS-scoreable and PL-gap large; else **CAPACITY → ship `nll_mlp64`, no OPC**.
4. **ABSTAIN:** run **one likelihood widen**; A/B **`{DM, nll_mlp64}` only** (no OPC).

Offline stand-in for (4): pick by simulator greedy CTR (`v_ab_oracle`), plus a 0.25pp-margin variant (`v_ab_margin`). That is a **lab ceiling** for a well-powered online A/B — not yet a production offline proxy (need held-out BCE or plug-in-$\hat q$ comparison).

Grid: **8 cells × 10 seeds = 80** rows. ABSTAIN rows: **37/80**. On ABSTAIN, oracle A/B picks nll_mlp **21**, DM **16**.

## v0 — original runner (reference FAIL)

ABSTAIN→ship DM; capacity ladder still SNIPS-duels OPC.

| panel | n | mean±se | **q90** | always-OPC q90 | always-DM q90 | ships | false-DM |
|---|---:|---:|---:|---:|---:|---|---:|
| F | 40 | +0.820±0.163 | **+2.260** | +1.512 | +4.199 | {'dm': 24, 'opc': 16} | 13/24 |
| N | 40 | +2.496±0.297 | **+5.520** | +3.756 | +5.735 | {'dm': 39, 'opc': 1} | 17/39 |
| all | 80 | +1.658±0.193 | **+3.177** | +3.006 | +4.400 | {'dm': 63, 'opc': 17} | 30/63 |

| cell | n | mean±se | q90 | ships | ABSTAIN A/B→nll |
|---|---:|---:|---:|---|---:|
| Noise_high | 10 | +1.400±0.209 | +2.106 | {'dm': 10} | 0/1 |
| Rstar_high | 10 | +1.591±0.232 | +2.538 | {'dm': 10} | 0/5 |
| Rstar_persist | 10 | +0.988±0.342 | +2.331 | {'dm': 1, 'opc': 9} | 0/1 |
| SA_capflip | 10 | +4.449±0.735 | +7.868 | {'dm': 9, 'opc': 1} | 0/7 |
| SA_null | 10 | +1.366±0.424 | +3.218 | {'opc': 3, 'dm': 7} | 0/7 |
| ST_lowESS | 10 | +2.543±0.490 | +3.456 | {'dm': 10} | 0/1 |
| W0_midN | 10 | +0.127±0.096 | +0.391 | {'dm': 8, 'opc': 2} | 0/7 |
| W0_smallN | 10 | +0.799±0.254 | +1.614 | {'dm': 8, 'opc': 2} | 0/8 |

- vs always-OPC/DM **mean**: FAIL (cook +1.658±0.193 / OPC +1.544 / DM +2.149)
- vs always-OPC **q90**: FAIL (cook +3.177 / OPC +3.006)
- SA_capflip: ships nll_mlp 0/10; true mlp-ETO>lin-OPC 10/10; mean +4.449

## v_keep — capacity⇒NLL, ABSTAIN keeps DM

No OPC on capacity; ABSTAIN does not widen.

| panel | n | mean±se | **q90** | always-OPC q90 | always-DM q90 | ships | false-DM |
|---|---:|---:|---:|---:|---:|---|---:|
| F | 40 | +0.820±0.163 | **+2.260** | +1.512 | +4.199 | {'dm': 24, 'opc': 16} | 13/24 |
| N | 40 | +1.149±0.304 | **+3.422** | +3.756 | +5.735 | {'dm': 14, 'nll_mlp64': 25, 'opc': 1} | 7/14 |
| all | 80 | +0.984±0.173 | **+3.117** | +3.006 | +4.400 | {'dm': 38, 'opc': 17, 'nll_mlp64': 25} | 20/38 |

| cell | n | mean±se | q90 | ships | ABSTAIN A/B→nll |
|---|---:|---:|---:|---|---:|
| Noise_high | 10 | +0.201±0.156 | +0.433 | {'nll_mlp64': 9, 'dm': 1} | 0/1 |
| Rstar_high | 10 | +0.732±0.300 | +2.116 | {'dm': 5, 'nll_mlp64': 5} | 0/5 |
| Rstar_persist | 10 | +0.988±0.342 | +2.331 | {'dm': 1, 'opc': 9} | 0/1 |
| SA_capflip | 10 | +3.025±0.740 | +5.732 | {'dm': 7, 'nll_mlp64': 2, 'opc': 1} | 0/7 |
| SA_null | 10 | +1.366±0.424 | +3.218 | {'opc': 3, 'dm': 7} | 0/7 |
| ST_lowESS | 10 | +0.637±0.637 | +0.637 | {'dm': 1, 'nll_mlp64': 9} | 0/1 |
| W0_midN | 10 | +0.127±0.096 | +0.391 | {'dm': 8, 'opc': 2} | 0/7 |
| W0_smallN | 10 | +0.799±0.254 | +1.614 | {'dm': 8, 'opc': 2} | 0/8 |

- vs always-OPC/DM **mean**: PASS (cook +0.984±0.173 / OPC +1.544 / DM +2.149)
- vs always-OPC **q90**: FAIL (cook +3.117 / OPC +3.006)
- SA_capflip: ships nll_mlp 2/10; true mlp-ETO>lin-OPC 10/10; mean +3.025

## v_ab_oracle — **primary table** (ABSTAIN widen + perfect A/B)

Capacity⇒NLL; ABSTAIN⇒widen; ship argmax true CTR among `{dm, nll_mlp64}`.

| panel | n | mean±se | **q90** | always-OPC q90 | always-DM q90 | ships | false-DM |
|---|---:|---:|---:|---:|---:|---|---:|
| F | 40 | +0.519±0.113 | **+1.614** | +1.512 | +4.199 | {'dm': 17, 'opc': 16, 'nll_mlp64': 7} | 6/17 |
| N | 40 | +0.111±0.086 | **+0.144** | +3.756 | +5.735 | {'nll_mlp64': 39, 'opc': 1} | 0/0 |
| all | 80 | +0.315±0.074 | **+0.993** | +3.006 | +4.400 | {'dm': 17, 'opc': 17, 'nll_mlp64': 46} | 6/17 |

| cell | n | mean±se | q90 | ships | ABSTAIN A/B→nll |
|---|---:|---:|---:|---|---:|
| Noise_high | 10 | +0.043±0.032 | +0.146 | {'nll_mlp64': 10} | 1/1 |
| Rstar_high | 10 | +0.000±0.000 | +0.000 | {'nll_mlp64': 10} | 5/5 |
| Rstar_persist | 10 | +0.673±0.254 | +2.064 | {'nll_mlp64': 1, 'opc': 9} | 1/1 |
| SA_capflip | 10 | +0.401±0.336 | +0.626 | {'nll_mlp64': 9, 'opc': 1} | 7/7 |
| SA_null | 10 | +0.478±0.231 | +0.833 | {'opc': 3, 'nll_mlp64': 6, 'dm': 1} | 6/7 |
| ST_lowESS | 10 | +0.000±0.000 | +0.000 | {'nll_mlp64': 10} | 1/1 |
| W0_midN | 10 | +0.127±0.096 | +0.391 | {'dm': 8, 'opc': 2} | 0/7 |
| W0_smallN | 10 | +0.799±0.254 | +1.614 | {'dm': 8, 'opc': 2} | 0/8 |

- vs always-OPC/DM **mean**: PASS (cook +0.315±0.074 / OPC +1.544 / DM +2.149)
- vs always-OPC **q90**: PASS (cook +0.993 / OPC +3.006)
- SA_capflip: ships nll_mlp 9/10; true mlp-ETO>lin-OPC 10/10; mean +0.401

## v_ab_margin — same with 0.25pp true margin toward DM

Incumbent DM kept unless nll_mlp wins by >0.25pp true CTR.

| panel | n | mean±se | **q90** | always-OPC q90 | always-DM q90 | ships | false-DM |
|---|---:|---:|---:|---:|---:|---|---:|
| F | 40 | +0.525±0.112 | **+1.614** | +1.512 | +4.199 | {'dm': 18, 'opc': 16, 'nll_mlp64': 6} | 7/18 |
| N | 40 | +0.111±0.086 | **+0.144** | +3.756 | +5.735 | {'nll_mlp64': 39, 'opc': 1} | 0/0 |
| all | 80 | +0.318±0.074 | **+0.993** | +3.006 | +4.400 | {'dm': 18, 'opc': 17, 'nll_mlp64': 45} | 7/18 |

| cell | n | mean±se | q90 | ships | ABSTAIN A/B→nll |
|---|---:|---:|---:|---|---:|
| Noise_high | 10 | +0.043±0.032 | +0.146 | {'nll_mlp64': 10} | 1/1 |
| Rstar_high | 10 | +0.000±0.000 | +0.000 | {'nll_mlp64': 10} | 5/5 |
| Rstar_persist | 10 | +0.673±0.254 | +2.064 | {'nll_mlp64': 1, 'opc': 9} | 1/1 |
| SA_capflip | 10 | +0.401±0.336 | +0.626 | {'nll_mlp64': 9, 'opc': 1} | 7/7 |
| SA_null | 10 | +0.501±0.227 | +0.833 | {'opc': 3, 'nll_mlp64': 5, 'dm': 2} | 5/7 |
| ST_lowESS | 10 | +0.000±0.000 | +0.000 | {'nll_mlp64': 10} | 1/1 |
| W0_midN | 10 | +0.127±0.096 | +0.391 | {'dm': 8, 'opc': 2} | 0/7 |
| W0_smallN | 10 | +0.799±0.254 | +1.614 | {'dm': 8, 'opc': 2} | 0/8 |

- vs always-OPC/DM **mean**: PASS (cook +0.318±0.074 / OPC +1.544 / DM +2.149)
- vs always-OPC **q90**: PASS (cook +0.993 / OPC +3.006)
- SA_capflip: ships nll_mlp 9/10; true mlp-ETO>lin-OPC 10/10; mean +0.401

## ABSTAIN slice (what the widen+A/B does)

| cell | n_ab | oracle→nll | oracle→dm | mean gap nll_mlp−dm (pp) |
|---|---:|---:|---:|---:|
| Noise_high | 1 | 1 | 0 | +1.58 |
| Rstar_high | 5 | 5 | 0 | +1.46 |
| Rstar_persist | 1 | 1 | 0 | +3.15 |
| SA_capflip | 7 | 7 | 0 | +3.75 |
| SA_null | 7 | 6 | 1 | +1.26 |
| ST_lowESS | 1 | 1 | 0 | +6.37 |
| W0_midN | 7 | 0 | 7 | -1.83 |
| W0_smallN | 8 | 0 | 8 | -15.31 |

## Is n=80 enough for a solid statement?

- **Point estimate under oracle-A/B:** mean regret +0.315±0.074 pp; q90 +0.993 vs always-OPC q90 +3.006.
- **Per cell n=10** is enough to see *direction* (W0 wants DM on ABSTAIN; SoftAND wants NLL) but **not** enough to lock pass bars to ±0.1 pp or false-DM ≤15% with tight CI.
- **Solid as a design claim (yes, with caveat):** “If ABSTAIN runs one NLL widen and A/B can choose `{DM, nll_mlp}`, post-action regret drops below always-OPC on this MVP grid; blind always-NLL does not.”
- **Not solid as a ship-lock claim (no):** A/B is oracle/true-CTR here; production needs an offline proxy or a real online test. Also NLL retrain gap vs study CTR remains a measurement caveat.
- **Next evidence to harden:** (i) held-out BCE or plug-in-$\hat q$ picker for `{DM, nll_mlp}` on ABSTAIN/CAPACITY; (ii) 20–30 seeds on SA_capflip + W0_smallN only; (iii) do **not** burn a full 8-cell re-HPO until the offline A/B proxy exists.

Long table: `cookbook_v1_abstain_widen_ab_long.csv`
