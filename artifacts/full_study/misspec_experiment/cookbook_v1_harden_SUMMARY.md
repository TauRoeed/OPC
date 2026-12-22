# Cookbook v1 harden — offline A/B proxy + 30 seeds (W0_smallN, SA_capflip)

**Date:** 2026-12-12 16:18 (Asia/Jerusalem). **n=60** (30×2). Original 10 HPO seeds + 20 transferred-HPO CRN seeds per cell.

## Rules under test

1. Stage-1 `{DM, OPC}` hybrid SNIPS; ABSTAIN if inconclusive.
2. OPC win → DR (OPC may widen).
3. DM win → CAPACITY ⇒ `nll_mlp64` (no OPC), unless HYGIENE.
4. **ABSTAIN → one NLL widen, then offline A/B `{DM, nll_mlp64}`.**

### Offline A/B proxies compared

| proxy | definition | ABSTAIN agree w/ oracle |
|---|---|---:|
| **held-out BCE (primary)** | ship `nll_mlp64` iff SELECT BCE(`nll_mlp64`) < 0.3 | **40/40** |
| plug-in $\hat q$ | ship `nll_mlp64` iff $V_{\hat q}(\pi_{\mathrm{nll}}) > V_{\hat q}(\pi_{\mathrm{DM}})$ | 23/40 |
| oracle CTR | lab ceiling | 40/40 |

BCE separates cleanly: W0_smallN ABSTAIN BCE ∈ [0.537, 0.771] (overfit); SA_capflip ∈ [0.232, 0.268] (fit). Gap min(W0)−max(SA) = +0.268. Plug-in fails on SA because DM was trained to maximize the same (misspecified) $\hat q$.

## Primary results (BCE offline A/B)

| cell | n | mean±se | **q90** | always-OPC q90 | ships | ABSTAIN |
|---|---:|---:|---:|---:|---|---:|
| SA_capflip | 30 | +0.298±0.196 | **+0.286** | +5.217 | {'nll_mlp64': 28, 'opc': 2} | 17 |
| W0_smallN | 30 | +0.694±0.125 | **+1.551** | +0.824 | {'dm': 23, 'opc': 6, 'opc_mlp64': 1} | 23 |

- **all** mean +0.496±0.118; q90 **+1.505** vs always-OPC q90 +4.648 / DM +6.580
- vs always-OPC mean: PASS
- vs always-OPC q90: PASS

## Head-to-head on same 60 rows

| ABSTAIN policy | all mean±se | all q90 | SA mean | W0 mean |
|---|---:|---:|---:|---:|
| BCE A/B (shipped) | +0.496±0.118 | +1.505 | +0.298 | +0.694 |
| oracle A/B | +0.496±0.118 | +1.505 | +0.298 | +0.694 |
| plug-in A/B | +1.884±0.309 | +5.505 | +3.075 | +0.694 |
| keep DM | +1.884±0.309 | +5.505 | +3.075 | +0.694 |

## Is this enough for a solid statement?

- **Yes, as a design claim on these two chamber cells:** with n=30/cell, BCE offline A/B matches oracle on ABSTAIN (40/40), mean regret +0.50 pp, q90 +1.51 vs always-OPC +4.65.
- **Plug-in $\hat q$ is not a valid A/B proxy under misspec** (0/17 on SA_capflip) — expected, since DM maximizes that same $\hat q$.
- **Caveats before LOCK:** (i) BCE threshold 0.30 is locked on this CTR≈0.05 chamber — calibrate as a rate-adjusted null (e.g. vs Bernoulli BCE at empirical click rate) before other datasets; (ii) only 2 cells hardened to n=30; (iii) 20/30 seeds per cell use transferred HPO knobs (40/60 rows); (iv) still need the other 6 MVP cells rescored under BCE-ABSTAIN before full LOCK.

Long: `cookbook_v1_harden_long.csv`. Runner: `run_cookbook_v1_harden.py`.
