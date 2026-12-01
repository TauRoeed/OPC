# Scaling laws — current conclusions (with numbers)

**Updated:** 2026-12-01 (Asia/Jerusalem)  
**Scope done:** Phase 0 gates · Phase 1 linear N-ladders (seeds 100–104) · capacity×N Tiers 1–3  
**In flight:** Phase 2a identifying ladders (seeds 300–309, R\* + SoftThresh, N_max=400k)  
**Not yet:** 800k/1.6M · full N×C surface · multi-ds/ESS · confirmatory 400–419  

Primary metric: **exact-greedy CTR %**.  
\(D=V_{\mathrm{OPC}}-V_{\mathrm{NLL}}\) in percentage points.  
Clear winner = 95% Student-\(t\) CI for \(D\) excludes 0. \(n=5\) unless noted.

Source tables: `NOTE_ess_opc_usability.md` · tags `scale_p1_*`, `scale_cap_*`.

---

## 1. Absolute CTR rises with \(N\); the flip is relative

OPC’s **absolute** greedy CTR climbs with \(N\) in every misspec world we ran.  
What changes sign is \(D\): NLL catches absorbable misspec at mild \(\gamma\); at strong \(\gamma\) NLL stalls and OPC keeps climbing.

**Linear \(\gamma{=}2\) (greedy means):**

| \(N\) | \(V_{\mathrm{OPC}}\) | \(V_{\mathrm{NLL}}\) | \(D\) [95% CI] | clear |
|---:|---:|---:|---|---|
| 25k | 16.76 | 13.43 | +3.33 [+1.00, +5.66] | **OPC** |
| 100k | 19.61 | 14.83 | +4.78 [+1.52, +8.04] | **OPC** |
| 400k | 20.96 | 15.41 | +5.55 [+1.94, +9.16] | **OPC** |

NLL is stuck ~15%; OPC ~21% at 400k. Clipped ESS/\(N\) under this cell is ~0.3% — ESS collapse does **not** track the sign of \(D\).

---

## 2. Crossover \(N^\star(\gamma)\) is real and γ-dependent

Band = first ladder step where mean \(D\) is ≤0 after having been >0 (or report bound).

| World | \(N^\star\) band | Evidence |
|---|---|---|
| linear \(\gamma{=}0\) | **(25k, 50k]** | \(D(25\mathrm{k})=+0.42\) [−0.49,+1.33]; \(D(50\mathrm{k})=-0.23\); clear **NLL** from 100k (\(D=-1.04\) [−1.84,−0.24]) |
| linear \(\gamma{=}0.5\) | **(100k, 200k]** | clear OPC through 25k (\(D=+1.68\)); \(D(100\mathrm{k})=+0.45\); \(D(200\mathrm{k})=-0.06\) |
| linear \(\gamma{=}2\) | **none ≤400k** | \(D\) stays +3.3…+5.6 with CI LB >0 at every \(N\) |
| wellspec | \(D\to 0\) | clear OPC at small \(N\); \(D(400\mathrm{k})=+0.26\) [−0.06,+0.58] (not clear) |

---

## 3. Capacity moves \(N^\star\) earlier at mild γ; compresses edge at strong γ

Fixed \(N{=}100\mathrm{k}\) mlp256 still held a positive R\*γ=2 edge in capacity-confirm.  
The **ladder** is the real test (Tier 1 G1_NO_STOP):

**Mean \(D\) (pp, \(n=5\)) — Tier 1:**

| \(N\) | γ=0.5 mlp256 | γ=0.5 linear | γ=2 mlp256 | γ=2 linear |
|---:|---:|---:|---:|---:|
| 25k | +1.56 | +1.68 | +2.04 | +3.33 |
| 100k | −0.37 | +0.45 | +1.19 | +4.78 |
| 400k | −2.87 | −0.26 | +0.93 | +5.55 |

**Dose-response at γ=0.5 (after densify + Tier 3):**

| \(N\) | linear | mlp64 | mlp256 |
|---:|---:|---:|---:|
| 25k | **+1.68\*** | +0.85 | +1.56 |
| 50k | +0.86 | +0.36 | +0.04 |
| 100k | +0.45 | −0.76 | −0.37 |
| 200k | −0.06 | **−1.41\*** | −0.59 |
| 400k | −0.26 | **−2.82\*** | −2.87 |

\* = 95% \(t\) CI excludes 0.

**\(N^\star(\gamma{=}0.5)\):** linear ≈200k → **mlp64 ≈100k** → **mlp256 ≈50k**.

G2 PASS: γ=0 @25k mlp256 vs linear did **not** hurt NLL/OPC by >2 pp (not a pure \(N/p\) artifact).

---

## 4. Oracle pin (A3-0) — do not use the old recoverability number

Strong lik oracle (seeds 300–302, γ=0): **\(V_{\mathrm{lin,lik}}\approx 19.0\)–\(21.0\)** (point ~**19.9**).  
Old recoverability pin ~13 was under-optimized (~+7 pt).  
Legacy NLL@100k (~18.5) does **not** beat the strong pin → huge-N A3 **not** needed for that F2 decision.  
Artifacts: `phase0_a3_0/lik_pin_decision.json`.

---

## 5. What this does *not* claim

- Universal \(N^\star\) outside ML + frozen \(d{=}32\) BPR + `clip:10`.
- SoftAND/ST \(N\)-laws (Phase 2 SoftThresh ladders are the first identifying check).
- Capacity substitutes for data when \(R^2(\phi\mid\mathrm{features})\approx 0\) — at γ=2, mlp256 **compresses** \(D\) but does not flip the misspec story; at mild γ it **helps NLL** catch up sooner.
- Power-law exponents (need leave-largest-N-out on Phase 2+).

---

## 6. Program status

| Phase | Intent | Status |
|---|---|---|
| 0 | Nested data, pins, HPO | **done** |
| 1 | Cheap linear probe n=5 | **done** (incl. wellspec) |
| capacity×N | mlp64/256 vs linear | **done** (Tiers 1–3) |
| **2a** | Seeds 300–309, R\*+ST, N_max=400k | **running** (GPU1/2) |
| 2b | N_max 800k / 1.6M | queued after 2a |
| 3 | Full N×C surface | not started |
| 4 | multi-ds / ESS collapse | not started |
| 5 | Confirmatory + 3.2M | not started |

Drivers: `run_scaling_phase2.sh` · protocol `PROTOCOL_LOCKED_scaling_phase2.md`.
