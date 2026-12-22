# DRAFT — Absolute logging-spread probe (multi-ds confound check)

**Status:** CLOSED 2026-10-29 (Asia/Jerusalem). **A1 FAIL** — absolute spread did not unlock G1–G5 on kuairec/kuairand. Keep fractional `logging_spread=0.5`. Lean models not run.

## 1. Hypothesis

Fractional `logging_spread=0.5` sets clean-logger effective items = `0.5·nA`, so larger catalogs get a larger interest set. Holding **absolute** effective items to MovieLens’s value should restore a comparable top-mass / interest concentration and may unlock G1–G5 on kuairec / kuairand (currently aborted on G2/G4 sandwich).

## 2. Design (pre-registered)

**Anchor.** \(K_\mathrm{eff} := 0.5 \times nA_{\mathrm{ml}} = 0.5 \times 3533 = 1766.5\).

**Treatment.** Per dataset: `logging_spread = K_eff / nA` (still passed through the existing calibrator).

| dataset | nA | logging_spread |
|---|---:|---:|
| ml (by construction) | 3533 | 0.5 (unchanged — no re-run required) |
| kuairec | 10611 | 0.166478 |
| kuairand | 7579 | 0.233079 |

**Held fixed:** `best_ctr=0.30`, `target_ctr=0.05`, `logger_greedy_share=0.8`, residual R* spec `s=1,m=4,psi=tanh`, bias=`high`, seeds `200–202`.

**Phase A — oracle gates.** `misspec_phase0a`: γ∈{0, 0.25, 0.5, 0.6, 1.0}, kinds `rstar`+`nc1`. Per-dataset G1–G5 via `analyze_phase0a_multids.py`.

**Phase B — lean models (only if Phase A GO).** On each new passer: methods `opc` `nll` (the identifying DiD pair), γ∈{0, γ\*}, seeds `320–324` (n=5), same train/val/trials as Phase-1 confirmatory but **not** paper-confirmatory. Tag prefix `nlres_abspread_lean_`.

## 3. Decision rules

| ID | Rule | Action if fail |
|---|---|---|
| A1 | ≥1 of {kuairec, kuairand} has `pass_gates` under absolute spread | Stop; report “spread not the unlock”; keep fractional default |
| A2 | Failure mode on the other abort (if still abort) is documented | — |
| B1 | On each Phase-A passer: mean greedy CTR DiD_OPC ≥ DiD_NLL − 0.5 pt (same direction as ml) | Do not adopt; treat as oracle-only curiosity |
| B2 | Logger ESS at γ\* not pathologically below fractional baseline mean/2 | Flag; may still adopt with ESS caveat |

**Adopt absolute spread as multi-ds default only if A1 ∧ B1.** Then justify in paper + update `WorldConfig` / protocol (separate change).

## 4. Out of scope

- Changing `best_ctr` / `lgs`
- Candidate-set truncation
- Re-running anime/myket Phase-1 under absolute spread (unless adopt)
- Softening G2/G4 thresholds


## 5. Results (executed)

**A1 FAIL.** passers=[]. Decision: stop_keep_fractional_default. Lean models not run.

| dataset | effect of absolute spread | still fails |
|---|---|---|
| kuairec | ESS 13.5→70.9 (logging less pathological) but **G4 worse** at γ=0.25 (drift_max 0.82→1.15); G2/G4 sandwich remains | G4 whenever G2 clears |
| kuairand | ddp_min at γ=0.5 2.13→2.32 (still <2.5); **G4 newly fails** at γ=0.5 (drift_max 0.79→1.16) | G2 at 0.5; G4 at ≥0.5 |

**Interpretation.** Holding top-mass via absolute K_eff improves kuairec ESS but **increases** logger CTR drift under residual — opposite of unlocking G4. The multi-ds abort is not cured by size-matched interest-set calibration. Do not change WorldConfig.logging_spread default.

**Artifacts.** phase0a_abspread/, logs/abspread_queue.nohup, phase0a_abspread/probe_decision.json.
