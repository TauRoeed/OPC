# Cookbook LOCK — success checklist

**Date:** 2026-12-12 17:00 (Asia/Jerusalem).  
**Target file when green:** `PROTOCOL_LOCKED_offpolicy_cookbook.md`.

## Already green (do not re-burn)

| # | Claim | Evidence |
|---|---|---|
| 1 | Stage-1 `{DM,OPC}` + hybrid SNIPS | `cookbook_v1_*` runners |
| 2 | CAPACITY ⇒ `nll_mlp`, **no OPC re-duel** | `cookbook_v1_nocap_opc_*` / harden |
| 3 | ABSTAIN offline A/B via **proper score**, not SNIPS/plug-in | BCE gate; plug-in rejected on SA |
| 4 | Well-spec ABSTAIN → keep DM | W0_smallN / W0_midN |
| 5 | Rate-adjusted null (`0.95·H(p)` / `0.95·p(1-p)`) | harden + brier probe |
| 6 | MVP mean & q90 beat always-OPC (all-panel) | `cookbook_v1_bce_mvp_SUMMARY.md` (n=120) |
| 7 | F4 / SA_capflip ships widened ETO | 28/30 under BCE doctrine |

## Must finish before calling LOCK a success

| # | Item | Why | Suggested run |
|---|---|---|---|
| A | **Held-out mult calibration** | `0.95` fit on this chamber; need a held-out cell or second seed block | Freeze mult on seeds 300–314; validate 315–329 (or vice versa) |
| B | **Second dataset / embedding pack** | Avoid ML-1M-only overfitting of the doctrine | 1 SoftAND-high + 1 well-spec cell on Kuai / alternate emb |
| C | **false-DM ≤15% on residual/N DM-ships** | Protocol hard bar; still watch W0 DM-ships | Report from `cookbook_v1_bce_mvp_long.csv`; if >15%, tighten ABSTAIN or hygiene |
| D | **F-panel q90** | Still can lose to always-OPC on F | Accept as documented caveat **or** add absolute-value stop / ship-margin |
| E | **Proper-score family check** | CE vs Brier (done in probe); continuous MSE only if reward is real-valued | This brier probe + (optional) continuous-reward toy |
| F | **Wire into production runner** | Harden script ≠ LOCKED flowchart in `run_offpolicy_cookbook_trial.py` | Port BCE/Brier ABSTAIN + CAPACITY⇒NLL into v1 trial; re-LOCK bars |
| G | **Paper outline sync** | Outline still may describe old SNIPS capacity ladder | Update `COOKBOOK_PAPER_OUTLINE.tex` Monday path |

## Explicit non-goals (do not block LOCK)

- Full 8-cell × 30-seed HPO redo
- Plug-in \(\hat q\) A/B
- Blind ABSTAIN→NLL
- mlp256 third rung (optional SoftAND-only follow-up)

## Live false-DM (from n=120 BCE MVP)

Under current doctrine almost no N-panel rows ship DM (CAPACITY/BCE send them to `nll_mlp`), so the residual false-DM bar is mostly about **F well-spec DM-ships where OPC was actually better** — report explicitly in LOCK text.

## Call it a success when

1. Checklist A–C green (D either pass or explicitly waived in LOCK text),  
2. Brier probe shows CE/Brier gates agree (≥90% on ABSTAIN) **or** documents which proper score is LOCKED,  
3. `PROTOCOL_LOCKED_offpolicy_cookbook.md` written with the exact ship rule + pass bars from the n=120 MVP table.

Live MVP pointer: `artifacts/full_study/misspec_experiment/cookbook_v1_bce_mvp_SUMMARY.md`.  
Brier probe: `cookbook_v1_brier_probe_SUMMARY.md` (agree BCE 28/29, Brier 28/29).
