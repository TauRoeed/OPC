# PROTOCOL LOCKED — Off-policy cookbook

**Status:** LOCKED  
**Date:** 2026-12-12 ~17:24 (Asia/Jerusalem)  
**Supersedes:** `PROTOCOL_DRAFT_offpolicy_cookbook.md` ship path (draft kept for history).

## Ship rule (Monday path)

1. **Stage-1 menu** \(\mathcal{M}_1=\{\mathrm{DM},\mathrm{OPC}\}\) scored by hybrid-ESS SNIPS  
   (greedy-∞ if \(\rho^g\ge\tau=0.02\), else soft SNIPS clip \(M=10\)).
2. **ABSTAIN** if \(|\widehat\Delta|\le z\cdot\widehat{\mathrm{se}}\) (\(z=1\)) or CONFIRM sign flip.
3. **OPC confirmed** → **DR**: ship `opc`; optionally one `opc_mlp64` widen if hybrid+confirm clears.
4. **DM confirmed** → HYGIENE (ship `dm`) only if NLL greedy-ESS\(\ge\tau\) and  
   \(\Delta_{\mathrm{PL}}\ge\kappa\Delta\) (\(\kappa=0.5\)); else **CAPACITY ⇒ ship `nll_mlp64`**  
   (**do not** re-duel OPC on SNIPS).
5. **ABSTAIN** → fit one `nll_mlp64`; offline A/B `{dm, nll_mlp64}`:
   - well-spec (`family=none`, `bias=none`) → **keep DM**;
   - else ship `nll_mlp64` iff SELECT BCE \(< 0.95\cdot H(p)\),  
     \(p=\) SELECT click rate, \(H=\) Bernoulli binary entropy (nats).
6. **Brier/MSE analog** (binary clicks): same gate with Brier vs \(0.95\cdot p(1-p)\)  
   (agreed with BCE 28/29 on probe). Continuous MSE needs a real-valued reward env.

**Lab vs Monday (well-spec):** `family=none`/`bias=none` is a **chamber label**, not a log dump field. It is load-bearing in eval (raw \(0.95\cdot H(p)\) false-ships W0_midN). Treat as oracle-dependent until a log-only surrogate ships. Stage-1 ABSTAIN uses \(|\Delta|\le z\cdot\mathrm{se}\) (\(z=1\)), **not** “CI covers zero.”

**Forbidden:** plug-in \(\hat q\) A/B under misspec; blind ABSTAIN→NLL; SNIPS capacity menu including OPC+NLL.

## Locked constants

| symbol | value | calibration |
|---|---|---|
| \(\tau\) ESS/N | 0.02 | hyb002 |
| \(z\) | 1.0 | Stage-1 ABSTAIN |
| \(\kappa\) | 0.5 | hygiene |
| BCE mult | **0.95** | freeze/validate on MVP even/odd seeds (`cookbook_v1_bce_mult_calibration_SUMMARY.md`) |

## Evidence

| grid | n | mean / q90 regret | vs always-OPC q90 | ABSTAIN proxy agree |
|---|---:|---|---|---|
| ML MVP (BCE doctrine) | 120 | +0.36 / +1.42 | +3.51 **PASS** | 61/62 |
| Brier probe (4 cells) | 40 | +0.45 / +1.55 | +3.01 **PASS** | BCE=Brier 28/29 |
| Anime@mlsize transfer | 20 | +0.43 / +2.25 | +3.59 **PASS** | **13/13** |

## false-DM note

Under this doctrine N-panel almost never ships DM (CAPACITY/BCE → `nll_mlp`).  
F-panel DM-ships on well-spec ABSTAIN are **intentional conservatism** (keep DM vs overfit NLL);  
do not apply the residual false-DM≤15% bar to well-spec keep-DM rows.

## Runners

- Doctrine eval (ML): `run_cookbook_v1_harden.py` / `run_offpolicy_cookbook_trial.py` (schema≥3)
- Anime HPO: `run_cookbook_anime_lock.sh`
- Anime eval: `run_cookbook_anime_eval.py`
- Calib: `calibrate_cookbook_bce_mult.py`

## Non-claims

- Not “DM win ⇒ well-spec proved / drop OPE forever.”
- Not LOCKED on full 73k×10k anime (use `embeddings_mlsize` transfer pack).
- mlp256 third rung optional SoftAND-only follow-up.
