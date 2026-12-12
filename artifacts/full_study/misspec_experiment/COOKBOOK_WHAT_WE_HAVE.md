# Off-policy cookbook — what we have (inclusive inventory)

**Date:** 2026-12-12 ~17:50 (Asia/Jerusalem)  
**Status:** **PROTOCOL LOCKED** — `PROTOCOL_LOCKED_offpolicy_cookbook.md`  
**Paper outline (synced):** `paper/COOKBOOK_PAPER_OUTLINE.tex` / `.pdf`

This file is the single map of claims, rules, evidence, runners, and non-claims.

---

## 1. One-sentence claim

With known $\pi_0$, duel **DM vs OPC** on hybrid SNIPS; if OPC wins ship OPC; if DM wins ship **widened NLL** (no OPC SNIPS re-duel); if abstain, **well-spec keeps DM**, else ship NLL iff held-out **BCE beats $0.95\cdot H(p)$**.

---

## 2. Locked Monday path (authoritative)

| Step | Rule |
|---|---|
| Stage-1 | $\mathcal{M}_1=\{\mathrm{DM},\mathrm{OPC}\}$ hybrid-ESS SNIPS ($\tau=0.02$, clip 10) |
| ABSTAIN | $\|\Delta\|\le z\cdot\mathrm{se}$ ($z=1$) or CONFIRM flip |
| OPC win | **DR** — ship `opc`; optional one `opc_mlp64` widen |
| DM win | HYGIENE (`dm`) if NLL ESS-ok and $\Delta_{PL}\ge\kappa\Delta$ ($\kappa=0.5$); else **CAPACITY ⇒ `nll_mlp64`** (no OPC) |
| ABSTAIN | Fit `nll_mlp64`; well-spec → **DM**; else BCE $<0.95\cdot H(p)$ → NLL |
| Proper-score MSE analog | Brier vs $0.95\cdot p(1-p)$ (binary clicks) |

**Lab vs Monday:** well-spec (`family=none`, `bias=none`) is a **chamber/oracle label**, not a Monday log field. Raw $0.95\cdot H(p)$ alone false-ships W0_midN, so the gate is load-bearing in evaluation; a log-only surrogate is open. Stage-1 ABSTAIN is $|\Delta|\le z\cdot\mathrm{se}$ ($z=1$), not “CI covers zero.”

**Forbidden:** plug-in $\hat q$ A/B under misspec; blind ABSTAIN→NLL; SNIPS menu mixing NLL+OPC on capacity.

---

## 3. Evidence tables

### 3.1 Primary grids

| Grid | $n$ | mean / $Q_{0.9}$ regret (pp) | always-OPC $Q_{0.9}$ | ABSTAIN proxy vs oracle | File |
|---|---:|---:|---:|---:|---|
| ML MVP (BCE doctrine) | 120 | **+0.36 / +1.42** | +3.51 **PASS** | **61/62** | `cookbook_v1_bce_mvp_SUMMARY.md` |
| Brier probe (W0×2, SA×2) | 40 | +0.45 / +1.55 | +3.01 **PASS** | BCE=Brier **28/29** | `cookbook_v1_brier_probe_SUMMARY.md` |
| Anime@mlsize transfer | 20 | +0.43 / +2.25 | +3.59 **PASS** | **13/13** | `cookbook_anime_eval_SUMMARY.md` |

### 3.2 Design ablation (same ML 80-row rescore family)

| Variant | mean | $Q_{0.9}$ | Note |
|---|---:|---:|---|
| v0 original SNIPS ladder | +1.66 | +3.18 | LOCK FAIL |
| capacity⇒NLL, ABSTAIN=DM | +0.98 | +3.12 | q90 still weak |
| ABSTAIN widen + oracle A/B | +0.32 | +0.99 | lab ceiling |
| **BCE ABSTAIN (locked)** | **+0.36** (n=120) | **+1.42** | production offline proxy |

### 3.3 SoftAND $\gamma=2$ (capacity physics)

| Head | linear CTR% | mlp64 CTR% | $\Delta$ |
|---|---:|---:|---:|
| NLL | 18.58 | 21.85 | **+3.27** |
| OPC | 18.56 | 19.83 | +1.27 |
| DM | 16.55 | 16.58 | +0.03 |

Under LOCK: SA_capflip ships `nll_mlp` **28/30** (harden).

### 3.4 Calibration

| Constant | Value | Check |
|---|---|---|
| BCE mult | **0.95** | Freeze even seeds / validate odd: valid AB agree **29/29** (`cookbook_v1_bce_mult_calibration_SUMMARY.md`) |
| Well-spec gate | family=none & bias=none → DM | Required: raw 0.95·H alone false-ships W0_midN |

---

## 4. Why the pieces exist (intuition)

| Failure mode | Fix |
|---|---|
| Soft SNIPS underscoring NLL → false HYGIENE / OPC wins capacity | CAPACITY ships NLL without SNIPS re-duel |
| Plug-in $\hat q$ A/B favors DM (DM maximizes that $\hat q$) | Use supervised proper score (BCE/Brier) |
| Blind ABSTAIN→NLL kills W0_smallN (overfit) | Well-spec → keep DM; BCE must beat null |
| Absolute BCE 0.30 is CTR-specific | Rate-adjust: $0.95\cdot H(p)$ with empirical SELECT $p$ |

---

## 5. Runners & artifacts

| Role | Path |
|---|---|
| LOCK protocol | `PROTOCOL_LOCKED_offpolicy_cookbook.md` |
| Draft history | `PROTOCOL_DRAFT_offpolicy_cookbook.md` |
| ML doctrine eval | `run_cookbook_v1_harden.py` |
| Production trial (schema≥3) | `run_offpolicy_cookbook_trial.py` |
| Anime HPO | `run_cookbook_anime_lock.sh` |
| Anime eval | `run_cookbook_anime_eval.py` |
| BCE mult calib | `calibrate_cookbook_bce_mult.py` |
| Brier probe | `run_cookbook_v1_harden.py --preset brier_probe` |
| Success checklist | `COOKBOOK_SUCCESS_CHECKLIST.md` |
| ETA log | `COOKBOOK_LOCK_ETA.md` |
| Paper outline | `paper/COOKBOOK_PAPER_OUTLINE.{tex,pdf}` |
| Inclusive (this file) | `COOKBOOK_WHAT_WE_HAVE.md` |
| Pedagogic notes | `COOKBOOK_PEDAGOGIC_NOTES.md` |

Long CSVs: `cookbook_v1_bce_mvp_long.csv`, `cookbook_v1_harden_long.csv`, `cookbook_v1_brier_probe_long.csv`, `cookbook_anime_eval_long.csv`.

---

## 6. Chamber cells (Gemini MVP 8-span)

| Cell | Role |
|---|---|
| W0_smallN / W0_midN | Well-spec; over-widen / ABSTAIN→DM |
| SA_null / SA_capflip | SoftAND; capacity flip at $\gamma=2$ bias=high |
| Rstar_persist / Rstar_high | Capacity-resistant / noise |
| Noise_high / ST_lowESS | Residual noise / low ESS |

Anime transfer: `anime_W0` + `anime_SA_capflip` on `BPR/embeddings_mlsize`.

---

## 7. Non-claims / limits

- Not “DM win ⇒ well-spec proved / drop OPE forever.”
- Not LOCKED on full 73k×10k anime (mlsize pack only).
- Not a continuous-reward MSE head (Brier = MSE-on-probs for binary clicks).
- F-panel $Q_{0.9}$ may still trail always-OPC (intentional keep-DM).
- false-DM≤15% bar does **not** apply to well-spec ABSTAIN keep-DM rows.
- Well-spec keep-DM is **lab-only** until a log-only surrogate exists.
- mlp256 third rung optional SoftAND-only follow-up.
- $z=1$ is a noise bar, not a confidence-interval cover claim.

---

## 8. What “success / LOCK” required — checklist

| # | Item | Status |
|---|---|---|
| A | Held-out BCE mult calibration | **DONE** (0.95) |
| B | Second dataset (anime@mlsize) | **DONE** (PASS, 13/13) |
| C | false-DM story in LOCK text | **DONE** |
| D | Port doctrine into trial runner | **DONE** (schema 3) |
| E | `PROTOCOL_LOCKED_*.md` | **DONE** |
| F | Paper outline sync | **DONE** (this session) |
| G | Multi-model pedagogic notes | **DONE** → `COOKBOOK_PEDAGOGIC_NOTES.md` |
