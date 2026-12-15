# NOTE — SNIPS DM vs DR, then capacity NLL (full summary)

**Updated:** 2026-12-15 ~11:55 Asia/Jerusalem  
**Purpose:** Summarize the **advanced** Monday path: Stage-1 **DM vs OPC (DR)** scored by **hybrid-ESS SNIPS**, then — when DM wins or we abstain — **capacity / proper-score → ship widened NLL (`nll_mlp64`)**.  
**Writeup rules:** Wakefulness style — absolute greedy CTR %, regret vs oracle with mean / \(Q_{0.9}\), clear PASS when vs always-OPC \(Q_{0.9}\) bar clears; timezone-stamped; state non-claims. LOCKED protocol wins on conflict.  
**This note supersedes** the earlier Misspec-DR-v1 DiD-centric draft of the same filename (that arc is prior context only; see §8).

**Authoritative sources (branch `cursor/conference-review-rewrite-a817`, tip ~`3a5a305`, locked 2026-12-12 Asia/Jerusalem):**

| Doc | Role |
|---|---|
| `PROTOCOL_LOCKED_offpolicy_cookbook.md` | **LOCKED** ship rule |
| `COOKBOOK_WHAT_WE_HAVE.md` | Inventory + evidence tables |
| `COOKBOOK_PEDAGOGIC_NOTES.md` | Why SNIPS≠NLL; open issues |
| `paper/COOKBOOK_PAPER_OUTLINE.{tex,pdf}` | Formal outline |
| Predecessor | `PROTOCOL_LOCKED_usage_regime.md` / `NOTE_usage_regime_phone.*` (Δ_ETO via SNIPS → \(g\) dial → widen) |

**Capacity physics companion:** SoftAND γ=2 linear→mlp64 numbers in cookbook inventory; fair matched head claim on `cursor/fair-linear-mlp64-efa2` (`capacity_fair_pi/REPORT.md`).

**Phone PDF:** `NOTE_dm_dr_then_nll_full_summary.{tex,pdf}` (geometry `5.8in×10in`, margin `0.35in`).

---

## 0. One-sentence claim

With known \(\pi_0\), duel **DM vs OPC** on **hybrid SNIPS**; if OPC wins ship OPC (DR); if DM wins ship **widened NLL** (`nll_mlp64`, **no** OPC SNIPS re-duel); if abstain, **well-spec keeps DM**, else ship NLL iff held-out **BCE beats \(0.95\cdot H(p)\)**.

---

## 1. Why this path (failure modes → fixes)

| Failure mode | Fix |
|---|---|
| Soft SNIPS underscoring NLL → false HYGIENE / OPC “wins” capacity cells | **CAPACITY ships NLL** without SNIPS re-duel against OPC |
| Plug-in \(\hat q\) A/B favors DM (DM maximizes that \(\hat q\)) | Supervised proper score (**BCE / Brier**) for {DM, NLL} |
| Blind ABSTAIN→NLL kills well-spec small-\(N\) (overfit) | Well-spec → **keep DM**; BCE must beat Bernoulli null |
| Absolute BCE 0.30 is CTR-specific | Rate-adjust: \(0.95\cdot H(p)\) with empirical SELECT click rate \(p\) |

**Three teaching whys:** (1) SNIPS ≠ NLL; (2) ABSTAIN ≠ blind NLL; (3) BCE ≠ plug-in \(\hat q\).

---

## 2. Methods — Stage-1 SNIPS duel (DM vs DR/OPC)

### 2.1 Menu

\[
\mathcal{M}_1=\{\mathrm{DM},\mathrm{OPC}\}
\]

- **DM** = plug-in \(\sum_a \hat q(u,a)\,\pi(a\mid u)\) (Direct Method).  
- **OPC** = raw **DR** policy optimization (DM term + IPS correction); ship label `opc`.

Score each candidate with **hybrid-ESS SNIPS** (self-normalized IPS under the candidate policy):

- If greedy ESS fraction \(\rho^g \ge \tau=0.02\) → use **greedy-∞** SNIPS.  
- Else → **soft SNIPS** with clip \(M=10\).

**ABSTAIN** if \(|\widehat\Delta| \le z\cdot\widehat{\mathrm{se}}\) with \(z=1\) (noise bar ≈68%, **not** “CI covers zero”), or CONFIRM sign flip.

### 2.2 Locked constants

| Symbol | Value | Role |
|---|---|---|
| \(\tau\) ESS/\(N\) | **0.02** | hybrid ESS gate (hyb002) |
| Soft SNIPS clip \(M\) | **10** | when \(\rho^g<\tau\) |
| \(z\) | **1.0** | Stage-1 ABSTAIN |
| \(\kappa\) | **0.5** | hygiene \(\Delta_{\mathrm{PL}}\) vs \(\Delta\) |
| BCE multiplier | **0.95** | freeze even / validate odd seeds |

### 2.3 Forbidden

- Plug-in \(\hat q\) A/B under misspec.  
- Blind ABSTAIN → NLL.  
- SNIPS **capacity** menu that includes **OPC + NLL** (must stay dead).

---

## 3. Methods — then NLL with larger capacity

### 3.1 Monday branches after Stage-1

```text
Stage-1 SNIPS {DM, OPC}
├── OPC confirmed  → ship opc  (DR)
│                    optional one opc_mlp64 widen if hybrid+confirm clears
├── DM confirmed   → HYGIENE ship dm  only if NLL greedy-ESS≥τ
│                    and Δ_PL ≥ κ Δ (κ=0.5)
│                 else CAPACITY ⇒ ship nll_mlp64
│                    (**do not** re-duel OPC on SNIPS)
└── ABSTAIN        → fit one nll_mlp64; offline A/B {dm, nll_mlp64}
                     ├── well-spec (family=none, bias=none) → keep DM
                     └── else ship nll_mlp64 iff SELECT BCE < 0.95·H(p)
                         (p = SELECT click rate; H = Bernoulli entropy, nats)
```

**Brier analog** (binary clicks): same gate with Brier vs \(0.95\cdot p(1-p)\) — agreed with BCE **28/29** on probe. Continuous MSE needs a real-valued reward env (out of scope).

### 3.2 What “capacity” means here

Ship head **`nll_mlp64`**: logged NLL with matched **`linear+mlp` hidden width 64** (not the old LN+dropout `mlp` transform).  
Fair-π companion (`capacity_fair_pi/REPORT.md`): width 64 is the default fair head; width 256 worsens γ=0 hybrid cost; SoftAND mlp64 third rung optional.

### 3.3 Capacity physics (why DM-win ⇒ NLL-mlp, SoftAND γ=2)

| Head | linear CTR% | mlp64 CTR% | \(\Delta\) |
|---|---:|---:|---:|
| **NLL** | 18.58 | 21.85 | **+3.27** |
| OPC | 18.56 | 19.83 | +1.27 |
| DM | 16.55 | 16.58 | +0.03 |

DM is essentially **flat** under MLP when \(\hat q\) stays fixed; NLL gains ~3+ pt. Under LOCK, SoftAND capflip cell ships `nll_mlp` **28/30**.

---

## 4. Evidence (LOCKED grids)

Primary metric for cookbook: **regret** (pp) of the ship policy vs chamber oracle; report mean and \(Q_{0.9}\). PASS when \(Q_{0.9}\) beats always-OPC \(Q_{0.9}\) by a large margin (LOCKED tables).

### 4.1 Primary

| Grid | \(n\) | mean / \(Q_{0.9}\) regret | always-OPC \(Q_{0.9}\) | ABSTAIN proxy |
|---|---:|---|---|---|
| **ML MVP (BCE doctrine)** | 120 | **+0.36 / +1.42** | +3.51 **PASS** | 61/62 |
| Brier probe (4 cells) | 40 | +0.45 / +1.55 | +3.01 **PASS** | BCE=Brier 28/29 |
| Anime@mlsize transfer | 20 | +0.43 / +2.25 | +3.59 **PASS** | **13/13** |

### 4.2 Design ablation (same ML 80-row rescore family)

| Variant | mean | \(Q_{0.9}\) | Note |
|---|---:|---:|---|
| v0 original SNIPS ladder | +1.66 | +3.18 | **LOCK FAIL** (history) |
| capacity⇒NLL, ABSTAIN=DM | +0.98 | +3.12 | q90 still weak |
| ABSTAIN widen + oracle A/B | +0.32 | +0.99 | lab ceiling |
| **BCE ABSTAIN (locked)** | **+0.36** (n=120) | **+1.42** | production offline proxy |

### 4.3 Calibration

BCE mult **0.95**: freeze even seeds / validate odd → valid AB agree **29/29** (`cookbook_v1_bce_mult_calibration_SUMMARY.md`).  
Well-spec gate `family=none` & `bias=none` → keep DM is **required**: raw \(0.95\cdot H(p)\) alone false-ships W0_midN.

### 4.4 Chamber cells (Gemini MVP 8-span)

| Cell | Role |
|---|---|
| W0_smallN / W0_midN | Well-spec; over-widen / ABSTAIN→DM |
| SA_null / SA_capflip | SoftAND; capacity flip at γ=2 bias=high |
| Rstar_persist / Rstar_high | Capacity-resistant / noise |
| Noise_high / ST_lowESS | Residual noise / low ESS |

Anime transfer: `anime_W0` + `anime_SA_capflip` on `BPR/embeddings_mlsize`.

### 4.5 false-DM note

Under this doctrine the N-panel almost never ships DM (CAPACITY/BCE → `nll_mlp`).  
F-panel DM-ships on well-spec ABSTAIN are **intentional conservatism** (keep DM vs overfit NLL).  
Do **not** apply a residual “false-DM ≤15%” bar to well-spec keep-DM rows.

---

## 5. Lab vs Monday honesty

- Well-spec (`family=none` / `bias=none`) is a **chamber / oracle label**, not a log-dump field. Load-bearing in eval; **lab-only** until a log-only surrogate ships.  
- Stage-1 ABSTAIN uses \(|\Delta|\le z\cdot\mathrm{se}\) (\(z=1\)), **not** “CI covers zero.”  
- F-panel \(Q_{0.9}\) may still trail always-OPC (intentional keep-DM); LOCK wins on **N tails**.  
- Hygiene SNIPS \(\Delta_{\mathrm{PL}}\) is biased against NLL → **CAPACITY is primary**; hygiene = ESS-gated remnant.

---

## 6. Runners & artifacts

| Role | Path |
|---|---|
| LOCK protocol | `PROTOCOL_LOCKED_offpolicy_cookbook.md` |
| Inclusive inventory | `COOKBOOK_WHAT_WE_HAVE.md` |
| Pedagogic panels | `COOKBOOK_PEDAGOGIC_NOTES.md` |
| Paper outline | `paper/COOKBOOK_PAPER_OUTLINE.{tex,pdf}` |
| ML doctrine eval | `run_cookbook_v1_harden.py` |
| Production trial (schema≥3) | `run_offpolicy_cookbook_trial.py` |
| Anime HPO / eval | `run_cookbook_anime_lock.sh`, `run_cookbook_anime_eval.py` |
| BCE mult calib | `calibrate_cookbook_bce_mult.py` |
| Long CSVs (often gitignored / host-local) | `cookbook_v1_bce_mvp_long.csv`, `…_harden_…`, `…_brier_…`, `cookbook_anime_eval_long.csv` |

Branch for LOCK docs: **`cursor/conference-review-rewrite-a817`**.

---

## 7. Non-claims / hard don’ts

**Not claimed:**

- “DM win ⇒ well-spec proved / drop OPE forever.”  
- LOCKED on full 73k×10k anime (mlsize transfer pack only).  
- Continuous-reward MSE head (Brier = MSE-on-probs for binary clicks only).  
- Well-spec keep-DM as a Monday log-only rule (lab until surrogate).  
- mlp256 as required third rung (optional SoftAND-only follow-up).

**Don’t:**

- Re-duel OPC vs NLL on SNIPS after a DM win.  
- Plug-in \(\hat q\) A/B under misspec.  
- Blind ABSTAIN→NLL.  
- Treat \(z=1\) as a CI-cover claim.  
- Apply false-DM≤15% to well-spec keep-DM rows.

---

## 8. Prior context (not this note’s primary arc)

Earlier program pieces still useful as background, **not** the Monday SNIPS cookbook:

- Misspec-DR-v1 confirmatory DiD OPC−NLL **+1.53** [+0.97,+2.09] (`REPORT.md` on handoff) — exact-greedy identifying contrast, not SNIPS ship.  
- Hybrid `hybrid_seq_f0.5` grid / fair-π capacity DiDs — training hybrids, not Stage-1 SNIPS.  
- Scaling \(N^\star(\gamma)\) capacity×N ladders — sample-size physics for OPC−NLL, separate from cookbook regret.  
- Early `opc_vs_dm` revalidation CSVs — simulator CTR HPO comparison, not SNIPS.

If anything conflicts with `PROTOCOL_LOCKED_offpolicy_cookbook.md`, **that LOCK wins**.

---

## 9. Bottom line

1. **DM vs DR:** hybrid-ESS SNIPS Stage-1 menu \(\{\mathrm{DM},\mathrm{OPC}\}\).  
2. **Then NLL:** DM win (or non–well-spec ABSTAIN that clears BCE) ⇒ ship **`nll_mlp64`** — larger capacity under likelihood, **without** putting OPC+NLL on SNIPS.  
3. Empirically locked: ML MVP n=120 mean/q90 regret **+0.36 / +1.42** vs always-OPC q90 **+3.51** (PASS); anime@mlsize transfer PASS 13/13; SoftAND capacity flip ships NLL-mlp **28/30**.

*End of note.*
