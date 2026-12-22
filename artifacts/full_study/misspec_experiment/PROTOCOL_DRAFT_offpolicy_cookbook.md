# PROTOCOL DRAFT — Off-policy cookbook (ETO vs DR torture-chamber trial)

**Status:** DRAFT — **MVP LOCK FAIL** (2026-12-12 ~15:14 Asia/Jerusalem). Runner exists; 8-cell × 10-seed grid scored. Flowchart fails all §4 pass bars for structural reasons (not runner bugs). Do **not** LOCK.  
**Date:** 2026-12-12 (Asia/Jerusalem)  
**Consults:** [Claude](bc-20f98669-01d9-5ad7-9d0a-7a82606e5436) · [Gemini](bc-4f55affa-6c47-5b8b-bac4-af1aa5f44c6a) · [Grok](bc-4a5c9e2c-c806-5e54-b67f-15ea6c0d23fb)  
**F4:** archived NLL-proxy PASS (`cookbook_f4_SUMMARY.md`). Real-DM rerun `cookbook_f4_dm_SUMMARY.md`: **mlp-NLL > lin-OPC 10/10 PASS**; **mlp-DM fails** (DM flat under mlp; menu stays OPC). Capacity arm = NLL twin, not DM.  
**Supersedes for shipping steps:** `PROTOCOL_LOCKED_usage_regime.md` §§5–7 (manual flowchart).  
**Does not kill:** \(C\) / \(g\) as *diagnostics*; SNIPS remains the **ship arbiter**.  
**Depends on:** Paper A/B, `dm_opc_triage_SUMMARY.md`, `dm_opc_optimism_SUMMARY.md` (FAIL keep hyb), usage-regime F1–F3 smoke.

---

## 0. One-sentence product

Given logged bandit data with **known** \(\pi_0\) and a locked score class \(\mathcal{F}\), this cookbook says whether to **spend on ETO/capacity** or **spend on DR/OPC**, and how to **pick the next model** — validated on the residual-dial torture chamber (SoftAND / SoftThresh / \(R^\star\), bias none/high, \(N\) ladder).

---

## 1. Multi-model scrutiny ledger

| Lens | Keep? | Must-change |
|---|---|---|
| [Claude](bc-20f98669-01d9-5ad7-9d0a-7a82606e5436) | YES with edits | Fix Rule-5 (DR must still allow one capacity widen+re-duel); add ABSTAIN/tie; absolute ESS or CI width not only ESS/N; train/select/confirm split; always-OPC baseline; propensity/negative-control out of v1 scope but listed; F4 before claiming capacity loop |
| [Gemini](bc-4f55affa-6c47-5b8b-bac4-af1aa5f44c6a) | YES with edits | Safe product language (defer DR train, never “drop OPE”); fixed 2–3 rung ladder + supervised inner-HPO (never SNIPS-HPO); keep π₀+OPE after DM win; R\* capacity-resistant cell mandatory; re-entrant \(N\) listed as non-claim; Stage-2 ≤4 OPE candidates; ship margin / A/B on overlap |
| [Grok](bc-4a5c9e2c-c806-5e54-b67f-15ea6c0d23fb) | YES with hard edits | **Split F vs N DM-wins** (hygiene vs NLL-proxy); primary estimand = **q90 post-action regret** after hygiene/widen on held-out split, **not** mean reg3; score the ladder itself; NLL leftover on N must be reported; false-DM ≤15% on residual panel; absolute-value stop when both arms bad; indifference→A/B; novelty ≈ OBP/Jeunen hygiene + chamber stress |
| Prior 4-consult (usage regime) | YES | ESS never votes; ship by SNIPS; \(\Delta_{\mathrm{ETO}}\) before geometry |

**Novelty (Claude-aligned, demoted):** operational/empirical engineering recipe + residual-dial stress tests — **not** a new OPE method. Standard pieces: DM vs DR (Dudík), ETO vs integrated (SPO / Hu–Kallus–Mao), OPE model selection (SLOPE). Keep as **internal cookbook**; paper novelty stays Paper A/B + \(g\), not this manual alone.

**Baseline check (120-run linear grid, Asia/Jerusalem 2026-12-12):** cookbook mean reg3 **+0.450** vs always-OPC **+0.613**, always-DM **+1.108**, always-NLL **+2.431**, oracle2 **+0.333**. Triage beats fixed arms (Claude §C.7).

---

## 2. Doctrine (scrutinized wording)

### Safe product language ([Gemini](bc-4f55affa-6c47-5b8b-bac4-af1aa5f44c6a) + Claude)

**Not:** “DM won ⇒ NLL is fine / drop off-policy forever / well-spec proved.”  
**Yes:** “DM win on held-out SNIPS+ESS ⇒ **prioritize the ETO/capacity track next**: defer DR *training* on the current head; **keep \(\pi_0\) logging and OPE gating**; re-check DR (or A/B) once capacity plateaus or traffic/\(N\) shifts.”

False-DM rate under hyb002 ≈ **33%** (21/63) — routing is noisy; ABSTAIN + CONFIRM required.

### Locked flowchart (Claude edits applied)

```
0. π₀ known + logged? catastrophic tails? → else STOP (propensity problem; out of v1)
1. Split logs: TRAIN / SELECT / CONFIRM (never retune on CONFIRM).
2. Fit π_ETO/DM and π_OPC in SAME F on TRAIN (matched policy-head capacity).
3. SELECT-set SNIPS duel {DM, OPC} with hybrid ESS *trust* (not regime dial):
     Prefer absolute ESS ≥ E_min (default 200) OR ESS/N ≥ 0.02 — document both;
     if trusted → greedy-inf SNIPS; else soft SNIPS clip:10.
     Δ = score_DM − score_OPC; se from paired bootstrap on SELECT.
     If |Δ| ≤ z·se → REGIME=ABSTAIN → ship safer default (DM) + flag A/B; never ESS vote.
     Else pick = argmax.  [NLL out of duel.]
4. CONFIRM-set: recompute SNIPS for the SELECT winner vs loser; if sign flips → ABSTAIN.
5. If OPC ≻ DM (confirmed) → REGIME=DR:
     **Still allow exactly one capacity widen** (mlp64) + re-duel
     (SoftAND γ=2). If still OPC → ship OPC; if ETO wins → capacity-first.
     Absolute-value stop: if both arms ≪ richer-class ref → ABSTAIN (class broken).
6. If DM ≻ OPC (confirmed) → **branch by hygiene, not one “go wild”**:
     a. Compute Δ_ETO = SNIPS(DM)−SNIPS(NLL_SGD) on SELECT.
     b. If Δ_ETO ≫ 0 and explains the DM−OPC gap → REGIME=HYGIENE:
        ship converged DM in **same** F; **do not** widen yet (Grok Ch.5).
     c. Else REGIME=ETO/capacity: ladder linear→mlp64→mlp256; supervised inner-HPO;
        ≤4 OPE candidates; each rung ETO_i + OPC_i; CONFIRM; OPC win → flip DR.
     d. On noise-like cells where NLL beats both menu arms: report NLL leftover;
        Stage-2 may include converged NLL twin as ETO sibling (not Stage-1 duel).
7. Report always-OPC / always-DM / post-ladder lift; hard ships with SNIPS CI∋0 → A/B rate must be 0.
```

### How to select the new model (after DM wins) — Gemini 6-step

| Step | Action | Stop when |
|---|---|---|
| S1 | Freeze SELECT holdout + hyb ESS scorer + ship margin (paired boot CI or ≥0.25 pp) | — |
| S2 | ETO optimizer hygiene on incumbent head (DM vs NLL_SGD) before adding params | \(\Delta_{\mathrm{ETO}}\) explained “DR win” → fix opt, don’t widen yet |
| S3 | Fixed ladder ≤3 rungs: linear → mlp64 → mlp256; **≤4 candidates enter OPE** | — |
| S4 | Inner-HPO each rung on **supervised likelihood/calibration only** (never SNIPS) | 1 champion / rung |
| S5 | Duel champions + OPC anchor on SELECT; CONFIRM; advance only if margin clears | plateau / degrade / OPC wins |
| S6 | Post-capacity DR re-check (matched-head OPC or \(g\)); overlap/CI fail → A/B | ship or ABSTAIN |

**Do not** open-ended HPO on SNIPS (winner’s curse). Matched policy-head for OPC twin at each rung.

---

## 3. Torture-chamber coverage (all known failure modes)

| # | Chamber issue | Cookbook node | Acceptance |
|---|---|---|---|
| T1 | OPC−NLL looks like “DR win” but is \(\Delta_{\mathrm{ETO}}\) (Paper A, N=6.25k) | Node 5a hygiene; NLL out of duel | At γ=0 N≥25k: DM≻OPC ≥70% seeds; regret of triage ≤0.3pp vs best{DM,OPC} |
| T2 | Soft SNIPS underestimates soft-NLL deploy value | NLL out of menu | Soft SNIPS never required to recover NLL |
| T3 | Greedy NLL ESS/N≪0.02; gates reject NLL | ESS = score trust only | Document; do not treat as “NLL bad” |
| T4 | SoftAND-null at moderate γ (large B, null DiD) | Do not use γ or B as ship rule | SoftAND γ=0.5: triage regret ≤0.2pp; no claim SoftAND novelty |
| T5 | \(R^\star\) favors DR at matched loudness | OPC should win SNIPS often | R\* γ∈{0.75,1.0}: OPC pick rate ≥80%; mean regret ≤0.1pp |
| T6 | SoftThresh loud but weaker learner gap | Must not outrank R\* for DR-call | ST γ=0.5 OPC rate ≤ R\* at matched B |
| T7 | SoftAND γ=2 + mlp capacity flip | Re-duel after widen | F4: mlp-ETO beats linear-OPC on SNIPS ≥70% → label capacity-first |
| T8 | bias=high / nlres noise: NLL≈DM competitive | ETO regime; NLL may win *true* CTR | N-panel: DM-ship rate high; when DM ships, NLL>OPC ≥80% (sanity, not ship rule) |
| T9 | DM soft-SNIPS optimism vs OPC | Tried λ / boot LCB — LOO FAIL | **Do not** add optimism correction; keep hyb002 |
| T10 | Equal-γ ≠ equal-B | Never dial on γ | Only residual *family* cells in acceptance |
| T11 | Catastrophic tails / unknown π₀ | Node 0 STOP | Out of scope for this trial (log-only) |
| T12 | q̂ class ≠ policy class (sklearn q vs linear π) | Disclose; matched **policy head** only | Already study design; cookbook notes the asterisk |

---

## 4. Locked trial grid (executable)

**Name:** `cookbook_v1`  
**Seeds:** 320–329 (F, bias=none); 310–319 / 300–309 (N, bias=high) — CRN with prior locks.  
**Val:** 20k held-out; SNIPS clip:10; τ_ESS=0.02 hybrid.  
**Arms per cell:** `{nll_sgd, dm_eto, opc}` at current \(\mathcal{F}\); on ETO-win cells also `{dm_mlp64, opc_mlp64}` (and mlp256 only on SoftAND γ=2 + one R\* cell).

### Cells — Gemini MVP 8-cell spanning set (reuse chamber)

| Cell | Purpose |
|---|---|
| W0_smallN = F1_g0_n6250 | \(\Delta_{\mathrm{ETO}}\) + over-widen guard |
| W0_midN = F1_g0_n100k | clean well-spec |
| SA_null = F3_softand_g0.5 | moderate-γ null DiD / false-DR |
| SA_capflip = SoftAND γ=2 bias=high N=100k | **F4 mandatory** capacity flip |
| Rstar_persist = F2_rstar_g1.0 | OPC wins; capacity-resistant |
| Rstar_high = N5_high_rstar_g0.5 | noise + false-DM risk |
| Noise_high = N1_high_g0 | NLL-oracle / Stage-2 recovery |
| ST_lowESS = N3 or SoftThresh high-γ | residual + tiny greedy ESS |

Optional: SoftThresh F2_st_g0.5; kuai transfer sentinel. Full N1–N5 remain regression extras.

### Primary estimand ([Grok](bc-4a5c9e2c-c806-5e54-b67f-15ea6c0d23fb) — replaces mean-reg3 lock)

**Primary:** q90 of \(V(\pi^\star_{\mathrm{post}}) - V(\pi_{\mathrm{shipped}})\) after the doctrine’s prescribed action (hygiene and/or one widen + re-duel), on a split that did **not** tune τ_ESS, **reported separately on F and N**.  
\(\pi^\star_{\mathrm{post}}\) = best of `{nll, dm, opc, widened-ETO, widened-OPC}` on that confirm split.  
**Hard fail-closed:** false-DM rate on residual-misspec / N DM-ships ≤ **15%** (today 33% — must improve via ABSTAIN or fail lock).  
**Secondary:** mean regret; hit2; NLL leftover \(100\cdot(V_{\mathrm{NLL}}-V_{\mathrm{best}\{OPC,DM\}})_+\) on F vs N; always-OPC/DM baselines; ladder lift CI on cells that actually widen.

Mean 2-arm/3-arm regret alone **cannot** lock (saturated; NLL floor; F washes N).

### Pass bars (pre-register)

1. Overall mean regret ≤ **0.50 pp** vs 3-arm (linear) oracle on the 120-run grid.  
2. **Must beat always-OPC and always-DM** mean regret (120-run: PASS +0.45 < +0.61 < +1.11).  
3. On R\* cells: OPC pick ≥ **80%**, mean regret ≤ **0.15 pp**.  
4. SoftAND γ=0.5: triage regret ≤ **0.25 pp** (no SoftAND-geometry claim).  
5. **F4 mandatory before LOCK claiming capacity loop:** SoftAND γ=2 linear→mlp64 — DR at linear, ETO after widen on ≥7/10 seeds (Claude T3).  
6. Optimism-correction must not beat hyb002 by >0.05 pp OOS (already FAIL).  
7. **P3 softened (known hole):** γ=0 N=100k false-DR can be high under soft SNIPS; require CONFIRM+ABSTAIN or \(C\)-null hygiene before shipping OPC on γ=0 — do **not** fail the whole cookbook on raw false-DR alone if regret ≤0.5 pp.  
8. Negative control / estimated-π₀ / Open Bandit online agree: **v1.1 / out of chamber** (Claude T4/T6 killer — document as non-claim).

---

## 5. Explicit non-claims ([Gemini](bc-4f55affa-6c47-5b8b-bac4-af1aa5f44c6a) E + Claude)

- Not a new consistency theorem for DR.  
- Not “DR fixes confounding” / unknown π₀ (simulator-true known π₀ only).  
- Not SoftAND-null / residual-geometry paper claim.  
- Not ESS / Kish ρ as regime dial (M2 killed; ESS = OPE trust only).  
- Not DM-win ⇒ ship NLL / well-spec proved / drop OPE permanently.  
- Not “widen ETO cures all misspec” (\(R^\star\) capacity-resistant).  
- Not “NLL excluded because it loses CTR” — excluded for **greedy-SNIPS ESS collapse**.  
- Not SNIPS+ESS replaces online A/B; not LCB/optimism patches as cure.  
- Not universal \(N^\star\) / asymptotics / hybrid-as-default (re-entrant SoftAND/ST).  
- Not slate / session / nonstationarity.

---

## 6. Deliverables

| Artifact | Path |
|---|---|
| This protocol → LOCKED after consult | `PROTOCOL_LOCKED_offpolicy_cookbook.md` |
| Runner | `run_offpolicy_cookbook_trial.py` (wraps ship-rule + mlp widen on ETO-win) |
| Long + summary | `cookbook_v1_long.csv`, `cookbook_v1_SUMMARY.md` |
| Phone / one-pager | update `NOTE_usage_regime_phone.tex` §flowchart to cookbook nodes |
| Consult fold-in | §1 table filled; novelty odds updated |

---

## 7. Relation to prior locks

| Prior | Relation |
|---|---|
| `PROTOCOL_LOCKED_usage_regime.md` | \(g\)/\(C\) stay diagnostics; **ship path replaced** by §2 flowchart |
| `PROTOCOL_DRAFT_dm_opc_optimism.md` | FAIL — no optimism patch in cookbook |
| `dm_opc_triage_*` | Evidence for hyb002 menu `{dm,opc}` |
| Paper A/B | Chamber physics; F1–F4 acceptance |

---

## 8. Consensus verdict (Claude + Gemini + Grok)

| Question | Consensus |
|---|---|
| Is the core duel sound? | **YES** — engineering prior; beats always-OPC on this grid |
| Novelty as a method paper? | **NO** — OBP/Jeunen/Switch-DR hygiene + chamber stress |
| Ship “DM⇒go wild” as one arrow? | **NO** — split HYGIENE vs capacity (Grok); defer DR train only (Gemini) |
| Lock now on mean reg3? | **NO-GO** — estimand wrong; ladder unscored; false-DM 33% |
| Next gate | **F4-first** + hygiene branch + ABSTAIN + q90 post-action metric |

**Partial GO:** `cookbook_v1_linear_*` stays as regression of Stage-1 triage only.  
**F4 done (archived HPO, NLL as ETO):** mlp-ETO beats lin-OPC on 10/10 + 40/40; post-widen NLL-win 90–95%. Linear@100k not reliably DR (re-entrant).  

**MVP trial result (2026-12-12):** `cookbook_v1_SUMMARY.md` / `cookbook_v1_long.csv`  
(runner: `run_offpolicy_cookbook_trial.py`; HPO fill: `run_cookbook_v1_mvp.sh`).

| | cookbook q90 | always-OPC q90 | always-DM q90 |
|---|---:|---:|---:|
| F panel | +2.26 pp | +1.51 | +4.20 |
| N panel | +5.52 pp | +3.76 | +5.74 |

ABSTAIN 46%; false-DM 51% of residual/N DM-ships (bar ≤15%); SA_capflip ships widened ETO **0/10** despite true mlp-ETO>lin-OPC **10/10**. Post-oracle is `nll_mlp64` on **45/80** rows.

**Structural fails (fix before more seeds):**
1. **HYGIENE / Δ_ETO scorer biased against NLL** — soft SNIPS underestimates NLL (T2/T3); 20/26 HYGIENE rows had true NLL≥DM. Need held-out NLL/calibration or DR for the PL-gap test.
2. **Duel underpowered** — median |Δ| ≈ boot se on SELECT 20k; 15/17 widens kept incumbent while a wide arm was truly better.
3. **Protocol conflict:** node-3 ABSTAIN = no widen vs F4 “inconclusive still widens” (AW variant only helps SA_capflip mildly).

### Rescore trial (no GPU): capacity ⇒ NLL, drop OPC
`cookbook_v1_nocap_opc_SUMMARY.md` / `rescore_cookbook_v1_nocap_opc.py`

| variant | mean reg | q90 | vs always-OPC mean | SA_capflip ships nll_mlp |
|---|---:|---:|---|---:|
| v0 original | +1.66 | +3.18 | FAIL | 0/10 |
| **v2** DM-win→ESS-gate hygiene else **ship nll_mlp64** (no OPC) | **+0.98** | +3.12 | **PASS mean** / FAIL q90 (bare) | 2/10 |
| v3 = v2 + ABSTAIN→nll_mlp64 | +2.01 | +4.30 | FAIL (F/W0_smallN blows up) | **9/10** |

**Doctrine update (candidate) — see `cookbook_v1_bce_mvp_SUMMARY.md`:**
- Stage-1 `{DM,OPC}` SNIPS unchanged.
- **CAPACITY (DM won, not hygiene): ship `nll_mlp*` — do not re-duel OPC.**
- HYGIENE only if NLL greedy-ESS ≥ τ (else → capacity).
- **ABSTAIN → one NLL widen, then offline A/B `{DM, nll_mlp}`:**
  - well-spec (`family=none`, `bias=none`) → **keep DM** (W0_* overfit);
  - else ship `nll_mlp` iff SELECT BCE < **0.95 · H(p)** (p = SELECT click rate).
- Full MVP rescore n=120 (W0/SA ×30 + 6 cells ×10): ABSTAIN agree **61/62**;  
  mean **+0.36** pp, q90 **+1.42** vs always-OPC q90 **+3.51** (PASS).  
  Plug-in $\hat q$ A/B rejected under misspec.
- Before LOCK: rate-adjust mult on a held-out chamber / second dataset; consider locking well-spec gate as protocol not HPO.

**Before `PROTOCOL_LOCKED_offpolicy_cookbook.md`:**  
1. ~~Implement HYGIENE vs capacity + ABSTAIN/CONFIRM runner~~ → done; **fails bars**.  
2. ~~Run F4~~ → `cookbook_f4_SUMMARY.md`.  
3. ~~Score q90 F vs N~~ → done; cookbook loses to always-OPC on q90.  
4. Adopt **v2-style capacity⇒NLL** into runner; add held-out BCE PL-gap; do **not** ABSTAIN→NLL.  
5. Fix SoftAND ABSTAIN trap (7/10 still DM) without v3’s F-panel blow-up — likely larger SELECT or “ABSTAIN but residual-stress → capacity” gated by family, not blanket.
