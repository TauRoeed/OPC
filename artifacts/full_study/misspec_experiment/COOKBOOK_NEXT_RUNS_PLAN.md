# Cookbook — next runs plan (LOCKED residual compute)

**Date:** 2026-12-12 ~23:24 (Asia/Jerusalem)  
**Panels:** [Claude](bc-0b2c6ee7-08ce-52a5-b01e-6f2d9cdf3443) · [Grok](bc-9a942d0c-e122-56b7-88c5-d8687ddd6046) · [Composer](bc-ff4f260e-5723-53c6-a152-8219d11e9928)

LOCK already **PASS**. Residual compute is **Monday honesty + referee-proofing**, not flipping PASS bars.

---

## Verdict

**Do Run 1 first.** Everything else is gated. If Run 1 fails, **stop GPU** and ship with an honest Monday rule (lab oracle **or** gate-free BCE with W0_midN cost stated).

| # | Run | Cost | Priority |
|---:|---|---|---|
| **1** | **Log-only well-spec surrogate** (`Δ_RP` = BCE(q̂) − BCE(nll_mlp); freeze `z_RP`) | ~35–45 min GPU + tiny logging | **MUST** |
| **2** | **F-panel / small-N honesty** — W0 size ladder + optional “ABSTAIN→OPC if N&lt;N*” pre-reg; parallel **z-rescore** on n=120 | ~30–60 min + 0-GPU rescore | **HIGH** |
| **3** | **Third dataset** — Kuai@mlsize W0 + SA_capflip (+ SA_null optional); freeze 0.95 + surrogate | ~45–90 min | **HIGH** if #1 green |
| **4** | **Held-out ML cells** (pre-registered SoftAND/Rstar/SoftThresh interpolants) | ~1–1.5 h | **MED** |
| **5** | **Seed extend** Rstar_persist / SA_null / W0_midN to 30; **CONFIRM BCE** honesty; trial smoke | ~15–30 min | **LOW–MED** |

---

## Run 1 detail (unanimous #1; surrogate design from Claude)

**Kill these candidates (CSV already settles them):**
- SELECT **click-rate** threshold — SA_null tops ~0.2315 vs W0 from ~0.2336 (chamber artifact). Grok+Claude reject; Composer’s `t` idea dies.
- **MLP-vs-linear BCE gain alone** — ~87% best-threshold accuracy; Noise/Rstar overlap W0_midN (Claude). Grok’s `ε` alone is insufficient.

**Try instead:** log `qhat_sel_bce` on SELECT;  
\(S=\text{well-spec}\) iff \(\Delta_{RP}=\mathrm{BCE}(\hat q)-\mathrm{BCE}(\texttt{nll\_mlp})\le z_{RP}\cdot\mathrm{se}\).  
Freeze `z_RP∈{0.5,1,2}` on even seeds; validate odd + anime. Also use as **CAPACITY guard** (anime W0 seed 320 leak).

**PASS (all):** ABSTAIN agree ≥58/62 ML and ≥12/13 anime; ≤1/7 W0_midN ships NLL; ≤1 false keep-DM on Noise/Rstar/SA_null; pooled mean≤0.40 q90≤1.60 vs OPC.

**FAIL →** Monday rule = gate-free “BCE&lt;0.95·H(p) else OPC”; report W0_midN ~+1.83 pp cost; well-spec stays open. **No more GPU that week** (Grok decision rule).

Claude rescoring note: gate-free variant already ties LOCK pooled (+0.35/+1.26 vs +0.36/+1.42); oracle mainly buys W0_midN.

---

## Run 2 detail (F-panel — Claude corrects LOCK wording)

LOCK “intentional keep-DM conservatism” is **backwards** on W0_smallN ABSTAIN: keep-DM regret ~+0.89 vs OPC ~+0.30. In-sample swap to OPC would pull F q90 under always-OPC.

- W0 ladder n∈{12.5k,25k,50k} + existing 6.25k/100k → find crossover N*.  
- Pre-register: well-spec ABSTAIN → OPC iff N&lt;N*; validate held-out seeds + anime_W0 midN.  
- Parallel 0-GPU: rescore Stage-1 `z∈{0.5…2}` (Grok/Composer). Prefer lower-z over absolute-value stop.

**FAIL →** keep LOCK ship rule but rewrite caveat: “keep-DM loses to OPC at small N” + publish curve.

---

## Runs 3–5

- **Kuai@mlsize** (Composer/Grok/Claude): 2–3 cells, freeze constants, score surrogate + N* OOS. Label mlsize explicitly.  
- **Held-out ML cells** (Claude): SoftAND γ=1 high, SoftAND γ=2 none, Rstar/SoftThresh mild — answers “fit on same 8 cells.”  
- **Seed×30** on tight cells; **CONFIRM vs SELECT BCE**; schema-3 trial smoke (Composer).

---

## DO-NOT-RUN

Full anime 73k×10k · mlp256 · 8×30 HPO redo · retune 0.95/z/τ/κ · plug-in q̂ A/B · blind ABSTAIN→NLL · SNIPS OPC+NLL · more Brier cells · continuous MSE env · Kuai amp/dense packs · click-rate surrogate · absolute-value F stop

---

## Sequence

1. Same session: add q̂-BCE logging → Run 1 (~40 min). Parallel CPU: z-rescore; start W0-ladder / kuai HPO if GPUs free.  
2. Freeze `z_RP` (+ N* if ladder done) in a short pre-reg file **before** OOS.  
3. OOS: kuai → W0 held-out → held-out ML cells → seed extend.  
4. Decide: amend LOCK to v1.1 **or** ship lab-only / gate-free with stated costs.

---

## Ship-without-more-runs risk

A reviewer can rescore the long CSV in minutes and show: (1) oracle isn’t what earns pooled PASS; (2) F-panel caveat is mis-explained. **Unobservable well-spec remains a Monday foot-gun** if engineers use raw BCE alone.

---

## Panel digests (one-liners)

- **Claude:** Δ_RP surrogate; F-panel = small-N OPC loss; gate-free ties pooled; held-out cells + kuai.  
- **Grok:** Monday-first; kill click-rate; CAPACITY also needs guard; if #1 FAIL stop GPU; anime W0_smallN before kuai.  
- **Composer:** surrogate first; kuai; z-sensitivity; trial smoke; (click-rate candidate **rejected** by others).
