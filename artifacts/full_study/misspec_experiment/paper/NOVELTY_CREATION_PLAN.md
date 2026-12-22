# Novelty creation plan (multi-model)

**Goal:** Implementable bets to create *real* novelty from the existing OPC stack.  
**Constraint:** Prefer reuse; kill remakes of known ETO/IEO.

---

## GPT 5.6 ([GPT novelty plan](bc-839c8346-0ca7-5427-b784-e82abf46cc99)) — done

**Blunt advice:** Finish hygiene jobs but stop expanding the current paper. Spend novelty budget on (1) true R\*v2 vs SoftAND/ST at matched energy, (2) an ex-ante transfer predictor. If those fail → honest RecSys Eval/TMLR, not AISTATS.

### Ranked bets
1. **Energy-matched residual-geometry transfer (NEW, Cost M)**  
   Claim: at matched energy + bias=none, R\*v2 transfers; SoftAND/ST do not.  
   Critical: merely passing `norm=v2` on R\* **does not work** today — R\* path ignores it; need true ortho+unit-SD `rstar_v2`. Calibrate sd-ratio 0.5; families R\*v2, SoftAND, ST1.5, PL, NC1; N=100k primary; seeds 320–339.  
   Kill: R\*v2 − mean(SoftAND/ST) DiD <0.5 pp or CI∋0 or PL/NC1 reproduce ordering.

2. **Predictive transfer statistic (NEW, Cost S–M)**  
   Claim: value−lik mismatch transfers iff Fisher-normalized value gradient at pop NLL exceeds logged noise → predict \(N^\star\) ex ante.  
   Kill: <80% winner accuracy or worse than raw sd-ratio / ΔΔ_proj.

3. **Oracle-to-learner bottleneck factorial (extend in-flight DM/oracles)**  
   `q̂` reg|oracle × selection ci_low|actual_reward on bet-1 worlds.  
   Kill: oracle stack doesn’t recover ≥0.5 pp.

4. **Capacity only via residual recoverability** (MLP in flight = enabler only)  
   Link top-K residual R² to NLL-ward flip; kill if all families flip identically.

5. **Val-budget transport** (fixed 20k vs val∝N) — RecSys methodology; high risk for AISTATS.

### Do NOT bother
Hygiene-as-novelty; more γ/seeds/mega-N before matching; hybrid zoo; ESS; noise rankings; CausE/BLOB level chases; claiming SoftAND geometry from current R\* comparison.

---

## Grok 4.7 ([Grok novelty plan](bc-3b2906d4-d1fc-5cf5-b39b-47a29915ccfa)) — done

**Bluntest:** After repairs, expected outcome is R\*/SoftAND/ST collapse onto **one curve indexed by \(B=\Delta\Delta_{\mathrm{proj}}\)** — draft’s distinctive plot dies. Be willing to end with **no paper**. Do not run another factorial.

### Ranked bets (Grok reframes)
1. **Pre-register \(N^\star\) from \(B\), show residual SD ranks families wrong** — only novelty sentence vs 2510.18215 is that *logit residual SD is the wrong plug-in*. Lock predictions before any ladder peek. Kill: both plug-ins rank the same; or variance differs across pair.
2. **Separable vs coupled at matched \(B\) (and matched DR variance), not matched γ** — only geometry claim that isn’t a straw man. Prior it survives: **low (<25–35%)**. Kill: DiD CIs overlap or ESS/variance explains the split.
3. **Oracle-\(q\) DR in trained head vs \(B\)** — \(\Delta\Delta_{\mathrm{proj}}\) *is* already the population gap; novelty only if raw-DR@true-\(q\) ≠ \(B\). Kill if |gap−B|<0.5 → SoftAND null is finite-sample/Jeunen footnote.
4. **Amplitude-matched R\*v2 vs SoftAND = kill test, not a contribution** — if DiDs match once \(B\) matched, 2510.18215 working. Budget as **stop-rule**.
5. **`bias=none` = validity switch, empty as a claim** — pass |B(0)|≤0.5 pt or repair the world; never a result section.

### Do NOT bother
Same list as GPT + equal-γ R\*vs SoftAND plots; sufficient conditions that restate SPO; matched-stack appendix as “the claim.”

### Spine if 1–2 succeed
Title idea: *the misspecification parameter is the population decision gap, not residual SD.* One claim, two pictures, one locked file. RecSys/TMLR validating a plug-in — not AISTATS replacing Lan et al.

---

## Pending
- Claude, Gemini → then final ranked walkthrough for the user.

## Gemini 4 neon ([Gemini novelty plan](bc-69694fde-1db2-5165-9fb9-b8c1d55f2b68)) — done

**Blunt:** Next 48h = kill tests, not tables. If Bet1+2 die under bias=none → RecSys workshop/TMLR, not AISTATS.

### Ranked bets
1. **Capacity-reversal paradox** — mlp64→256 pushes SoftAND toward NLL but R*/SoftThresh toward OPC (already in nlres_cap tables). Kill if bias=none + R*v2 makes all families NLL-ward.
2. **Support-gated transfer** — matched ΔΔ_proj still differs by logger π0 mass on value-oracle flips; use head_match / logger_topk_center. Kill if families collapse onto one DiD=f(ΔΔ) curve or oracle-q̂ erases gap.
3. **Small-N argmax winner's curse** — opposite of textbook ETO@small-N; val∝N + NLL weight-decay kill test first (~50–60% it's artifact).
4. **Softmax DR plateau** — hybrid≫OPC at mega-N is optimization geometry; kill if oracle-q̂+oracle-select makes pure DR match hybrid.
5. **Objective–selector lock-in** — nll_dr −3–4pp forensic on existing trials_long (near zero GPU).

## Claude Opus 5.5 ([Claude novelty plan](bc-ee95da15-b8e8-56a4-af97-3362c1542013)) — done

**Blunt:** SoftAND null ≈ loudness (+0.46 vs R* +0.37 at matched SD); stop cells; pin strong oracles; freeze law; run two mega-N γ=0 cells.

### Ranked bets
1. **Pinned convergence-race law** D(N)=Δ∞−[e_DR−e_NLL]; fit e on γ=0 only; predict held-out; bias=high γ=0 may re-cross to DR at few M rows. Kill: MAE>1pt or sign errors.
2. **Oracle-q̂ optimization vs statistical deficit** — already have --reward-model oracle path. Kill if oracle-q DM ≈ V_val within 1pt @1.6M.
3. **Matched-dose separable curve; SoftThresh off-curve** — R*v2+SoftAND on one dose–response; SoftThresh falls off. Kill if SoftThresh sits on curve or R*v2≠SoftAND at matched dose.
4. **NLL user-intercept (logistic non-collapsibility)** — nll_ub closes ≥50% of R* DiD. Needs ~20 lines model code.
5. **SoftThresh coverage law** N·m_π0(τ) ≥ c → DiD>0; zero-GPU Spearman first.

---

## FINAL CONSENSUS (what to actually run)

### Already started (this session)
- [x] R* v2 code (`norm=v2` → real ⊥ + unit-SD)
- [x] bias=none SoftAND ladders (GPU)
- [x] Oracle B ladder CPU (`run_novelty_oracle_ladder.py`)
- [x] Matched DiD launcher ready (`run_novelty_matched_did.sh`)

### Ordered next (kill-first)
| Priority | Bet | Why | Kill |
|---|---|---|---|
| P0 | Matched-B / matched-sd DiD R*v2 vs SoftAND (± SoftThresh) @ bias=none N=100k | All 4 models: make-or-break | DiDs collapse → SoftAND-null geometry **dead** |
| P0 | Small-N artifact strip: val∝N + NLL WD @ γ=0 | Gemini ~50% kill | If D(6.25k)≤0, drop small-N OPC story |
| P1 | Oracle-q̂ / DM / selection factorial on P0 worlds | GPT/Claude/Gemini | Gap vanishes → finite-sample/Jeunen footnote |
| P1 | Strong-oracle re-pin + freeze predicted D/N* (Claude law / GPT transfer) | Only AISTATS path | Predictions miss → no law paper |
| P2 | Capacity reversal SoftAND vs SoftThresh vs R*v2 @ bias=none | Gemini anomaly already in repo | All flip NLL-ward |
| P2 | Support / coverage (π0 on flips; SoftThresh m_π0) | Gemini+Claude | No Spearman / no family split |
| P3 | nll_dr selector forensic (CPU) | Cheap RecSys note | r_hat fixes crash → thin |

### Still do NOT bother
Hybrid-as-estimator; ESS; warp rankings; γ=100; mega-N before P0; CausE/BLOB level; equal-γ R*v1 plots; claiming SoftAND geometry without matched dose.

### Paper decision tree
- **P0 survives (geometry or support split):** tight RecSys/AISTATS paper on transfer ≠ loudness / support-gated transfer; throw away 70% of old draft.
- **P0 dies, P1 law predicts held-out:** AISTATS “when” paper (convergence race); SoftAND-null demoted to dose point.
- **Both die:** stop. RecSys Eval/TMLR hygiene note only — or no paper.

## Extra ideas hunt ([GPT extra ideas](bc-b598819f-04b2-512e-a908-8482eb2832e5)) — done

Orthogonal to amplitude-matching; none rated High novelty alone.

| Rank | Idea | Odds | Note |
|---|---|---|---|
| 1 | **Misspec concentration** — matched mean \(B\), vary % users affected | Med | Best add-on; can falsify scalar-\(B\) story |
| 2 | **Residual–logger copula** — align/anti-align φ with π0 exposure | Med | Logging-relative misspec |
| 3 | **Catalog-arrival / item-age** objective reversal | Med | Only with positive exposure |
| 4 | **CTR prevalence** phase diagram via \(N p(1-p)\) | Low | Pilot 3 seeds only |
| 5 | **Session/clustered impressions** | Low | Skip unless central |

**Skip for now:** #5; full #4 ladder; zero-support cold-start. Prefer #1 only after P0 matched-dose DiD returns.
