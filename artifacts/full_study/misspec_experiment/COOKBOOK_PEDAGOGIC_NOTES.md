# Pedagogic / multi-model notes — LOCKED cookbook

**Date:** 2026-12-12 ~17:55 (Asia/Jerusalem)  
**Inputs:** LOCK protocol, MVP/anime/Brier summaries, synced `COOKBOOK_PAPER_OUTLINE.tex`  
**Panels:** [Claude](bc-4b285c45-b253-5ac7-8d22-b7e8dff33fa8) · [Grok](bc-c1f9e598-6b64-5a4f-b606-807bb2056fc8) · [Composer](bc-983ee142-bbfc-586c-b451-54cab8f9e6f8)

---

## Synthesis verdict (after three panels)

LOCK is a **coherent, empirically passing** ship rule. Outline How/Monday/Evidence were synced to LOCK in this session; panels that still cite “ABSTAIN→DM only” or “MVP LOCK FAIL” were reading residual pre-sync wording (some leftovers fixed below).

**Unanimous open issue:** the well-spec gate (`family=none`, `bias=none`) is a **chamber label**, not a Monday log field. Raw `0.95·H(p)` alone false-ships NLL on W0_midN, so the gate is load-bearing—but a practitioner cannot observe it. Treat as **lab / oracle-dependent** until a log-only surrogate exists.

---

## Panel digests

### Claude
- LOCK numbered list + Forbidden/Non-claims = strong pedagogy; toy path numbers check out; BCE vs Brier mini-experiment is clean.
- Ranked risks: (1) well-spec oracle input, (2) 0.95 tuned on same chamber / anime not independent calib, (3) pooled q90 hides F-panel loss, (4) false-DM waiver post-hoc, (5) z=1 ≠ “CI covers zero”, (6) Brier generalization overclaimed for continuous MSE, (7) anime = mlsize subsample.
- Wanted How/Monday as one flowchart; Evidence = three LOCK tables with F vs N honesty.

### Grok (Monday-ops emphasis)
- LOCK is runnable four-branch rule; engineer cannot execute chamber well-spec on a dump.
- Capacity menu with OPC+NLL on SNIPS must stay dead; SoftAND “score mlp-NLL under SNIPS” is rejected debt.
- Hygiene needs greedy-ESS≥τ (LOCK has it; teach it).
- Title “ETO vs DR” mis-sells Stage-1 (correction vs plug-in). Say z=1 out loud (~68% noise bar).
- F-panel: W0_smallN cook q90 can lose to OPC—LOCK wins N tails.

### Composer (rhetorical order)
- Why→What→How→Monday→Evidence still right; put **Monday right after How**, Evidence as validation (outline currently Evidence then Monday—swap or accept author preference).
- Missing “three whys” up front: SNIPS≠NLL; ABSTAIN≠blind NLL; BCE≠plug-in q̂.
- Elevate n=120 PASS table earlier; Brier=BCE 28/29 when introducing proper-score gate.
- Appendix must not contradict LOCK PASS (status section already pointed at LOCK; keep FAIL as history only).

---

## Consensus ranked issues

| Rank | Issue | Status |
|---:|---|---|
| 1 | Well-spec gate not Monday-observable | **Documented in LOCK + outline + inventory** as lab-only; surrogate TBD |
| 2 | F-panel q90 can lose to always-OPC | Document as keep-DM conservatism (done in Evidence) |
| 3 | Hygiene SNIPS Δ_PL biased against NLL | CAPACITY is primary; hygiene = ESS-gated remnant |
| 4 | z=1 weaker than “CI covers zero” | **Fixed** Monday/LOCK wording → “\|Δ\|≤z·se” |
| 5 | Brier ≠ continuous MSE proof | Scope: binary-click only |
| 6 | Anime mlsize ≠ full anime | Already in Non-claims |
| 7 | Residual outline “M_k ladder” phrase | **Fixed** → $\mathcal{M}_{\mathrm{cap}}$ |

---

## What works (all panels)

1. SNIPS for {DM,OPC}; proper scores for {DM,NLL}.
2. DM flat under MLP under fixed $\hat q$ (SoftAND +0.03 vs NLL +3.27).
3. Forbidden list as teaching device.
4. Rate-adjusted null + freeze/validate of 0.95.
5. Numbered LOCK steps are Monday-teachable once well-spec is scoped.

---

## Follow-ups applied this pass

- Folded all three panels into this file.
- Outline: remove leftover $\mathcal{M}_k$ ladder language in scoring closure; Monday uses $z\cdot\mathrm{se}$ not “CI covers zero”; well-spec marked lab-only with surrogate note.
- LOCK protocol: explicit **Lab vs Monday** note on well-spec + F-panel honesty.

---

## Still open (paper draft, not LOCK redesign)

1. Log-only well-spec surrogate (e.g. high SELECT click-rate regime, or “BCE near $H(p)$ and NLL does not beat linear NLL”)—needs a held-out probe.
2. Swap Evidence↔Monday order if desired for “recipe then validation.”
3. Title tone: “correction vs capacity” not “ETO vs DR.”
4. Pre-register false-DM waiver language for camera-ready.

---

## Bottom line

Doctrine holds. Biggest pedagogic honesty gap is **well-spec as chamber oracle**—say it loud, don’t pretend it’s on the log dump. Outline + LOCK now agree on CAPACITY⇒NLL and ABSTAIN BCE; draft the paper from those, not from the pre-BCE FAIL ledger.
