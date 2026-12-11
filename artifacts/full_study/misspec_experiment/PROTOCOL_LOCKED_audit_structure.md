# PROTOCOL LOCKED — Paper A (audit) + Paper B (structure @ matched B)

**Locked:** 2026-12-10 (Asia/Jerusalem)  
**Preference:** B first; A in parallel as the spine if B dies.  
**SoftAND-geometry:** still NO-GO.

---

## Paper A — Audit: *Is the DR edge the direct method?*

**Question:** After reporting SGD-NLL vs DM vs DR on the same clean cell, does any DR−DM residue remain?

| Knob | Value |
|---|---|
| Dataset | ml, `bias=none` |
| Residual | γ=0 (`residual-kind softand` or `none`; B(0)≈0.11 pt) |
| N | 6.25k, 25k, 100k |
| Seeds | 320–329 |
| Arms | `nll`, `opc` (DR), `dm` |
| Val | fixed 20k (match prior mid DiD); optional follow-up val∝N |
| HPO | same as novelty matched DiD (60 trials, lr/epochs ranges) |

**Primary contrasts (pp, greedy CTR):**
- D_SGD = OPC − NLL  
- D_DM = OPC − DM  
- Gap_NLL = DM − NLL (optimizer/regularization confound size)

**Kill / decide:**
- If D_DM CI ∋ 0 (or |D_DM|≪|D_SGD|) at small N → audit thesis confirmed; DR edge was ETO/DM.  
- If D_DM stays clearly positive with CI above 0 → residue worth Paper B / R\* follow-up.

**Already in hand (re-analyze, do not rerun unless gap):** `scale_sm_softand_g0_biasnone` + DM (seeds 300–309). New run uses seeds 320–329 for CRN with Paper B.

---

## Paper B — Structure after matched B (+ same optimizer stack)

**Question:** At matched population decision gap B, does residual *family* still move D = OPC−NLL (and D_DM) after the same NLL/DM/DR stack?

### Dose lock (3-seed oracle means, bias=none)

| Role | Family | γ | mean B (pt) |
|---|---|---|---|
| Mid (done) | R\* | 0.75 | 5.18 |
| Mid (done) | SoftAND | 0.5 | 5.47 |
| SoftThresh match | SoftThresh | **0.5** | **7.54** |
| SoftThresh partner | R\* | **1.0** | **7.40** |
| SoftThresh partner (optional) | SoftAND | 0.75 | 8.50 |

Primary B-cell for structure: **SoftThresh γ=0.5 ↔ R\* γ=1.0** (|ΔB|≈0.14).  
Secondary: compare to SoftAND γ=0.5 / R\* γ=0.75 mid pair already run (add DM into those dirs if missing).

| Knob | Value |
|---|---|
| N | 100k |
| Seeds | 320–329 (CRN across families) |
| Arms | `nll`, `opc`, `dm` |
| bias | none |
| Specs | R\* `s=1,m=4,psi=tanh,proj_tag=default,norm=v2`; SoftAND `m=4,c=1,gate_s=0.25,proj_tag=default,norm=v2`; SoftThresh `m=4,tau=1.5,s_th=0.25,proj_tag=default,norm=v2` |

**Kill:**
- SoftThresh D and D_DM CIs overlap R\* (and SoftAND) at matched B → **structure dead**; scalar B (+ optimizer) dominate.  
- SoftThresh falls off the D=f(B) curve with CI clear of R\* → structure survives as scoped claim only (not SoftAND-null).

**Do not:** equal-γ SoftAND vs R\* plots; SoftAND geometry spine; mega-N before A/B resolve.

---

## Launch order
1. Paper A γ=0 audit (GPU free).  
2. Paper B SoftThresh γ=0.5 + R\* γ=1.0 with nll/opc/dm.  
3. DM backfill on mid SoftAND γ=0.5 / R\* γ=0.75 if needed.  
4. SoftThresh oracle γ=2.0 seed302 can finish in background (ladder completeness only).

## Decision tree
- A kills DR residue + B families collapse → **Paper A only** (audit/negative).  
- A kills residue but SoftThresh off-curve → **short B paragraph** inside audit paper.  
- A leaves DR−DM residue + B structure → conditional GO for scoped structure note (workshop/TMLR), still not SoftAND-null.
