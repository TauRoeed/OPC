# Paper A+B results (locked cells) — 2026-12-10 Asia/Jerusalem

SoftAND-geometry remains **NO-GO**. These cells answer the audit + structure questions.

## Paper A — Audit @ γ=0, bias=none (seeds 320–329)

| N | OPC−NLL | OPC−DM | DM−NLL |
|---|---|---|---|
| 6.25k | +9.57 [+8.43,+10.70] | +0.83 [+0.47,+1.20] | +8.73 [+7.69,+9.77] |
| 25k | +6.26 [+5.41,+7.12] | **−0.27** [−0.38,−0.16] | +6.53 [+5.67,+7.40] |
| 100k | +1.54 [+1.00,+2.07] | **−0.66** [−0.83,−0.49] | +2.20 [+1.80,+2.60] |

**A verdict:** Confirmed. Small-N OPC−NLL is almost entirely DM−NLL (converged \(\hat q\) ETO vs SGD-NLL). At ≥25k, **DM beats OPC**.

## Paper B — Structure @ matched B, N=100k, bias=none (seeds 320–329)

### High match (B≈7.5 pt): SoftThresh γ=0.5 vs R\* γ=1.0

| Family | γ | mean B | OPC−NLL | OPC−DM | DM−NLL |
|---|---|---|---|---|---|
| SoftThresh | 0.5 | 7.54 | +0.83 [+0.39,+1.27] | +1.35 [+0.95,+1.74] | −0.52 [−1.15,+0.11] |
| R\* | 1.0 | 7.40 | +2.52 [+1.68,+3.37] | +3.15 [+2.75,+3.54] | −0.62 [−1.33,+0.08] |

### Mid match (B≈5.3 pt): SoftAND γ=0.5 vs R\* γ=0.75 (+ DM backfill)

| Family | γ | mean B | OPC−NLL | OPC−DM | DM−NLL |
|---|---|---|---|---|---|
| SoftAND | 0.5 | 5.47 | +1.18 [+0.64,+1.71] | +0.97 [+0.40,+1.53] | +0.21 [−0.65,+1.08] |
| R\* | 0.75 | 5.18 | +2.14 [+1.47,+2.82] | +2.03 [+1.84,+2.22] | +0.12 [−0.48,+0.72] |

**B verdict:** Structure **survives**. At matched loudness, R\* ≫ SoftThresh (and SoftAND) on both OPC−NLL and OPC−DM. Unlike γ=0, residual cells show **OPC ≫ DM** (DR residue real when misspec is on). SoftThresh falls off R\*’s D=f(B) curve — not SoftAND-null, but family/structure matters after matching B.

## Combined spine (one thesis)

> Under clean well-spec (γ=0), finite-sample OPC−NLL gaps are an optimizer/ETO confound: DM matches or beats OPC while SGD-NLL lags. Under amplitude-matched residual families, structure reappears: R\* yields a larger OPC edge than SoftAND/SoftThresh at the same population decision gap B, and OPC beats DM — so DR is not always “just DM,” but SoftAND geometry is still the wrong novelty claim.

**Venue:** Workshop / RecSys Eval / TMLR audit+structure note. Not SoftAND-null AISTATS.
