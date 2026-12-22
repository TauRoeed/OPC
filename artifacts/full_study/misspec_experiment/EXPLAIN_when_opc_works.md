# When OPC works — short explain

**Updated:** 2026-12-06 (Asia/Jerusalem)  
Canonical tables + full thumb rules: `NOTE_thumb_rules_draft.md`.  
Priority dump: `PRIORITY_RESULTS_DUMP.md`. ESS: `ess_everywhere_tables.md`. M2: `m2_ess_mediation.md`.

## One-paragraph answer
OPC beats NLL on **exact-greedy CTR** when either (i) **N is small** (≲12.5–25k) so NLL has not yet recovered the in-class projection, or (ii) **residual misspecification is strong** (SoftAND/SoftThresh γ≈2) so the likelihood projection is value-suboptimal even as \(N\to\) millions. Hybrid fills the crossover. Tiny Kish ρ does **not** veto OPC (M2: median-ρ rule disagrees with sign(D) on 56% of cells).

## Infinity
At 3.2M with locked HPO: SoftAND γ=2 D=+3.9; SoftThresh γ=2 D=+7.4 — **does not converge to 0**. Mild-γ mega-N OPC reappearance needs free-HPO confirmation (NLL absolute CTR dropped under the locked schedule).

## Thumb rules
| If… | Prefer |
|---|---|
| Small N, greedy CI(D)>0 | **OPC** / **hybrid** |
| Mild γ, N ≳ N★ (~25–100k) | **NLL** |
| Strong γ (≈2), any N through 3.2M | **OPC** / **hybrid** |
| Unsure / near crossover | **hybrid** |
| Only ρ is tiny | **ignore ρ as veto** |
