# Brier (MSE) vs BCE ABSTAIN gate — probe

**Date:** 2026-12-12 17:00 (Asia/Jerusalem). Cells ['SA_capflip', 'SA_null', 'W0_midN', 'W0_smallN'], n=40 (original 10 HPO seeds). Same NLL heads; only the proper score changes.

On binary clicks, **MSE of predicted probabilities = Brier score**. Null = \(p(1-p)\) for constant predictor \(p=\bar r_{\mathrm{SELECT}}\). Gate mirrors BCE: well-spec → DM; else ship `nll_mlp` iff score < 0.95 · null.

## Agreement with oracle on ABSTAIN

| gate | agree |
|---|---:|
| BCE vs \(0.95\cdot H(p)\) | **28/29** |
| Brier vs \(0.95\cdot p(1-p)\) | **28/29** |
| both agree with oracle | 28/29 |
| BCE≠Brier pick | 0/29 |

## Per-cell ABSTAIN agree

| cell | n_ab | BCE | Brier |
|---|---:|---:|---:|
| SA_capflip | 7 | 7/7 | 7/7 |
| SA_null | 7 | 6/7 | 6/7 |
| W0_midN | 7 | 7/7 | 7/7 |
| W0_smallN | 8 | 8/8 | 8/8 |

## Regret if shipped by each gate

| gate | mean±se | q90 | vs OPC q90 (+3.006) |
|---|---:|---:|---|
| BCE | +0.453±0.124 | +1.552 | PASS |
| Brier | +0.453±0.124 | +1.552 | PASS |

## Takeaway

Brier is the right MSE stand-in **on this binary-click chamber**. A true continuous-reward MSE head would need a different env + MSE-trained ETO loss (not in `custom_losses` today). If BCE and Brier agree here, the proper-score template generalizes across CE vs squared scoring; only the null changes.

Long: `cookbook_v1_brier_probe_long.csv`.
