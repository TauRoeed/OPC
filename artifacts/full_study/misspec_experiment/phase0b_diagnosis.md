# Phase 0b — anime CausE-cap collapse (seed 102)

Status: diagnosed from Phase-1 S1 v2emb artifacts; **no hyperparameter rescue** (protocol). Anime stays out of confirmatory scope until a real fix or an explicit scope decision.

## Symptom (reproduced in artifacts)

`run_phase1_v2emb_s1_linear`, anime, seed **102**, all three axis-high biases (`warp-high`, `group-high`, `vector-high`):

| bias | CausE-C selected greedy | logger greedy | all-20 trial greedy range | selected val NLL |
|---|---|---|---|---|
| warp-high | 0.78% | 20.6% | 0.78–0.86% | 0.449 |
| group-high | 0.60% | 23.2% | 0.60–0.61% | 0.486 |
| vector-high | 0.66% | 22.2% | 0.66–0.67% | 0.474 |

- **all_collapsed**: every one of 20 trials below 0.5 × V_L.
- OPC and BLOB on the same cells are healthy (near/above logger).
- Same recipe on **ml seed 102** is healthy (CausE-C greedy 24–29%).
- Anime seeds **100** (good) and **101** (near-logger, not collapsed) on the same bias do not show this floor.

## Root-cause reading (from trial diagnostics)

Comparing CausE-cap-C warp-high trials:

| seed | mean c_val_auc | mean \|map\|_user | mean alpha | greedy |
|---|---|---|---|---|
| 100 | 0.64 | 1.03 | +0.21 | 22–28% |
| 101 | 0.64 | 0.06 | +0.04 | ~20% (stuck near init) |
| **102** | **0.38** | 0.04 | −0.03 | **~0.8%** |

Seed 102 is not “a good NLL fit whose argmax extrapolates to unsupported items.” The control predictor is **anti-predictive** (AUC ≪ 0.5) with near-zero maps; argmax then lands on catalog-floor items (~uniform / cold items ≈ 0.6–0.9% CTR). Val NLL stays in the same 0.44–0.49 band as healthy seeds, so **NLL selection cannot see the collapse**.

World meta (logging CTR, T_log, signal kept) for seeds 100/101/102 are unremarkable and similar — not a calibration smoking gun.

## Implications for the misspec protocol

1. **Datasets in scope after Phase 0:** `ml` only, until CausE is either fixed for anime-102 or anime is permanently excluded from CausE reference rows.
2. **Handling if anime is ever re-included:** keep collapsed cells in ITT tables; dual-report all-worlds vs no-collapse; do not reseed or retune.
3. **Not a fix (out of protocol):** changing lr/epochs/L2, clipping catalog at train support, or swapping selection to DR for CausE in Phase 1.

## Next (optional engineering follow-ups, not required to lock ml-only)

- Replay one collapsed trial with saved logits / top-item support overlap (needs `--save-policies` canary).
- Check whether anime-102’s logged support leaves large score basins outside the training actions for linear item maps (hypothesis consistent with floor CTR, secondary to the AUC failure).
- Canary command (when GPU free): anime seed 102, g=0, CausE-cap-lin, 20 trials, tag `nlres_p0_canary`.
