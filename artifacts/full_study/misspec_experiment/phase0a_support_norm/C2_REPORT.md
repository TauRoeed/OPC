# C2 support-topk φ-norm — early FAIL

Stopped before full CPU finish (2026-11-02). MovieLens alone is decisive:

| catalog | ddp@0.5 (rstar) |
|---|---:|
| full (baseline) | ≈ 6.5 |
| C2 `support_topk` k=1766 | ≈ **1.6** |

Support-normalized φ **damps** the projectable gap on the working dataset. Abandon C2; do not finish anime/kuai cells.
