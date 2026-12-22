# Inner standard error against cross-validation standard error

Both intervals sit on the full-holdout unclipped DR mean.
Inner uses s/sqrt(n) with df = n-1. CV uses one hundred equal folds and s/sqrt(K) with df = K-1.
The true reward is the softmax oracle of that policy.
Coverage is the fraction of policy-epochs whose interval contains that oracle.
Width and error are in percentage points.

## gamma = 0, every epoch

mean |estimate - true| = 0.32. median inner width = 1.34. median CV width = 1.36.
coverage inner = 0.96, CV = 0.97.

## gamma = 100, every epoch

mean |estimate - true| = 11.58. median inner width = 5.96. median CV width = 5.98.
coverage inner = 0.85, CV = 0.84.

## finished policies only

| gamma | cap | |est-true| | inner width | CV width | inner cover | CV cover |
|---:|---|---:|---:|---:|---:|---:|
| 0 | m1 | 0.32 | 1.35 | 1.36 | 0.90 | 1.00 |
| 0 | m10 | 0.31 | 1.46 | 1.42 | 1.00 | 0.90 |
| 0 | m100 | 0.50 | 2.12 | 2.12 | 0.90 | 0.90 |
| 100 | m1 | 32.91 | 107.27 | 108.78 | 0.50 | 0.50 |
| 100 | m10 | 21.08 | 82.66 | 83.61 | 0.80 | 0.80 |
| 100 | m100 | 2.30 | 9.42 | 9.43 | 0.90 | 0.90 |

## selection at the last epoch

Three caps per trial. Mean is the full holdout mean. Lower CI is the bottom of the inner interval. q05 is the 0.05 quantile of the 100 fold means. Regret is the true softmax of the best cap minus the true softmax of the picked cap, in percentage points.

| gamma | rule | correct | mean regret |
|---:|---|---:|---:|
| 0 | mean | 10/10 | 0.00 |
| 0 | inner_lo | 10/10 | 0.00 |
| 0 | q05 | 8/10 | 0.20 |
| 100 | mean | 0/10 | 5.74 |
| 100 | inner_lo | 5/10 | 4.08 |
| 100 | q05 | 3/10 | 4.62 |

Distance from the 0.05 quantile to the true softmax, finished policies, percentage points.

| gamma | cap | true - q05 | true - mean |
|---:|---|---:|---:|
| 0 | m1 | 5.58 | -0.02 |
| 0 | m10 | 5.24 | 0.10 |
| 0 | m100 | 7.42 | 0.21 |
| 100 | m1 | 13.55 | -32.91 |
| 100 | m10 | 14.65 | -20.61 |
| 100 | m100 | 17.46 | -1.22 |

