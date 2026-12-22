# Clip chosen by bias bound plus variance

Policy class: mlp. Doubly robust training at caps 100, 10, and 1.
Each finished policy is scored on the holdout by the clip whose bias bound squared
plus variance is smallest. The unclipped score has bias bound 0.
select is the policy with the highest chosen score.
Oracle greedy CTR, percentage points.

## gamma = 0

| method | greedy | softmax |
|---|---:|---:|
| select | 28.78 [28.51, 29.06] | 27.89 [27.66, 28.12] |
| m100 | 26.17 [25.88, 26.46] | 25.11 [24.77, 25.45] |
| m10 | 27.94 [27.72, 28.16] | 26.50 [26.31, 26.70] |
| m1 | 28.78 [28.51, 29.06] | 27.89 [27.66, 28.12] |

Selected training cap: m1 10.

## gamma = 100

| method | greedy | softmax |
|---|---:|---:|
| select | 19.85 [16.13, 23.58] | 19.21 [15.74, 22.68] |
| m100 | 23.56 [19.12, 28.01] | 22.29 [18.05, 26.53] |
| m10 | 19.61 [15.04, 24.17] | 19.26 [14.76, 23.76] |
| m1 | 16.32 [13.73, 18.90] | 16.36 [13.77, 18.94] |

Selected training cap: m1 4, m100 3, m10 3.

