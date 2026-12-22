# Clip chosen by bias bound plus variance

Linear DR policies at caps 100, 10, and 1. Each is scored on the holdout by the clip
whose bias bound squared plus variance is smallest. The unclipped score has bias bound 0.
select is the DR policy with the highest chosen score. nll_mlp is an MLP trained by logged likelihood.
Oracle greedy CTR, percentage points.

## gamma = 0

| method | greedy | softmax |
|---|---:|---:|
| select | 28.95 [28.69, 29.20] | 27.70 [27.46, 27.94] |
| m100 | 26.97 [26.70, 27.23] | 25.82 [25.57, 26.07] |
| m10 | 28.25 [28.00, 28.49] | 26.71 [26.49, 26.93] |
| m1 | 28.95 [28.69, 29.20] | 27.70 [27.46, 27.94] |
| nll_mlp | 14.00 [12.48, 15.52] | 5.01 [4.72, 5.31] |

Selected training cap: m1 10.

## gamma = 100

| method | greedy | softmax |
|---|---:|---:|
| select | 16.86 [13.39, 20.33] | 16.41 [13.11, 19.72] |
| m100 | 23.73 [20.95, 26.51] | 22.15 [19.59, 24.71] |
| m10 | 21.54 [19.01, 24.08] | 20.39 [17.83, 22.96] |
| m1 | 15.49 [12.55, 18.42] | 15.37 [12.49, 18.25] |
| nll_mlp | 19.40 [16.08, 22.73] | 14.00 [11.95, 16.05] |

Selected training cap: m1 7, m10 2, m100 1.

