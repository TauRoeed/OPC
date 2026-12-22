# Likelihood grid, bias-bound clip on a fresh half

init is the embedding policy with no step. linear is a linear correction.
mlp is the linear correction plus an MLP. hi is learning rate 0.01, otherwise 0.001.
wd is weight decay 0.001, wd_strong is 0.01. e is the epoch.
greedy and softmax are true click rates. score is the bias-bound clip on the full holdout.
split is that rule's clip chosen on one half and averaged on the other half.
Figures are means over seeds, in percentage points.

## gamma = 0

| model | greedy | softmax | score | split | clip |
|---|---:|---:|---:|---:|---|
| init | 30.0 | 24.0 | 23.9 | 23.9 | m1 10 |
| linear_e10 | 3.9 | 2.9 | 21.6 | 2.1 | raw 10 |
| mlp_e1 | 13.0 | 8.4 | 12.1 | 7.3 | raw 10 |
| mlp_e3 | 4.1 | 2.6 | 12.4 | 1.7 | raw 10 |
| mlp_e10 | 22.1 | 7.9 | 8.0 | 6.9 | raw 10 |
| mlp_wd_e10 | 23.3 | 8.9 | 8.9 | 8.3 | raw 10 |
| mlp_wd_strong_e10 | 26.5 | 13.2 | 13.1 | 12.7 | raw 10 |
| mlp_hi_e1 | 8.7 | 4.9 | 7.5 | 3.9 | raw 10 |
| mlp_hi_e10 | 19.5 | 7.1 | 9.3 | 6.2 | raw 10 |
| mlp_hi_wd_e10 | 25.5 | 9.4 | 11.8 | 8.6 | raw 10 |

Best minus second best, mean over seeds: greedy 3.5, softmax 10.8.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| full holdout | 9 | 2.6 | 9 | 2.1 |
| fresh half | 10 | 0.0 | 10 | 0.0 |
| always unclipped | 9 | 2.6 | 9 | 2.1 |
| always clip 100 | 10 | 0.0 | 10 | 0.0 |
| always clip 10 | 10 | 0.0 | 10 | 0.0 |
| always clip 1 | 10 | 0.0 | 10 | 0.0 |

## gamma = 1

| model | greedy | softmax | score | split | clip |
|---|---:|---:|---:|---:|---|
| init | 25.2 | 20.5 | 20.4 | 20.4 | m1 10 |
| linear_e10 | 3.7 | 2.8 | 1.5 | 3.8 | raw 10 |
| mlp_e1 | 11.7 | 7.8 | 8.2 | 8.9 | raw 10 |
| mlp_e3 | 4.0 | 2.6 | 0.1 | 2.3 | raw 10 |
| mlp_e10 | 22.4 | 8.8 | 9.9 | 9.2 | raw 10 |
| mlp_wd_e10 | 23.5 | 9.4 | 10.0 | 10.3 | raw 10 |
| mlp_wd_strong_e10 | 25.0 | 12.8 | 13.4 | 13.5 | raw 10 |
| mlp_hi_e1 | 9.8 | 5.3 | 7.0 | 7.9 | raw 10 |
| mlp_hi_e10 | 26.7 | 14.6 | 11.8 | 10.2 | raw 10 |
| mlp_hi_wd_e10 | 29.0 | 13.3 | 12.6 | 11.9 | raw 10 |

Best minus second best, mean over seeds: greedy 1.7, softmax 5.6.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| full holdout | 1 | 5.2 | 8 | 1.5 |
| fresh half | 1 | 4.0 | 9 | 0.3 |
| always unclipped | 1 | 5.2 | 8 | 1.5 |
| always clip 100 | 1 | 4.0 | 9 | 0.3 |
| always clip 10 | 1 | 4.0 | 9 | 0.3 |
| always clip 1 | 1 | 4.0 | 9 | 0.3 |

## gamma = 10

| model | greedy | softmax | score | split | clip |
|---|---:|---:|---:|---:|---|
| init | 11.8 | 10.5 | 10.6 | 10.6 | m1 10 |
| linear_e10 | 7.4 | 5.1 | 3.8 | 2.3 | raw 9, m100 1 |
| mlp_e1 | 8.0 | 6.2 | 6.3 | 4.8 | raw 10 |
| mlp_e3 | 6.0 | 3.9 | 3.1 | 2.1 | raw 10 |
| mlp_e10 | 24.8 | 15.4 | 16.1 | 14.2 | raw 10 |
| mlp_wd_e10 | 24.9 | 15.3 | 16.0 | 13.9 | raw 10 |
| mlp_wd_strong_e10 | 22.3 | 14.0 | 13.0 | 13.4 | raw 10 |
| mlp_hi_e1 | 13.5 | 9.5 | 8.2 | 6.6 | raw 10 |
| mlp_hi_e10 | 46.7 | 41.7 | 28.0 | 13.4 | raw 10 |
| mlp_hi_wd_e10 | 43.2 | 34.8 | 23.0 | 26.2 | raw 10 |

Best minus second best, mean over seeds: greedy 5.9, softmax 6.9.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| full holdout | 3 | 7.1 | 2 | 8.8 |
| fresh half | 2 | 7.3 | 2 | 9.1 |
| always unclipped | 3 | 7.1 | 2 | 8.8 |
| always clip 100 | 3 | 9.6 | 1 | 12.3 |
| always clip 10 | 2 | 13.9 | 0 | 16.8 |
| always clip 1 | 1 | 23.7 | 0 | 24.8 |

## gamma = 100

| model | greedy | softmax | score | split | clip |
|---|---:|---:|---:|---:|---|
| init | 7.9 | 7.4 | 7.5 | 7.5 | m1 10 |
| linear_e10 | 6.8 | 5.2 | 0.1 | 3.3 | raw 10 |
| mlp_e1 | 7.3 | 5.8 | 5.4 | 5.6 | raw 10 |
| mlp_e3 | 5.3 | 3.6 | 2.6 | 3.1 | raw 10 |
| mlp_e10 | 21.8 | 13.7 | 13.3 | 18.8 | raw 10 |
| mlp_wd_e10 | 22.3 | 13.8 | 13.4 | 17.6 | raw 10 |
| mlp_wd_strong_e10 | 18.8 | 12.0 | 10.9 | 12.0 | raw 10 |
| mlp_hi_e1 | 13.5 | 9.3 | 7.3 | 8.5 | raw 10 |
| mlp_hi_e10 | 43.6 | 40.5 | 18.2 | 21.3 | raw 10 |
| mlp_hi_wd_e10 | 36.1 | 31.0 | 21.1 | 25.7 | raw 10 |

Best minus second best, mean over seeds: greedy 7.8, softmax 9.4.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| full holdout | 4 | 12.4 | 3 | 13.4 |
| fresh half | 3 | 9.6 | 2 | 11.1 |
| always unclipped | 4 | 12.4 | 3 | 13.4 |
| always clip 100 | 1 | 9.9 | 0 | 12.3 |
| always clip 10 | 1 | 19.6 | 0 | 22.6 |
| always clip 1 | 0 | 22.7 | 0 | 25.9 |

