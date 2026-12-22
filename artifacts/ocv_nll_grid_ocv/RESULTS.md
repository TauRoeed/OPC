# Likelihood grid, clip chosen by variance-proportional partitions

init is the embedding policy with no step. linear is a linear correction.
mlp is the linear correction plus an MLP. hi is learning rate 0.01, otherwise 0.001.
wd is weight decay 0.001, wd_strong is 0.01. e is the epoch.
greedy and softmax are true click rates.
sn is the self-normalized score whose clip was chosen by the bias bound.
ocv chooses that clip by 100 variance-proportional partitions against inverse propensity.
The loss on a split is the squared gap, and the bound is its mean plus its standard error.
A tie keeps the tighter clip. fresh chooses the clip on one half and scores the other half.
Figures are means over seeds, in percentage points.

## gamma = 0

| model | greedy | softmax | ocv | ocv fresh | ocv clip | slice |
|---|---:|---:|---:|---:|---|---:|
| init | 30.0 | 24.0 | 23.9 | 23.9 | m10 6, m1 4 | 50% |
| linear_e10 | 3.9 | 2.9 | 1.4 | 1.8 | raw 4, m100 3, m10 2, m1 1 | 71% |
| mlp_e1 | 13.0 | 8.4 | 7.5 | 7.9 | raw 4, m1 4, m10 1, m100 1 | 45% |
| mlp_e3 | 4.1 | 2.6 | 1.5 | 1.9 | m10 4, m1 3, raw 3 | 69% |
| mlp_e10 | 22.1 | 7.9 | 7.5 | 7.8 | m1 7, raw 3 | 37% |
| mlp_wd_e10 | 23.3 | 8.9 | 8.5 | 8.9 | m1 7, raw 3 | 36% |
| mlp_wd_strong_e10 | 26.5 | 13.2 | 12.9 | 13.3 | m1 7, raw 3 | 34% |
| mlp_hi_e1 | 8.7 | 4.9 | 3.9 | 4.5 | raw 6, m1 3, m10 1 | 51% |
| mlp_hi_e10 | 19.5 | 7.1 | 6.4 | 6.6 | m1 6, raw 4 | 41% |
| mlp_hi_wd_e10 | 25.5 | 9.4 | 8.9 | 9.2 | m1 6, raw 4 | 38% |

Best minus second best, mean over seeds: greedy 3.5, softmax 10.8.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| ocv, full holdout | 10 | 0.0 | 10 | 0.0 |
| ocv, fresh half | 10 | 0.0 | 10 | 0.0 |
| sn bias bound | 9 | 2.6 | 9 | 2.1 |
| sn, always unclipped | 9 | 2.6 | 9 | 2.1 |
| sn, always clip 100 | 10 | 0.0 | 10 | 0.0 |
| sn, always clip 10 | 10 | 0.0 | 10 | 0.0 |
| sn, always clip 1 | 10 | 0.0 | 10 | 0.0 |

## gamma = 1

| model | greedy | softmax | ocv | ocv fresh | ocv clip | slice |
|---|---:|---:|---:|---:|---|---:|
| init | 25.2 | 20.5 | 20.4 | 20.4 | m1 7, m10 3 | 50% |
| linear_e10 | 3.7 | 2.8 | 2.8 | 3.5 | raw 4, m1 4, m10 2 | 47% |
| mlp_e1 | 11.7 | 7.8 | 7.5 | 7.8 | m1 8, raw 1, m100 1 | 29% |
| mlp_e3 | 4.0 | 2.6 | 2.3 | 3.4 | raw 4, m1 4, m10 2 | 62% |
| mlp_e10 | 22.4 | 8.8 | 9.5 | 9.8 | m1 10 | 17% |
| mlp_wd_e10 | 23.5 | 9.4 | 10.0 | 10.2 | m1 10 | 19% |
| mlp_wd_strong_e10 | 25.0 | 12.8 | 13.1 | 13.1 | m1 8, m100 1, m10 1 | 23% |
| mlp_hi_e1 | 9.8 | 5.3 | 5.6 | 6.7 | m1 7, raw 2, m100 1 | 27% |
| mlp_hi_e10 | 26.7 | 14.6 | 11.2 | 12.1 | m1 6, m10 2, raw 2 | 26% |
| mlp_hi_wd_e10 | 29.0 | 13.3 | 12.2 | 12.3 | m1 10 | 17% |

Best minus second best, mean over seeds: greedy 1.7, softmax 5.6.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| ocv, full holdout | 1 | 4.0 | 9 | 0.3 |
| ocv, fresh half | 1 | 4.0 | 9 | 0.3 |
| sn bias bound | 2 | 4.2 | 8 | 1.4 |
| sn, always unclipped | 2 | 4.2 | 8 | 1.4 |
| sn, always clip 100 | 1 | 3.2 | 10 | 0.0 |
| sn, always clip 10 | 1 | 3.2 | 10 | 0.0 |
| sn, always clip 1 | 1 | 4.0 | 9 | 0.3 |

## gamma = 10

| model | greedy | softmax | ocv | ocv fresh | ocv clip | slice |
|---|---:|---:|---:|---:|---|---:|
| init | 11.8 | 10.5 | 10.6 | 10.6 | m1 6, m10 4 | 50% |
| linear_e10 | 7.4 | 5.1 | 2.8 | 2.4 | raw 7, m100 1, m10 1, m1 1 | 81% |
| mlp_e1 | 8.0 | 6.2 | 5.2 | 5.2 | m1 5, raw 3, m10 1, m100 1 | 36% |
| mlp_e3 | 6.0 | 3.9 | 1.7 | 1.6 | raw 5, m1 3, m100 2 | 73% |
| mlp_e10 | 24.8 | 15.4 | 15.4 | 16.7 | m1 6, raw 3, m100 1 | 27% |
| mlp_wd_e10 | 24.9 | 15.3 | 15.4 | 16.5 | m1 6, raw 3, m100 1 | 27% |
| mlp_wd_strong_e10 | 22.3 | 14.0 | 13.5 | 14.4 | m1 6, raw 4 | 29% |
| mlp_hi_e1 | 13.5 | 9.5 | 8.6 | 9.5 | m1 6, raw 3, m100 1 | 35% |
| mlp_hi_e10 | 46.7 | 41.7 | 27.2 | 30.6 | m1 7, raw 2, m100 1 | 29% |
| mlp_hi_wd_e10 | 43.2 | 34.8 | 24.0 | 28.4 | m1 9, m10 1 | 12% |

Best minus second best, mean over seeds: greedy 5.9, softmax 6.9.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| ocv, full holdout | 7 | 2.1 | 9 | 1.1 |
| ocv, fresh half | 6 | 2.5 | 8 | 1.6 |
| sn bias bound | 4 | 3.7 | 6 | 3.3 |
| sn, always unclipped | 4 | 3.7 | 6 | 3.3 |
| sn, always clip 100 | 8 | 1.2 | 10 | 0.0 |
| sn, always clip 10 | 8 | 1.2 | 10 | 0.0 |
| sn, always clip 1 | 8 | 1.2 | 10 | 0.0 |

## gamma = 100

| model | greedy | softmax | ocv | ocv fresh | ocv clip | slice |
|---|---:|---:|---:|---:|---|---:|
| init | 7.9 | 7.4 | 7.5 | 7.5 | m1 6, m10 4 | 50% |
| linear_e10 | 6.8 | 5.2 | 3.4 | 4.7 | raw 8, m1 2 | 77% |
| mlp_e1 | 7.3 | 5.8 | 5.2 | 5.8 | m1 6, raw 3, m10 1 | 35% |
| mlp_e3 | 5.3 | 3.6 | 2.9 | 3.7 | raw 7, m1 2, m100 1 | 73% |
| mlp_e10 | 21.8 | 13.7 | 15.8 | 21.2 | m1 5, m10 3, raw 1, m100 1 | 22% |
| mlp_wd_e10 | 22.3 | 13.8 | 13.3 | 20.0 | m1 5, raw 4, m10 1 | 35% |
| mlp_wd_strong_e10 | 18.8 | 12.0 | 11.3 | 12.4 | m1 6, raw 4 | 33% |
| mlp_hi_e1 | 13.5 | 9.3 | 7.0 | 7.9 | raw 6, m1 3, m10 1 | 50% |
| mlp_hi_e10 | 43.6 | 40.5 | 34.7 | 46.7 | m1 8, m10 1, raw 1 | 28% |
| mlp_hi_wd_e10 | 36.1 | 31.0 | 23.0 | 28.2 | m1 6, raw 3, m100 1 | 30% |

Best minus second best, mean over seeds: greedy 7.8, softmax 9.4.

| scorer | greedy hits / 10 | greedy regret | softmax hits / 10 | softmax regret |
|---|---:|---:|---:|---:|
| ocv, full holdout | 9 | 0.1 | 10 | 0.0 |
| ocv, fresh half | 8 | 1.1 | 9 | 1.5 |
| sn bias bound | 5 | 8.0 | 6 | 8.2 |
| sn, always unclipped | 5 | 8.0 | 6 | 8.2 |
| sn, always clip 100 | 9 | 0.1 | 10 | 0.0 |
| sn, always clip 10 | 9 | 0.1 | 10 | 0.0 |
| sn, always clip 1 | 9 | 0.1 | 10 | 0.0 |

