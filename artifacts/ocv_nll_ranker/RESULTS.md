# One ranker chosen by split regret

Weight is 1/p when the logged item is the greedy item, else 0.
score = mean(q at the greedy item) + sum(clipped weight * residual) / sum(clipped weight).
The ranker is chosen on one half. Scores below are that clip on the other half.
Hits use the true greedy click rate. Figures are means over seeds, in percentage points.

## gamma = 0

| model | greedy | softmax |
|---|---:|---:|
| init | 30.0 | 24.0 |
| linear_e10 | 3.9 | 2.9 |
| mlp_e1 | 13.0 | 8.4 |
| mlp_e3 | 4.1 | 2.6 |
| mlp_e10 | 22.1 | 7.9 |
| mlp_wd_e10 | 23.3 | 8.9 |
| mlp_wd_strong_e10 | 26.5 | 13.2 |
| mlp_hi_e1 | 8.7 | 4.9 |
| mlp_hi_e10 | 19.5 | 7.1 |
| mlp_hi_wd_e10 | 25.5 | 9.4 |

Ranker chosen: m1 8, m10 1, raw 1.

| scorer | greedy hits / 10 | regret |
|---|---:|---:|
| chosen ranker | 9 | 2.3 |
| clip 1 | 10 | 0.0 |
| clip 10 | 10 | 0.0 |
| clip 100 | 9 | 2.6 |
| unclipped | 7 | 3.3 |

## gamma = 1

| model | greedy | softmax |
|---|---:|---:|
| init | 25.2 | 20.5 |
| linear_e10 | 3.7 | 2.8 |
| mlp_e1 | 11.7 | 7.8 |
| mlp_e3 | 4.0 | 2.6 |
| mlp_e10 | 22.4 | 8.8 |
| mlp_wd_e10 | 23.5 | 9.4 |
| mlp_wd_strong_e10 | 25.0 | 12.8 |
| mlp_hi_e1 | 9.8 | 5.3 |
| mlp_hi_e10 | 26.7 | 14.6 |
| mlp_hi_wd_e10 | 29.0 | 13.3 |

Ranker chosen: m1 4, m10 3, raw 2, m100 1.

| scorer | greedy hits / 10 | regret |
|---|---:|---:|
| chosen ranker | 6 | 0.5 |
| clip 1 | 4 | 1.7 |
| clip 10 | 5 | 1.5 |
| clip 100 | 7 | 0.5 |
| unclipped | 4 | 6.9 |

## gamma = 10

| model | greedy | softmax |
|---|---:|---:|
| init | 11.8 | 10.5 |
| linear_e10 | 7.4 | 5.1 |
| mlp_e1 | 8.0 | 6.2 |
| mlp_e3 | 6.0 | 3.9 |
| mlp_e10 | 24.8 | 15.4 |
| mlp_wd_e10 | 24.9 | 15.3 |
| mlp_wd_strong_e10 | 22.3 | 14.0 |
| mlp_hi_e1 | 13.5 | 9.5 |
| mlp_hi_e10 | 46.7 | 41.7 |
| mlp_hi_wd_e10 | 43.2 | 34.8 |

Ranker chosen: m1 7, m10 1, raw 1, m100 1.

| scorer | greedy hits / 10 | regret |
|---|---:|---:|
| chosen ranker | 8 | 0.9 |
| clip 1 | 9 | 0.6 |
| clip 10 | 9 | 0.6 |
| clip 100 | 8 | 1.4 |
| unclipped | 5 | 10.7 |

## gamma = 100

| model | greedy | softmax |
|---|---:|---:|
| init | 7.9 | 7.4 |
| linear_e10 | 6.8 | 5.2 |
| mlp_e1 | 7.3 | 5.8 |
| mlp_e3 | 5.3 | 3.6 |
| mlp_e10 | 21.8 | 13.7 |
| mlp_wd_e10 | 22.3 | 13.8 |
| mlp_wd_strong_e10 | 18.8 | 12.0 |
| mlp_hi_e1 | 13.5 | 9.3 |
| mlp_hi_e10 | 43.6 | 40.5 |
| mlp_hi_wd_e10 | 36.1 | 31.0 |

Ranker chosen: m1 9, raw 1.

| scorer | greedy hits / 10 | regret |
|---|---:|---:|
| chosen ranker | 9 | 0.1 |
| clip 1 | 9 | 0.1 |
| clip 10 | 7 | 2.4 |
| clip 100 | 6 | 3.2 |
| unclipped | 5 | 8.9 |

