# ESS of the greedy policy, vector noise high

| γ | best model | greedy | ESS | effective rows | match |
|---|---|---:|---:|---:|---:|
| 0 | init 10 | 22.3 | 0.1482 | 7408 | 23.73% |
| 1 | mlp_hi_wd_e10 7, init 2, mlp_hi_e10 1 | 21.1 | 0.0319 | 1593 | 10.39% |
| 10 | mlp_hi_e10 6, mlp_hi_wd_e10 4 | 27.4 | 0.0002 | 9 | 0.98% |
| 100 | mlp_hi_e10 8, mlp_hi_wd_e10 2 | 24.1 | 0.0001 | 6 | 0.52% |
