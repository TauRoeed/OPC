# Vector noise, high, warp and group off

True greedy click rate of the policy each rule keeps. Percentage points.

| γ | best | ours | likelihood | DM | IPS | SNIPS | DR | SNDR | IPS lower | DR lower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.3 | 22.3 | 19.3 | 22.3 | 20.5 | 19.9 | 20.5 | 20.5 | 22.3 | 22.3 |
| 1 | 21.1 | 19.5 | 20.5 | 19.3 | 18.9 | 18.9 | 19.1 | 18.7 | 19.7 | 19.4 |
| 10 | 27.4 | 24.7 | 26.8 | 17.4 | 23.2 | 21.6 | 24.4 | 23.5 | 18.9 | 22.0 |
| 100 | 24.1 | 21.9 | 23.9 | 15.5 | 18.4 | 16.1 | 17.9 | 16.1 | 12.9 | 16.7 |

γ = 0 ranker: m1 6, m10 2, m100 1, raw 1.
γ = 1 ranker: m100 3, raw 3, m1 3, m10 1.
γ = 10 ranker: m1 7, raw 3.
γ = 100 ranker: m1 7, raw 2, m100 1.
