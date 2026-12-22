# Standard selectors

Each cell is the true greedy click rate of the policy that rule keeps.
Best is the highest true greedy click rate in the grid.
Likelihood keeps the lowest held-out log loss. The others keep the highest score.
Lower bounds are mean - 1.64 * standard error.
Figures are means over seeds, in percentage points.

| γ | best | likelihood | DM | IPS | SNIPS | DR | SNDR | IPS lower | DR lower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30.0 | 25.0 | 30.0 | 29.3 | 25.0 | 29.3 | 29.3 | 30.0 | 30.0 |
| 1 | 29.1 | 27.5 | 25.2 | 26.8 | 19.6 | 27.4 | 25.7 | 25.9 | 25.6 |
| 10 | 47.9 | 46.7 | 22.7 | 28.8 | 39.2 | 29.5 | 37.9 | 30.4 | 29.9 |
| 100 | 43.8 | 43.6 | 19.4 | 33.4 | 38.9 | 33.7 | 39.8 | 19.3 | 22.8 |
