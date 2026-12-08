# Off-policy cross-validation learning pilot

Greedy and softmax are oracle CTR, mean over the seeds below, in percentage points.
The path arm retunes the surrogate every epoch. A frozen arm trains with that surrogate only.
A one-point gap is one CTR point.

## gamma = 0

| arm | greedy | softmax | seconds |
|---|---:|---:|---:|
| path | 29.70 | 29.20 | 3 |
| dm | 29.70 | 29.20 | 1 |
| ips_clip10 | 28.93 | 27.45 | 1 |
| dr_clip10 | 28.75 | 27.55 | 1 |
| dr_raw | 26.85 | 26.07 | 1 |

Resolved epochs: 30 / 30.
Resolved mix: dm 100%.
Constant-path kill (>=90% one surrogate): yes (dm at 100%).

## gamma = 100

| arm | greedy | softmax | seconds |
|---|---:|---:|---:|
| path | 18.32 | 18.26 | 3 |
| dm | 18.32 | 18.26 | 1 |
| ips_clip10 | 23.51 | 20.38 | 1 |
| dr_clip10 | 21.92 | 21.60 | 2 |
| dr_raw | 26.82 | 25.57 | 2 |

Resolved epochs: 3 / 30.
Resolved mix: dm 100%.
Constant-path kill (>=90% one surrogate): yes (dm at 100%).

