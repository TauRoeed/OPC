# Gradient comparison to raw IPS

Greedy CTR in percentage points, mean over seeds. The path chooses the loss whose gradient is closest to the raw IPS gradient.

## gamma = 0

| arm | greedy | softmax |
|---|---:|---:|
| path | 29.70 | 29.21 |
| dm | 29.70 | 29.21 |
| ips_clip10 | 28.92 | 27.48 |
| dr_clip10 | 28.74 | 27.53 |
| dr_raw | 27.00 | 26.18 |

Resolved epochs: 30 / 30.
Losses actually trained: dm 100%.

## gamma = 100

| arm | greedy | softmax |
|---|---:|---:|
| path | 22.20 | 21.82 |
| dm | 18.31 | 18.27 |
| ips_clip10 | 23.58 | 20.41 |
| dr_clip10 | 22.20 | 21.82 |
| dr_raw | 26.74 | 25.58 |

Resolved epochs: 8 / 30.
Losses actually trained: dr_clip10 100%.

