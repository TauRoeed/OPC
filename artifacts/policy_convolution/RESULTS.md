# Policy convolution trial

Oracle greedy value is the mean over seeds 0, 1, 2. Delta is that mean minus the DR arm on the same dataset. OPE MSE is the mean squared error of the held-out estimate against the oracle softmax value of the same policy.

## kuairec

| arm | k | graph | greedy | delta vs DR | softmax | OPE-DR MSE | OPE-PC MSE |
|---|---:|---|---:|---:|---:|---:|---:|
| logger | 1 | logger | 0.2954 | +0.0280 | 0.1346 | 9.392e-06 | 9.391e-06 |
| greedy_q | 0 | none | 0.2360 | -0.0314 |  |  |  |
| dr | 1 | logger | 0.2675 | +0.0000 | 0.2476 | 3.560e-03 | 7.510e-04 |
| pc | 16 | logger | 0.2689 | +0.0014 | 0.2479 | 2.678e-03 | 8.162e-04 |
| pc | 16 | shuffle | 0.2679 | +0.0005 | 0.2477 | 3.074e-03 | 7.542e-04 |
| clpi | 1 | none | 0.2813 | +0.0139 | 0.1197 | 4.053e-06 | 6.028e-06 |
| pc | 16 | privileged | 0.2689 | +0.0014 | 0.2479 | 2.678e-03 | 8.162e-04 |

## ml

| arm | k | graph | greedy | delta vs DR | softmax | OPE-DR MSE | OPE-PC MSE |
|---|---:|---|---:|---:|---:|---:|---:|
| logger | 1 | logger | 0.2999 | +0.0507 | 0.1303 | 5.516e-06 | 5.515e-06 |
| greedy_q | 0 | none | 0.2524 | +0.0031 |  |  |  |
| dr | 1 | logger | 0.2493 | +0.0000 | 0.2266 | 4.221e-04 | 3.776e-05 |
| pc | 16 | logger | 0.2496 | +0.0004 | 0.2290 | 5.499e-04 | 6.217e-05 |
| pc | 16 | shuffle | 0.2526 | +0.0033 | 0.2295 | 4.694e-04 | 4.004e-05 |
| clpi | 1 | none | 0.2827 | +0.0335 | 0.1201 | 5.381e-06 | 1.066e-05 |
| pc | 64 | logger | 0.2497 | +0.0005 | 0.2309 | 6.696e-04 | 6.613e-05 |
