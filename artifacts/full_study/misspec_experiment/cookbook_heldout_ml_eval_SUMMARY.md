# Held-out ML interpolant cookbook eval

n=30

| cell | n | mean | q90 | OPC q90 | ships |
|---|---:|---:|---:|---:|---|
| HO_rstar_g0p5_none | 10 | +1.097 | +1.682 | +0.329 | {'nll_mlp64': 9, 'opc': 1} |
| HO_softand_g1_high | 10 | +0.409 | +0.700 | +3.546 | {'nll_mlp64': 9, 'opc': 1} |
| HO_softand_g2_none | 10 | +5.673 | +11.231 | +11.231 | {'opc_mlp64': 1, 'opc': 5, 'nll_mlp64': 4} |

all mean +2.393 q90 +8.871 vs OPC q90 +10.957 (PASS)
