# Cookbook OPC-loss confirmatory eval (sndr / ipw)

n=40. LOCK doctrine; HPO tags `cookbook_loss_{loss}_…`.

| loss | cell | n | mean | q90 | OPC q90 | ships |
|---|---|---:|---:|---:|---:|---|
| ipw | ipw_SA_capflip | 10 | +0.000 | +0.000 | +6.105 | {'nll_mlp64': 10} |
| ipw | ipw_W0_midN | 10 | +0.204 | +0.206 | +0.881 | {'dm': 9, 'nll_mlp64': 1} |
| sndr | sndr_SA_capflip | 10 | +1.280 | +2.833 | +5.239 | {'nll_mlp64': 7, 'opc': 2, 'opc_mlp64': 1} |
| sndr | sndr_W0_midN | 10 | +0.204 | +0.206 | +0.973 | {'dm': 9, 'nll_mlp64': 1} |

## Pooled per loss

| loss | n | mean | q90 | OPC q90 | vs OPC |
|---|---:|---:|---:|---:|---|
| sndr | 20 | +0.742 | +2.081 | +3.289 | PASS |
| ipw | 20 | +0.102 | +0.000 | +4.312 | PASS |
