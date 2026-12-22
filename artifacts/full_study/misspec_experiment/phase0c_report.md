# Phase 0c — ops pilot

Tag: `nlres_p0c_g{0,0.5}_s100`  
Recipe: ml · seed 100 · bias high · OPC-lin · raw DR (`--train-weights none`) · 3 trials · residual rstar

## Checks

| Check | Result |
|---|---|
| γ=0 run key has no residual suffix | `...seed=100__qhat=train...` (no `__rg` / `__rk`) |
| γ=0.5 run key carries residual | `...__rg=0.5__rk=rstar__...` |
| `--skip-completed` collision avoided | distinct folders |
| Study runner + residual world | both tags finished rc=0 |
| Residual in `run_meta.json` world | present for γ=0.5 |

Full CRN / val-DR / DiD-SD measurement needs the NLL identifying arm (not yet a study method). This pilot only proves residual wiring + folder identity under the study runner.

## Next before confirmatory Phase 1

1. Implement matched linear NLL arm (train + select by logged NLL).
2. Shared HPO draws + shared uniforms across γ (CRN).
3. Log val-DR on NLL-selected policies.
4. Re-estimate `predicted_D_hat` from a 3-seed pilot DiD SD.
