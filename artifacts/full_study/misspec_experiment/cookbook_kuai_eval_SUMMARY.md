# Cookbook kuairec@mlsize transfer eval

**Date:** 2026-12-13 00:26 (Asia/Jerusalem). dataset=kuairec emb=`BPR/embeddings_mlsize` n=20.

ABSTAIN BCE vs oracle: **11/11**.

| cell | n | mean | q90 | OPC q90 | ships | ABSTAIN |
|---|---:|---:|---:|---:|---|---:|
| kuai_SA_capflip | 10 | +0.505 | +1.443 | +3.047 | {'nll_mlp64': 10} | 4 |
| kuai_W0 | 10 | +0.212 | +0.714 | +0.575 | {'dm': 7, 'nll_mlp64': 1, 'opc': 2} | 7 |

all mean +0.359 q90 +1.036 vs OPC q90 +2.487 (PASS)

Long: `artifacts/full_study/misspec_experiment/cookbook_kuai_eval_long.csv`
