# Cookbook kuairand@mlsize transfer eval

**Date:** 2026-12-13 08:42 (Asia/Jerusalem). dataset=anime emb=`BPR/embeddings_mlsize` n=20.

ABSTAIN BCE vs oracle: **13/13**.

| cell | n | mean | q90 | OPC q90 | ships | ABSTAIN |
|---|---:|---:|---:|---:|---|---:|
| kuairand_SA_capflip | 10 | +0.000 | +0.000 | +7.132 | {'nll_mlp64': 10} | 4 |
| kuairand_W0 | 10 | +0.000 | +0.000 | +0.567 | {'dm': 10} | 9 |

all mean +0.000 q90 +0.000 vs OPC q90 +6.112 (PASS)

Long: `artifacts/full_study/misspec_experiment/cookbook_kuairand_eval_long.csv`
