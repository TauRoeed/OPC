# Cookbook anime@mlsize transfer eval

**Date:** 2026-12-12 17:24 (Asia/Jerusalem). dataset=anime emb=`BPR/embeddings_mlsize` n=20.

ABSTAIN BCE vs oracle: **13/13**.

| cell | n | mean | q90 | OPC q90 | ships | ABSTAIN |
|---|---:|---:|---:|---:|---|---:|
| anime_SA_capflip | 10 | +0.573 | +2.327 | +4.109 | {'opc': 2, 'nll_mlp64': 8} | 5 |
| anime_W0 | 10 | +0.280 | +0.281 | +0.718 | {'nll_mlp64': 1, 'dm': 9} | 8 |

all mean +0.426 q90 +2.253 vs OPC q90 +3.592 (PASS)

Long: `artifacts/full_study/misspec_experiment/cookbook_anime_eval_long.csv`
