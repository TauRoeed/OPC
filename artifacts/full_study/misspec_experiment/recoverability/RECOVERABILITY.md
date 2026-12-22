# Recoverability — biased features vs residual dial

What fraction of $\phi$ / the true logit is linearly (or MLP) visible on **biased**
`our_x`/`our_a`? How does that compare to class oracles and learned methods?

## Signal kept (representation bias)

| family | γ | mean signal_kept | mean $R^2_{\mathrm{lin}}(\phi\mid$biased$)$ | mean $R^2_{\mathrm{lin}}(\ell\mid$biased$)$ | mean $R^2$ clean-lin on biased |
|---|---:|---:|---:|---:|---:|
| rstar | 0.0 | 0.500 | nan | 0.626 | 0.626 |
| rstar | 0.5 | 0.500 | 0.003 | 0.267 | 0.626 |
| rstar | 2.0 | 0.500 | 0.003 | 0.031 | 0.626 |
| softand | 0.0 | 0.500 | nan | 0.626 | 0.626 |
| softand | 0.5 | 0.500 | -0.019 | 0.497 | 0.626 |
| softand | 2.0 | 0.500 | -0.019 | 0.110 | 0.626 |
| softthresh | 0.0 | 0.500 | nan | 0.626 | 0.626 |
| softthresh | 0.5 | 0.500 | -0.018 | 0.502 | 0.626 |
| softthresh | 2.0 | 0.500 | -0.018 | 0.116 | 0.626 |

**Reading.** `signal_kept`≈0.5 is the locked high-bias cell. $R^2(\phi\mid$biased$)$ is how much of the residual a bilinear map of **learner** features can already see (⊥ was only w.r.t. clean embeddings). $R^2$ of clean linear on biased features is the representation-mismatch floor.

## Oracle bounds (greedy CTR)

| family | γ | logger | $V_{\mathrm{lin}}$ value | $V_{\mathrm{lin}}$ lik | repair lin | repair mlp64 | ceiling | $\Delta_{\mathrm{proj}}$ pt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rstar | 0.0 | 11.20 | 24.15 | 13.05 | 23.90 | 24.38 | 30.34 | 11.09 |
| rstar | 0.5 | 11.12 | 29.50 | 13.86 | 27.66 | 29.83 | 54.62 | 15.63 |
| rstar | 2.0 | 9.13 | 34.85 | 13.88 | 30.95 | 34.77 | 77.94 | 20.97 |
| softand | 0.0 | 11.20 | 24.15 | 13.05 | 23.90 | 24.38 | 30.34 | 11.09 |
| softand | 0.5 | 10.99 | 27.87 | 13.86 | 26.70 | 28.06 | 41.29 | 14.00 |
| softand | 2.0 | 9.84 | 30.28 | 15.57 | 29.42 | 30.55 | 52.93 | 14.71 |
| softthresh | 0.0 | 11.20 | 24.15 | 13.05 | 23.90 | 24.38 | 30.34 | 11.09 |
| softthresh | 0.5 | 11.37 | 31.93 | 15.91 | 30.38 | 31.28 | 50.33 | 16.02 |
| softthresh | 2.0 | 10.46 | 39.11 | 18.30 | 35.97 | 35.52 | 71.53 | 20.82 |

**In words.** $V_{\mathrm{lin}}$ value = best affine-bilinear ranking under true $q$ (what the linear class can restore with perfect information). Likelihood oracle = KL projection. Gap between them is $\Delta_{\mathrm{proj}}$. Repair mlp64/256 = oracle ascent in the expanded policy class on biased vectors.

