# DRAFT — CausE / BLOB → raw-DR sequential fine-tune

**Status:** LOCKED for lean execution 2026-10-31.  
**Implements:** Phase-2b Tier-2 item that was deferred as H-C *sequential* (not joint ELBO/DR).

## Definition

For each Optuna trial:

1. **Phase A:** native CausE-cap / BLOB-ELBO fit (unchanged search).
2. **Phase B:** copy that prediction’s ranking vectors into a free dot-product softmax; train **raw DR** for  
   `ft_epochs = max(1, round(f * native_epochs))` with `f=0.5`, fresh Adam, `lr = native_lr`, `train_weights=none`, `use_log_trick=false` (match Phase-2 OPC).
3. **Select** by `val_dr_greedy_low` (DR-LB), not val NLL.
4. Labels: `*_drft` suffix so they never collide with Phase-2 standalone rows.

## Locked world / arms

- Dataset `ml`, R\* `s=1,m=4,psi=tanh`, γ∈{0, 0.5}, bias=high, n=100k, val=20k, n_trials=20.
- **CausE:** family=cap, rho=0, linear transform, same cause search as Phase-2 refs.
- **BLOB:** family=nq, variant=L10, same blob search as Phase-2 refs.
- Seeds **300–304** (lean); extend 305–309 only if pattern is readable.
- Tag: `nlres_p2b_drft_rstar_g{0,0.5}`.

## Estimands

- Levels: \(V(\mathrm{CausE\textrm{-}drft})\), \(V(\mathrm{BLOB\textrm{-}drft})\) greedy CTR %.
- vs Phase-2 standalone same seed: \(\Delta_{\mathrm{ft|native}}\).
- vs NLL / OPC linear (Phase-1) only as context — primary claim is “does DR FT help CausE/BLOB?”

## Forbidden claims

- Not a joint CausE/BLOB+DR objective.
- Not evidence that published BLOB ELBO “is” hybrid_seq.
- Do not overwrite Phase-2 standalone numbers.
