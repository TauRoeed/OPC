# Dual-model review notes → final deck

Reviewers: Claude Opus 5.5 · GPT-5.6 Sol (independent reads of `misspec_dr_slides.tex` + `residual_env.py`).

## Consensus critical fixes (applied)

1. **Define-before-use still broken** on title / “what setup must achieve” / early γ. Move jargon later; open Part B with goal in words.
2. **α is misdefined.** Not a Phase-0a constant: per-seed world calibration so best-item CTR ≈ 0.30; also sets \(s_{\mathrm{env}}=\alpha/\mathrm{sd}(z_1)\). Residual uses same α so γ ≈ residual logit-sd / main logit-sd.
3. **\(R^\star\) is not \(\psi(z_2)\).** It is bilinear in *even feature maps*: \(\phi_{\mathrm{raw}}=\sum_k \psi(t_{u,k})\psi(t_{a,k})/\sqrt{m}\). Move scalar \(z_2\) to the PL control slide.
4. **P,R motivation.** Not “orthogonal to \(z_1\).” Motivations: (a) rotate off BPR axes, (b) separate user/item directions, (c) rank-\(m\) cost. Decorrelation for \(R^\star\) comes mainly from *evenness*, not randomness. Code’s `_project_orthogonal_to_linear` is a no-op.
5. **Evenness argument.** Approximate sign-flip symmetry of projected coords ⇒ even \(\psi(t)\) has low correlation with linear \(t\); odd \(\psi\) (e.g. \(t^3\)) does not.
6. **Bias ≠ residual.** Bias fixed across γ; residual dials truth \(q^\star\) while observed features stay fixed. DiD subtracts the bias piece.
7. **CRN** never defined: same users, same logged actions, same uniforms; clicks \(r=\mathbf{1}[U<q^\star_\gamma]\).
8. **Score classes not nested** (blob intercepts ⊄ affine linear item term).
9. **Notation collisions:** \(A\) (set/size/matrix), \(R\) (proj/family/ℝ), \(s\) (sharpness/scale/seed), \(f\) (factor/score). Rename projections \(G,H\); sizes \(n_U,n_A\); factors \(g,h\).
10. **Who sees what** table; **reference CTR** = calibration sample mean, not logger CTR.

## Claude-only (applied carefully)

- Present *intended* unit-sd normalization of \(\phi\) (divide so catalog-pair sd = 1). Do not claim locked NC1/PL are perfectly variance-matched to \(R^\star\) as run; report Phase-0a numbers as measured.
- Worked \(m{=}1\) mini-example for evenness.
- Design map: requirement → construction step.
- Locked cell only after setup is explained.

## GPT-only (applied)

- Build ingredients first, reveal full \(\ell^\star_\gamma\) after.
- Soften “every bilinear class” → feature-relative misspecification on learner features.
- PL: same *construction*, not same RNG draw as \(R^\star\) (seed includes `kind`).
- Bridge slide into Part C.

## Not changed in code this pass

- Possible factor-scaling bug (`fu,fa /= sd` ⇒ \(\mathrm{sd}(\phi)=1/\mathrm{sd}_{\mathrm{raw}}\)) flagged by Claude. Slides describe the *intended* math; code fix would require re-running confirmatory arms.
