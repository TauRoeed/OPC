# Residual families — how they differ from tanh R*

All families live in the same world equation:

\[
\ell^*_\gamma=\alpha\bigl(\tilde z_1+\gamma\,\phi\bigr)+b'(\gamma),\qquad \mathrm{sd}(\phi)=1
\]

(for NC1 after the amp fix: \(\mathrm{sd}(\phi)=\texttt{nc1\_amp}=0.5\)).  
γ dials how much extra structure sits on top of the main bilinear taste score \(\tilde z_1\).

Shared geometry for SoftAND* / SoftThresh / Cosine / PL: random projections \(G,H\) give facet scores \(t_{u,k}, t_{a,k}\) (z-scored). Same draw for every family on a `proj_tag`.

---

## 1. R* (tanh) — what we already ran

**Idea:** “second bilinear channel, then an *even* nonlinearity.”

1. Project users/items to m facets → \(t_u, t_a\).
2. Apply even map \(\psi(t)=\tanh(s(t^2-1))\) (or \(t^2-1\)) **per facet**.
3. \(\phi_{\mathrm{raw}} = m^{-1/2}\sum_k \psi(t_{u,k})\,\psi(t_{a,k})\).
4. Double-center; unit-sd (v1 accidentally divided both factor sides).

**Why even?** Flipping the sign of a facet leaves \(\psi\) unchanged, so the residual is approximately uncorrelated with the linear score (odd in \(t\)).  
**What it is intuitively:** a second interaction index, warped so large |facet| agreements count differently than mid-range — still a **product of per-side transforms** (separable / low-rank).

**Foils in that study:** PL = same product *without* \(\psi\) (pure bilinear placebo); NC1 = pure noise.

---

## 2. SoftAND* — thresholded concordance

**Idea:** “both user and item must light up the *same* facet above a threshold.”

\[
g_{u,k}=\mathrm{softplus}\bigl((t_{u,k}-c)/s\bigr),\quad
h_{a,k}=\mathrm{softplus}\bigl((t_{a,k}-c)/s\bigr),\quad
\phi_{\mathrm{raw}}=m^{-1/2}\sum_k g_{u,k}h_{a,k}
\]

then **⊥** (strip anything representable as clean affine-bilinear \(x^\top M a+\ldots\)), then unit-sd.

| vs tanh R* | |
|---|---|
| Nonlinearity | softplus **threshold gate** on each facet (odd-ish / one-sided), not even \(\tanh(t^2-1)\) |
| Meaning | concordance of *above-threshold* activations (“AND-like”), not even warp of a second index |
| Class escape | explicit ⊥ from bilinear span (R* mostly relied on evenness) |
| Still separable? | Yes before ⊥ — product of user factors × item factors. After ⊥, residual is “what bilinear cannot get.” |

---

## 3. SoftThresh — threshold on the bilinear score itself

**Idea:** “bonus only when the second-index dot product \(z_2\) is large.”

\[
z_2=m^{-1/2}\sum_k t_{u,k}t_{a,k},\quad
\phi_{\mathrm{raw}}=\mathrm{softplus}\bigl((\tilde z_2-\tau)/s_{\mathrm{th}}\bigr)
\]

then ⊥, unit-sd.

| vs tanh R* | |
|---|---|
| Where ψ sits | On the **scalar** \(z_2\) (one softplus), not on each facet before multiplying |
| Shape | Sparse “high second-index” spikes; τ controls how rare |
| vs SoftAND* | SoftAND* needs *per-facet* co-activation; SoftThresh only cares that the *sum* of facet products is large |
| Separable? | softplus of a sum is **not** finite-rank separable — different inductive bias than R*/SoftAND* |

---

## 4. Cosine (exploratory only)

**Idea:** “directional alignment of facet vectors,” ignoring magnitudes.

\[
\phi_{\mathrm{raw}}=\bigl\langle t_u/\|t_u\|,\; t_a/\|t_a\| \bigr\rangle
\]

then ⊥, unit-sd.

| vs tanh R* | |
|---|---|
| Uses | angles only; R* uses even-warped magnitudes × products |
| Risk | mostly low-rank in normalized facets → often absorbed by richer bilinear/Blob; hence not lock-eligible |

---

## 5. Foils (same in both studies, math tightened here)

| Foil | Role |
|---|---|
| **PL** | Same \(z_2\) bilinear, unit-sd, **no ⊥** — “is Δ_proj just from a second linear channel?” |
| **NC1** | Feature-free noise — “is Δ_proj just from any logit jitter?” |

NC1 amp fix: v2 unit-sd made NC1 ~2× louder than R*’s accidental sd≈0.5. We now set `nc1_amp=0.5` so G5 matches the R* null loudness.

---

## One-line map

| Family | One line |
|---|---|
| **R* tanh** | Even warp of a second facet-product channel |
| **SoftAND*** | Thresholded per-facet AND, then strip bilinear |
| **SoftThresh** | Soft threshold on the second-index score, then strip bilinear |
| **Cosine** | Facet-direction alignment, then strip bilinear |
| **PL** | Second-index bilinear, no strip |
| **NC1** | Unstructured noise (amp-matched to R*) |
