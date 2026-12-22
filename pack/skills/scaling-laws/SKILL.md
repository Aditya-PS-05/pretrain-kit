---
name: scaling-laws
description: Fit, check and use scaling laws for language-model pretraining. Use when fitting loss against model size, data or compute (power laws with an irreducible term), extrapolating to larger runs, estimating training FLOPs with the 6ND rule, or splitting a compute budget between parameters and tokens.
---

# Scaling laws

A scaling law is a model of final loss as a function of size: `L(N) = E + A * N**(-alpha)` for parameters, or `L(N, D) = E + A / N**alpha + B / D**beta` for parameters and tokens (this second form is the one reported by Hoffmann et al. 2022, "Training Compute-Optimal Large Language Models"). `E` is the irreducible loss: what no amount of scale removes. The numbers below come from simulations with made-up laws, not from any published fit.

## Fitting

**Subtract E before taking logs.** `log(L - E)` is a straight line in `log N` with slope `-alpha`; `log L` is not. Fitting a pure power law to `log L` ignores `E` and gets everything wrong. In a simulation with `E = 1.8, A = 500, alpha = 0.3` and noise-free runs from `1e7` to `1e9` parameters, a straight line through `log L` gave `alpha = 0.157`, predicted 1.32 at `1e11` where the truth is 2.05, and fell below `E` itself beyond about `1.4e10`.

**A robust recipe.** For a fixed `E` the rest is linear regression of `log(L - E)` on `log N`. So search `E` over a grid strictly below `min(L)` (every candidate must keep `L - E > 0`), fit the line for each, and keep the best. Include `E = 0` in the grid, or a pure power law can never be found. Residuals in log space measure relative error, so small and large models count alike; residuals of `L` itself weight the largest losses (the smallest models) most. Pick one, state it, and judge it on held-out runs, not on in-sample error.

**Units change A, not alpha.** Measuring `N` in millions instead of parameters divides `A` by `1e6**alpha` and leaves `alpha` and `E` unchanged. The base of the logarithm does not change the slope either. Report the units of `N` with `A`.

## E and alpha trade off

The data rarely pin down `E`. A lower `E` with a smaller `alpha` fits a short range of sizes almost as well as the truth, and the two diverge only when extrapolated. In a simulation with six runs from `1e7` to `3e8` parameters and 1% multiplicative noise, refitting over 200 noise draws gave `E` anywhere from 0 to 2.2 (90% range; true value 1.8), with a correlation of 0.97 between fitted `E` and fitted `alpha`. The prediction three times beyond the largest run was within -8% to +3%; 33 times beyond, within -25% to +8%.

So:

- **Hold out the largest runs.** Fit on the smaller ones, predict the largest, and report that error. It is the only direct evidence the law extrapolates.
- Report the range of sizes the fit saw, and how far beyond it any prediction goes.
- Refit on resampled or re-noised data to see how much `E` and `alpha` move, before quoting either to two decimals.
- Prefer more decades of `N` over more points within one decade.

## Training compute: C = 6ND

A training step costs about 6 FLOPs per parameter per token: 2 for the forward pass, 4 for the backward pass (gradients with respect to both inputs and weights). (That split was measured on a linear layer; the approximation is the one reported by Kaplan et al. 2020, "Scaling Laws for Neural Language Models".) Measured with `torch.utils.flop_counter.FlopCounterMode` on small GPT models, the matmul FLOPs of one training step matched

```
6 * (non-embedding parameters + output head parameters) * tokens + 12 * n_layer * T * d_model * tokens
```

to within 1%, where `T` is the context length. Where 6ND is off:

- **Attention at long context.** The second term is the attention score and value matmuls, computed densely. Relative to `6N` it is about `T / (6 * d_model)` when the blocks hold most of the parameters: 8% at `T = 2048, d_model = 4096`, 33% at `T = 8192`. A causal kernel that skips the masked upper triangle does about half of it.
- **Embeddings.** The input embedding lookup and learned position embeddings cost no matmul FLOPs; the output head costs 6 FLOPs per weight per token like any other layer. Counting every parameter in `N` overstated the FLOPs by about half in one small untied model (vocabulary 8000, width 256). The share matters at small scale: with a 50257-token vocabulary and blocks of `12 * d_model**2` parameters each, the token embedding is about half of blocks plus embedding at width 512 and 8 layers, and about 3% at width 4096 and 32 layers.
- Normalisation, activations, softmax and the optimizer step are not matmuls and are left out of both counts.

Say which `N` a law uses (with or without embeddings) and keep it consistent between fitting and planning.

## Compute-optimal allocation

With `L = E + A / N**alpha + B / D**beta` and `C = 6ND`, substitute `D = C / (6N)` and set `dL/dN = 0`. The optimum satisfies `alpha * A / N**alpha = beta * B / D**beta`, so the two reducible terms stand in the ratio `beta : alpha`, and

- `N_opt` grows as `C**(beta / (alpha + beta))` and `D_opt` as `C**(alpha / (alpha + beta))`,
- the constant in front of `N_opt` is `(alpha * A / (beta * B))**(1 / (alpha + beta))` times `(1/6)**(beta / (alpha + beta))`, and `D_opt = C / (6 * N_opt)`.

With `alpha = beta`, N and D both grow as `sqrt(C)` and the tokens-per-parameter ratio is constant. With `alpha != beta` it is not: for `alpha = 0.3, beta = 0.25, A = B = 400`, `D/N` is 29 at `1e20` FLOPs, 44 at `1e22` and 67 at `1e24`. A fixed tokens-per-parameter rule is therefore a property of one fit, not a law.

Check any implementation numerically: `6 * N * D` must equal `C`, and moving `N` either way along the budget must raise the loss. Compare reducible losses (`L - E`) when you do, because `E` can swamp the difference in floating point.

## Common mistakes

| Mistake | Effect |
|---|---|
| Fitting `log L` against `log N` with no `E` | `alpha` far too small; predictions eventually fall below the irreducible loss |
| Grid for `E` reaching `min(L)` | `log(0)`; the fit crashes or returns infinities |
| Grid for `E` starting above 0 | A pure power law cannot be recovered |
| Returning the slope as `alpha` | `alpha` has the wrong sign; check that predicted loss falls with `N` |
| Judging the fit by in-sample error | Says nothing about extrapolation; hold out the largest runs |
| Forgetting the 6 in `C = 6ND` | Every planned run is 6 times too large for the budget |
| Swapping the exponents of the allocation | Invisible when `alpha = beta`, wrong otherwise; test with unequal exponents |
| Mixing `N` with and without embeddings | Laws and budgets disagree, most at small scale |
