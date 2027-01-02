# Discrimination formula for CumulativeLogit

## Goal
Fit `disc ~ z` with `CumulativeLogit()` as pinned drmTMB (`99bb72f65`) does, refs #2089.

## What changed
- `bf()` accepts `disc`; `CumulativeLogit()` fits `Pr(y ≤ k) = logistic(disc·(θ_k − η))`,
  `log(disc) = Zγ`, with the `disc` intercept fixed at 0 and dropped.
- `fitted`, `predict(type = :mean)`, `predict_parameters`, `sigma` (`1/disc`), `simulate`, the
  quantile residuals, the summary, the missing-response rebuild and the R bridge payload use `disc`.
- The refusals follow drmTMB: two categories, a removed intercept, an offset or a random term in `disc`.

## Choices
- `disc ~ 1` is dropped before fitting, so the fit is identical to one with no `disc` formula.
- The likelihood reuses the existing row kernel at `disc·η` and `disc·θ`; the path without `disc`
  is unchanged.
- drmTMB source was read for the contract; only its numerical output is stored in the test.

## Evidence
See `docs/dev-log/check-log.d/2026-12-29-cumulative-disc.md`.

## Not done
- `disc ~ z` with a random, structured or `sd(group)` term on the mean. drmTMB fits a random
  intercept with it; here it is refused by name.
- drmTMB's own `engine = "julia"` still refuses `disc` before Julia starts. The bridge payload here is ready.
