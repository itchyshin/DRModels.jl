# Group modes for VA and BetaBinomial sd(g) fits, and NaN standard errors on clamped rows (refs #1792, #1796, #1793, #1354)

## What was decided (23 December 2026)

- #1792: `fitted()` includes the group effects; the stored means stay population values. The modes go
  in `scales[:cond_fit_eta_re]` for the VA routes and the BetaBinomial `sd(g)` route. The
  `structured_effects()` rows stay as they are and the difference from drmTMB is documented.
- #1796: `NaN` with a note, only where the clamp that this fit uses is active, not drmTMB's band. A
  capped mean loses only its response-scale SE. NegBinomial2, Gamma and Beta scale rows outside their
  band report the clamped sigma.
- #1793: both guards stay; the limit is documented.
- #1354: the hold on PR #1423 stays; one docstring line is added.

## What changed

- **VA fits** (`src/variational.jl`): the objective can hand back the mean `m` of each group's fitted
  normal, and the five fitters store it per row. If an inner solve is not stationary, the failure key
  is stored instead and `fitted()` refuses.
- **BetaBinomial `sd(g)`** (`src/betabinomial.jl`): the modes are stored by the helper that the other
  adaptive-quadrature routes use. A mode that had to be reset is now counted, so it cannot be reported.
- **Clamps**: each fitter that clamps a linear predictor stores its band in `scales[:clamp_mu]` or
  `scales[:clamp_sigma]`. `predict(...; se = true)` and `predict_parameters(...; se = true)` read it. The two keys
  are bookkeeping keys, so `sigma()`, the R bridge and `simulate()` do not see them as parameters.
- **Docs**: `predict_parameters`, `predict`, `fitted` and `structured_effects` help, the convergence
  guide, the Laplace/VA guide, the prediction guide and the Rosetta page.

Estimates, log-likelihoods, covariances and stored means are not changed by any of this.

## Checks

On Totoro, one thread per process.

- `test_1792_va_betabinomial_fitted_modes.jl`: compares each stored mode with an independent maximisation of
  the evidence lower bound (VA) or of the penalised density (BetaBinomial). On `main` (Julia 1.10):
  19 pass, 12 error, each on the refusal of `fitted()` or the missing helper.
- `test_1796_clamped_prediction_se.jl`: on `main` (Julia 1.10) 37 pass, 16 fail, 2 error.
- With the change both tests pass on Julia 1.10 and 1.13.
- Every test file that names a changed function, plus the quantile-residual and clamp tests: 268 files on
  1.10 and 339 on 1.13, all passing. Files were run in groups of 12 per process, each in its own
  module. `test_postfit_conditional_residuals.jl` and `test_wave2_postfit.jl` build fixtures in `Main`, so they
  fail when grouped and were run alone. On 1.13, 279 of the 339 files ran before the last source edit
  (one line in `src/quantile_residuals.jl`, below) and were not repeated; on 1.10 all ran after it.

Two problems were found by these runs and corrected:

- The quantile residuals of a fit with one random intercept read every entry of `scales` row by row, so the
  new three-number clamp entry was an error (seen on a Gamma fit). `_at_index` now skips the entries that
  have no value per row. That includes the flag for a failed mode, which had the same problem before.
  `test_1796_clamped_prediction_se.jl` covers both.
- `test_fitted_conditional.jl` listed only the `cond_` keys as internal. It now also requires that the clamp
  keys do not appear in `sigma()` or in the R bridge.

The documentation site was not built, and the full suite was not run here.

## Not covered

- `predict_parameters` rows for `nu`, `zi`, `hu`, `zoi`, `coi` and the `sd` blocks also pass through
  clamps on some routes. Their SEs are not blanked: the decision names `sigma` and the capped mean.
- Tweedie, BetaBinomial, ZeroOneBeta and LogNormal still report `exp` of the raw predictor for a `sigma`
  row outside the band (with `NaN` SE). The decision names NegBinomial2, Gamma and Beta.
  TruncatedNegBinomial2 was treated as NegBinomial2, whose clamp it shares.
- On the `sd(g)` and sparse Laplace routes the stored `sigma(fit)` is the raw value, so it can differ from
  `predict_parameters` for a training row past the clamp.
- `sd(g)` fits of other families keep refusing the default `fitted()`.
- The `fitted` help still says that `marginal = :Laplace` fits keep no modes. The Rosetta page and
  `test_laplace_fitted_modes.jl` show that they do. It was wrong before this change and is left for its own fix.
- When the hold on PR #1423 is lifted, the internal code that relies on `exp(mu)` for LogNormal has to be
  repaired first: `predict(type = :mean)`, `simulate(newdata)`, and the stored means of fits with missing responses.
