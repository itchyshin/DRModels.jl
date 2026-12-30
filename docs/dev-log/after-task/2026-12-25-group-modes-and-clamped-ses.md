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
- `test_1796_clamped_prediction_se.jl`: the final file on `main` (Julia 1.10) gives 46 pass, 19 fail, 3 error.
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

### After the review

The review found that the advice in the convergence guide was wrong for the main limit. In `src/`
only help text changed afterwards.

- The guide said to rescale the response when a fit stops at a limit. On a 32-tip tree with a residual SD
  about 1e-6 of the phylogenetic SD, the default fit stops at a ratio of 1.2207e-4 with the response as it is,
  times 1000 or divided by 1000, and reports convergence with `NaN` standard errors. `algorithm = :gls` reaches
  5.9e-7 and a log-likelihood of 327.3 instead of 171.4. The guide now gives advice for each limit.
- `algorithm = :gls` is not a general remedy, and the guide says so. `LogNormal()` refuses the keyword; a
  Gaussian fit of `log(y)` gives the same estimates, and its log-likelihood minus `sum(log.(y))` equals the
  LogNormal one (-69.65288 both). On a tree with tips at different distances from the root it is another
  model (at an ordinary residual SD, log-likelihood -75.83 against -77.46).
- TruncatedNegBinomial2 is named in the help and the news, and has its own case in the 1796 test.
- The `fitted` help said that `marginal = :Laplace` fits keep no modes. One fit per family showed that Poisson,
  NegBinomial2, Binomial, Gamma and Beta `(1 | g)` keep them; Student and SkewNormal do not.

Rerun after these edits, on Julia 1.10 and 1.13, all passing: the two new tests, `test_fitted_conditional.jl`,
`test_laplace_fitted_modes.jl`, `test_laplace_fitted_modes_more.jl`, `test_truncated_nb.jl`,
`test_report_clamped_sigma.jl`, `test_predict_parameters.jl`, `test_eta_clamp_parity.jl`,
`test_985_reference_docs_blocks.jl` and `test_api_stability.jl`. The wider run above was not repeated.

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
- Student fits with `marginal = :Laplace` and SkewNormal `(1 | g)` fits keep no modes, so the default `fitted()`
  refuses them, as before.
- When the hold on PR #1423 is lifted, the internal code that relies on `exp(mu)` for LogNormal has to be
  repaired first: `predict(type = :mean)`, `simulate(newdata)`, and the stored means of fits with missing responses.
