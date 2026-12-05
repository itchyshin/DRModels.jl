# After task: `fitted_distribution` (#1699)

Shannon coordinating. Hopper (fixture coefficients) and Noether (population
parameters). No subagents.

## What changed

`fitted_distribution(fit, newdata=nothing, response=nothing)` returns the
univariate Gaussian population distribution. Scorecard row
`ft_fitted_distribution` (PR #1689). In-sample parameters are the fitted
mean and the response-scale residual standard deviation. `newdata` goes
through `predict_parameters` at `type=:response`.

## Rose audit

- **Claim.** For the committed `bridge-minus-term` Gaussian, the returned
  `params.mu` and `params.sigma` equal the linear predictor and
  `exp(sigma_(Intercept))` built from the recorded drmTMB 0.7.0
  coefficients (`mu_(Intercept) = 1.23602776609841`, `mu_x =
  0.46447548853442899`, `sigma_(Intercept) = -1.1248394705581199`).
- **Evidence.** `test/test_fitted_distribution.jl` builds those two vectors
  from `expected.toml` and `data.csv` and requires agreement to 1e-6.
  `d` and `p` are then the normal density and cdf of that recorded
  distribution. The fixture does not store a drmTMB `fitted_distribution`
  probability vector; the probabilities are that documented Gaussian cdf,
  not a second optimiser. No drmTMB source was vendored.
- **Scope.** A non-Gaussian fit and a univariate call that passes
  `response` are refused. The bivariate marginal (`response` in 1 or 2)
  is not implemented.
- **Verdict.** The univariate Gaussian call in the scorecard is covered.
  Other families and the bivariate marginal remain out of scope.
