- **`impute_model` now refuses a `Binomial` predictor model with a probit or cloglog link (#2017).**
  The missing-predictor fitter is logit only, so these links were silently fitted as logit.
  Use `Binomial()`. Response models are unchanged. Test: `test/test_2017_impute_binomial_link.jl`.
