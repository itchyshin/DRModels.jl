- **Fixed-effect bivariate lognormal fits honour prior weights.**
  Each row's weight applies to the Gaussian log density and the change of scale back to the original responses. Weighted fits use complete response pairs.
  `miss_control(response = "include")` now reaches the inner fit on the log scale, so partly observed rows enter the coefficients; before, they were dropped from the estimates but still counted in the change of scale.
