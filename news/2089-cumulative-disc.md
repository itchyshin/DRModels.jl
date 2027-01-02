- **`CumulativeLogit()` fits a discrimination formula `disc ~ z` (refs #2089).** The model is
  `Pr(y ≤ k) = logistic(disc·(θ_k − η))` with `log(disc) = Zγ`, as in drmTMB. The `disc` intercept is
  fixed at `log(disc) = 0`, so `coef(fit, :disc)` are log-ratios of discrimination, and `disc ~ 1` is the
  same fit as no `disc` formula. `fitted`, `predict(type = :mean)`, `predict_parameters`, `simulate`,
  the quantile and Pearson residuals and the R bridge payload use the fitted discrimination, and `sigma(fit)` is the
  latent scale `1/disc`. On the issue's example the estimate (0.5687), the log-likelihood gain (16.68)
  and the category probabilities agree with drmTMB. `disc ~ 0 + z` and a `disc` predictor with two
  categories are refused, as in drmTMB. A `disc` predictor together with a random or structured effect,
  which drmTMB fits, is refused by name for now.
