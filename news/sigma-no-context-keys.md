- **`sigma(fit)` on a `CumulativeLogit` fit returns an empty `Dict` (#1357).** It
  returned the linear predictor and the cut points as if they were scale
  parameters. The family has no fitted scale, so the result is now empty, as the
  docstring says. The R bridge `sigma` entry is empty for these fits too. The cut
  point parameters are still in `coef(fit, :cutpoints)`.
