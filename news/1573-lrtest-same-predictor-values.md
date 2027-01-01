- **`lrtest`, `anova` and `lrt_boundary` refuse two fits to different predictor values (#1562, #1573).**
  They compared the responses but not the predictors, so two models fitted to different values of the
  same column gave a meaningless statistic. They now stop with an error that names the column. A
  predictor that was centred or rescaled between the two fits is refused too: fit both models to one
  table, or give the changed column its own name. Rows dropped for a missing value do not count.
