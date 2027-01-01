- **`prediction_grid(fit, data; focal, at, condition, margin, n)` builds a grid from a fitted model,
  as drmTMB's `prediction_grid()` does.** It keeps the predictors named in the fit's formulas, sweeps
  the `focal` ones and holds the rest at a reference value (`margin = :mean_reference`: numeric mean,
  first value for `Bool` and categorical columns) or repeats the supplied rows (`margin = :empirical`).
  Pass the result to `predict` or `predict_parameters`. `weights` is accepted but does not change the
  rows. The existing `prediction_grid(reference; ...)` form is unchanged.
