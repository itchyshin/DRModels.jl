- **Internal correlated slope-axis fitter (`_fit_slope_axis_re`, not reached by `drm()`): `converged` follows the unit-free rule (#1050).**
  It used the optimiser's own flag. It now requires that the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate. The point estimate is
  computed as before.
