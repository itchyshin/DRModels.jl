- **Internal `sigma` random-intercept fitter (`_fit_sigma_axis_re`, not reached by `drm()`): `converged` follows the unit-free rule (#1050).**
  It used the absolute gradient test. It now requires that the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate. The point estimate is
  computed as before.
