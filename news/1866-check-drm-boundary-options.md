- **`check_drm` has optional `rho_boundary` and `sd_boundary` checks (#1866).** Each adds a
  report-only entry (`rho_boundary_check`, `sd_boundary_check`) for correlations or random-effect
  standard deviations near their boundary. The correlation
  check also reads the fitted `cor(...)` coefficients, such as the one between the `(1 | p | g)`
  effects of `mu` and `sigma`, and the correlations of `sd()` regression fits on a correlated
  block. Each SD is divided by its own reference before the
  comparison, so the answer does not depend on the units of a response. Without these keywords the
  report is unchanged.
