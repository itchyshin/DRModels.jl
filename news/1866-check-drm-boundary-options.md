- **`check_drm` has optional `rho_boundary` and `sd_boundary` checks (#1866).** Each adds a
  report-only entry (`rho_boundary_check`, `sd_boundary_check`) for correlations or random-effect
  standard deviations near their boundary. Each SD is divided by its own reference before the
  comparison, so the answer does not depend on the units of a response. Without these keywords the
  report is unchanged.
