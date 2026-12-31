- **`convergence_status` reads the objective a REML fit minimised (refs #1798).** It tested whether
  the stored likelihood was finite, and took the curvature of a fit without standard errors, from the
  ordinary likelihood kept for profile intervals. Both checks now use the restricted likelihood.
