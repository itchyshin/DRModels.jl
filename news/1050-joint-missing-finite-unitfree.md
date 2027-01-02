- **Prepared finite-state (ordinal or categorical) joint missing-data fit: `converged` follows the unit-free rule (#1050).**
  It used the absolute gradient test. It now requires that the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate. A fit stopped at its
  start by a loose `g_tol` now reads not converged. If the optimiser returns a point with a
  non-finite likelihood, the conditional probabilities are reported as unavailable.
