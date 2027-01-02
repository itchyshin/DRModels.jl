- **Prepared one-predictor joint missing-data fit (Gaussian or Bernoulli predictor): `converged` follows the unit-free rule (#1050).**
  It used the absolute gradient test. It now requires that the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate. A fit whose residual SD
  is very small can now read converged where it read not converged; a fit stopped at its
  start by a loose `g_tol` now reads not converged.
