- **Gaussian `(1 + x | g)` mean with `sigma ~ (1 | g)`: `converged` follows the unit-free rule (#1050).**
  The flag, and the decision to restart the optimiser, used the absolute gradient test or a
  gradient bound scaled by the objective, both of which depend on predictor units. They now
  use one rule: the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate. A fit stopped at its start by a loose `g_tol` now reads not converged.
