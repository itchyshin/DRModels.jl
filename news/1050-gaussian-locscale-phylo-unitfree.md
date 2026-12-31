- **Gaussian `sigma`-phylogeny location-scale optimiser: its `converged` flag follows the unit-free rule (#1050).**
  `_glsp_optimise` used the absolute gradient test. It now requires that the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate, and that the
  likelihood is finite at the points used to form the Hessian. The REML path reads this flag
  as its ML convergence flag.
