- **Gaussian `sigma`-phylogeny location-scale optimiser: its `converged` flag follows the unit-free rule (#1050).**
  `_glsp_optimise` used the absolute gradient test. It now requires that the optimiser was not stopped by its iteration limit, and the Newton step is at most `1e-3` standard errors in every coordinate, and that the
  likelihood is finite at the points used to form the Hessian.
  This changes the flag of ML and penalised (MAP) fits. A REML fit reports the flag of its own joint
  REML fit, and a coupled fit that ends on the correlation bound reports the flag of the bound fit;
  this entry changes neither.
