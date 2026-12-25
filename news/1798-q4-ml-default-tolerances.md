- **Four-axis (q=4) bivariate ML fits run closer to the optimum by default (refs #1798).** The
  defaults are now `q4_g_tol = 1e-5` (was `1e-4`) and `q4_f_reltol = 1e-12` (was `1e-7`), for
  `Gaussian()` and `LogNormal()`. In 90 simulated phylogenetic data sets one fit on the old defaults
  ended within 0.001 standard errors of the optimum, the distance `convergence_status` now asks for;
  66 do on the new ones. 38 of these fits read `:converged` under the old status rule and defaults,
  and 20 do now; under the new status rule with the old defaults it would be 1. Log-likelihoods rose
  by at most 0.004.
  Coefficients that have a standard error moved by at most about 0.03 of it, in the 75 data sets
  where this was recorded. Coefficients without a standard error were not measured; 40 of the 90
  data sets have some. A fit takes about 1.4 times as long (median).
  With few species or few rows per species the optimum often has a singular group covariance. The
  old defaults could stop before it; the fit now reaches it and reads `:degenerate`, `:boundary` or
  `:not_converged`, and some coefficients of that covariance then have no standard error. Other fits can still
  stop short and read `:not_converged`; `convergence_info(fit)` shows by how much.
  REML fits and the refits of `bootstrap_sigma_a` do not change. Pass
  `q4_g_tol = 1e-4, q4_f_reltol = 1e-7` for the old behaviour.
