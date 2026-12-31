- **`objective_at` now works for a Gaussian REML fit with `(1 | p | g)` in both `mu` and `sigma` (#2008).**
  The SD and correlation coefficients (`resd`, `cor`) can be moved. The `mu` and `sigma`
  coefficients are integrated out of this criterion and are refused. Estimates are unchanged.
  Test: `test/test_2008_coupled_reml_objective_at.jl`.
