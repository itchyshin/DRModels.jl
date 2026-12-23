- **`fit_coevolution`, `fit_coevolution_q2_residual`, `fit_q4_sparse_fisherz` and `fit_q4_sparse_tmb` now return a `status` (refs #946).**
  `status` is `:converged` only when the optimiser flag is set and the scale-free
  gradient at the reported point passes; `:boundary` when a finite-difference
  probe there was not finite (the two coevolution fits); otherwise
  `:not_converged`. `converged` is unchanged and can be `true` while `status` is
  `:not_converged`. The q=2 REML fit (`fit_coevolution_q2_reml`) now applies the
  same gradient rule before it reports `:converged`. No Hessian is checked.
