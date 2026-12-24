- **Test: the Gaussian `sigma ~ 1 + (1 | g)` Laplace fit is compared with drmTMB on outer curvature and log-likelihood (drmTMB#2025).**
  `test/test_drmtmb_2025_sigma_re_curvature.jl` fits the `re_gaussian_sigma_re` row of the
  parity scorecard (300 rows, 25 groups) and compares it with drmTMB 0.9.0 (`engine = "tmb"`):
  the five estimates within `1e-8`, the log-likelihood within `1e-9`, the positive-definite
  flag of the outer Hessian (`convergence_info(fit)$pd_hessian` in R,
  `isposdef(Symmetric(vcov(fit)))` in Julia), and the eigenvalues of that Hessian and the
  standard errors within a relative `1e-5`. The data and the R script that wrote the
  reference values are in `test/fixtures/drmtmb_2025_sigma_re/`. No fitting code changed.
