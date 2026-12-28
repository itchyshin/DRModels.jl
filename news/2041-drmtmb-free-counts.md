- **Explicit `rule = :drmtmb` information criteria count free q=4 parameters (#2041).**
  `dof`, `dof_residual`, `aic`, `bic`, and `aicc` accept `rule = :native` (default) or
  `rule = :drmtmb`. The drmTMB rule drops zero-pinned covariance coordinates on a split
  Gaussian four-axis fit, so a 17-coordinate working vector counts as 13 free parameters.
  `loglik` / `loglikelihood` keep the same likelihood value under that rule. Native Julia
  defaults still use the storage width. Full (untagged) q=4 blocks pin nothing and keep 17
  under both rules.
