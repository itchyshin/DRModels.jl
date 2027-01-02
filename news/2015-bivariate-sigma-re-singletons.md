- **Bivariate Gaussian `sigma` random effects now refuse all-singleton groups.** When every group
  holds one row, `drm()` raises an `ArgumentError`, as `drmTMB` does. Data with at least one repeated group
  do not change.
