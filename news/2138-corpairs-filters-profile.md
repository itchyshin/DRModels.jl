- **`corpairs(fit; format = :table, ...)` adds drmTMB filters and profile intervals (#2138, #1962).**
  Table-format `corpairs()` now accepts `level`, `group`, `block`, and `class`
  filters (with drmTMB's location aliases) and opt-in `conf_int = true`
  (`conf_level = 0.95`, `method = :profile`) profile-likelihood confidence
  intervals for constant residual `rho12` and univariate Gaussian correlated
  `(1 + x | g)` blocks, returning the 27-column drmTMB schema. The default
  `corpairs(fit)` return is unchanged.
