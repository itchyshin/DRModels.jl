- **`drm_prior_sd_gamma` accepts drmTMB's argument order (#2138).**
  Use `drm_prior_sd_gamma("mu", "site", "(Intercept)", 2.5, 1.7)` or
  `drm_prior_sd_gamma("mu", "site"; shape=2.5, rate=1.7)`.
  The constructor now rejects Boolean rates.
