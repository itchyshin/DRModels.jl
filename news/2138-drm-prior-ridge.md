- __You can now pass `drm_prior_ridge` arguments in drmTMB order.__
  For example, `drm_prior_ridge("mu", "all", 2.5, "exclude")` leaves the
  intercept unpenalized. Named arguments still work. The constructor rejects
  unsupported parameter names and Boolean values of `lambda` but accepts zero.
