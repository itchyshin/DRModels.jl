- **The prior constructors also take drmTMB's positional arguments (#1933).** `drm_prior_normal`,
  `drm_prior_ridge`, `drm_prior_student_t`, `drm_prior_sd_gamma` and
  `drm_prior_residual_sd_gamma` now have positional methods, and `drm_prior_student_t` accepts
  `mean` as another name for `location` (passing both is an `ArgumentError`). Existing keyword
  calls are unchanged.
