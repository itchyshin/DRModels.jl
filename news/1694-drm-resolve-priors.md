- **`drm_resolve_priors` is exported (refs #1694).** The drmTMB spelling of
  `resolve_priors`: `drm_resolve_priors(formula, family; data, priors)`, or
  `drm_resolve_priors(formula, family, data, priors)` in the R argument order.
  As in drmTMB, `family` may be omitted when `data` and `priors` are named, and
  is then `Gaussian()`. Experimental tier; no estimate or default changes.
