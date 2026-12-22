- **`drm_resolve_priors` is exported (refs #1694).** The drmTMB spelling of
  `resolve_priors`, taking `data` and `priors` positionally:
  `drm_resolve_priors(formula, family, data, priors)`. As in drmTMB, `family`
  may be omitted and is then `Gaussian()`. Experimental tier; no estimate or
  default changes.
