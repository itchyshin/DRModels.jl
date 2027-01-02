- **`biv_gaussian()` is now a public family for bivariate fits (refs #1969).** `drm(bf, biv_gaussian(); data)`
  and `drm(bf; family = biv_gaussian(), data)` fit the same model as `drm(bf, Gaussian(); data)`.
  On these two `biv_gaussian()` routes only, `missing = miss_control(rule = :drmtmb, …)` is also
  accepted. Existing fits are unchanged.
