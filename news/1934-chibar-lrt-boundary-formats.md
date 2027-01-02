- **`chibar_pvalue` and `lrt_boundary` accept drmTMB's argument and result formats (#1934).**
  `chibar_pvalue` now takes `q` by position or keyword and accepts an array of statistics, and
  `lrt_boundary` also takes `q` by position. `lrt_boundary` now returns a fifth field, `df`, the
  difference in degrees of freedom, so code that destructures the whole result by position sees
  one more element. Existing p-values are unchanged.
