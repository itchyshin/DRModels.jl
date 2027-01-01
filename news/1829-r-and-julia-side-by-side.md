- **R and Julia side by side for ordinary GLMs (#1829).** The Rosetta page and the Poisson
  and binomial tutorials show the drmTMB call and the DRModels.jl call for the same data, with
  the printed output of both. The page also corrects one claim: `cbind(k, n - k) ~ x` works
  in DRModels.jl, so the failures do not need their own column.
  It lists three differences between the packages: the contrasts of ordered factors, the
  reference level of text predictors with mixed-case or accented labels, and coefficient names.
