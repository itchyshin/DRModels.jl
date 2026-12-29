- **Gaussian Q–Q and worm plots can now use the fitted group effects** ([#2088](https://github.com/itchyshin/DRModels.jl/issues/2088)).
  With a Makie backend and AlgebraOfGraphics loaded, use
  `qq_plot(fit; rule=:drmtmb)` or `worm_plot(fit; rule=:drmtmb)`.
  Both plots label the conditional reference and omit unmeasured responses
  and zero-weight observations. Omitting `rule` keeps the native reference.
