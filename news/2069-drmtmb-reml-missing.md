- `miss_control` takes `rule = :drmtmb` (default `:native`, unchanged). With it, a univariate
  Gaussian fit with `method = :REML` is refused, as in drmTMB, when a model column has missing
  values and the control is not `response = "drop"`, `predictor = "fail"`. (#2069)
