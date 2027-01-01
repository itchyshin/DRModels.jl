- Gaussian `relmat` fits now accept **precision matrices** (#2138).
  Pass `Q` instead of `K` and use `ids` to match groups by label.
  Mean models can include known sampling covariance `V`. Matching mean
  and log-scale intercepts estimate their correlation under ML.
