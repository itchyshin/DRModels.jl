- **Gaussian fits can use drmTMB's soft limits on log σ (#2138).**
  Set `logsigma_clamp` and `logsigma_clamp_margin` in `DRMControl` for
  maximum likelihood with fixed effects, a mean random intercept, or
  independent mean and scale intercepts for the same group. In the last
  case, `repeatability` explains why it cannot report a ratio if a fitted
  group crosses either limit. Omitting both settings keeps existing fits unchanged.
